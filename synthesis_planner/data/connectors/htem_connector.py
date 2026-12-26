"""Priority 01 Connector: NREL/NLR High-Throughput Experimental Materials Database (HTEM).

Queries the live HTEM REST API (https://htem-api.nlr.gov/api/sample_library) to acquire
structured combinatorial Pulsed Laser Deposition (PLD) and Magnetron Sputtering records
and normalize them into the unified NOMAD process schema.
"""

from __future__ import annotations

import json
import logging
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

from synthesis_planner.data.nomad_process_schema import (
    NOMADChamberEnvironment,
    NOMADMethodFamily,
    NOMADOutcomeSpec,
    NOMADPrecursorSpec,
    NOMADProcessStep,
    NOMADSubstrateSpec,
    NOMADSynthesisOutcome,
    NOMADSynthesisProcess,
)

log = logging.getLogger(__name__)

HTEM_API_BASE = "https://htem-api.nlr.gov/api"


def _fetch_json(url: str, timeout: int = 25) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "SynthesisPlanner-HTEM/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _safe_float(val: Any) -> Optional[float]:
    try:
        if val is None or val == "":
            return None
        return float(val)
    except (ValueError, TypeError):
        return None


def _safe_int(val: Any) -> Optional[int]:
    try:
        if val is None or val == "":
            return None
        return int(float(val))
    except (ValueError, TypeError):
        return None


def fetch_htem_libraries(
    out_dir: Path,
    fetch_pld_details_limit: int = 250,
) -> List[Dict[str, Any]]:
    """Download all sample libraries from HTEM API and enrich PLD/pulsed libraries with detail fields."""
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_file = out_dir / "htem_sample_libraries.json"

    log.info("Fetching HTEM sample_library catalog from %s/sample_library ...", HTEM_API_BASE)
    libraries: List[Dict[str, Any]] = _fetch_json(f"{HTEM_API_BASE}/sample_library", timeout=45)
    log.info("Retrieved %d combinatorial libraries from HTEM.", len(libraries))

    # Enrich libraries with cycles != None/0 (PLD candidates) using /api/sample_library/{id}
    enriched_cache: Dict[int, Dict[str, Any]] = {}
    pld_candidates = [lib for lib in libraries if lib.get("deposition_cycles") not in (None, 0)]
    log.info("Fetching detailed laser/pressure parameters for %d PLD-indicator HTEM libraries...", min(len(pld_candidates), fetch_pld_details_limit))

    for lib in pld_candidates[:fetch_pld_details_limit]:
        lib_id = lib["id"]
        try:
            detail = _fetch_json(f"{HTEM_API_BASE}/sample_library/{lib_id}", timeout=15)
            detail.pop("sample_ids", None)
            enriched_cache[lib_id] = detail
        except Exception as e:
            log.debug("Failed to fetch HTEM detail for library %s: %s", lib_id, e)

    merged: List[Dict[str, Any]] = []
    for lib in libraries:
        lid = lib["id"]
        if lid in enriched_cache:
            merged_item = {**lib, **enriched_cache[lid]}
        else:
            merged_item = lib
        merged.append(merged_item)

    with open(raw_file, "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2)
    log.info("Saved %d HTEM records to %s", len(merged), raw_file)
    return merged


def map_htem_to_nomad(raw_libraries: List[Dict[str, Any]]) -> List[NOMADSynthesisProcess]:
    """Convert raw HTEM library dicts into unified NOMADSynthesisProcess records."""
    processes: List[NOMADSynthesisProcess] = []

    for lib in raw_libraries:
        lid = str(lib["id"])
        elements = [str(e) for e in (lib.get("elements") or []) if e]
        compounds = [str(c) for c in (lib.get("deposition_compounds") or []) if c]
        powers = lib.get("deposition_power") or []
        has_power = any(_safe_float(p) is not None and _safe_float(p) > 0 for p in powers) if isinstance(powers, list) else False

        cycles = _safe_int(lib.get("deposition_cycles"))
        pulses = _safe_int(lib.get("deposition_target_pulses"))
        energy = _safe_float(lib.get("deposition_energy"))
        rep_rate = _safe_float(lib.get("deposition_rep_rate"))
        ts_dist = _safe_float(lib.get("deposition_ts_distance"))

        if cycles or pulses or energy or rep_rate:
            method_fam = NOMADMethodFamily.PULSED_LASER_DEPOSITION
            role = "pld_target"
        elif has_power:
            method_fam = NOMADMethodFamily.SPUTTER_DEPOSITION
            role = "sputter_target"
        else:
            method_fam = NOMADMethodFamily.PHYSICAL_VAPOR_DEPOSITION_OTHER
            role = "vapor_source"

        precs: List[NOMADPrecursorSpec] = []
        for idx, comp in enumerate(compounds):
            pwr = _safe_float(powers[idx]) if isinstance(powers, list) and idx < len(powers) else None
            precs.append(NOMADPrecursorSpec(
                formula_or_name=comp,
                role=role,
                power_W=pwr,
            ))

        sub_mat = lib.get("deposition_substrate_material")
        init_T = _safe_float(lib.get("deposition_initial_temp_c"))
        substrate = NOMADSubstrateSpec(
            material=str(sub_mat) if sub_mat else None,
            substrate_temperature_C=init_T,
        )

        gases = [str(g) for g in (lib.get("deposition_gases") or []) if g]
        flows = [_safe_float(f) for f in (lib.get("deposition_gas_flow_sccm") or [])]
        flows_clean = [f for f in flows if f is not None]
        base_p = _safe_float(lib.get("deposition_base_pressure_mtorr"))
        growth_p = _safe_float(lib.get("deposition_growth_pressure_mtorr"))

        atm_kind = "vacuum"
        if any("o2" in g.lower() or "oxygen" in g.lower() for g in gases):
            atm_kind = "oxygen"
        elif any("n2" in g.lower() or "nitrogen" in g.lower() for g in gases):
            atm_kind = "inert_nitrogen"
        elif any("ar" in g.lower() for g in gases):
            atm_kind = "inert_argon"

        env = NOMADChamberEnvironment(
            gases=gases,
            gas_flow_sccm=flows_clean,
            base_pressure_mtorr=base_p,
            growth_pressure_mtorr=growth_p,
            atmosphere_kind=atm_kind,
            containment_kind="vacuum_chamber",
        )

        dur_min = _safe_float(lib.get("deposition_sample_time_min"))
        steps = [NOMADProcessStep(
            step_index=0,
            step_name="combinatorial_deposition",
            step_kind="deposition",
            temperature_C=init_T,
            duration_min=dur_min,
            cycles_or_pulses=pulses or cycles,
            laser_energy_mJ=energy,
            laser_rep_rate_Hz=rep_rate,
            target_substrate_distance_cm=ts_dist,
        )]

        qual = _safe_float(lib.get("quality"))
        if qual is not None and qual >= 2:
            synth_outcome = NOMADSynthesisOutcome.SUCCESS
        elif qual is not None and qual == 1:
            synth_outcome = NOMADSynthesisOutcome.PARTIAL
        elif qual is not None and qual == 0:
            synth_outcome = NOMADSynthesisOutcome.FAILED
        else:
            synth_outcome = NOMADSynthesisOutcome.UNKNOWN

        outcome = NOMADOutcomeSpec(
            has_xrd=bool((lib.get("has_xrd") or 0) > 0),
            has_xrf=bool((lib.get("has_xrf") or 0) > 0),
            has_optical=bool((lib.get("has_opt") or 0) > 0),
            has_electrical=bool((lib.get("has_ele") or 0) > 0),
            quality_score=qual,
            synthesis_outcome=synth_outcome,
        )

        target_name = "".join(elements) if elements else (compounds[0] if compounds else f"HTEM_Lib_{lid}")
        proc = NOMADSynthesisProcess(
            process_id=f"HTEM_{lid}",
            source_database="HTEM",
            source_identifier=lid,
            source_doi_or_url=f"https://htem.nlr.gov/library/{lid}",
            method_family=method_fam,
            target_material=target_name,
            target_elements=elements,
            product_form="thin_film",
            precursors=precs,
            substrate=substrate,
            environment=env,
            steps=steps,
            outcome=outcome,
            is_combinatorial_library=True,
            n_library_samples=_safe_int(lib.get("num")),
            notes=f"HTEM library {lid} (quality={qual}, elements={elements})",
        )
        processes.append(proc)

    return processes
