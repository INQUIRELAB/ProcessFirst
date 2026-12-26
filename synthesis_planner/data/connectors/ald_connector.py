"""Priority 04 Connector: AtomicLimits ALD Database & Precursor-Property Catalog.

Downloads structured AtomicLimits / ORKG ALD deposition recipes, reactant tables, and
precursor-property extractions (volatility, safety, GPC, temperature/pressure windows)
from https://github.com/jd-coderepos/awases-ald and maps them into the NOMAD schema.
"""

from __future__ import annotations

import csv
import json
import logging
import re
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

from synthesis_planner.chem.formula import try_parse
from synthesis_planner.data.nomad_process_schema import (
    NOMADChamberEnvironment,
    NOMADMethodFamily,
    NOMADOutcomeSpec,
    NOMADPrecursorSpec,
    NOMADProcessStep,
    NOMADSynthesisOutcome,
    NOMADSynthesisProcess,
)

log = logging.getLogger(__name__)

AWASES_RAW_BASE = "https://raw.githubusercontent.com/jd-coderepos/awases-ald/main"

FILES_TO_FETCH = {
    "filtered_ald_processes.csv": f"{AWASES_RAW_BASE}/step%201/data/2-filtered-data.csv",
    "orkg_reactants.csv": f"{AWASES_RAW_BASE}/step%202/data/5-orkg-added-reactants.csv",
    "orkg_materials.csv": f"{AWASES_RAW_BASE}/step%202/data/5-orkg-added-materials.csv",
    "structured_ald_extractions.csv": f"{AWASES_RAW_BASE}/step%202/data/6-gpt-annotations.csv",
    "ald_schema_ver4.json": f"{AWASES_RAW_BASE}/step%202/data/ald-schema_ver4.json",
}


def _download_file(url: str, dest: Path, timeout: int = 45) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    req = urllib.request.Request(url, headers={"User-Agent": "SynthesisPlanner-ALD/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
    dest.write_bytes(data)
    log.info("Downloaded %s (%d bytes)", dest.name, len(data))
    return dest


def fetch_atomiclimits_ald_data(out_dir: Path) -> Dict[str, Path]:
    """Download curated AtomicLimits ALD CSVs, precursor tables, and schema to out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}
    for fname, url in FILES_TO_FETCH.items():
        try:
            paths[fname] = _download_file(url, out_dir / fname)
        except Exception as e:
            log.warning("Failed to download %s: %s", fname, e)
    return paths


def _extract_numeric_temp_C(temp_str: str) -> Optional[float]:
    if not temp_str or temp_str == "-":
        return None
    nums = re.findall(r"(\d+(?:\.\d+)?)\s*(?:°?C|degC)", temp_str, flags=re.IGNORECASE)
    if nums:
        vals = [float(x) for x in nums if 20 <= float(x) <= 1500]
        if vals:
            return round(sum(vals) / len(vals), 1)
    # Fallback: numbers in C-like range
    nums2 = re.findall(r"\b(\d{2,4}(?:\.\d+)?)\b", temp_str)
    vals2 = [float(x) for x in nums2 if 50 <= float(x) <= 900]
    if vals2:
        return round(sum(vals2) / len(vals2), 1)
    return None


def _extract_gpc_A(gpc_str: str) -> Optional[float]:
    if not gpc_str or gpc_str == "-":
        return None
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:Å|A|angstrom)", gpc_str, flags=re.IGNORECASE)
    if m:
        return float(m.group(1))
    m_nm = re.search(r"(\d+(?:\.\d+)?)\s*nm", gpc_str, flags=re.IGNORECASE)
    if m_nm:
        return round(float(m_nm.group(1)) * 10.0, 3)
    return None


def map_ald_to_nomad(data_dir: Path) -> tuple[List[NOMADSynthesisProcess], List[Dict[str, Any]]]:
    """Parse AtomicLimits ALD datasets into NOMADSynthesisProcess objects and precursor property records."""
    csv.field_size_limit(10_000_000)

    # 1. Load structured JSON extractions keyed by process_id
    extractions_by_pid: Dict[str, Dict[str, Any]] = {}
    ext_path = data_dir / "structured_ald_extractions.csv"
    if ext_path.exists():
        with open(ext_path, "r", encoding="utf-8", errors="ignore") as f:
            reader = csv.DictReader(f)
            for row in reader:
                pid = str(row.get("process_id", "")).strip()
                raw_json = row.get("extracted_info", "")
                if pid and raw_json:
                    try:
                        extractions_by_pid[pid] = json.loads(raw_json)
                    except Exception:
                        pass

    # 2. Load filtered AtomicLimits recipes
    processes: List[NOMADSynthesisProcess] = []
    precursor_props: List[Dict[str, Any]] = []
    seen_pids = set()

    filt_path = data_dir / "filtered_ald_processes.csv"
    if filt_path.exists():
        with open(filt_path, "r", encoding="utf-8", errors="ignore") as f:
            reader = csv.DictReader(f)
            for row in reader:
                pid = str(row.get("process_id", "")).strip()
                if not pid or pid in seen_pids:
                    continue
                seen_pids.add(pid)

                target = str(row.get("process_material", "")).strip()
                if not target:
                    continue

                reactants = [
                    str(row.get(col, "")).strip()
                    for col in ("process_reactanta", "process_reactantb", "process_reactantc", "process_reactantd")
                    if str(row.get(col, "")).strip()
                ]
                doi = str(row.get("reference_doi", "")).strip() or None

                ext = extractions_by_pid.get(pid, {})
                proc_params = ext.get("process_parameters", {})
                film_props = ext.get("film_properties", {})
                proc_chars = ext.get("process_characteristics", {})
                safety_txt = str(ext.get("safety", "")).strip()
                extra_props = ext.get("extra_properties", {})

                vol_note = None
                if isinstance(extra_props, dict):
                    for k, v in extra_props.items():
                        if any(w in k.lower() for w in ("volatil", "vapor", "precursor", "thermal")):
                            vol_note = f"{k}: {v}"
                            break

                temp_range = str(proc_params.get("temperature_range", "") or "")
                press_range = str(proc_params.get("pressure_range", "") or "")
                t_c = _extract_numeric_temp_C(temp_range)
                gpc_a = _extract_gpc_A(str(proc_chars.get("growth_per_cycle", "") or ""))

                precs: List[NOMADPrecursorSpec] = []
                for idx, r_str in enumerate(reactants):
                    role = "precursor_a" if idx == 0 else ("co_reactant_b" if idx == 1 else f"reactant_{idx+1}")
                    precs.append(NOMADPrecursorSpec(
                        formula_or_name=r_str,
                        role=role,
                        volatility_notes=vol_note if idx == 0 else None,
                        safety_notes=safety_txt if (idx == 0 and safety_txt and safety_txt != "-") else None,
                    ))
                    if idx == 0 and (vol_note or (safety_txt and safety_txt != "-")):
                        precursor_props.append({
                            "precursor": r_str,
                            "target_material": target,
                            "doi": doi,
                            "temperature_range": temp_range,
                            "pressure_range": press_range,
                            "growth_per_cycle_A": gpc_a,
                            "volatility_notes": vol_note,
                            "safety_notes": safety_txt if safety_txt != "-" else None,
                        })

                p_t, _ = try_parse(target)
                t_els = list(p_t.elements) if p_t else []

                steps = [NOMADProcessStep(
                    step_index=0,
                    step_name="ald_cyclic_deposition",
                    step_kind="deposition",
                    temperature_C=t_c,
                    temperature_range_raw=temp_range or None,
                )]

                env = NOMADChamberEnvironment(
                    gases=[r for r in reactants[1:]],
                    pressure_range_raw=press_range or None,
                    atmosphere_kind="ald_pulsed_vacuum",
                    containment_kind="ald_reactor",
                )

                outcome = NOMADOutcomeSpec(
                    growth_per_cycle_A=gpc_a,
                    synthesis_outcome=NOMADSynthesisOutcome.REPORTED_LITERATURE,
                )

                proc = NOMADSynthesisProcess(
                    process_id=f"ALD_AL_{pid}",
                    source_database="AtomicLimits_ALD",
                    source_identifier=pid,
                    source_doi_or_url=f"https://doi.org/{doi}" if doi else "https://www.atomiclimits.com/alddatabase/",
                    method_family=NOMADMethodFamily.ATOMIC_LAYER_DEPOSITION,
                    target_material=target,
                    target_elements=t_els,
                    product_form="thin_film",
                    precursors=precs,
                    environment=env,
                    steps=steps,
                    outcome=outcome,
                    notes=f"AtomicLimits ALD process {pid}: {row.get('title', '')[:120]}",
                )
                processes.append(proc)

    with open(data_dir / "ald_precursor_properties.json", "w", encoding="utf-8") as f:
        json.dump(precursor_props, f, indent=2)
    log.info("Mapped %d AtomicLimits ALD processes and %d precursor property entries.", len(processes), len(precursor_props))
    return processes, precursor_props
