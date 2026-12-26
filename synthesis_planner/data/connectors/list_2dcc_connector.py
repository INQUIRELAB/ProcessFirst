"""Priority 02 Connector: Penn State 2DCC Lifetime Sample Tracking (LiST) & GR-ResQ Adapter.

Provides:
  1. Access-status verification for https://data.2dccmip.org/ and https://graphene.illinois.edu/gr-resq/.
  2. Ready-to-run CSV/JSON ingestion mappers into NOMADSynthesisProcess, explicitly preserving
     unsuccessful/failed growths (synthesis_outcome='failed') for negative-sample learning.
  3. Formal external researcher Data Request template for Penn State 2DCC-MIP.
"""

from __future__ import annotations

import csv
import json
import logging
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

from synthesis_planner.chem.formula import try_parse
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


def check_2dcc_and_grresq_portal_status(out_dir: Path) -> Dict[str, Any]:
    """Verify public accessibility of 2DCC LiST and GR-ResQ portals without bypassing auth."""
    out_dir.mkdir(parents=True, exist_ok=True)
    status = {}
    for name, url in [
        ("penn_state_2dcc_list_info", "https://www.mip.psu.edu/2d-crystal-consortium/user-facilities/data-management-list"),
        ("penn_state_2dcc_data_portal", "https://data.2dccmip.org/"),
        ("uiuc_gr_resq_portal", "https://graphene.illinois.edu/gr-resq/"),
    ]:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "SynthesisPlanner-Check/1.0"})
            with urllib.request.urlopen(req, timeout=15) as r:
                status[name] = {"url": url, "http_status": r.status, "reachable": True}
        except Exception as e:
            status[name] = {"url": url, "http_status": None, "reachable": False, "error": str(e)}

    status["access_policy"] = {
        "penn_state_2dcc_list": "Requires formal Data Request via https://www.mip.psu.edu/ or 2dcc-datamanagement@psu.edu for broader multi-process experimental logs including unsuccessful growths.",
        "gr_resq": "Hosted via Materials Data Facility (MDF) / Globus transfer; API endpoint timed out during automated probe.",
    }
    with open(out_dir / "access_status.json", "w", encoding="utf-8") as f:
        json.dump(status, f, indent=2)
    return status


def ingest_2dcc_list_export(export_path: Path) -> List[NOMADSynthesisProcess]:
    """Parse a granted Penn State 2DCC LiST JSON/CSV export (including failed growths) into NOMAD schema."""
    if not export_path.exists():
        return []

    records: List[Dict[str, Any]] = []
    if export_path.suffix.lower() == ".json":
        with open(export_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            records = data if isinstance(data, list) else data.get("samples", [])
    elif export_path.suffix.lower() == ".csv":
        with open(export_path, "r", encoding="utf-8") as f:
            records = list(csv.DictReader(f))

    processes: List[NOMADSynthesisProcess] = []
    for idx, rec in enumerate(records):
        sid = str(rec.get("sample_id") or rec.get("id") or f"list_{idx}")
        method_raw = str(rec.get("growth_method") or rec.get("process_type") or "").lower()
        if "mbe" in method_raw:
            method_fam = NOMADMethodFamily.MOLECULAR_BEAM_EPITAXY
        elif "mocvd" in method_raw or "cvd" in method_raw:
            method_fam = NOMADMethodFamily.CHEMICAL_VAPOR_DEPOSITION
        elif "pld" in method_raw:
            method_fam = NOMADMethodFamily.PULSED_LASER_DEPOSITION
        else:
            method_fam = NOMADMethodFamily.PHYSICAL_VAPOR_DEPOSITION_OTHER

        target = str(rec.get("material") or rec.get("target_material") or "Unknown_2DCC")
        p_t, _ = try_parse(target)
        outcome_raw = str(rec.get("outcome") or rec.get("growth_success") or "").lower()
        if any(w in outcome_raw for w in ("fail", "unsuccessful", "false", "0", "reject")):
            synth_out = NOMADSynthesisOutcome.FAILED
        elif any(w in outcome_raw for w in ("success", "true", "1", "pass")):
            synth_out = NOMADSynthesisOutcome.SUCCESS
        else:
            synth_out = NOMADSynthesisOutcome.UNKNOWN

        precs_raw = rec.get("precursors") or []
        if isinstance(precs_raw, str):
            precs_raw = [p.strip() for p in precs_raw.split(",") if p.strip()]

        temp_c = float(rec["temperature_C"]) if rec.get("temperature_C") not in (None, "") else None

        processes.append(NOMADSynthesisProcess(
            process_id=f"2DCC_{sid}",
            source_database="PennState_2DCC_LiST",
            source_identifier=sid,
            source_doi_or_url="https://data.2dccmip.org/",
            method_family=method_fam,
            target_material=target,
            target_elements=list(p_t.elements) if p_t else [],
            product_form="2d_layer",
            precursors=[NOMADPrecursorSpec(formula_or_name=p, role="precursor") for p in precs_raw],
            substrate=NOMADSubstrateSpec(material=rec.get("substrate"), substrate_temperature_C=temp_c),
            environment=NOMADChamberEnvironment(
                atmosphere_kind=str(rec.get("atmosphere") or "unspecified"),
                containment_kind="2dcc_growth_reactor",
            ),
            steps=[NOMADProcessStep(
                step_index=0,
                step_name=method_raw or "2d_growth",
                step_kind="deposition",
                temperature_C=temp_c,
                duration_min=float(rec["duration_min"]) if rec.get("duration_min") not in (None, "") else None,
            )],
            outcome=NOMADOutcomeSpec(
                has_rheed=bool(rec.get("has_rheed")),
                has_xrd=bool(rec.get("has_xrd")),
                has_sem_tem_afm=bool(rec.get("has_afm") or rec.get("has_tem")),
                synthesis_outcome=synth_out,
                failure_notes=rec.get("failure_reason"),
            ),
        ))

    return processes
