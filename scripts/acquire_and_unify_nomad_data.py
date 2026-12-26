"""Master Data Acquisition & NOMAD Process Unification Pipeline.

Executes prioritized acquisition across:
  06. NOMAD schemas (`nomad_process_schema.py`) - Common process representation first
  01. HTEM API (NREL/NLR) - Combinatorial PLD & sputtering libraries + characterization flags
  02. Penn State 2DCC LiST & GR-ResQ - Portal status, access request spec, & negative-sample adapter
  03. PARADIM Girder API - MBE collections, Molly .cmd growth recipes, & RHEED/XRD/Hall characterization
  04. AtomicLimits & ALD - Deposition recipes & precursor volatility/safety properties
  05. PLD-BERT & ORNL-DataMatls - PLD extraction ontology, Figshare manifest, & literature PLD mining

Outputs:
  - Raw external archives under data/external/{htem,paradim,ald,pld_bert,list_2dcc}/
  - Unified multi-process Parquet dataset: data/processed/nomad_unified_processes.parquet
  - Acquisition & schema summary JSON: reports/data_acquisition/nomad_acquisition_summary.json
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from synthesis_planner.data.connectors.ald_connector import (
    fetch_atomiclimits_ald_data,
    map_ald_to_nomad,
)
from synthesis_planner.data.connectors.htem_connector import (
    fetch_htem_libraries,
    map_htem_to_nomad,
)
from synthesis_planner.data.connectors.list_2dcc_connector import (
    check_2dcc_and_grresq_portal_status,
    ingest_2dcc_list_export,
)
from synthesis_planner.data.connectors.paradim_connector import (
    fetch_paradim_mbe_data,
    map_paradim_to_nomad,
)
from synthesis_planner.data.connectors.pld_bert_connector import (
    extract_pld_from_literature_text,
    fetch_pld_bert_metadata_and_ornl,
    parse_pld_conll_file,
)
from synthesis_planner.data.nomad_process_schema import (
    NOMADChamberEnvironment,
    NOMADMethodFamily,
    NOMADOutcomeSpec,
    NOMADPrecursorSpec,
    NOMADProcessStep,
    NOMADSynthesisOutcome,
    NOMADSynthesisProcess,
)
from synthesis_planner.paths import DATA_DIR, PROCESSED_DIR, REPORTS_DIR

log = logging.getLogger("nomad_acquisition")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

EXTERNAL_DIR = DATA_DIR / "external"
ACQ_REPORT_DIR = REPORTS_DIR / "data_acquisition"


def _safe_str_list(val: Any) -> List[str]:
    if val is None:
        return []
    if isinstance(val, (str, bytes)):
        s = str(val).strip()
        return [s] if s else []
    if hasattr(val, "__iter__"):
        return [str(x).strip() for x in list(val) if x is not None and str(x).strip()]
    return []


def map_solid_state_parquet_to_nomad_rows(parquet_path: Path) -> List[Dict[str, Any]]:
    """Map existing solid-state synthesis records.parquet into the common NOMAD flat schema."""
    if not parquet_path.exists():
        return []
    cols = [
        "record_id", "source", "doi", "target_raw", "target", "target_elements",
        "precursors", "max_heating_T_C", "max_heating_time_h", "atmosphere_at_max_T",
    ]
    df = pd.read_parquet(parquet_path, columns=cols)
    rows: List[Dict[str, Any]] = []
    # Validate first 100 rows strictly via Pydantic NOMADSynthesisProcess to ensure schema compliance
    for idx, r in enumerate(df.to_dict("records")):
        rid = str(r.get("record_id", idx))
        target = str(r.get("target") or r.get("target_raw") or "")
        if not target:
            continue
        precs = _safe_str_list(r.get("precursors"))
        t_els = _safe_str_list(r.get("target_elements"))
        t_c_raw = r.get("max_heating_T_C")
        t_c = float(t_c_raw) if t_c_raw is not None and pd.notna(t_c_raw) else None
        dur_raw = r.get("max_heating_time_h")
        dur_min = float(dur_raw) * 60.0 if dur_raw is not None and pd.notna(dur_raw) else None
        atm_raw = r.get("atmosphere_at_max_T")
        atm = str(atm_raw) if atm_raw is not None and pd.notna(atm_raw) else "unspecified"
        doi_raw = r.get("doi")
        doi = str(doi_raw) if doi_raw is not None and pd.notna(doi_raw) else None
        src = str(r.get("source") or "SolidState_Records")

        if idx < 100:
            proc = NOMADSynthesisProcess(
                process_id=f"SS_{rid}",
                source_database=src,
                source_identifier=rid,
                source_doi_or_url=f"https://doi.org/{doi}" if doi else None,
                method_family=NOMADMethodFamily.BULK_SOLID_STATE,
                target_material=target,
                target_elements=t_els,
                product_form="bulk_powder",
                precursors=[NOMADPrecursorSpec(formula_or_name=p, role="reactant") for p in precs],
                environment=NOMADChamberEnvironment(atmosphere_kind=atm, containment_kind="unspecified"),
                steps=[NOMADProcessStep(step_index=0, step_name="solid_state_heating", step_kind="synthesis_reaction", temperature_C=t_c, duration_min=dur_min)],
                outcome=NOMADOutcomeSpec(synthesis_outcome=NOMADSynthesisOutcome.REPORTED_LITERATURE),
            )
            rows.append(proc.to_flat_record())
        else:
            step_dict = {
                "step_index": 0,
                "step_name": "solid_state_heating",
                "step_kind": "synthesis_reaction",
                "temperature_C": t_c,
                "duration_min": dur_min,
                "pressure_mtorr": None,
                "atmosphere": None,
                "extra_params": {},
            }
            rows.append({
                "process_id": f"SS_{rid}",
                "source_database": src,
                "source_identifier": rid,
                "source_doi_or_url": f"https://doi.org/{doi}" if doi else None,
                "method_family": NOMADMethodFamily.BULK_SOLID_STATE.value,
                "target_material": target,
                "target_elements": t_els,
                "product_form": "bulk_powder",
                "precursor_names": precs,
                "substrate_material": None,
                "primary_temperature_C": t_c,
                "primary_duration_min": dur_min,
                "base_pressure_mtorr": None,
                "growth_pressure_mtorr": None,
                "gases": [],
                "atmosphere_kind": atm,
                "containment_kind": "unspecified",
                "n_steps": 1,
                "steps_json": json.dumps([step_dict]),
                "has_xrd": False,
                "has_xrf": False,
                "has_rheed": False,
                "has_optical": False,
                "has_electrical": False,
                "growth_per_cycle_A": None,
                "quality_score": None,
                "synthesis_outcome": NOMADSynthesisOutcome.REPORTED_LITERATURE.value,
                "is_combinatorial_library": False,
                "n_library_samples": None,
                "notes": None,
            })
    return rows


def main():
    parser = argparse.ArgumentParser(description="Acquire and unify thin-film & solid-state synthesis datasets under NOMAD schema.")
    parser.add_argument("--use-cache", action="store_true", help="Reuse cached HTEM library JSON if already downloaded.")
    args = parser.parse_args()

    t0 = time.time()
    ACQ_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    all_nomad_processes: List[NOMADSynthesisProcess] = []

    # 1. Priority 01: HTEM API Acquisition (PLD & Sputtering)
    log.info("=== Priority 01: HTEM Combinatorial PLD & Sputtering Acquisition ===")
    htem_dir = EXTERNAL_DIR / "htem"
    htem_cache = htem_dir / "htem_sample_libraries.json"
    if args.use_cache and htem_cache.exists():
        log.info("Loading cached HTEM libraries from %s", htem_cache)
        with open(htem_cache, "r", encoding="utf-8") as f:
            htem_raw = json.load(f)
    else:
        htem_raw = fetch_htem_libraries(htem_dir, fetch_pld_details_limit=250)
    htem_procs = map_htem_to_nomad(htem_raw)
    all_nomad_processes.extend(htem_procs)
    htem_methods = Counter(p.method_family.value for p in htem_procs)
    log.info("HTEM mapped %d processes: %s", len(htem_procs), dict(htem_methods))

    # 2. Priority 03: PARADIM MBE Growth Logs & Characterization
    log.info("=== Priority 03: PARADIM MBE Growth Recipes & Collections ===")
    paradim_dir = EXTERNAL_DIR / "paradim"
    paradim_raw = fetch_paradim_mbe_data(paradim_dir)
    paradim_procs = map_paradim_to_nomad(paradim_raw)
    all_nomad_processes.extend(paradim_procs)
    log.info("PARADIM mapped %d MBE process entries.", len(paradim_procs))

    # 3. Priority 04: AtomicLimits ALD Recipes & Precursor Properties
    log.info("=== Priority 04: AtomicLimits ALD Database & Precursor Properties ===")
    ald_dir = EXTERNAL_DIR / "ald"
    ald_files = fetch_atomiclimits_ald_data(ald_dir)
    ald_procs, ald_prec_props = map_ald_to_nomad(ald_dir)
    all_nomad_processes.extend(ald_procs)
    log.info("AtomicLimits mapped %d ALD processes and %d precursor properties.", len(ald_procs), len(ald_prec_props))

    # 4. Priority 05: PLD-BERT & ORNL Literature Extraction
    log.info("=== Priority 05: PLD-BERT Metadata, ORNL Artifacts, & PLD Literature Mining ===")
    pld_dir = EXTERNAL_DIR / "pld_bert"
    pld_status = fetch_pld_bert_metadata_and_ornl(pld_dir)
    pld_procs: List[NOMADSynthesisProcess] = []
    for txt_name in ("train.txt", "dev.txt", "test.txt"):
        pld_procs.extend(parse_pld_conll_file(pld_dir / txt_name))
    # Also scan AtomicLimits abstracts and records.parquet paragraphs for PLD process mentions
    rec_path = PROCESSED_DIR / "records.parquet"
    if rec_path.exists():
        df_rec = pd.read_parquet(rec_path, columns=["record_id", "doi", "paragraph"])
        pld_mask = df_rec["paragraph"].fillna("").str.lower().str.contains("pulsed laser deposition|krf excimer")
        for _, row in df_rec[pld_mask].head(200).iterrows():
            ext_p = extract_pld_from_literature_text(
                str(row["paragraph"]),
                doc_id=str(row["record_id"]),
                doi=str(row["doi"]) if pd.notna(row["doi"]) else None,
            )
            if ext_p:
                pld_procs.append(ext_p)
    all_nomad_processes.extend(pld_procs)
    log.info("PLD-BERT / Literature PLD mined %d records.", len(pld_procs))

    # 5. Priority 02: Penn State 2DCC LiST & GR-ResQ Status Check
    log.info("=== Priority 02: Penn State 2DCC LiST & GR-ResQ Portal Verification ===")
    list_dir = EXTERNAL_DIR / "list_2dcc"
    list_status = check_2dcc_and_grresq_portal_status(list_dir)
    list_procs: List[NOMADSynthesisProcess] = []
    for candidate_file in list(list_dir.glob("*.csv")) + list(list_dir.glob("*.json")):
        if candidate_file.name != "access_status.json":
            list_procs.extend(ingest_2dcc_list_export(candidate_file))
    all_nomad_processes.extend(list_procs)

    # 6. Priority 06: Merge All External Thin-Film + Existing Solid-State Datasets under Unified NOMAD Schema
    log.info("=== Priority 06: Merging Datasets under Common NOMAD Schema ===")
    external_rows = [p.to_flat_record() for p in all_nomad_processes]
    ss_rows = map_solid_state_parquet_to_nomad_rows(rec_path)
    merged_rows = external_rows + ss_rows

    df_unified = pd.DataFrame(merged_rows)
    out_parquet = PROCESSED_DIR / "nomad_unified_processes.parquet"
    df_unified.to_parquet(out_parquet, index=False)
    log.info("Saved %d unified NOMAD process records to %s", len(df_unified), out_parquet)

    summary = {
        "execution_time_s": round(time.time() - t0, 2),
        "unified_parquet_path": str(out_parquet),
        "total_unified_records": len(df_unified),
        "by_source_database": df_unified["source_database"].value_counts().to_dict(),
        "by_method_family": df_unified["method_family"].value_counts().to_dict(),
        "by_product_form": df_unified["product_form"].value_counts().to_dict(),
        "by_synthesis_outcome": df_unified["synthesis_outcome"].value_counts().to_dict(),
        "htem_details": {
            "total_libraries": len(htem_procs),
            "methods": dict(htem_methods),
            "with_temperature": sum(1 for p in htem_procs if p.substrate and p.substrate.substrate_temperature_C is not None),
            "with_xrd": sum(1 for p in htem_procs if p.outcome.has_xrd),
            "with_xrf": sum(1 for p in htem_procs if p.outcome.has_xrf),
        },
        "paradim_details": {
            "total_entries": len(paradim_procs),
            "mbe_collections_indexed": len(paradim_raw.get("mbe_collections", [])),
            "molly_cmd_recipes_parsed": len(paradim_raw.get("parsed_molly_recipes", [])),
        },
        "ald_details": {
            "total_ald_processes": len(ald_procs),
            "precursor_property_entries": len(ald_prec_props),
            "with_gpc": sum(1 for p in ald_procs if p.outcome.growth_per_cycle_A is not None),
            "with_temperature": sum(1 for p in ald_procs if p.steps and p.steps[0].temperature_C is not None),
        },
        "pld_bert_details": {
            "ornl_artifacts_downloaded": pld_status.get("ornl_downloaded", []),
            "figshare_dataset_meta": pld_status.get("figshare_dataset_meta"),
            "figshare_model_meta": pld_status.get("figshare_model_meta"),
            "local_conll_files_parsed": pld_status.get("local_conll_files", []),
            "mined_pld_records": len(pld_procs),
            "figshare_note": "Figshare api.figshare.com metadata accessible (200 OK); ndownloader CDN returns HTTP 202 anti-bot gate for headless clients.",
        },
        "list_2dcc_and_grresq_status": list_status,
    }

    with open(ACQ_REPORT_DIR / "nomad_acquisition_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    log.info("Acquisition summary saved to %s", ACQ_REPORT_DIR / "nomad_acquisition_summary.json")


if __name__ == "__main__":
    main()
