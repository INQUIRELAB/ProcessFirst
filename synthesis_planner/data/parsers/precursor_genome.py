"""Parser for the Precursor Genome (A-Lab autonomous solid-state synthesis experiments)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
import pandas as pd

log = logging.getLogger(__name__)


def parse_precursor_genome(raw_dir: Path) -> pd.DataFrame:
    p = raw_dir / "ledger_precursor_genome.json"
    if not p.exists():
        log.warning("Precursor Genome ledger missing in %s", raw_dir)
        return pd.DataFrame()

    data = json.loads(p.read_text(encoding="utf-8"))
    samples = data.get("samples", [])
    records = []

    for s in samples:
        sample_id = s.get("sample_id")
        target = s.get("target_compound")
        precursors = s.get("precursors") or []
        prec_formulas = [pr.get("formula_clean") or pr.get("formula") for pr in precursors if pr]

        synth = s.get("synthesis") or {}
        t_c = synth.get("heating_temperature")
        t_k = (t_c + 273.15) if t_c is not None else None
        t_min = synth.get("heating_time")
        t_h = (t_min / 60.0) if t_min is not None else None
        t_s = (t_min * 60.0) if t_min is not None else None
        furnace = synth.get("furnace_name")

        outcome = s.get("outcome") or {}
        cat = outcome.get("reaction_category")
        q_score = outcome.get("human_quality_score")

        char = s.get("characterization") or {}
        xrd = char.get("xrd") or {}
        scans = xrd.get("scans") or []
        active_idx = s.get("active_scan_index") or 0
        rwp = None
        phase_weights = {}

        if scans and active_idx < len(scans):
            scan = scans[active_idx]
            cases = scan.get("refinement_cases") or []
            if cases:
                best_case = cases[0]  # rank 1
                rwp = best_case.get("rwp")
                pw = best_case.get("phase_weights") or {}
                phase_weights = {str(k): float(v) for k, v in pw.items()}

        rec = {
            "experiment_id": f"pg:{sample_id}",
            "sample_id": sample_id,
            "target": target,
            "precursors": prec_formulas,
            "heating_temperature_C": t_c,
            "heating_temperature_K": t_k,
            "heating_time_min": t_min,
            "heating_time_h": t_h,
            "heating_time_s": t_s,
            "furnace": furnace,
            "reaction_energy_eV_atom": s.get("reaction_energy_ev_per_atom"),
            "rwp": rwp,
            "n_phases": len(phase_weights),
            "phase_weights_json": json.dumps(phase_weights),
            "outcome_category": cat,
            "quality_score": q_score,
            "data_origin": "precursor_genome_alab"
        }
        records.append(rec)

    df = pd.DataFrame(records)
    log.info("Parsed %d Precursor Genome experiments (%d with quantitative Rietveld refinement).",
             len(df), sum(df["n_phases"] > 0))
    return df

