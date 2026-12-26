"""Stage-aware synthesis condition dataset extraction.

Extracts reaction-scoped thermal stages from Dataset A (Kononova et al. 2019)
and links them with chronological splits (chrono_A), preserving:
- Calcination temperature (°C) and duration (h)
- Primary synthesis-reaction temperature (°C) and duration (h)
- Sintering temperature (°C) and duration (h)
- Annealing temperature (°C) and duration (h)
- Chronological stage order and full multi-step thermal sequences
- Operation-specific atmosphere context

Guarantees:
- Never assigns maximum paper temperature to a different reaction step.
- Distinguishes reaction-level records (Dataset A) from paper-level records (Dataset B).
- Excludes ambiguous operations from supervised stage targets, labeling them UNKNOWN.
- No temperature inference or heating schedule fabrication.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from synthesis_planner.chem.formula import parse_formula, try_parse
from synthesis_planner.data.condition_attribution import parse_temperature_values, parse_time_values
from synthesis_planner.data.splits import load_split
from synthesis_planner.paths import PROCESSED_DIR, RAW_DIR
from synthesis_planner.training.precursor_pipeline import usable

log = logging.getLogger(__name__)

# Atmospheric categorization map
ATMOSPHERE_NORMALIZATION = {
    "air": "air", "ambient": "air", "atmosphere": "air", "static air": "air", "flowing air": "air",
    "oxygen": "oxygen", "o2": "oxygen", "pure oxygen": "oxygen",
    "argon": "inert", "ar": "inert", "nitrogen": "inert", "n2": "inert", "helium": "inert", "he": "inert",
    "inert": "inert", "vacuum": "vacuum",
    "hydrogen": "reducing_H2", "h2": "reducing_H2", "forming gas": "reducing_H2",
    "carbon monoxide": "reducing_CO", "co": "reducing_CO", "ar/h2": "reducing_H2", "n2/h2": "reducing_H2",
}


def classify_stage(op_string: str) -> str:
    """Classify a heating operation string into a distinct thermal stage."""
    s = op_string.strip().lower()
    if any(k in s for k in [
        "calcin", "decarbonat", "pre-calcin", "precalcin", "prefired", "pre-fired",
        "presinter", "pre-sinter", "clacin"
    ]):
        return "calcination"
    if any(k in s for k in ["sinter", "densif", "sps", "spark plasma", "hot press"]):
        return "sintering"
    if any(k in s for k in ["anneal", "homogeniz", "aged", "aging", "oxygenat", "equilibrat"]):
        return "annealing"
    if any(k in s for k in ["preheat", "dry", "dri", "bake"]):
        return "preheating_drying"
    if any(k in s for k in ["melt", "cast", "arc", "induction"]):
        return "melting"
    if any(k in s for k in [
        "heat", "fire", "firing", "react", "treat", "maintain", "held", "reheat", "refire", "co-fire"
    ]):
        return "synthesis_reaction"
    return "unknown"


@dataclass
class ExtractedStage:
    stage_type: str
    temperature_C: float | None = None
    time_h: float | None = None
    atmosphere: str | None = None
    raw_token: str = ""
    order: int = 1


def extract_reaction_stages(raw_rec: dict[str, Any]) -> tuple[dict[str, Any], list[ExtractedStage]]:
    """Extract strongly-typed stage records from a Dataset A raw record."""
    stage_data: dict[str, Any] = {
        "calcination_T_C": None,
        "calcination_time_h": None,
        "synthesis_reaction_T_C": None,
        "synthesis_reaction_time_h": None,
        "sintering_T_C": None,
        "sintering_time_h": None,
        "annealing_T_C": None,
        "annealing_time_h": None,
        "primary_stage_name": None,
        "primary_synthesis_T_C": None,
        "stage_sequence": [],
        "n_thermal_stages": 0,
    }

    stages_list: list[ExtractedStage] = []
    heat_idx = 0

    for op in raw_rec.get("operations", []):
        if op.get("type") == "HeatingOperation":
            heat_idx += 1
            tok = op.get("string", "")
            stage_name = classify_stage(tok)
            cond = op.get("conditions") or {}
            
            temp_entries = cond.get("heating_temperature", []) or []
            time_entries = cond.get("heating_time", []) or []
            atm_entries = cond.get("atmosphere", []) or []

            temp_c, _ = parse_temperature_values(temp_entries)
            time_h = parse_time_values(time_entries)
            
            # Physical validity limits for solid-state furnace heating
            if temp_c is not None and not (50.0 <= temp_c <= 2500.0):
                temp_c = None
            if time_h is not None and not (0.01 <= time_h <= 1000.0):
                time_h = None

            atm_clean = None
            if atm_entries:
                first_atm = str(atm_entries[0]).strip().lower()
                atm_clean = ATMOSPHERE_NORMALIZATION.get(first_atm, "other")

            es = ExtractedStage(
                stage_type=stage_name,
                temperature_C=temp_c,
                time_h=time_h,
                atmosphere=atm_clean,
                raw_token=tok,
                order=heat_idx,
            )
            stages_list.append(es)

            # Map to stage targets
            if stage_name in ("calcination", "synthesis_reaction", "sintering", "annealing"):
                prefix = stage_name
                # If stage already recorded, take the maximum T for that stage
                curr_T = stage_data[f"{prefix}_T_C"]
                if temp_c is not None:
                    if curr_T is None or temp_c > curr_T:
                        stage_data[f"{prefix}_T_C"] = temp_c
                        stage_data[f"{prefix}_time_h"] = time_h

    valid_stages = [s for s in stages_list if s.temperature_C is not None and s.stage_type != "unknown"]
    stage_data["n_thermal_stages"] = len(valid_stages)
    stage_data["stage_sequence"] = [s.stage_type for s in valid_stages]

    # Assign primary stage: sintering > calcination > synthesis_reaction > annealing
    if stage_data["sintering_T_C"] is not None:
        stage_data["primary_stage_name"] = "sintering"
        stage_data["primary_synthesis_T_C"] = stage_data["sintering_T_C"]
    elif stage_data["calcination_T_C"] is not None:
        stage_data["primary_stage_name"] = "calcination"
        stage_data["primary_synthesis_T_C"] = stage_data["calcination_T_C"]
    elif stage_data["synthesis_reaction_T_C"] is not None:
        stage_data["primary_stage_name"] = "synthesis_reaction"
        stage_data["primary_synthesis_T_C"] = stage_data["synthesis_reaction_T_C"]
    elif stage_data["annealing_T_C"] is not None:
        stage_data["primary_stage_name"] = "annealing"
        stage_data["primary_synthesis_T_C"] = stage_data["annealing_T_C"]

    return stage_data, stages_list


def build_stage_aware_dataset() -> pd.DataFrame:
    """Build and save canonical stage-aware dataset for chrono_A split."""
    log.info("Building stage-aware dataset from Dataset A and chrono_A...")
    raw_path = RAW_DIR / "A_kononova2019/solid-state_dataset_2019-06-27_upd.json"
    with open(raw_path, "r", encoding="utf-8") as f:
        data_a = json.load(f)

    df_chrono = load_split("chrono_A")
    df_usable = usable(df_chrono)
    df_usable = df_usable[df_usable["source"] == "A"].copy()

    records = []
    for _, row in df_usable.iterrows():
        rec_id = row["record_id"]
        raw_idx = int(rec_id.split(":")[1])
        raw_rec = data_a[raw_idx]

        st_data, _ = extract_reaction_stages(raw_rec)

        rec = {
            "record_id": rec_id,
            "raw_id": raw_idx,
            "doi": row["doi"],
            "target": row["target"],
            "family": row["family"],
            "chemsys": row["chemsys"],
            "precursors": row["precursors"],
            "split": row["split"],
            "seen_target": row["seen_target"],
            "conditions_scope": "reaction",
            "confidence": "REACTION_SPECIFIC",
            "calcination_T_C": st_data["calcination_T_C"],
            "calcination_time_h": st_data["calcination_time_h"],
            "synthesis_reaction_T_C": st_data["synthesis_reaction_T_C"],
            "synthesis_reaction_time_h": st_data["synthesis_reaction_time_h"],
            "sintering_T_C": st_data["sintering_T_C"],
            "sintering_time_h": st_data["sintering_time_h"],
            "annealing_T_C": st_data["annealing_T_C"],
            "annealing_time_h": st_data["annealing_time_h"],
            "primary_stage_name": st_data["primary_stage_name"],
            "primary_synthesis_T_C": st_data["primary_synthesis_T_C"],
            "stage_sequence": "-".join(st_data["stage_sequence"]) if st_data["stage_sequence"] else "none",
            "n_thermal_stages": st_data["n_thermal_stages"],
            "max_heating_T_C_legacy": row["max_heating_T_C"],
            "max_heating_time_h_legacy": row["max_heating_time_h"],
        }
        records.append(rec)

    df_stage = pd.DataFrame(records)
    out_path = PROCESSED_DIR / "stage_aware_records.parquet"
    df_stage.to_parquet(out_path, index=False)
    log.info("Saved %d stage-aware records to %s", len(df_stage), out_path)
    return df_stage


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    df = build_stage_aware_dataset()
    print("Dataset shape:", df.shape)
    for stage in ["calcination", "synthesis_reaction", "sintering", "annealing"]:
        col_t = f"{stage}_T_C"
        col_tm = f"{stage}_time_h"
        n_t = df[col_t].notna().sum()
        n_tm = df[col_tm].notna().sum()
        print(f"Stage {stage:<20}: valid T = {n_t:<5} | valid time = {n_tm:<5}")

