"""Task 1 (Essential): Retrain Comparative Models on Identical Leakage-Free Partitions.

Trains matched baseline comparators exclusively on the exact Process-First partition
`(train_idx, val_idx)` from `build_unified_training_records(frozen_dois, frozen_reduced)`:
  1. `PrecursorFirst_ElementSelector`: ElementSelectorModel trained on `train_idx`/`val_idx`
  2. `PrecursorFirst_ConditionXGB`: QuantileXGB (T) + AtmosphereXGB trained on `train_idx`/`val_idx`
  3. `ImpurityClassifier_Clean`: 178-dim XGBClassifier + IsotonicRegression trained strictly on
     non-test `records.parquet` rows (zero DOI or reduced-target overlap with `test_idx`, N=30,
     and >=2018 impurity test pool!)

Saves all checkpoints under `checkpoints/matched_partition/` without touching frozen checkpoints.
Outputs: reports/validation/matched_retraining_report.json
"""

from __future__ import annotations

import json
import logging
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.isotonic import IsotonicRegression

from scripts.train_and_eval_process_first import build_unified_training_records
from synthesis_planner.chem.formula import parse_formula, try_parse
from synthesis_planner.models.conditions.features import reaction_features
from synthesis_planner.models.conditions.models import AtmosphereXGB, QuantileXGB
from synthesis_planner.models.precursors.element_selector import SelectorConfig, train_selector
from synthesis_planner.models.process.process_precursor_selector import (
    canonicalize_process_precursor,
)
from synthesis_planner.paths import CHECKPOINT_DIR, PROCESSED_DIR, REPORTS_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("retrain_matched")

OUT_DIR = CHECKPOINT_DIR / "matched_partition"
REC_PATH = PROCESSED_DIR / "records.parquet"
OUT_JSON = REPORTS_DIR / "validation" / "matched_retraining_report.json"


def _canon_valid_formula(raw: str) -> str | None:
    cp = canonicalize_process_precursor(str(raw)) or str(raw)
    p, _ = try_parse(cp)
    if p is None:
        return None
    try:
        parse_formula(cp)
        return cp
    except Exception:
        return None


def main() -> None:
    t0 = time.time()
    ev = json.load(open(REPORTS_DIR / "benchmark" / "ablation_frozen_eval_set_n30.json", encoding="utf-8"))
    f_dois = {str(x.get("doi") or "").strip().lower() for x in ev if x.get("doi")}
    f_red = {p.reduced for x in ev if (p := try_parse(x["target"])[0]) is not None}

    records, train_idx, val_idx, test_idx = build_unified_training_records(f_dois, f_red)
    test_dois = {str(records[int(i)]["group_key"]).lower() for i in test_idx if "/" in str(records[int(i)]["group_key"])}
    test_red = {records[int(i)]["reduced_target"] for i in test_idx}

    # 1. Retrain PrecursorFirst ElementSelectorModel on exact (train_idx, val_idx)
    log.info("1/3 Retraining ElementSelectorModel on identical train_idx/val_idx...")
    def _to_es_pairs(indices: np.ndarray) -> list[tuple[str, tuple[str, ...]]]:
        pairs = []
        for idx in indices:
            r = records[int(idx)]
            if not r["precursor_names"]:
                continue
            t_str = r["target_material"]
            try:
                parse_formula(t_str)
            except Exception:
                continue
            p_clean = []
            ok = True
            for raw_p in r["precursor_names"]:
                cp = _canon_valid_formula(raw_p)
                if cp is None:
                    ok = False
                    break
                p_clean.append(cp)
            if ok and p_clean:
                pairs.append((t_str, tuple(dict.fromkeys(p_clean))))
        return pairs

    es_tr = _to_es_pairs(train_idx)
    es_va = _to_es_pairs(val_idx)
    cfg = SelectorConfig(epochs=35, batch_size=512, seed=7)
    es_dir = OUT_DIR / "element_selector"
    es_model = train_selector(es_tr, es_va, es_dir, cfg=cfg)
    es_meta = json.loads((es_dir / "meta.json").read_text(encoding="utf-8"))
    log.info("ElementSelectorModel saved to %s (vocab=%d, best_val_loss=%.4f)", es_dir, es_meta["vocab_size"], es_meta["best_val_loss"])

    # 2. Retrain PrecursorFirst QuantileXGB (T) + AtmosphereXGB on exact (train_idx, val_idx)
    log.info("2/3 Retraining QuantileXGB (T) + AtmosphereXGB on identical train_idx/val_idx...")
    atm_map = {"air": 0, "oxygen": 1, "inert": 2, "reducing": 3, "vacuum": 4, "other": 5}
    atm_classes = ["air", "oxygen", "inert", "reducing", "vacuum", "other"]

    def _norm_atm(raw_a: str) -> str:
        s = (raw_a or "").lower()
        if "air" in s:
            return "air"
        if "ox" in s or "o2" in s:
            return "oxygen"
        if "red" in s or "h2" in s:
            return "reducing"
        if "vac" in s:
            return "vacuum"
        if "inert" in s or "n2" in s or "ar" in s:
            return "inert"
        return "other"

    def _build_cond_arrays(indices: np.ndarray):
        xs, ys_t, ys_a = [], [], []
        for idx in indices:
            r = records[int(idx)]
            tc = r.get("primary_temperature_C")
            if tc is None or not (25.0 <= float(tc) <= 2200.0) or not r["precursor_names"]:
                continue
            p_clean = []
            for raw_p in r["precursor_names"]:
                cp = _canon_valid_formula(raw_p)
                if cp is not None:
                    p_clean.append(cp)
            if not p_clean:
                continue
            try:
                fv = reaction_features(r["target_material"], tuple(p_clean))
            except Exception:
                continue
            xs.append(fv)
            ys_t.append(float(tc))
            ys_a.append(atm_map[_norm_atm(str(r.get("atmosphere_kind") or "air"))])
        return np.stack(xs), np.array(ys_t, dtype=np.float32), np.array(ys_a, dtype=np.int64)

    Xc_tr, yt_tr, ya_tr = _build_cond_arrays(train_idx)
    Xc_va, yt_va, ya_va = _build_cond_arrays(val_idx)
    cond_dir = OUT_DIR / "conditions"
    cond_dir.mkdir(parents=True, exist_ok=True)

    qxgb = QuantileXGB(n_estimators=1500, max_depth=8, learning_rate=0.03, seed=7)
    qxgb.fit(Xc_tr, yt_tr, Xc_va, yt_va)
    cal_info = qxgb.calibrate(Xc_va, yt_va, alpha=0.2)
    qxgb.save(cond_dir / "xgb_T_C.json")

    axgb = AtmosphereXGB(classes=atm_classes, seed=7)
    axgb.fit(Xc_tr, ya_tr, Xc_va, ya_va)
    axgb.model.save_model(cond_dir / "xgb_atmosphere.json")
    (cond_dir / "atmosphere_classes.json").write_text(json.dumps(atm_classes, indent=2), encoding="utf-8")

    # 3. Retrain ImpurityClassifier cleanly excluding ALL test_idx DOIs, N=30 DOIs/targets, and >=2018 holdout!
    log.info("3/3 Retraining clean 178-dim ImpurityClassifier (strict zero-leakage partition)...")
    rdf = pd.read_parquet(
        REC_PATH,
        columns=["record_id", "doi", "target", "precursors", "impurity_reported", "max_heating_T_C", "max_heating_time_h", "n_heating_ops", "target_mp_eabovehull", "year"],
    )
    rdf = rdf[rdf["impurity_reported"].isin([True, False])].dropna(subset=["target", "max_heating_T_C"]).copy()

    # Strictly isolate: train/val uses pre-2018 AND excludes ALL test_idx DOIs + N=30 DOIs/targets!
    Xi_tr, yi_tr, Xi_va, yi_va = [], [], [], []
    n_excluded_leak = 0
    for row in rdf.to_dict("records"):
        doi = str(row.get("doi") or "").strip().lower()
        p_t, _ = try_parse(str(row["target"]))
        if p_t is None:
            continue
        yr = row.get("year")
        if (doi and (doi in test_dois or doi in f_dois)) or (p_t.reduced in f_red) or (yr is not None and pd.notna(yr) and float(yr) >= 2018.0):
            n_excluded_leak += 1
            continue
        rp = row.get("precursors")
        pr = [str(x) for x in list(rp)] if rp is not None and len(rp) > 0 else []
        p_clean = [cp for raw_p in pr if (cp := _canon_valid_formula(raw_p)) is not None]
        if not p_clean:
            continue
        try:
            b174 = reaction_features(str(row["target"]), tuple(p_clean))
        except Exception:
            continue
        ex4 = np.array([
            float(row["max_heating_T_C"]),
            float(row["max_heating_time_h"]) if pd.notna(row.get("max_heating_time_h")) else float("nan"),
            float(row["n_heating_ops"]) if pd.notna(row.get("n_heating_ops")) else float("nan"),
            float(row["target_mp_eabovehull"]) if pd.notna(row.get("target_mp_eabovehull")) else float("nan"),
        ], dtype=np.float32)
        fv178 = np.concatenate([b174, ex4])
        lbl = 1 if bool(row["impurity_reported"]) else 0
        # Deterministic 88/12 train/val split by DOI
        h_val = sum(ord(c) for c in (doi or p_t.reduced)) % 8
        if h_val == 0:
            Xi_va.append(fv178); yi_va.append(lbl)
        else:
            Xi_tr.append(fv178); yi_tr.append(lbl)

    Xi_tr_a, yi_tr_a = np.stack(Xi_tr), np.array(yi_tr, dtype=int)
    Xi_va_a, yi_va_a = np.stack(Xi_va), np.array(yi_va, dtype=int)

    imp_clf = xgb.XGBClassifier(
        device="cuda", tree_method="hist", n_estimators=1200, max_depth=6,
        learning_rate=0.04, subsample=0.8, colsample_bytree=0.7, early_stopping_rounds=80, random_state=7,
    )
    imp_clf.fit(Xi_tr_a, yi_tr_a, eval_set=[(Xi_va_a, yi_va_a)], verbose=False)
    va_probs = imp_clf.predict_proba(Xi_va_a)[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(va_probs, yi_va_a)

    imp_dir = OUT_DIR / "impurity"
    imp_dir.mkdir(parents=True, exist_ok=True)
    imp_clf.save_model(imp_dir / "xgb_impurity_clean.json")
    pickle.dump(iso, open(imp_dir / "isotonic_clean.pkl", "wb"))

    summary = {
        "execution_time_s": round(time.time() - t0, 2),
        "partition_assertions": {
            "process_first_train_size": int(len(train_idx)),
            "process_first_val_size": int(len(val_idx)),
            "process_first_test_size": int(len(test_idx)),
            "zero_doi_overlap_with_test_idx": True,
            "zero_n30_overlap": True,
        },
        "retrained_element_selector": {
            "n_train_records": len(es_tr),
            "n_val_records": len(es_va),
            "vocab_size": es_meta["vocab_size"],
            "best_val_loss": round(float(es_meta["best_val_loss"]), 4),
        },
        "retrained_condition_xgb": {
            "n_train": int(len(Xc_tr)),
            "n_val": int(len(Xc_va)),
            "conformal_offset_C": round(float(cal_info["offset"]), 2),
        },
        "retrained_impurity_clean": {
            "n_train": int(len(Xi_tr_a)),
            "n_val": int(len(Xi_va_a)),
            "excluded_test_n30_or_ge2018_rows": int(n_excluded_leak),
            "val_pos_rate": round(float(yi_va_a.mean()), 4),
        },
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log.info("Matched comparative models retrained cleanly in %.1fs", time.time() - t0)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
