"""Training and comparative evaluation pipeline for stage-aware synthesis temperature and thermal schedule modeling.

Trains stage-specific QuantileXGB models for:
- calcination temperature and duration
- primary synthesis reaction temperature and duration
- sintering temperature and duration
- annealing temperature and duration

Evaluates head-to-head against the frozen maximum-heating-temperature baseline (xgb_max_heating_T_C)
on held-out chronological test data (chrono_A split), reporting:
- N evaluation records
- MAE (median prediction vs true stage label)
- Median AE
- Mean bias (pred - true)
- 90th percentile AE
- Empirical 80% prediction interval coverage vs nominal
- Average interval width
- Relative temperature error reduction vs baseline
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from synthesis_planner.data.splits import load_split
from synthesis_planner.models.conditions.features import reaction_feature_names, reaction_features
from synthesis_planner.models.conditions.models import QUANTILES, QuantileXGB
from synthesis_planner.paths import CHECKPOINT_DIR, PROCESSED_DIR, REPORTS_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("stage_aware_pipeline")

STAGES = ("calcination", "synthesis_reaction", "sintering", "annealing")


def _pinball(y: np.ndarray, q: np.ndarray, alpha: float) -> float:
    d = y - q
    return float(np.mean(np.maximum(alpha * d, (alpha - 1) * d)))


def _regression_metrics(y: np.ndarray, q: np.ndarray) -> dict[str, Any]:
    err = q[:, 1] - y
    abs_err = np.abs(err)
    return {
        "n": int(len(y)),
        "mae": float(np.mean(abs_err)),
        "median_ae": float(np.median(abs_err)),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mean_bias": float(np.mean(err)),
        "p90_ae": float(np.percentile(abs_err, 90)),
        "coverage_80": float(np.mean((y >= q[:, 0]) & (y <= q[:, 2]))),
        "mean_interval_width": float(np.mean(q[:, 2] - q[:, 0])),
        "pinball": {str(a): _pinball(y, q[:, i], a) for i, a in enumerate(QUANTILES)},
    }


def _doi_holdout(df: pd.DataFrame, mask: np.ndarray, frac: float, salt: str) -> tuple[np.ndarray, np.ndarray]:
    """Split mask rows into (fit, holdout) keeping DOIs grouped deterministically."""
    doi = df["doi"].to_numpy(dtype=object)
    bucket = np.array([
        int(hashlib.sha256(f"{salt}:{d}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        for d in doi
    ])
    hold = mask & (bucket < frac)
    if hold.sum() == 0 or (mask & ~hold).sum() == 0:
        raise ValueError(f"DOI hold-out for {salt} is degenerate ({int(hold.sum())} held out)")
    return mask & ~hold, hold


def build_feature_matrix(df: pd.DataFrame) -> np.ndarray:
    log.info("Computing reaction features for %d records...", len(df))
    feats = []
    for t, p in zip(df["target"], df["precursors"]):
        feats.append(reaction_features(t, tuple(p)))
    X = np.stack(feats).astype(np.float32)
    log.info("Feature matrix constructed: %s", X.shape)
    return X


def run_stage_training(
    stage_data_path: Path | None = None,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    t0_start = time.perf_counter()
    if stage_data_path is None:
        stage_data_path = PROCESSED_DIR / "stage_aware_records.parquet"
    if output_dir is None:
        output_dir = CHECKPOINT_DIR / "conditions" / "stage_aware_chrono_A"
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(stage_data_path)
    X = build_feature_matrix(df)

    # Load frozen legacy baseline model for comparative benchmarking
    baseline_path = CHECKPOINT_DIR / "conditions" / "chrono_A" / "xgb_max_heating_T_C.json"
    legacy_baseline = QuantileXGB.load(baseline_path)
    log.info("Loaded legacy baseline model from %s", baseline_path)

    parts = {s: (df["split"] == s).to_numpy() for s in ("train", "val", "test")}
    tr, va, te = parts["train"], parts["val"], parts["test"]

    results: dict[str, Any] = {
        "split": "chrono_A",
        "n_features": X.shape[1],
        "dataset_counts": {k: int(v.sum()) for k, v in parts.items()},
        "stages": {},
        "comparison_with_legacy_baseline": {},
        "model_hashes": {},
    }

    # 1. Train stage-specific temperature models
    for stage in STAGES:
        col_T = f"{stage}_T_C"
        col_t = f"{stage}_time_h"
        y_T = df[col_T].to_numpy(dtype=float)
        have_T = np.isfinite(y_T)

        a_T, b_T, c_T = tr & have_T, va & have_T, te & have_T
        log.info("--- Training Stage Model: %s ---", stage)
        log.info("  T_C samples: train=%d, val=%d, test=%d", a_T.sum(), b_T.sum(), c_T.sum())

        if a_T.sum() < 50 or c_T.sum() < 20:
            log.warning("Insufficient samples for stage %s; skipping model fit", stage)
            results["stages"][stage] = {"status": "insufficient_data"}
            continue

        # Fit temperature model
        fit_T, es_T = _doi_holdout(df, a_T, frac=0.1, salt=f"stage_T:{stage}")
        qx_T = QuantileXGB(n_estimators=3000, max_depth=7, learning_rate=0.03, seed=20261106)
        t_fit_start = time.perf_counter()
        qx_T.fit(X[fit_T], y_T[fit_T], X[es_T], y_T[es_T])
        t_fit = time.perf_counter() - t_fit_start

        # Predict raw & calibrate conformally on independent val split
        q_raw_test, crossing_test = qx_T.predict_raw(X[c_T])
        conformal_T = qx_T.calibrate(X[b_T], y_T[b_T], alpha=0.2)
        q_cal_test, _ = qx_T.predict(X[c_T])

        # Save model and conformal sidecar
        model_file = output_dir / f"xgb_{stage}_T_C.json"
        qx_T.save(model_file)
        model_bytes = model_file.read_bytes()
        results["model_hashes"][f"xgb_{stage}_T_C.json"] = hashlib.sha256(model_bytes).hexdigest()

        # Evaluate legacy baseline on the exact same test records for this stage
        q_base_test, _ = legacy_baseline.predict(X[c_T])
        base_metrics = _regression_metrics(y_T[c_T], q_base_test)
        new_metrics = _regression_metrics(y_T[c_T], q_cal_test)
        raw_metrics = _regression_metrics(y_T[c_T], q_raw_test)

        mae_red_c = base_metrics["mae"] - new_metrics["mae"]
        mae_red_pct = (mae_red_c / base_metrics["mae"]) * 100.0

        # Fit duration (dwell time) model if sufficient data
        time_metrics = {}
        y_time = np.log10(np.where(df[col_t].to_numpy(dtype=float) > 0, df[col_t].to_numpy(dtype=float), np.nan))
        have_time = np.isfinite(y_time)
        a_t, b_t, c_t = tr & have_time, va & have_time, te & have_time

        if a_t.sum() >= 50 and c_t.sum() >= 20:
            fit_t, es_t = _doi_holdout(df, a_t, frac=0.1, salt=f"stage_t:{stage}")
            qx_t = QuantileXGB(n_estimators=2000, max_depth=6, learning_rate=0.03, seed=20261106)
            qx_t.fit(X[fit_t], y_time[fit_t], X[es_t], y_time[es_t])
            conformal_t = qx_t.calibrate(X[b_t], y_time[b_t], alpha=0.2)
            q_time_test, _ = qx_t.predict(X[c_t])
            time_file = output_dir / f"xgb_{stage}_time_h.json"
            qx_t.save(time_file)
            results["model_hashes"][f"xgb_{stage}_time_h.json"] = hashlib.sha256(time_file.read_bytes()).hexdigest()
            time_metrics = {
                "n_train": int(a_t.sum()),
                "n_test": int(c_t.sum()),
                "metrics_log10": _regression_metrics(y_time[c_t], q_time_test),
                "conformal": conformal_t,
            }

        # Material family breakdown on test split
        family_breakdown = {}
        families = df.loc[c_T, "family"].unique()
        for fam in sorted(families):
            m_fam = (df.loc[c_T, "family"] == fam).to_numpy()
            if m_fam.sum() >= 10:
                fam_y = y_T[c_T][m_fam]
                fam_q_new = q_cal_test[m_fam]
                fam_q_base = q_base_test[m_fam]
                fam_new_mae = float(np.mean(np.abs(fam_q_new[:, 1] - fam_y)))
                fam_base_mae = float(np.mean(np.abs(fam_q_base[:, 1] - fam_y)))
                family_breakdown[fam] = {
                    "n_test": int(m_fam.sum()),
                    "baseline_mae": fam_base_mae,
                    "stage_model_mae": fam_new_mae,
                    "mae_reduction_C": fam_base_mae - fam_new_mae,
                    "mae_reduction_pct": ((fam_base_mae - fam_new_mae) / fam_base_mae) * 100.0,
                }

        stage_summary = {
            "n_train": int(a_T.sum()),
            "n_val": int(b_T.sum()),
            "n_test": int(c_T.sum()),
            "train_seconds": t_fit,
            "best_iteration": int(qx_T.model.best_iteration),
            "calibrated_metrics": new_metrics,
            "uncalibrated_metrics": raw_metrics,
            "conformal_calibration": conformal_T,
            "baseline_metrics": base_metrics,
            "error_reduction": {
                "mae_reduction_C": mae_red_c,
                "mae_reduction_pct": mae_red_pct,
                "median_ae_reduction_C": base_metrics["median_ae"] - new_metrics["median_ae"],
                "p90_ae_reduction_C": base_metrics["p90_ae"] - new_metrics["p90_ae"],
                "bias_before": base_metrics["mean_bias"],
                "bias_after": new_metrics["mean_bias"],
            },
            "family_breakdown": family_breakdown,
            "time_model": time_metrics,
        }
        results["stages"][stage] = stage_summary

        log.info(
            "Stage %s: Baseline MAE=%.1f °C (Bias=%+.1f °C) -> Stage MAE=%.1f °C (Bias=%+.1f °C) | Delta=%.1f °C (%.1f%%)",
            stage, base_metrics["mae"], base_metrics["mean_bias"],
            new_metrics["mae"], new_metrics["mean_bias"],
            mae_red_c, mae_red_pct
        )

    # Save feature names and overall evaluation report
    (output_dir / "feature_names.json").write_text(json.dumps(reaction_feature_names()), encoding="utf-8")
    report_file = REPORTS_DIR / "ml" / "stage_aware_temperature_evaluation.json"
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
    log.info("Stage-aware evaluation report saved to %s", report_file)
    log.info("Total pipeline elapsed: %.2f s", time.perf_counter() - t0_start)

    return results


if __name__ == "__main__":
    run_stage_training()

