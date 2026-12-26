"""Train/evaluate condition experts on Dataset A (reaction-scoped conditions) per split.

Regression targets (rows with the label present and no extraction-window flag only):
    max_heating_T_C, first_heating_T_C (only when ≥2 heating steps), log10 max_heating_time_h.
Classification: atmosphere_at_max_T (rows where a single atmosphere category was extracted).
Baselines: training-set median (regression) / majority class (classification); composition kNN
(k=10) median.
Intervals: XGB quantile models early-stop on a DOI-grouped 10 % slice of train; their 80 % interval is
then split-conformally calibrated on the validation split (independent of fitting and early stopping).
Test metrics are reported for calibrated and uncalibrated intervals.
Outputs: reports/ml/conditions_<split>.json, checkpoints/conditions/<split>/.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.neighbors import NearestNeighbors

from synthesis_planner.data.splits import load_split
from synthesis_planner.models.conditions.features import reaction_feature_names, reaction_features
from synthesis_planner.models.conditions.models import QUANTILES, AtmosphereXGB, MDNRegressor, QuantileXGB
from synthesis_planner.paths import CHECKPOINT_DIR, REPORTS_DIR
from synthesis_planner.training.precursor_pipeline import usable

log = logging.getLogger(__name__)
BAD_FLAGS = {"heating_T_outside_extraction_window", "heating_time_outside_extraction_window"}


def _pinball(y, q, alpha):
    d = y - q
    return float(np.mean(np.maximum(alpha * d, (alpha - 1) * d)))


def _regression_metrics(y, q) -> dict:
    return {"mae_median": float(np.mean(np.abs(y - q[:, 1]))),
            "rmse_median": float(np.sqrt(np.mean((y - q[:, 1]) ** 2))),
            "coverage_80": float(np.mean((y >= q[:, 0]) & (y <= q[:, 2]))),
            "mean_interval_width_80": float(np.mean(q[:, 2] - q[:, 0])),
            "pinball": {str(a): _pinball(y, q[:, i], a) for i, a in enumerate(QUANTILES)}}


def _ece(prob, y, n_bins=15) -> float:
    conf = prob.max(1); pred = prob.argmax(1); correct = pred == y
    bins = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(e)


def _doi_holdout(df, mask: np.ndarray, frac: float, salt: str) -> tuple[np.ndarray, np.ndarray]:
    """Split ``mask`` rows into (fit, holdout) with whole DOIs on one side (deterministic hash)."""
    doi = df["doi"].to_numpy(dtype=object)
    bucket = np.array([int(hashlib.sha256(f"{salt}:{d}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF for d in doi])
    hold = mask & (bucket < frac)
    if hold.sum() == 0 or (mask & ~hold).sum() == 0:
        raise ValueError(f"DOI hold-out for {salt} is degenerate ({int(hold.sum())} held out of {int(mask.sum())})")
    return mask & ~hold, hold


def _frame(split):
    df = usable(load_split(split))
    df = df[df["source"] == "A"]
    df = df[df["flags"].apply(lambda f: not (set(f) & BAD_FLAGS))]
    X = np.stack([reaction_features(t, tuple(p)) for t, p in zip(df["target"], df["precursors"])])
    return df, X


def run_split(split: str) -> dict:
    df, X = _frame(split)
    parts = {s: (df["split"] == s).to_numpy() for s in ("train", "val", "test")}
    out_dir = CHECKPOINT_DIR / "conditions" / split
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {"split": split, "n_features": X.shape[1], "counts": {k: int(v.sum()) for k, v in parts.items()}}
    tr, va, te = parts["train"], parts["val"], parts["test"]

    labels = {
        "max_heating_T_C": df["max_heating_T_C"].to_numpy(dtype=float),
        "first_heating_T_C": np.where(df["n_heating_ops"].to_numpy() >= 2, df["first_heating_T_C"].to_numpy(dtype=float), np.nan),
        "log10_max_heating_time_h": np.log10(np.where(df["max_heating_time_h"].to_numpy(dtype=float) > 0,
                                                      df["max_heating_time_h"].to_numpy(dtype=float), np.nan)),
    }
    Xz = np.nan_to_num(X)
    for name, y in labels.items():
        have = np.isfinite(y)
        a, b, c = tr & have, va & have, te & have
        if c.sum() < 20 or a.sum() < 100:
            res[name] = {"status": "insufficient_labels", "n_train": int(a.sum()), "n_test": int(c.sum())}
            continue
        t0 = time.time()
        # early stopping on a DOI-grouped slice of train, so that val stays independent for conformal calibration
        fit, es = _doi_holdout(df, a, frac=0.1, salt=f"{split}:{name}")
        qx = QuantileXGB().fit(X[fit], y[fit], X[es], y[es])
        q_raw, crossing = qx.predict_raw(X[c])
        conformal = qx.calibrate(X[b], y[b], alpha=0.2)
        q, _ = qx.predict(X[c])
        qx.save(out_dir / f"xgb_{name}.json")
        t_xgb = time.time() - t0
        t0 = time.time()
        mdn = MDNRegressor().fit(X[a], y[a], X[b], y[b])
        mdn.save(out_dir / f"mdn_{name}")
        qm = mdn.quantiles(X[c])
        t_mdn = time.time() - t0
        med = np.median(y[a])
        nn_ = NearestNeighbors(n_neighbors=10).fit(Xz[a])
        _, idx = nn_.kneighbors(Xz[c])
        knn = np.median(y[a][idx], axis=1)
        res[name] = {
            "n_train": int(a.sum()), "n_val": int(b.sum()), "n_test": int(c.sum()),
            "xgb_quantile": {**_regression_metrics(y[c], q), "quantile_crossing_rate_before_sort": crossing,
                             "uncalibrated": _regression_metrics(y[c], q_raw), "conformal": conformal,
                             "n_fit": int(fit.sum()), "n_early_stopping": int(es.sum()),
                             "train_seconds": t_xgb, "best_iteration": int(qx.model.best_iteration)},
            "mdn": {**_regression_metrics(y[c], qm), "nll_mean": float(np.mean(mdn.nll(X[c], y[c]))),
                    "epochs": len(mdn.history), "train_seconds": t_mdn},
            "baseline_train_median": {"mae": float(np.mean(np.abs(y[c] - med)))},
            "baseline_knn10_median": {"mae": float(np.mean(np.abs(y[c] - knn)))},
        }
        log.info("%s %s xgb MAE %.3f mdn MAE %.3f median %.3f knn %.3f", split, name,
                 res[name]["xgb_quantile"]["mae_median"], res[name]["mdn"]["mae_median"],
                 res[name]["baseline_train_median"]["mae"], res[name]["baseline_knn10_median"]["mae"])

    atm = df["atmosphere_at_max_T"].to_numpy(dtype=object)
    have = np.array([a not in (None, "mixed", "other") and a == a for a in atm])
    classes = sorted({a for a, h in zip(atm, have & tr) if h})
    cidx = {c: i for i, c in enumerate(classes)}
    ok = have & np.array([a in cidx for a in atm])
    a, b, c = tr & ok, va & ok, te & ok
    if c.sum() >= 20 and len(classes) >= 2:
        y = np.array([cidx.get(v, -1) for v in atm])
        clf = AtmosphereXGB(classes).fit(X[a], y[a], X[b], y[b])
        clf.model.save_model(out_dir / "xgb_atmosphere.json")
        p = clf.predict_proba(X[c])
        prior = np.bincount(y[a], minlength=len(classes)) / a.sum()
        res["atmosphere"] = {
            "classes": classes, "n_train": int(a.sum()), "n_test": int(c.sum()),
            "train_class_counts": dict(zip(classes, np.bincount(y[a], minlength=len(classes)).tolist())),
            "test_class_counts": dict(zip(classes, np.bincount(y[c], minlength=len(classes)).tolist())),
            "accuracy": accuracy_score(y[c], p.argmax(1)), "macro_f1": f1_score(y[c], p.argmax(1), average="macro"),
            "log_loss": log_loss(y[c], p, labels=list(range(len(classes)))), "ece": _ece(p, y[c]),
            "baseline_majority_accuracy": float(np.mean(y[c] == prior.argmax())),
            "baseline_prior_log_loss": log_loss(y[c], np.tile(prior, (c.sum(), 1)), labels=list(range(len(classes)))),
        }
        (out_dir / "atmosphere_classes.json").write_text(json.dumps(classes), encoding="utf-8")
    else:
        res["atmosphere"] = {"status": "insufficient_labels", "n_test": int(c.sum())}
    (out_dir / "feature_names.json").write_text(json.dumps(reaction_feature_names()), encoding="utf-8")
    d = REPORTS_DIR / "ml"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"conditions_{split}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["chrono_A", "chemsys", "sulfide_ood"])
    for s in ap.parse_args().splits:
        print(json.dumps(run_split(s), indent=1)[:4000])
