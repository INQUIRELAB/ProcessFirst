"""Impurity-report risk model (Dataset B labels).

Label semantics (strict): y = 1 iff the source paper's extracted text reports an impurity phase
for this reaction. y = 0 means *no impurity was reported*, which is NOT evidence of phase-pure
success (impurities are under-reported; characterisation depth varies). The model therefore
estimates P(impurity reported | recipe features) and is used only for *relative* risk ranking.

Features: reaction composition/precursor features, (paper-scoped) max heating T/time, number of
heating steps, MP energy above hull of the target when present (NaN otherwise).
Model: XGBoost (GPU) + isotonic calibration fitted on the validation split.
Outputs: reports/ml/impurity_<split>.json, checkpoints/impurity/<split>/.
"""

from __future__ import annotations

import json
import logging
import pickle

import numpy as np
import xgboost as xgb
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from synthesis_planner.data.splits import load_split
from synthesis_planner.hardware import require_cuda
from synthesis_planner.models.conditions.features import reaction_feature_names, reaction_features
from synthesis_planner.paths import CHECKPOINT_DIR, REPORTS_DIR
from synthesis_planner.training.conditions_pipeline import _ece
from synthesis_planner.training.precursor_pipeline import usable

log = logging.getLogger(__name__)
EXTRA = ["max_heating_T_C", "max_heating_time_h", "n_heating_ops", "target_mp_eabovehull"]


def _label(df):
    y = df["impurity_reported"].where(df["source"] == "B", df["impurity_reported_b"])
    return y


def _binary_ece(p, y, n_bins=15):
    return _ece(np.stack([1 - p, p], 1), y.astype(int), n_bins)


def run_split(split: str) -> dict:
    require_cuda()
    df = usable(load_split(split))
    y = _label(df)
    df = df[y.notna()].copy()
    y = _label(df).astype(bool).to_numpy().astype(int)
    for c in EXTRA:
        if c not in df:
            df[c] = np.nan
    X = np.hstack([np.stack([reaction_features(t, tuple(p)) for t, p in zip(df["target"], df["precursors"])]),
                   df[EXTRA].to_numpy(dtype=float)])
    names = reaction_feature_names() + EXTRA
    sp = df["split"].to_numpy()
    tr, va, te = (sp == s for s in ("train", "val", "test"))
    res = {"split": split, "label": "impurity_phase_reported_in_text",
           "counts": {k: int(m.sum()) for k, m in (("train", tr), ("val", va), ("test", te))},
           "positive_rate": {k: float(y[m].mean()) if m.any() else None for k, m in (("train", tr), ("val", va), ("test", te))}}
    if te.sum() < 50 or y[te].min() == y[te].max():
        res["status"] = "insufficient_test_labels"
    else:
        clf = xgb.XGBClassifier(objective="binary:logistic", device="cuda", tree_method="hist", n_estimators=3000,
                                max_depth=7, learning_rate=0.03, subsample=0.8, colsample_bytree=0.6,
                                eval_metric="logloss", early_stopping_rounds=100, random_state=0)
        clf.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)
        p_va_raw = clf.predict_proba(X[va])[:, 1]
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p_va_raw, y[va])
        p_raw = clf.predict_proba(X[te])[:, 1]
        p = iso.predict(p_raw)
        base = y[tr].mean()
        imp = clf.get_booster().get_score(importance_type="gain")
        top = sorted(((names[int(k[1:])], v) for k, v in imp.items()), key=lambda kv: -kv[1])[:15]
        res.update({
            "status": "ok", "best_iteration": int(clf.best_iteration),
            "roc_auc": roc_auc_score(y[te], p_raw), "pr_auc": average_precision_score(y[te], p_raw),
            "pr_auc_base_rate": float(y[te].mean()),
            "brier_raw": brier_score_loss(y[te], p_raw), "brier_calibrated": brier_score_loss(y[te], p),
            "brier_base_rate_predictor": brier_score_loss(y[te], np.full(te.sum(), base)),
            "ece_raw": _binary_ece(p_raw, y[te]), "ece_calibrated": _binary_ece(p, y[te]),
            "top_features_by_gain": top,
        })
        out = CHECKPOINT_DIR / "impurity" / split
        out.mkdir(parents=True, exist_ok=True)
        clf.save_model(out / "xgb_impurity.json")
        with open(out / "isotonic.pkl", "wb") as fh:
            pickle.dump(iso, fh)
        (out / "feature_names.json").write_text(json.dumps(names), encoding="utf-8")
    d = REPORTS_DIR / "ml"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"impurity_{split}.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    return res


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO)
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["chrono", "chemsys", "sulfide_ood"])
    for s in ap.parse_args().splits:
        print(json.dumps(run_split(s), indent=1, default=float))
