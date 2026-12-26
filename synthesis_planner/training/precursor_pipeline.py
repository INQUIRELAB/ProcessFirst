"""Train and evaluate precursor-prediction models on leakage-aware splits.

Models: element-wise selector (trained, GPU) and two non-learned baselines (element-wise
frequency, composition kNN). Metrics per unique test target, where a prediction counts as an
exact match if it equals *any* precursor set reported for that target in the test split
(synthesis is multimodal):
    top-1/5/10 exact match; precursor-level recall of the top-1 set; fraction of top-1 sets that
    can form the target with common gaseous by-products (compositional validity); out-of-vocabulary
    rate. Results: reports/ml/precursors_<split>.json
"""

from __future__ import annotations

import json
import logging
import math
import time
from collections import Counter, defaultdict

import numpy as np

from synthesis_planner.chem.formula import balance_with_optional, parse_formula
from synthesis_planner.data.splits import load_split
from synthesis_planner.models.features import composition_features
from synthesis_planner.models.precursors.element_selector import (
    ALLOWED_EXTRA, ElementSelectorModel, SelectorConfig, _elements, _source_elements, train_selector)
from synthesis_planner.paths import CHECKPOINT_DIR, REPORTS_DIR

log = logging.getLogger(__name__)
EXCLUDE_FLAGS = {"target_unparseable", "precursor_unparseable", "no_precursors",
                 "target_element_not_in_precursors", "multiple_targets"}


def usable(df):
    m = df["flags"].apply(lambda f: not (set(f) & EXCLUDE_FLAGS)) & df["target"].notna()
    return df[m]


def records(df) -> list[tuple[str, tuple[str, ...]]]:
    return [(t, tuple(p)) for t, p in zip(df["target"], df["precursors"])]


class FrequencyBaseline:
    model_id = "elementwise_frequency_baseline"

    def __init__(self, train_recs):
        self.freq: dict[str, Counter] = defaultdict(Counter)
        for t, precs in train_recs:
            for e in _source_elements(set(_elements(t))):
                for p in precs:
                    if e in _elements(p):
                        self.freq[e][p] += 1

    def predict_sets(self, target: str, k: int) -> list[tuple[str, ...]]:
        els = set(_elements(target))
        allowed = els | ALLOWED_EXTRA
        beams = [(0.0, frozenset())]
        for e in sorted(_source_elements(els)):
            cands = [(p, c) for p, c in self.freq.get(e, {}).items() if set(_elements(p)) <= allowed]
            if not cands:
                return []
            tot = sum(c for _, c in cands)
            new = []
            for s, chosen in beams:
                if any(e in _elements(p) for p in chosen):
                    new.append((s, chosen)); continue
                for p, c in sorted(cands, key=lambda x: -x[1])[:15]:
                    new.append((s + math.log(c / tot), chosen | {p}))
            best = {}
            for s, c in new:
                if c not in best or s > best[c]:
                    best[c] = s
            beams = sorted(((s, c) for c, s in best.items()), key=lambda x: -x[0])[:50]
        return [tuple(sorted(c)) for _, c in beams[:k]]


class KNNBaseline:
    model_id = "composition_knn_baseline"

    def __init__(self, train_recs):
        self.recs = train_recs
        X = np.stack([np.nan_to_num(composition_features(t)) for t, _ in train_recs])
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-8
        Z = (X - self.mu) / self.sd
        self.Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)

    def compatible_neighbours(self, target: str, depth: int = 5000):
        """Indices of training records, nearest first, whose precursors supply every source element of
        ``target`` and contain no foreign element."""
        els = set(_elements(target))
        allowed = els | ALLOWED_EXTRA
        src = set(_source_elements(els))
        z = (np.nan_to_num(composition_features(target)) - self.mu) / self.sd
        z /= np.linalg.norm(z) + 1e-12
        for i in np.argsort(-(self.Z @ z))[:depth]:
            pe = set().union(*(_elements(p) for p in self.recs[i][1]))
            if pe <= allowed and src <= pe:
                yield int(i)

    def predict_sets(self, target: str, k: int) -> list[tuple[str, ...]]:
        out, seen = [], set()
        for i in self.compatible_neighbours(target):
            key = tuple(sorted(self.recs[i][1]))
            if key not in seen:
                seen.add(key); out.append(key)
            if len(out) >= k:
                break
        return out


def _evaluate(predict_fn, test_targets: dict[str, set], vocab: set[str] | None, label: str) -> dict:
    hits = {1: 0, 5: 0, 10: 0}
    recall_top1, valid_top1, n, n_empty, n_oov = [], [], 0, 0, 0
    oov_targets = 0
    t0 = time.time()
    for tgt, truth_sets in test_targets.items():
        n += 1
        if vocab is not None and all(any(p not in vocab for p in s) for s in truth_sets):
            oov_targets += 1
        preds = predict_fn(tgt, 10)
        if not preds:
            n_empty += 1
            recall_top1.append(0.0); valid_top1.append(False)
            continue
        for kk in hits:
            if any(frozenset(p) in truth_sets for p in preds[:kk]):
                hits[kk] += 1
        top1 = set(preds[0])
        recall_top1.append(max(len(top1 & set(s)) / len(s) for s in truth_sets))
        valid_top1.append(balance_with_optional(list(preds[0]), tgt) is not None)
    return {"model": label, "n_targets": n, "top1": hits[1] / n, "top5": hits[5] / n, "top10": hits[10] / n,
            "top1_precursor_recall": float(np.mean(recall_top1)), "top1_balanceable": float(np.mean(valid_top1)),
            "no_prediction": n_empty / n, "targets_all_truth_sets_oov": oov_targets / n,
            "eval_seconds": time.time() - t0}


def run_split(split: str, cfg: SelectorConfig | None = None) -> dict:
    df = usable(load_split(split))
    tr, va, te = (df[df["split"] == s] for s in ("train", "val", "test"))
    train_recs, val_recs = records(tr), records(va)
    out_dir = CHECKPOINT_DIR / "precursors" / f"element_selector_{split}"
    t0 = time.time()
    model = train_selector(train_recs, val_recs, out_dir, cfg)
    train_s = time.time() - t0
    model = ElementSelectorModel.load(out_dir)  # evaluate the reloaded checkpoint, not the in-memory object
    vocab = set(model.vocab)
    test_targets: dict[str, set] = defaultdict(set)
    for t, p in records(te):
        test_targets[t].add(frozenset(p))
    res = {"split": split, "n_train_records": len(train_recs), "n_val_records": len(val_recs),
           "n_test_records": len(te), "n_test_targets": len(test_targets), "vocab_size": len(vocab),
           "train_seconds": train_s, "checkpoint": str(out_dir)}
    sel = lambda t, k: [c.precursors for c in model.predict(t, k).candidates]
    res["element_selector"] = _evaluate(sel, test_targets, vocab, model.model_id)
    res["frequency"] = _evaluate(FrequencyBaseline(train_recs).predict_sets, test_targets, vocab, FrequencyBaseline.model_id)
    res["knn"] = _evaluate(KNNBaseline(train_recs).predict_sets, test_targets, vocab, KNNBaseline.model_id)
    if split == "chrono" and "seen_target" in te:
        novel = {t: s for t, s in test_targets.items() if t not in set(tr["target"])}
        res["element_selector_novel_targets"] = _evaluate(sel, novel, vocab, model.model_id + "[novel targets]")
        res["knn_novel_targets"] = _evaluate(KNNBaseline(train_recs).predict_sets, novel, vocab, "knn[novel targets]")
    if split != "sulfide_ood":
        sulf = {t: s for t, s in test_targets.items() if "S" in parse_formula(t).elements and "O" not in parse_formula(t).elements}
        if sulf:
            res["element_selector_sulfide_subset"] = _evaluate(sel, sulf, vocab, model.model_id + "[sulfides]")
    d = REPORTS_DIR / "ml"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"precursors_{split}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO)
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["chrono", "target", "chemsys", "sulfide_ood"])
    for s in ap.parse_args().splits:
        r = run_split(s)
        print(s, json.dumps({k: (v if not isinstance(v, dict) else {kk: round(vv, 4) if isinstance(vv, float) else vv for kk, vv in v.items()})
                             for k, v in r.items()}, indent=1))
