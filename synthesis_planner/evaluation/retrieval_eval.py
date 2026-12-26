"""Retrieval evaluation on the held-out-target split (no target leakage by construction).

Index: training-split documents only. Queries: up to N unique test targets (deterministic sample),
query text "solid-state synthesis of <target> from precursors". Relevance (binary): document whose
target has the same chemical system as the query target. Queries without any relevant indexed
document are excluded and counted. Metrics: hit@k, recall@10 (fraction of relevant docs, capped),
MRR@10, nDCG@10; latency. Also checks that no retrieved document has the query target or a test DOI.
"""

from __future__ import annotations

import json
import logging
import math
import time
from collections import defaultdict

import numpy as np

from synthesis_planner.chem.formula import parse_formula
from synthesis_planner.data.splits import load_split
from synthesis_planner.models.retrieval.hybrid import DenseEncoder, HybridRetriever, documents_from_records
from synthesis_planner.paths import CHECKPOINT_DIR, REPORTS_DIR
from synthesis_planner.training.precursor_pipeline import usable

log = logging.getLogger(__name__)


def run(n_queries: int = 500, encoders=("matbert", "sentence-transformers/all-MiniLM-L6-v2")) -> dict:
    df = usable(load_split("target"))
    tr, te = df[df["split"] == "train"], df[df["split"] == "test"]
    docs = documents_from_records(tr)
    by_sys = defaultdict(int)
    for d in docs:
        by_sys[d.chemsys] += 1
    test_dois = set(te["doi"])
    tq = sorted(set(te["target"]))
    rng = np.random.default_rng(0)
    rng.shuffle(tq)
    queries = [(t, parse_formula(t)) for t in tq]
    queries = [(t, p) for t, p in queries if by_sys.get(_chemsys(p), 0) > 0][:n_queries]
    res = {"n_index_docs": len(docs), "n_test_targets": len(tq), "n_queries": len(queries),
           "relevance": "same chemical system as query target", "results": {}}
    for enc_name in encoders:
        t0 = time.time()
        cache = CHECKPOINT_DIR / "retrieval" / f"emb_target_train_{enc_name.replace('/', '__')}.npy"
        r = HybridRetriever.with_cached_embeddings(docs, DenseEncoder(enc_name), cache)
        build_s = time.time() - t0
        res["results"][f"self_retrieval_sanity[{enc_name}]"] = _self_retrieval(r, rng)
        for mode in (("bm25", "dense", "hybrid") if enc_name == encoders[0] else ("dense", "hybrid")):
            m = {"hit@1": [], "hit@5": [], "hit@10": [], "recall@10": [], "mrr@10": [], "ndcg@10": []}
            leaks, lat = 0, []
            for t, p in queries:
                q = f"solid-state synthesis of {t} from precursors"
                s = time.time()
                hits = r.search(q, k=10, mode=mode, exclude_targets={t})
                lat.append(time.time() - s)
                leaks += sum(h.target == t or h.doi in test_dois for h in hits)
                rel = [_hit_chemsys(h) == _chemsys(p) for h in hits]
                n_rel = by_sys[_chemsys(p)]
                for k in (1, 5, 10):
                    m[f"hit@{k}"].append(any(rel[:k]))
                m["recall@10"].append(sum(rel) / min(n_rel, 10))
                m["mrr@10"].append(next((1 / (i + 1) for i, x in enumerate(rel) if x), 0.0))
                dcg = sum(1 / math.log2(i + 2) for i, x in enumerate(rel) if x)
                idcg = sum(1 / math.log2(i + 2) for i in range(min(n_rel, 10)))
                m["ndcg@10"].append(dcg / idcg)
            key = mode if mode == "bm25" else f"{mode}[{enc_name}]"
            res["results"][key] = {k: float(np.mean(v)) for k, v in m.items()} | {
                "leaked_hits": leaks, "median_latency_s": float(np.median(lat)), "index_build_s": build_s}
            log.info("%s %s", key, res["results"][key])
    d = REPORTS_DIR / "ml"
    d.mkdir(parents=True, exist_ok=True)
    (d / "retrieval_eval.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def _self_retrieval(r: HybridRetriever, rng: np.random.Generator, n: int = 200) -> dict:
    """Pipeline sanity check: a document's own text must be its own top dense hit."""
    idx = rng.choice(len(r.docs), size=min(n, len(r.docs)), replace=False)
    top1 = [r.search(r.docs[i].text, k=1, mode="dense")[0].doc_id == r.docs[i].doc_id for i in idx]
    return {"n": len(idx), "dense_self_top1": float(np.mean(top1))}


def _chemsys(p) -> str:
    return "-".join(sorted(p.elements))


def _hit_chemsys(h) -> str | None:
    return _chemsys(parse_formula(h.target)) if h.target else None


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print(json.dumps(run(), indent=1))
