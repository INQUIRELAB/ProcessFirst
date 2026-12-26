"""Hybrid literature retrieval: BM25 (lexical) + dense embeddings, reciprocal-rank fusion.

Every hit carries DOI, record id, year and source dataset. Leakage control is explicit: callers
pass ``exclude_dois`` / ``exclude_targets`` / ``max_year``; evaluation builds the index from the
training split only. Dense encoders:
* ``matbert``: MatBERT (cased) mean-pooled last hidden state (domain LM, not retrieval-tuned);
* any sentence-transformers model id (general retrieval-tuned encoder) for comparison.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from rank_bm25 import BM25Okapi

from synthesis_planner.chem.formula import try_parse
from synthesis_planner.hardware import require_cuda
from synthesis_planner.paths import RAW_DIR

_TOKEN = re.compile(r"[A-Za-z0-9\.\-\+]+")
RRF_K = 60


def tokenize(text: str) -> list[str]:
    toks = []
    for t in _TOKEN.findall(text):
        toks.append(t.lower())
        p, _ = try_parse(t) if any(c.isupper() for c in t) and len(t) <= 40 else (None, None)
        if p is not None and len(p.elements) >= 1 and t[0].isupper():
            toks += [f"el_{e.lower()}" for e in p.elements]
    return toks


@dataclass
class Document:
    doc_id: str
    doi: str
    text: str
    target: str | None
    chemsys: str | None
    year: float | None
    source: str
    meta: dict = field(default_factory=dict)


def documents_from_records(df) -> list[Document]:
    docs = []
    for r in df.itertuples(index=False):
        precs = ", ".join(r.precursors)
        parts = [f"Target {r.target}. Precursors {precs}."]
        if isinstance(r.reaction_string, str):
            parts.append(f"Reaction {r.reaction_string}.")
        if r.max_heating_T_C == r.max_heating_T_C:
            parts.append(f"Max heating {r.max_heating_T_C:.0f} C.")
        if getattr(r, "atmosphere_at_max_T", None):
            parts.append(f"Atmosphere {r.atmosphere_at_max_T}.")
        imp = list(r.impurity_phases) if r.impurity_phases is not None else []
        if imp:
            parts.append(f"Impurity phases reported: {', '.join(map(str, imp))}.")
        if isinstance(r.paragraph, str):
            parts.append(r.paragraph[:2000])
        docs.append(Document(r.record_id, r.doi, " ".join(parts), r.target, r.chemsys,
                             None if r.year != r.year or r.year is None else float(r.year), r.source,
                             {"max_heating_T_C": None if r.max_heating_T_C != r.max_heating_T_C else float(r.max_heating_T_C),
                              "precursors": list(r.precursors), "impurity_phases": imp}))
    return docs


class DenseEncoder:
    def __init__(self, name: str = "matbert", max_length: int = 256, batch_size: int = 128):
        self.device = require_cuda()
        self.name, self.max_length, self.batch_size = name, max_length, batch_size
        if name == "matbert":
            from transformers import BertModel, BertTokenizerFast
            d = RAW_DIR / "F_matbert_cased"
            # from_pretrained, not BertTokenizerFast(vocab_file=...): under transformers 5 the latter
            # silently builds a 5-token vocabulary and maps every word to [UNK].
            self.tok = BertTokenizerFast.from_pretrained(str(d), do_lower_case=False)
            self.model = BertModel.from_pretrained(str(d), dtype=torch.float16).to(self.device).eval()
            if self.tok.vocab_size != self.model.config.vocab_size:
                raise RuntimeError(f"MatBERT tokenizer vocabulary ({self.tok.vocab_size}) does not match the model "
                                   f"({self.model.config.vocab_size})")
            self.st = None
        else:
            from sentence_transformers import SentenceTransformer
            self.st = SentenceTransformer(name, device=str(self.device))

    @property
    def fingerprint(self) -> dict:
        """Identifies everything that changes the embeddings; cached embeddings must match it."""
        if self.st is not None:
            return {"name": self.name, "kind": "sentence-transformers", "max_seq_length": self.st.max_seq_length}
        return {"name": self.name, "kind": "mean-pooled-bert", "max_length": self.max_length,
                "tokenizer_vocab": self.tok.vocab_size, "dtype": str(self.model.dtype)}

    @torch.no_grad()
    def encode(self, texts: list[str]) -> np.ndarray:
        if self.st is not None:
            return self.st.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                                  convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
        out = []
        for i in range(0, len(texts), self.batch_size):
            b = self.tok(texts[i:i + self.batch_size], padding=True, truncation=True, max_length=self.max_length,
                         return_tensors="pt").to(self.device)
            h = self.model(**b).last_hidden_state.float()
            m = b["attention_mask"].unsqueeze(-1).float()
            e = (h * m).sum(1) / m.sum(1)
            out.append(torch.nn.functional.normalize(e, dim=1).cpu().numpy())
        return np.concatenate(out).astype(np.float32)


@dataclass
class Hit:
    doc_id: str
    doi: str
    target: str | None
    year: float | None
    source: str
    score: float
    bm25_rank: int | None
    dense_rank: int | None
    snippet: str
    meta: dict


class HybridRetriever:
    def __init__(self, docs: list[Document], encoder: DenseEncoder | None, embeddings: np.ndarray | None = None):
        self.docs = docs
        self.bm25 = BM25Okapi([tokenize(d.text) for d in docs])
        self.encoder = encoder
        if encoder is not None:
            self.emb = embeddings if embeddings is not None else encoder.encode([d.text for d in docs])
            # fp32 scoring: mean-pooled BERT embeddings are highly anisotropic (pairwise cosines ~0.98),
            # so fp16 (resolution ~5e-4 near 1) turns the ranking into ties.
            self.emb_t = torch.tensor(self.emb, device=encoder.device, dtype=torch.float32)
        else:
            self.emb = None

    def _allowed(self, exclude_dois, exclude_targets, max_year) -> np.ndarray:
        ok = np.ones(len(self.docs), bool)
        for i, d in enumerate(self.docs):
            if (exclude_dois and d.doi in exclude_dois) or (exclude_targets and d.target in exclude_targets):
                ok[i] = False
            elif max_year is not None and (d.year is None or d.year > max_year):
                ok[i] = False
        return ok

    def search(self, query: str, k: int = 10, mode: str = "hybrid", exclude_dois: set[str] | None = None,
               exclude_targets: set[str] | None = None, max_year: float | None = None, depth: int = 200) -> list[Hit]:
        if mode not in ("bm25", "dense", "hybrid"):
            raise ValueError(mode)
        if mode != "bm25" and self.encoder is None:
            raise RuntimeError("dense retrieval requested but no encoder configured")
        ok = self._allowed(exclude_dois, exclude_targets, max_year)
        ranks_b, ranks_d = {}, {}
        if mode in ("bm25", "hybrid"):
            s = np.where(ok, self.bm25.get_scores(tokenize(query)), -np.inf)
            top = np.argsort(-s)[:depth]
            ranks_b = {int(i): r for r, i in enumerate(top) if np.isfinite(s[i])}
        if mode in ("dense", "hybrid"):
            q = torch.tensor(self.encoder.encode([query]), device=self.encoder.device, dtype=torch.float32)
            s = (self.emb_t @ q.T).squeeze(1).cpu().numpy()
            s = np.where(ok, s, -np.inf)
            top = np.argsort(-s)[:depth]
            ranks_d = {int(i): r for r, i in enumerate(top) if np.isfinite(s[i])}
        fused = {}
        for i in set(ranks_b) | set(ranks_d):
            fused[i] = sum(1.0 / (RRF_K + r + 1) for r in (ranks_b.get(i), ranks_d.get(i)) if r is not None)
        order = sorted(fused, key=lambda i: -fused[i])[:k]
        return [Hit(self.docs[i].doc_id, self.docs[i].doi, self.docs[i].target, self.docs[i].year, self.docs[i].source,
                    fused[i], ranks_b.get(i), ranks_d.get(i), self.docs[i].text[:300], self.docs[i].meta) for i in order]

    def save_embeddings(self, path: Path):
        np.save(path, self.emb)
        meta = {"doc_ids": [d.doc_id for d in self.docs], "encoder": self.encoder.fingerprint}
        path.with_suffix(".meta.json").write_text(json.dumps(meta), encoding="utf-8")

    @classmethod
    def with_cached_embeddings(cls, docs: list[Document], encoder: DenseEncoder, cache: Path) -> "HybridRetriever":
        """Reuse ``cache`` only if it was built for exactly these documents (same ids, same order) by an
        encoder with the same fingerprint."""
        meta_path = cache.with_suffix(".meta.json")
        emb = None
        if cache.exists() and meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("doc_ids") == [d.doc_id for d in docs] and meta.get("encoder") == encoder.fingerprint:
                emb = np.load(cache)
        r = cls(docs, encoder, emb)
        if emb is None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            r.save_embeddings(cache)
        return r
