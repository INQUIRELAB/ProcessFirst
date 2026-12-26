"""Element-wise precursor selector (trained baseline; GPU).

For each element E of the target (excluding the framework elements O, C, H, N that precursors
carry along), a network conditioned on the full target composition predicts a categorical
distribution over the precursor vocabulary. The distribution is masked to precursors that
(i) contain E and (ii) contain no element outside target ∪ ALLOWED_EXTRA (O, C, H, N and the
gas-forming anions S, Cl, F, Br, I). Training labels that violate this (e.g. flux cations) are
dropped and counted. Top-K precursor *sets*
are decoded by beam search over target elements; a precursor that supplies several target
elements satisfies all of them. Set score = Σ log p of the choices made.

This is a published-style baseline (element-wise precursor selection), *not* the user's
graph-conditioned generator, and is labelled as such everywhere it is reported.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn

from synthesis_planner.chem.formula import parse_formula
from synthesis_planner.hardware import require_cuda
from synthesis_planner.models.features import SYMBOL_INDEX, composition_features, n_features
from synthesis_planner.models.precursors.interface import PrecursorCandidate, PrecursorPrediction

# Elements that precursors carry along and that are never prediction "sources" for the target.
FRAMEWORK = frozenset({"O", "C", "H", "N"})
# Elements a precursor may contain without being in the target: framework plus anion formers that leave as
# gases (sulfates -> SO2/SO3, chlorides -> HCl/Cl2, fluorides -> HF, ...). Other foreign elements are excluded.
ALLOWED_EXTRA = FRAMEWORK | frozenset({"S", "Cl", "F", "Br", "I"})


@dataclass
class SelectorConfig:
    hidden: int = 512
    element_dim: int = 64
    dropout: float = 0.2
    lr: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 60
    batch_size: int = 512
    min_precursor_count: int = 2
    seed: int = 7


class Selector(nn.Module):
    def __init__(self, n_in: int, n_vocab: int, cfg: SelectorConfig):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(n_in, cfg.hidden), nn.GELU(), nn.Dropout(cfg.dropout),
                                 nn.Linear(cfg.hidden, cfg.hidden), nn.GELU(), nn.Dropout(cfg.dropout))
        self.el = nn.Embedding(len(SYMBOL_INDEX), cfg.element_dim)
        self.head = nn.Sequential(nn.Linear(cfg.hidden + cfg.element_dim, cfg.hidden), nn.GELU(),
                                  nn.Dropout(cfg.dropout), nn.Linear(cfg.hidden, n_vocab))

    def forward(self, x, el_idx):
        return self.head(torch.cat([self.enc(x), self.el(el_idx)], dim=1))


def _source_elements(target_elements: set[str]) -> list[str]:
    return sorted(target_elements - FRAMEWORK) or sorted(target_elements)


@lru_cache(maxsize=200000)
def _elements(formula: str) -> tuple[str, ...]:
    return parse_formula(formula).elements


class ElementSelectorModel:
    model_id = "element_selector_baseline_v1"

    def __init__(self, cfg: SelectorConfig, vocab: list[str], feat_mean: np.ndarray, feat_std: np.ndarray,
                 state_dict: dict | None = None):
        self.cfg = cfg
        self.vocab = vocab
        self.index = {p: i for i, p in enumerate(vocab)}
        self.vocab_elements = [set(_elements(p)) for p in vocab]
        self.feat_mean, self.feat_std = feat_mean, feat_std
        self.device = require_cuda()
        self.net = Selector(n_features(), len(vocab), cfg).to(self.device)
        if state_dict is not None:
            self.net.load_state_dict(state_dict)
        # (V, Z) element-membership matrix of the vocabulary; row v = elements of precursor v
        ve = np.zeros((len(vocab), len(SYMBOL_INDEX)), dtype=np.float32)
        for i, els in enumerate(self.vocab_elements):
            ve[i, [SYMBOL_INDEX[e] for e in els]] = 1
        self.vocab_el = torch.tensor(ve, device=self.device)
        self.contains = {el: self.vocab_el[:, SYMBOL_INDEX[el]].bool() for el in SYMBOL_INDEX}
        fw = torch.zeros(len(SYMBOL_INDEX), device=self.device)
        fw[[SYMBOL_INDEX[e] for e in ALLOWED_EXTRA]] = 1
        self.framework_vec = fw

    # ------------------------------------------------------------------ features
    def _x(self, targets: list[str]) -> torch.Tensor:
        X = np.stack([composition_features(t) for t in targets])
        X = np.nan_to_num((X - self.feat_mean) / self.feat_std, nan=0.0)
        return torch.tensor(X, dtype=torch.float32, device=self.device)

    def target_element_matrix(self, targets: list[str]) -> torch.Tensor:
        m = np.zeros((len(targets), len(SYMBOL_INDEX)), dtype=np.float32)
        for i, t in enumerate(targets):
            m[i, [SYMBOL_INDEX[e] for e in _elements(t)]] = 1
        return torch.tensor(m, device=self.device)

    def batch_mask(self, target_el: torch.Tensor, el_idx: torch.Tensor) -> torch.Tensor:
        """(B, V) mask: precursor contains the source element and no element outside target ∪ ALLOWED_EXTRA."""
        forbidden = 1.0 - torch.clamp(target_el + self.framework_vec, max=1.0)      # (B, Z)
        ok = (forbidden @ self.vocab_el.T) == 0                                       # (B, V)
        return ok & self.vocab_el.T[el_idx].bool()

    def _allowed_mask(self, target_elements: set[str], available: set[str] | None, exclude: set[str] | None) -> torch.Tensor:
        allowed_els = target_elements | ALLOWED_EXTRA
        m = torch.tensor([e <= allowed_els for e in self.vocab_elements], device=self.device)
        if available is not None:
            m &= torch.tensor([p in available for p in self.vocab], device=self.device)
        if exclude:
            m &= torch.tensor([p not in exclude for p in self.vocab], device=self.device)
        return m

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def element_distributions(self, target: str, available=None, exclude=None) -> dict[str, torch.Tensor]:
        self.net.eval()
        els = set(parse_formula(target).elements)
        src = _source_elements(els)
        x = self._x([target]).repeat(len(src), 1)
        idx = torch.tensor([SYMBOL_INDEX[e] for e in src], device=self.device)
        logits = self.net(x, idx)
        allowed = self._allowed_mask(els, available, exclude)
        out = {}
        for i, e in enumerate(src):
            mask = allowed & self.contains[e]
            lg = logits[i].masked_fill(~mask, -math.inf)
            out[e] = torch.log_softmax(lg, dim=0) if mask.any() else None
        return out

    def predict(self, target: str, k: int = 10, available: set[str] | None = None,
                exclude: set[str] | None = None, beam: int = 50, per_element_top: int = 15) -> PrecursorPrediction:
        dists = self.element_distributions(target, available, exclude)
        uncovered = [e for e, d in dists.items() if d is None]
        if uncovered:
            return PrecursorPrediction(target, [], self.model_id,
                                       {"status": "out_of_vocabulary", "elements_without_candidate_precursor": uncovered})
        order = sorted(dists)
        beams: list[tuple[float, frozenset[str], dict]] = [(0.0, frozenset(), {})]
        for e in order:
            new = []
            top = torch.topk(dists[e], min(per_element_top, int(torch.isfinite(dists[e]).sum())))
            for score, chosen, choice in beams:
                covered = any(e in self.vocab_elements[self.index[p]] for p in chosen)
                if covered:
                    new.append((score, chosen, {**choice, e: next(p for p in chosen if e in self.vocab_elements[self.index[p]])}))
                    continue
                for lp, j in zip(top.values.tolist(), top.indices.tolist()):
                    p = self.vocab[j]
                    new.append((score + lp, chosen | {p}, {**choice, e: p}))
            dedup: dict[frozenset, tuple] = {}
            for s, c, ch in new:
                if c not in dedup or s > dedup[c][0]:
                    dedup[c] = (s, c, ch)
            beams = sorted(dedup.values(), key=lambda b: -b[0])[:beam]
        cands = [PrecursorCandidate(tuple(sorted(c)), float(s), r + 1, ch) for r, (s, c, ch) in enumerate(beams[:k])]
        return PrecursorPrediction(target, cands, self.model_id, {"status": "ok", "source_elements": order})

    # ------------------------------------------------------------------ persistence
    def save(self, d: Path, extra: dict | None = None) -> None:
        d.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": self.net.state_dict(), "config": asdict(self.cfg), "vocab": self.vocab,
                    "feat_mean": self.feat_mean, "feat_std": self.feat_std}, d / "element_selector.pt")
        (d / "meta.json").write_text(json.dumps({"model_id": self.model_id, "vocab_size": len(self.vocab),
                                                 **(extra or {})}, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, d: Path) -> "ElementSelectorModel":
        ck = torch.load(d / "element_selector.pt", map_location="cpu", weights_only=False)
        return cls(SelectorConfig(**ck["config"]), ck["vocab"], ck["feat_mean"], ck["feat_std"], ck["state_dict"])


# ---------------------------------------------------------------------- training

def build_examples(records, vocab_index: dict[str, int], stats: dict | None = None
                   ) -> tuple[list[str], list[str], list[list[int]]]:
    """One example per (record, source element): labels = allowed vocab ids of precursors containing it."""
    targets, elements, labels = [], [], []
    stats = stats if stats is not None else {}
    for t, precs in records:
        els = set(_elements(t))
        allowed = els | ALLOWED_EXTRA
        pe = [(p, set(_elements(p))) for p in precs]
        for e in _source_elements(els):
            carriers = [(p, s) for p, s in pe if e in s]
            lab = [vocab_index[p] for p, s in carriers if p in vocab_index and s <= allowed]
            stats["labels_foreign_element"] = stats.get("labels_foreign_element", 0) + sum(not s <= allowed for _, s in carriers)
            stats["labels_out_of_vocab"] = stats.get("labels_out_of_vocab", 0) + sum(p not in vocab_index for p, _ in carriers)
            if lab:
                targets.append(t); elements.append(e); labels.append(lab)
            else:
                stats["examples_dropped_no_valid_label"] = stats.get("examples_dropped_no_valid_label", 0) + 1
    return targets, elements, labels


def train_selector(train_records, val_records, out_dir: Path, cfg: SelectorConfig | None = None) -> ElementSelectorModel:
    cfg = cfg or SelectorConfig()
    device = require_cuda()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    counts: dict[str, int] = {}
    for _, precs in train_records:
        for p in precs:
            counts[p] = counts.get(p, 0) + 1
    vocab = sorted(p for p, c in counts.items() if c >= cfg.min_precursor_count)
    vidx = {p: i for i, p in enumerate(vocab)}
    X_all = np.stack([composition_features(t) for t, _ in train_records])
    mean = np.nanmean(X_all, axis=0)
    std = np.nanstd(X_all, axis=0)
    std[~np.isfinite(std) | (std < 1e-8)] = 1.0
    mean[~np.isfinite(mean)] = 0.0
    model = ElementSelectorModel(cfg, vocab, mean, std)

    label_stats: dict = {}

    def tensors(recs):
        t, e, lab = build_examples(recs, vidx, label_stats)
        x = model._x(t)
        tel = model.target_element_matrix(t)
        ei = torch.tensor([SYMBOL_INDEX[z] for z in e], device=device)
        lmax = max(len(l) for l in lab)
        L = torch.full((len(lab), lmax), -1, dtype=torch.long, device=device)
        for i, l in enumerate(lab):
            L[i, :len(l)] = torch.tensor(l)
        return x, tel, ei, L

    def batch(T, idx):
        x, tel, ei, L = (z[idx] for z in T)
        Lb = L.clamp(min=0)
        w = (L >= 0).float()
        Y = torch.zeros(len(idx), len(vocab), device=device).scatter_add_(1, Lb, w / w.sum(1, keepdim=True))
        M = model.batch_mask(tel, ei)
        if bool(((Y > 0) & ~M).any()):
            raise AssertionError("training label outside the admissible precursor mask")
        return x, ei, Y, M

    tr, va = tensors(train_records), tensors(val_records)
    n_tr, n_va = len(tr[0]), len(va[0])
    opt = torch.optim.AdamW(model.net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.epochs)
    history, best, best_state = [], math.inf, None
    t0 = time.time()

    def masked_ce(logits, Y, M):
        lg = logits.masked_fill(~M, -1e9)
        return -(Y * torch.log_softmax(lg, dim=1)).sum(1)

    for ep in range(cfg.epochs):
        model.net.train()
        perm = torch.randperm(n_tr, device=device)
        tot = 0.0
        for i in range(0, n_tr, cfg.batch_size):
            x, ei, Y, M = batch(tr, perm[i:i + cfg.batch_size])
            opt.zero_grad(set_to_none=True)
            loss = masked_ce(model.net(x, ei), Y, M).mean()
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * len(x)
        sched.step()
        model.net.eval()
        vl_sum, hits = 0.0, 0.0
        with torch.no_grad():
            for i in range(0, n_va, 4096):
                x, ei, Y, M = batch(va, torch.arange(i, min(i + 4096, n_va), device=device))
                lv = model.net(x, ei)
                vl_sum += float(masked_ce(lv, Y, M).sum())
                pred = lv.masked_fill(~M, -1e9).argmax(1)
                hits += float((Y.gather(1, pred.unsqueeze(1)).squeeze(1) > 0).sum())
        vl, el_acc = vl_sum / n_va, hits / n_va
        history.append({"epoch": ep + 1, "train_loss": tot / n_tr, "val_loss": vl,
                        "val_element_top1_acc": el_acc, "elapsed_s": time.time() - t0})
        if vl < best:
            best, best_state = vl, {k: v.detach().clone() for k, v in model.net.state_dict().items()}
    model.net.load_state_dict(best_state)
    model.save(out_dir, {"history": history, "best_val_loss": best, "label_stats": label_stats, "n_train_examples": n_tr,
                         "n_val_examples": n_va, "train_seconds": time.time() - t0, "config": asdict(cfg)})
    (out_dir / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return model
