"""Stage 2: Process-Conditioned Precursor Selector ("Process First -> Then Precursor").

Given a target composition AND the predicted Stage 1 process state
`(method_family, primary_temperature_C, growth_pressure_mtorr)`, selects
compatible precursors / targets / ALD reagents via beam search over target elements
plus a learned framework co-reactant head (`H2O`, `O3`, `O2 plasma`, `NH3`, `H2S`, or `none`).

Includes pure IUPAC organometallic ligand & MBE channel chemical normalization so
ALD metalorganics (`Al(NiPr2)3`, `Ti(OiPr)4`) and MBE effusion cells (`Sn_tip`, `O3_valve`)
are cleanly element-parsed and deduplicated without lookup rules.
"""

from __future__ import annotations

import logging
import math
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from torch import nn

from synthesis_planner.chem.formula import try_parse
from synthesis_planner.data.nomad_process_schema import NOMADMethodFamily
from synthesis_planner.hardware import require_cuda
from synthesis_planner.models.features import SYMBOL_INDEX, n_features
from synthesis_planner.models.precursors.element_selector import ALLOWED_EXTRA, _source_elements
from synthesis_planner.models.process.process_predictor import (
    METHOD_FAMILIES,
    METHOD_TO_IDX,
    _target_physics_scalars,
)

log = logging.getLogger(__name__)

_HARDWARE_CHANNELS = {"subs_center", "substrate", "heater", "pyrometer", "thermocouple", "rheed"}
_CHANNEL_SUFFIX = re.compile(r"_(?:base|tip|current|nozzle|iongauge|valve|cell|shutter|source|port)+", re.I)
_PLASMA_RE = re.compile(r"\s*(?:plasma|remote\s*plasma|radical|vapor)\s*", re.I)

# Ordered longest-first so nested tokens like CpMe5, OiPr, NiPr2 expand accurately
_IUPAC_LIGANDS: tuple[tuple[str, str], ...] = (
    ("CpMe5", "C10H15"),
    ("Cp*", "C10H15"),
    ("CpMe", "C6H7"),
    ("OtBu", "OC4H9"),
    ("OiPr", "OC3H7"),
    ("OnPr", "OC3H7"),
    ("OBu", "OC4H9"),
    ("OEt", "OC2H5"),
    ("OMe", "OCH3"),
    ("NtBu", "NC4H9"),
    ("NiPr2", "NC6H14"),
    ("NEt2", "NC4H10"),
    ("NMe2", "NC2H6"),
    ("NMe", "NCH3"),
    ("NEt", "NC2H5"),
    ("acac", "C5H7O2"),
    ("hfac", "C5HF6O2"),
    ("tfac", "C5H4F3O2"),
    ("thd", "C11H19O2"),
    ("tmhd", "C11H19O2"),
    ("dmamb", "C6H14NO"),
    ("mmp", "C5H11O2"),
    ("fod", "C10H10F7O2"),
    ("cod", "C8H12"),
    ("tBu", "C4H9"),
    ("iPr", "C3H7"),
    ("nPr", "C3H7"),
    ("iBu", "C4H9"),
    ("Cp", "C5H5"),
    ("Et", "C2H5"),
    ("Me", "CH3"),
    ("Bu", "C4H9"),
    ("Ph", "C6H5"),
    ("Py", "C5H5N"),
)


@lru_cache(maxsize=50000)
def canonicalize_process_precursor(raw_precursor: str) -> str | None:
    """Strip hardware effusion port suffixes (e.g. `Sn_tip` -> `Sn`) while keeping chemical identity."""
    s = (raw_precursor or "").strip()
    if not s:
        return None
    low = s.lower()
    if any(tok in low for tok in _HARDWARE_CHANNELS):
        return None
    while True:
        new_s = _CHANNEL_SUFFIX.sub("", s)
        if new_s == s:
            break
        s = new_s
    s = s.strip(" _-/")
    return s or None


@lru_cache(maxsize=50000)
def parse_process_precursor_elements(raw_precursor: str) -> tuple[str, ...] | None:
    """Resolve elements of any bulk, PLD, MBE, or ALD precursor via IUPAC chemical parsing."""
    canon = canonicalize_process_precursor(raw_precursor)
    if not canon:
        return None
    s = _PLASMA_RE.sub("", canon).strip()
    if not s:
        return None

    # Expand IUPAC organometallic ligand abbreviations BEFORE element parsing so tokens like
    # "NiPr2" or "OiPr" are never misparsed as Ni+Pr or O+I+Pr by pymatgen.
    expanded = s
    for abbr, formula in _IUPAC_LIGANDS:
        expanded = re.sub(rf"(?:^|(?<=[(\[\dA-Za-z])){re.escape(abbr)}(?=[)\]\dA-Z]|$)", formula, expanded)
    expanded = expanded.replace("[", "(").replace("]", ")")
    if expanded != s:
        parsed2, _ = try_parse(expanded)
        if parsed2 is not None:
            return parsed2.elements

    parsed, _ = try_parse(s)
    if parsed is not None:
        return parsed.elements
    return None


class ProcessPrecursorSelectorNet(nn.Module):
    """Neural precursor selector + co-reactant predictor conditioned on (target, method_family, T, P)."""

    def __init__(
        self,
        in_dim: int,
        n_vocab: int,
        n_coreactant: int = 1,
        hidden: int = 512,
        method_dim: int = 32,
        element_dim: int = 64,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.method_emb = nn.Embedding(len(METHOD_FAMILIES), method_dim)
        cond_dim = 4  # [T_norm, has_T, logP_norm, has_P]
        self.enc = nn.Sequential(
            nn.Linear(in_dim + method_dim + cond_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.el_emb = nn.Embedding(len(SYMBOL_INDEX), element_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden + element_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_vocab),
        )
        self.co_head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, n_coreactant),
        )

    def encode_context(
        self,
        x_target: torch.Tensor,
        method_idx: torch.Tensor,
        cond_vec: torch.Tensor,
    ) -> torch.Tensor:
        m = self.method_emb(method_idx)
        return self.enc(torch.cat([x_target, m, cond_vec], dim=1))

    def forward(
        self,
        x_target: torch.Tensor,
        method_idx: torch.Tensor,
        cond_vec: torch.Tensor,
        el_idx: torch.Tensor,
    ) -> torch.Tensor:
        h = self.encode_context(x_target, method_idx, cond_vec)
        e = self.el_emb(el_idx)
        return self.head(torch.cat([h, e], dim=1))


@dataclass
class ProcessPrecursorCandidate:
    precursors: tuple[str, ...]
    log_prob: float
    method_family: str
    raw_log_prob: float | None = None
    n_components: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "precursors": list(self.precursors),
            "log_prob": round(self.log_prob, 4),
            "raw_log_prob": round(self.raw_log_prob if self.raw_log_prob is not None else self.log_prob, 4),
            "n_components": self.n_components or len(self.precursors),
            "method_family": self.method_family,
        }


class ProcessPrecursorSelector:
    """Stage 2 inference & beam-search wrapper conditioned on Stage 1 process state."""

    def __init__(
        self,
        vocab: list[str],
        vocab_elements: list[tuple[str, ...]],
        feat_mean: np.ndarray,
        feat_std: np.ndarray,
        cond_stats: dict[str, float],
        coreactant_vocab: list[str] | None = None,
        coreactant_elements: list[tuple[str, ...]] | None = None,
        state_dict: dict[str, Any] | None = None,
        hidden: int = 512,
        method_agnostic: bool = False,
    ):
        self.vocab = vocab
        self.index = {p: i for i, p in enumerate(vocab)}
        self.vocab_elements = [set(es) for es in vocab_elements]
        self.coreactant_vocab = coreactant_vocab or ["__none__"]
        self.coreactant_elements = [set(es) for es in (coreactant_elements or [()])]
        self.feat_mean = feat_mean.astype(np.float32)
        self.feat_std = feat_std.astype(np.float32)
        self.cond_stats = cond_stats
        self.method_agnostic = method_agnostic
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        in_dim = n_features() + 6
        self.net = ProcessPrecursorSelectorNet(
            in_dim=in_dim,
            n_vocab=len(vocab),
            n_coreactant=len(self.coreactant_vocab),
            hidden=hidden,
        ).to(self.device)
        if state_dict is not None:
            self.net.load_state_dict(state_dict, strict=False)
        self.net.eval()

        ve = np.zeros((len(vocab), len(SYMBOL_INDEX)), dtype=np.float32)
        for i, els in enumerate(self.vocab_elements):
            for el in els:
                if el in SYMBOL_INDEX:
                    ve[i, SYMBOL_INDEX[el]] = 1.0
        self.vocab_el = torch.tensor(ve, device=self.device)
        fw = torch.zeros(len(SYMBOL_INDEX), device=self.device)
        for el in ALLOWED_EXTRA:
            if el in SYMBOL_INDEX:
                fw[SYMBOL_INDEX[el]] = 1.0
        self.framework_vec = fw

    def _encode_inputs(
        self,
        targets: list[str],
        methods: list[str],
        temps_C: list[float | None],
        pressures_mtorr: list[float | None],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        xs = []
        for t in targets:
            v = _target_physics_scalars(t)
            if v is None:
                v = np.zeros(n_features() + 6, dtype=np.float32)
            xs.append(v)
        X = np.stack(xs)
        X = np.nan_to_num((X - self.feat_mean) / self.feat_std, nan=0.0)
        xt = torch.tensor(X, dtype=torch.float32, device=self.device)

        m_ids = [0 if self.method_agnostic else METHOD_TO_IDX.get(m, 0) for m in methods]
        mt = torch.tensor(m_ids, dtype=torch.long, device=self.device)

        t_mu = self.cond_stats["T_mean"]
        t_sd = self.cond_stats["T_std"]
        p_mu = self.cond_stats["logP_mean"]
        p_sd = self.cond_stats["logP_std"]
        c_arr = np.zeros((len(targets), 4), dtype=np.float32)
        if not self.method_agnostic:
            for i, (tc, pm) in enumerate(zip(temps_C, pressures_mtorr)):
                if tc is not None and np.isfinite(tc):
                    c_arr[i, 0] = (float(tc) - t_mu) / t_sd
                    c_arr[i, 1] = 1.0
                if pm is not None and np.isfinite(pm) and float(pm) > 0:
                    c_arr[i, 2] = (math.log10(float(pm)) - p_mu) / p_sd
                    c_arr[i, 3] = 1.0
        ct = torch.tensor(c_arr, dtype=torch.float32, device=self.device)
        return xt, mt, ct

    @staticmethod
    def _match_keys(raw_name: str) -> set[str]:
        s = str(raw_name or "").strip()
        if not s:
            return set()
        keys = {s, s.lower()}
        cp = canonicalize_process_precursor(s)
        if cp:
            keys.update({cp, cp.lower()})
        parsed, _ = try_parse(cp or s)
        if parsed is not None:
            keys.update({parsed.reduced, parsed.reduced.lower()})
        return keys

    @torch.no_grad()
    def predict_sets(
        self,
        target: str,
        method_family: str,
        T_C: float | None = None,
        pressure_mtorr: float | None = None,
        k: int = 5,
        beam_width: int = 32,
        per_element_top: int = 12,
        excluded_precursors: Iterable[str] | None = None,
        available_precursors: Iterable[str] | None = None,
        atmosphere_kind: str | None = None,
        max_temp_C: float | None = None,
        length_normalize: bool = True,
    ) -> list[ProcessPrecursorCandidate]:
        parsed, _ = try_parse(target)
        if parsed is None:
            return []
        t_els = set(parsed.elements)
        src_els = _source_elements(t_els)
        allowed_els = t_els | ALLOWED_EXTRA

        excl_keys: set[str] = set()
        for p in (excluded_precursors or ()):
            excl_keys.update(self._match_keys(str(p)))

        avail_raw = [str(p).strip() for p in available_precursors if str(p).strip()] if available_precursors is not None else None
        avail_keys: set[str] = set()
        if avail_raw is not None:
            for p in avail_raw:
                avail_keys.update(self._match_keys(p))

        vocab_compatible: list[bool] = []
        oov_inventory: list[tuple[str, set[str]]] = []
        matched_avail_keys: set[str] = set()
        for v_p, els in zip(self.vocab, self.vocab_elements):
            ok = els <= allowed_els
            v_keys = self._match_keys(v_p)
            if ok and excl_keys and (v_keys & excl_keys):
                ok = False
            if ok and avail_raw is not None:
                in_inv = bool(v_keys & avail_keys)
                ok = in_inv
                if in_inv:
                    matched_avail_keys.update(v_keys & avail_keys)
            elif ok and method_family != NOMADMethodFamily.BULK_SOLID_STATE.value:
                # T01: Enforce method-specific source compatibility in Stage 2 generation
                from synthesis_planner.physics.operating_domain import classify_method_precursor_compatibility

                sc = classify_method_precursor_compatibility(
                    [v_p], method_family, atmosphere_kind=atmosphere_kind or "vacuum", pressure_mtorr=pressure_mtorr
                )
                # For ALD individual token check, only reject decomposing salts; non-volatile solid check applies to full candidate set
                if any(
                    r.startswith("INCOMPATIBLE_DECOMPOSING_SALT")
                    or r.startswith("INCOMPATIBLE_VOLATILE_MO_FOR_SOLID_TARGET_PVD")
                    or r.startswith("INCOMPATIBLE_UNPASSIVATED_METAL_HIGH_PO2_PLD")
                    for r in sc["rejection_reasons"]
                ):
                    ok = False
            vocab_compatible.append(ok)

        # Include chemically compatible user-inventory precursors absent from frozen vocab
        if avail_raw is not None:
            seen_inv: set[str] = set()
            for inv_p in avail_raw:
                inv_k = self._match_keys(inv_p)
                if (inv_k & excl_keys) or (inv_k & matched_avail_keys) or inv_p in seen_inv:
                    continue
                seen_inv.add(inv_p)
                els_inv = parse_process_precursor_elements(inv_p)
                if els_inv is not None and set(els_inv) <= allowed_els:
                    oov_inventory.append((inv_p, set(els_inv)))

        compat = torch.tensor(vocab_compatible, dtype=torch.bool, device=self.device)
        xt, mt, ct = self._encode_inputs([target], [method_family], [T_C], [pressure_mtorr])

        # Soft thermal ceiling bias in Stage 2 logits when low T_max precludes high-T carbonates
        carbonate_pen = None
        if max_temp_C is not None and float(max_temp_C) < 650.0 and method_family == "bulk_solid_state":
            carbonate_pen = torch.tensor(
                [-1.2 if ("CO3" in v_p or "C2O4" in v_p) else 0.0 for v_p in self.vocab],
                dtype=torch.float32,
                device=self.device,
            )

        def _rank_key(raw_sc: float, n_dec: int) -> float:
            return (raw_sc / max(n_dec, 1)) if length_normalize else raw_sc

        # Constrained beam search over source elements: (raw_sum_lp, n_decisions, chosen_set)
        beams: list[tuple[float, int, frozenset[str]]] = [(0.0, 0, frozenset())]
        vocab_el_lookup = {p: els for p, els in zip(self.vocab, self.vocab_elements)}
        for inv_p, inv_els in oov_inventory:
            vocab_el_lookup[inv_p] = inv_els

        for el in src_els:
            if el not in SYMBOL_INDEX:
                return []
            el_idx = torch.tensor([SYMBOL_INDEX[el]], dtype=torch.long, device=self.device)
            logits = self.net(xt, mt, ct, el_idx)[0]
            if carbonate_pen is not None:
                logits = logits + carbonate_pen
            mask = compat & self.vocab_el[:, SYMBOL_INDEX[el]].bool()

            cands: list[tuple[str, float]] = []
            if mask.any():
                masked_logits = logits.masked_fill(~mask, -1e9)
                log_probs = torch.log_softmax(masked_logits, dim=0)
                top_vals, top_idxs = torch.topk(log_probs, min(per_element_top, int(mask.sum().item())))
                cands.extend(
                    (self.vocab[int(idx)], float(val))
                    for val, idx in zip(top_vals.cpu(), top_idxs.cpu())
                    if float(val) > -1e4
                )
            for inv_p, inv_els in oov_inventory:
                if el in inv_els:
                    # Smooth prior floor below in-vocab neural matches so trained preferences stay primary
                    cands.append((inv_p, -2.5))
            if not cands:
                return []

            next_beams: list[tuple[float, int, frozenset[str]]] = []
            for raw_sc, n_dec, chosen in beams:
                if any(el in vocab_el_lookup.get(p, ()) for p in chosen):
                    next_beams.append((raw_sc, n_dec, chosen))
                    continue
                for p, lp in cands:
                    next_beams.append((raw_sc + lp, n_dec + 1, chosen | {p}))

            dedup: dict[frozenset[str], tuple[float, int]] = {}
            for raw_sc, n_dec, st in next_beams:
                cur = dedup.get(st)
                if cur is None or _rank_key(raw_sc, n_dec) > _rank_key(cur[0], cur[1]):
                    dedup[st] = (raw_sc, n_dec)
            beams = sorted(
                ((raw_sc, n_dec, st) for st, (raw_sc, n_dec) in dedup.items()),
                key=lambda x: -_rank_key(x[0], x[1]),
            )[:beam_width]

        # Predict data-learned framework co-reactant conditioned also on atmosphere & inventory constraints
        if len(self.coreactant_vocab) > 1 and beams:
            h = self.net.encode_context(xt, mt, ct)
            co_logits = self.net.co_head(h)[0].clone()
            atm_low = (atmosphere_kind or "").strip().lower()

            co_compat_list: list[bool] = []
            for i, (co_tok, els) in enumerate(zip(self.coreactant_vocab, self.coreactant_elements)):
                if i == 0:
                    co_compat_list.append(True)
                    continue
                base_ok = (len(els & t_els) > 0) and (els <= (t_els | {"H", "C"}))
                co_keys = self._match_keys(co_tok)
                if excl_keys and (co_keys & excl_keys):
                    base_ok = False
                if avail_raw is not None:
                    # Allow co-reactant if explicitly in inventory or if chamber/inventory omits co-reactant gas tokens
                    has_any_co_in_inv = any(
                        self._match_keys(ctok) & avail_keys
                        for ctok in self.coreactant_vocab[1:]
                    )
                    if has_any_co_in_inv and not (co_keys & avail_keys):
                        base_ok = False
                # Atmosphere-guided co-reactant feasibility shaping inside beam search
                co_low = co_tok.lower()
                if "reduc" in atm_low or "h2" in atm_low or "forming" in atm_low:
                    if co_low in ("o3", "o2", "o2 plasma"):
                        co_logits[i] = co_logits[i] - 2.5
                    elif "h2" in co_low or "nh3" in co_low:
                        co_logits[i] = co_logits[i] + 1.0
                elif "oxid" in atm_low or "oxygen" in atm_low or "air" in atm_low:
                    if ("h2s" in co_low or "s plasma" in co_low) and ("S" not in t_els):
                        base_ok = False
                    if ("nh3" in co_low or "n plasma" in co_low) and ("N" not in t_els):
                        co_logits[i] = co_logits[i] - 2.0
                elif "vac" in atm_low or "inert" in atm_low or "ar" in atm_low:
                    if co_low in ("o2", "o3", "air"):
                        co_logits[i] = co_logits[i] - 1.5
                co_compat_list.append(base_ok)

            co_compat = torch.tensor(co_compat_list, dtype=torch.bool, device=self.device)
            co_lp = torch.log_softmax(co_logits.masked_fill(~co_compat, -1e9), dim=0)
            top_co_vals, top_co_idxs = torch.topk(co_lp, min(3, int(co_compat.sum().item())))
            expanded_beams: list[tuple[float, int, frozenset[str]]] = []
            for raw_sc, n_dec, st in beams[:max(k, 8)]:
                for cv, ci in zip(top_co_vals.cpu(), top_co_idxs.cpu()):
                    co_tok = self.coreactant_vocab[int(ci)]
                    lp_c = float(cv)
                    if lp_c < -5.0:
                        continue
                    if co_tok == "__none__":
                        expanded_beams.append((raw_sc + lp_c, n_dec, st))
                    else:
                        expanded_beams.append((raw_sc + lp_c, n_dec + 1, st | {co_tok}))
            dedup2: dict[frozenset[str], tuple[float, int]] = {}
            for raw_sc, n_dec, st in expanded_beams:
                cur = dedup2.get(st)
                if cur is None or _rank_key(raw_sc, n_dec) > _rank_key(cur[0], cur[1]):
                    dedup2[st] = (raw_sc, n_dec)
            beams = sorted(
                ((raw_sc, n_dec, st) for st, (raw_sc, n_dec) in dedup2.items()),
                key=lambda x: -_rank_key(x[0], x[1]),
            )[:beam_width]

        return [
            ProcessPrecursorCandidate(
                precursors=tuple(sorted(st)),
                log_prob=_rank_key(raw_sc, max(len(st), 1)),
                raw_log_prob=raw_sc,
                n_components=len(st),
                method_family=method_family,
            )
            for raw_sc, _n_dec, st in beams[:k]
        ]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "vocab": self.vocab,
                "vocab_elements": [sorted(list(es)) for es in self.vocab_elements],
                "coreactant_vocab": self.coreactant_vocab,
                "coreactant_elements": [sorted(list(es)) for es in self.coreactant_elements],
                "feat_mean": self.feat_mean,
                "feat_std": self.feat_std,
                "cond_stats": self.cond_stats,
                "method_agnostic": self.method_agnostic,
                "state_dict": self.net.state_dict(),
            },
            path,
        )

    @classmethod
    def load(cls, path: Path) -> "ProcessPrecursorSelector":
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        return cls(
            vocab=ckpt["vocab"],
            vocab_elements=[tuple(es) for es in ckpt["vocab_elements"]],
            feat_mean=ckpt["feat_mean"],
            feat_std=ckpt["feat_std"],
            cond_stats=ckpt["cond_stats"],
            coreactant_vocab=ckpt.get("coreactant_vocab", ["__none__"]),
            coreactant_elements=[tuple(es) for es in ckpt.get("coreactant_elements", [()])],
            state_dict=ckpt["state_dict"],
            method_agnostic=ckpt.get("method_agnostic", False),
        )


def train_process_precursor_selector(
    records: list[dict[str, Any]],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    epochs: int = 30,
    batch_size: int = 512,
    lr: float = 1e-3,
    seed: int = 42,
    method_agnostic: bool = False,
) -> tuple[ProcessPrecursorSelector, dict[str, Any]]:
    """Train ProcessPrecursorSelectorNet on multi-process dataset."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = require_cuda()

    prec_counts: Counter[str] = Counter()
    thin_film_precs: set[str] = set()
    co_counts: Counter[str] = Counter()
    parsed_cache: dict[str, tuple[str, ...] | None] = {}

    for idx in train_idx:
        r = records[int(idx)]
        mf = r["method_family"]
        for raw_p in r.get("precursor_names", []):
            p_str = canonicalize_process_precursor(str(raw_p))
            if not p_str:
                continue
            if p_str not in parsed_cache:
                parsed_cache[p_str] = parse_process_precursor_elements(p_str)
            els = parsed_cache[p_str]
            if els is not None:
                prec_counts[p_str] += 1
                if mf != "bulk_solid_state":
                    thin_film_precs.add(p_str)
                if set(els) <= ALLOWED_EXTRA and mf in ("atomic_layer_deposition", "molecular_beam_epitaxy"):
                    co_counts[p_str] += 1

    vocab = sorted([p for p, c in prec_counts.items() if c >= 2 or p in thin_film_precs])
    v_idx = {p: i for i, p in enumerate(vocab)}
    vocab_els = [parsed_cache[p] for p in vocab]
    coreactant_vocab = ["__none__"] + sorted([c for c, cnt in co_counts.items() if cnt >= 1])
    co_idx_map = {c: i for i, c in enumerate(coreactant_vocab)}
    coreactant_els = [()] + [parsed_cache[c] for c in coreactant_vocab[1:]]
    log.info(
        "ProcessPrecursorSelector vocab=%d (%d thin-film), coreactant_vocab=%d",
        len(vocab), len(thin_film_precs & set(v_idx)), len(coreactant_vocab),
    )

    def _extract_examples(indices: np.ndarray):
        xs, ms, cs, t_els_mat, el_ids, y_ids, co_ids = [], [], [], [], [], [], []
        for idx in indices:
            r = records[int(idx)]
            target = r["target_material"]
            mf = r["method_family"]
            if mf not in METHOD_TO_IDX:
                continue
            parsed_t, _ = try_parse(target)
            if parsed_t is None:
                continue
            vec = _target_physics_scalars(target)
            if vec is None:
                continue
            t_set = set(parsed_t.elements)
            allowed = t_set | ALLOWED_EXTRA
            precs_dedup = list(dict.fromkeys(
                cp for raw_p in r.get("precursor_names", [])
                if (cp := canonicalize_process_precursor(str(raw_p))) and cp in v_idx
            ))
            if not precs_dedup:
                continue
            if any(not (set(parsed_cache.get(p) or ()) <= allowed) for p in precs_dedup):
                continue

            # Identify optional framework co-reactant label for this record
            co_label = 0
            for p in precs_dedup:
                if p in co_idx_map:
                    co_label = co_idx_map[p]
                    break

            t_vec = np.zeros(len(SYMBOL_INDEX), dtype=np.float32)
            for e in t_set:
                if e in SYMBOL_INDEX:
                    t_vec[SYMBOL_INDEX[e]] = 1.0

            tc = r.get("primary_temperature_C")
            pm = r.get("growth_pressure_mtorr")
            tc_val = float(tc) if (tc is not None and np.isfinite(tc)) else np.nan
            lp_val = math.log10(float(pm)) if (pm is not None and np.isfinite(pm) and float(pm) > 0) else np.nan

            for e in _source_elements(t_set):
                if e not in SYMBOL_INDEX:
                    continue
                matches = [p for p in precs_dedup if e in (parsed_cache.get(p) or ())]
                if len(matches) != 1:
                    continue
                xs.append(vec)
                ms.append(0 if method_agnostic else METHOD_TO_IDX[mf])
                cs.append([tc_val, lp_val])
                t_els_mat.append(t_vec)
                el_ids.append(SYMBOL_INDEX[e])
                y_ids.append(v_idx[matches[0]])
                co_ids.append(co_label)

        if not xs:
            return (
                np.zeros((0, n_features() + 6), dtype=np.float32),
                np.zeros(0, dtype=np.int64),
                np.zeros((0, 2), dtype=np.float32),
                np.zeros((0, len(SYMBOL_INDEX)), dtype=np.float32),
                np.zeros(0, dtype=np.int64),
                np.zeros(0, dtype=np.int64),
                np.zeros(0, dtype=np.int64),
            )
        return (
            np.stack(xs),
            np.array(ms, dtype=np.int64),
            np.array(cs, dtype=np.float32),
            np.stack(t_els_mat),
            np.array(el_ids, dtype=np.int64),
            np.array(y_ids, dtype=np.int64),
            np.array(co_ids, dtype=np.int64),
        )

    X_tr, m_tr, c_tr_raw, tel_tr, el_tr, y_tr, co_tr = _extract_examples(train_idx)
    X_va, m_va, c_va_raw, tel_va, el_va, y_va, co_va = _extract_examples(val_idx)

    with np.errstate(invalid="ignore"):
        feat_mean = np.nanmean(X_tr, axis=0)
        feat_std = np.nanstd(X_tr, axis=0)
    feat_mean = np.where(np.isfinite(feat_mean), feat_mean, 0.0).astype(np.float32)
    feat_std = np.where(np.isfinite(feat_std) & (feat_std > 1e-6), feat_std, 1.0).astype(np.float32)

    t_valid = c_tr_raw[:, 0][np.isfinite(c_tr_raw[:, 0])]
    p_valid = c_tr_raw[:, 1][np.isfinite(c_tr_raw[:, 1])]
    cond_stats = {
        "T_mean": float(t_valid.mean()) if len(t_valid) else 900.0,
        "T_std": float(t_valid.std()) if (len(t_valid) and t_valid.std() > 1e-3) else 300.0,
        "logP_mean": float(p_valid.mean()) if len(p_valid) else 1.0,
        "logP_std": float(p_valid.std()) if (len(p_valid) and p_valid.std() > 1e-3) else 2.0,
    }

    def _norm_cond(c_raw: np.ndarray) -> np.ndarray:
        out = np.zeros((len(c_raw), 4), dtype=np.float32)
        if method_agnostic:
            return out
        mt = np.isfinite(c_raw[:, 0])
        mp = np.isfinite(c_raw[:, 1])
        out[mt, 0] = (c_raw[mt, 0] - cond_stats["T_mean"]) / cond_stats["T_std"]
        out[mt, 1] = 1.0
        out[mp, 2] = (c_raw[mp, 1] - cond_stats["logP_mean"]) / cond_stats["logP_std"]
        out[mp, 3] = 1.0
        return out

    X_tr_n = np.nan_to_num((X_tr - feat_mean) / feat_std, nan=0.0)
    X_va_n = np.nan_to_num((X_va - feat_mean) / feat_std, nan=0.0)
    c_tr_n = _norm_cond(c_tr_raw)
    c_va_n = _norm_cond(c_va_raw)

    ve = np.zeros((len(vocab), len(SYMBOL_INDEX)), dtype=np.float32)
    for i, els in enumerate(vocab_els):
        for el in els:
            if el in SYMBOL_INDEX:
                ve[i, SYMBOL_INDEX[el]] = 1.0
    vocab_el_t = torch.tensor(ve, device=device)
    fw_t = torch.zeros(len(SYMBOL_INDEX), device=device)
    for el in ALLOWED_EXTRA:
        if el in SYMBOL_INDEX:
            fw_t[SYMBOL_INDEX[el]] = 1.0

    def _batch_mask(tel: torch.Tensor, el_i: torch.Tensor) -> torch.Tensor:
        forbidden = 1.0 - torch.clamp(tel + fw_t, max=1.0)
        ok = (forbidden @ vocab_el_t.T) == 0
        return ok & vocab_el_t.T[el_i].bool()

    m_counts = np.bincount(m_tr, minlength=len(METHOD_FAMILIES)).astype(np.float32)
    sample_weights = np.ones(len(m_tr), dtype=np.float32)
    if not method_agnostic:
        cls_w = np.where(m_counts > 0, (m_counts.max() / np.maximum(m_counts, 1.0)) ** 0.78, 1.0)
        cls_w = cls_w / cls_w.mean()
        sample_weights = cls_w[m_tr]

    net = ProcessPrecursorSelectorNet(in_dim=X_tr_n.shape[1], n_vocab=len(vocab), n_coreactant=len(coreactant_vocab)).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    ce = nn.CrossEntropyLoss(reduction="none")

    best_val_acc = -1.0
    best_state = None
    for ep in range(1, epochs + 1):
        net.train()
        perm = np.random.permutation(len(X_tr_n))
        for start in range(0, len(perm), batch_size):
            b = perm[start : start + batch_size]
            xb = torch.tensor(X_tr_n[b], dtype=torch.float32, device=device)
            mb = torch.tensor(m_tr[b], dtype=torch.long, device=device)
            cb = torch.tensor(c_tr_n[b], dtype=torch.float32, device=device)
            if not method_agnostic:
                drop_c = (torch.rand(len(b), 1, device=device) < 0.35).float()
                cb = cb * (1.0 - drop_c)
            telb = torch.tensor(tel_tr[b], dtype=torch.float32, device=device)
            elb = torch.tensor(el_tr[b], dtype=torch.long, device=device)
            yb = torch.tensor(y_tr[b], dtype=torch.long, device=device)
            cob = torch.tensor(co_tr[b], dtype=torch.long, device=device)
            wb = torch.tensor(sample_weights[b], dtype=torch.float32, device=device)

            h = net.encode_context(xb, mb, cb)
            logits = net.head(torch.cat([h, net.el_emb(elb)], dim=1))
            co_logits = net.co_head(h)
            mask = _batch_mask(telb, elb)
            logits = logits.masked_fill(~mask, -1e4)
            loss_p = (ce(logits, yb) * wb).mean()
            loss_co = (ce(co_logits, cob) * wb).mean()
            loss = loss_p + 0.5 * loss_co
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        sched.step()

        if ep in (1, epochs // 2, epochs) or ep >= epochs - 3:
            net.eval()
            with torch.no_grad():
                correct = 0
                total = 0
                for start in range(0, len(X_va_n), 2048):
                    xv = torch.tensor(X_va_n[start : start + 2048], dtype=torch.float32, device=device)
                    mv = torch.tensor(m_va[start : start + 2048], dtype=torch.long, device=device)
                    cv = torch.tensor(c_va_n[start : start + 2048], dtype=torch.float32, device=device)
                    telv = torch.tensor(tel_va[start : start + 2048], dtype=torch.float32, device=device)
                    elv = torch.tensor(el_va[start : start + 2048], dtype=torch.long, device=device)
                    yv = torch.tensor(y_va[start : start + 2048], dtype=torch.long, device=device)
                    lv = net(xv, mv, cv, elv).masked_fill(~_batch_mask(telv, elv), -1e9)
                    correct += int((lv.argmax(dim=1) == yv).sum().item())
                    total += len(yv)
                acc = correct / max(total, 1)
                if acc > best_val_acc:
                    best_val_acc = acc
                    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                log.info("Precursor Selector (%s) Ep %2d/%d: val_el_acc=%.4f", "agnostic" if method_agnostic else "process_cond", ep, epochs, acc)

    selector = ProcessPrecursorSelector(
        vocab=vocab,
        vocab_elements=vocab_els,
        feat_mean=feat_mean,
        feat_std=feat_std,
        cond_stats=cond_stats,
        coreactant_vocab=coreactant_vocab,
        coreactant_elements=coreactant_els,
        state_dict=best_state or net.state_dict(),
        method_agnostic=method_agnostic,
    )
    return selector, {"best_val_element_acc": round(best_val_acc, 4), "n_train_examples": int(len(X_tr_n)), "n_val_examples": int(len(X_va_n)), "vocab_size": len(vocab), "coreactant_vocab_size": len(coreactant_vocab)}
