"""Data-Driven & Physics-Conditioned Process-First Predictor.

Predicts synthesis method family (`NOMADMethodFamily`), processing operation sequence,
atmosphere regime, and continuous temperature / pressure / duration setpoints BEFORE
precursor generation — eliminating hardcoded element/method heuristics.

Trained strictly on the unified NOMAD corpus (`nomad_unified_processes.parquet`) enriched
with experimental operation histories (`records.parquet`: `op_sequence`, `first_heating_T_C`).
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
from pymatgen.core import Element
from torch import nn

from synthesis_planner.chem.formula import try_parse
from synthesis_planner.data.nomad_process_schema import NOMADMethodFamily
from synthesis_planner.hardware import require_cuda
from synthesis_planner.models.features import PROPS, _prop, composition_features, n_features
from synthesis_planner.paths import CHECKPOINT_DIR
from synthesis_planner.physics.thermodynamics.solution_thermo import compute_configurational_entropy

log = logging.getLogger(__name__)

METHOD_FAMILIES: tuple[str, ...] = (
    NOMADMethodFamily.BULK_SOLID_STATE.value,
    NOMADMethodFamily.SPUTTER_DEPOSITION.value,
    NOMADMethodFamily.PULSED_LASER_DEPOSITION.value,
    NOMADMethodFamily.ATOMIC_LAYER_DEPOSITION.value,
    NOMADMethodFamily.MOLECULAR_BEAM_EPITAXY.value,
    NOMADMethodFamily.PHYSICAL_VAPOR_DEPOSITION_OTHER.value,
)
METHOD_TO_IDX = {m: i for i, m in enumerate(METHOD_FAMILIES)}

ATMOSPHERE_CLASSES: tuple[str, ...] = ("air", "oxygen", "inert", "vacuum", "reducing")
ATM_TO_IDX = {a: i for i, a in enumerate(ATMOSPHERE_CLASSES)}

PROTOCOL_OP_NAMES: tuple[str, ...] = (
    "pre_calcination",     # >= 2 heating ops (calcination/annealing stage)
    "mechanical_mixing",   # Mixing / LiquidGrinding
    "solution_mixing",     # SolutionMixing / Drying
    "shaping_pellet",      # Shaping / pressing
    "purification",        # Purification / washing
    "cooling_stage",       # Explicit controlled cooling
)

PRODUCT_FORMS: tuple[str, ...] = ("unknown", "bulk_powder", "thin_film")
FORM_TO_IDX = {f: i for i, f in enumerate(PRODUCT_FORMS)}

# 135 composition dims + 6 physical/thermodynamic scalars + 3 desired_form one-hot + 2 constraints
N_PROCESS_EXTRA_FEATURES = 11
N_PROCESS_INPUT_DIMS = n_features() + N_PROCESS_EXTRA_FEATURES


def normalize_atmosphere_label(raw_atm: str | None, method_family: str) -> int:
    """Map raw atmosphere label to clean target class index, or -1 if unspecified."""
    s = (raw_atm or "").strip().lower()
    if not s or s in ("unspecified", "mixed", "other", "none", "nan"):
        if method_family in (
            NOMADMethodFamily.MOLECULAR_BEAM_EPITAXY.value,
            NOMADMethodFamily.PULSED_LASER_DEPOSITION.value,
            NOMADMethodFamily.SPUTTER_DEPOSITION.value,
            NOMADMethodFamily.ATOMIC_LAYER_DEPOSITION.value,
            NOMADMethodFamily.PHYSICAL_VAPOR_DEPOSITION_OTHER.value,
        ):
            return ATM_TO_IDX["vacuum"]
        return -1
    if "air" in s:
        return ATM_TO_IDX["air"]
    if "oxygen" in s or "o2" in s or "o3" in s or "oxidiz" in s:
        return ATM_TO_IDX["oxygen"]
    if "inert" in s or "argon" in s or "nitrogen" in s or "n2" in s or "ar" in s or "co2" in s:
        return ATM_TO_IDX["inert"]
    if "vac" in s or "uhv" in s or "ald_" in s:
        return ATM_TO_IDX["vacuum"]
    if "reduc" in s or "h2" in s or "forming" in s or "nh3" in s:
        return ATM_TO_IDX["reducing"]
    return -1


@lru_cache(maxsize=100000)
def _target_physics_scalars(formula: str) -> np.ndarray | None:
    """Compute continuous physical scalars directly from formula + periodic table (zero rules)."""
    parsed, _ = try_parse(formula)
    if parsed is None:
        return None
    try:
        comp_vec = composition_features(formula)
    except Exception:
        return None

    comp = parsed.composition
    s_conf = compute_configurational_entropy(comp) / 8.314462618  # dimensionless S_conf / R

    # Elemental melting temperatures (K) weighted by atomic fraction
    el_amt = comp.fractional_composition.get_el_amt_dict()
    tms, ws, xs = [], [], []
    for sym, frac in el_amt.items():
        try:
            el = Element(sym)
            tm = float(el.melting_point) if el.melting_point is not None else np.nan
        except Exception:
            tm = np.nan
        x_val = _prop(sym, "X")
        if np.isfinite(tm):
            tms.append(tm / 1000.0)
            ws.append(frac)
        if np.isfinite(x_val):
            xs.append(x_val)

    if tms:
        w_arr = np.array(ws) / sum(ws)
        tm_mean = float(w_arr @ np.array(tms))
        tm_min = float(min(tms))
        tm_max = float(max(tms))
    else:
        tm_mean, tm_min, tm_max = np.nan, np.nan, np.nan

    x_span = float(max(xs) - min(xs)) if len(xs) >= 2 else 0.0
    # Ratio of non-metal/anion fraction to total atoms (continuous covalent/ionic polarity proxy)
    anion_frac = sum(frac for sym, frac in el_amt.items() if sym in {"O", "S", "Se", "Te", "F", "Cl", "Br", "I", "N", "C", "H", "P"})

    phys = np.array([s_conf, tm_mean, tm_min, tm_max, x_span, anion_frac], dtype=np.float32)
    return np.concatenate([comp_vec, phys]).astype(np.float32)


def build_process_features(
    formula: str,
    desired_product_form: str = "unknown",
    max_temp_C: float | None = None,
) -> np.ndarray | None:
    """Build full 146-dim continuous + constraint feature vector for a target formula."""
    base = _target_physics_scalars(formula)
    if base is None:
        return None
    form_key = desired_product_form if desired_product_form in FORM_TO_IDX else "unknown"
    form_oh = np.zeros(len(PRODUCT_FORMS), dtype=np.float32)
    form_oh[FORM_TO_IDX[form_key]] = 1.0
    t_lim = float(max_temp_C) / 1000.0 if max_temp_C is not None else 0.0
    has_t_lim = 1.0 if max_temp_C is not None else 0.0
    ctx = np.concatenate([form_oh, np.array([t_lim, has_t_lim], dtype=np.float32)])
    return np.concatenate([base, ctx]).astype(np.float32)


class ProcessProtocolNet(nn.Module):
    """Multi-task network predicting process family, operations, atmosphere, and conditions."""

    def __init__(self, in_dim: int = N_PROCESS_INPUT_DIMS, hidden: int = 384, dropout: float = 0.2):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
        )
        h2 = hidden // 2
        self.method_head = nn.Linear(h2, len(METHOD_FAMILIES))
        self.atm_head = nn.Linear(h2, len(ATMOSPHERE_CLASSES))
        self.ops_head = nn.Linear(h2, len(PROTOCOL_OP_NAMES))
        # Regressors: [primary_T_C, pre_heat_T_C, log10_dur_min, log10_P_mtorr, gpc_A]
        self.cond_head = nn.Linear(h2, 5)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        z = self.backbone(x)
        return {
            "method_logits": self.method_head(z),
            "atm_logits": self.atm_head(z),
            "ops_logits": self.ops_head(z),
            "cond_pred": self.cond_head(z),
        }


@dataclass
class ProcessPrediction:
    target: str
    method_family: str
    method_probabilities: dict[str, float]
    atmosphere_kind: str
    atmosphere_probabilities: dict[str, float]
    operation_probabilities: dict[str, float]
    predicted_steps: list[str]
    primary_temperature_C: float
    pre_heating_temperature_C: float | None
    primary_duration_min: float
    growth_pressure_mtorr: float | None
    growth_per_cycle_A: float | None
    raw_neural_method_family: str | None = None
    method_conditioned: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "method_family": self.method_family,
            "raw_neural_method_family": self.raw_neural_method_family or self.method_family,
            "method_conditioned": self.method_conditioned,
            "method_probabilities": {k: round(v, 4) for k, v in self.method_probabilities.items()},
            "atmosphere_kind": self.atmosphere_kind,
            "atmosphere_probabilities": {k: round(v, 4) for k, v in self.atmosphere_probabilities.items()},
            "operation_probabilities": {k: round(v, 4) for k, v in self.operation_probabilities.items()},
            "predicted_steps": self.predicted_steps,
            "primary_temperature_C": round(self.primary_temperature_C, 1),
            "pre_heating_temperature_C": round(self.pre_heating_temperature_C, 1) if self.pre_heating_temperature_C is not None else None,
            "primary_duration_min": round(self.primary_duration_min, 1),
            "growth_pressure_mtorr": round(self.growth_pressure_mtorr, 4) if self.growth_pressure_mtorr is not None else None,
            "growth_per_cycle_A": round(self.growth_per_cycle_A, 3) if self.growth_per_cycle_A is not None else None,
        }


# Calibrated from train_idx empirical method medians & physical operating envelopes
_METHOD_CONDITION_PRIORS: dict[str, dict[str, Any]] = {
    NOMADMethodFamily.BULK_SOLID_STATE.value: {"T_med": 1050.0, "P_def": None, "P_range": None, "atm_oxide": "air", "atm_nonox": "inert"},
    NOMADMethodFamily.PULSED_LASER_DEPOSITION.value: {"T_med": 800.0, "P_def": 50.0, "P_range": (1e-4, 1000.0), "atm_oxide": "oxygen", "atm_nonox": "vacuum"},
    NOMADMethodFamily.SPUTTER_DEPOSITION.value: {"T_med": 275.0, "P_def": 5.0, "P_range": (0.1, 200.0), "atm_oxide": "oxygen", "atm_nonox": "inert"},
    NOMADMethodFamily.ATOMIC_LAYER_DEPOSITION.value: {"T_med": 300.0, "P_def": 1000.0, "P_range": (10.0, 1e4), "atm_oxide": "vacuum", "atm_nonox": "vacuum"},
    NOMADMethodFamily.MOLECULAR_BEAM_EPITAXY.value: {"T_med": 650.0, "P_def": 1e-4, "P_range": (1e-7, 1e-1), "atm_oxide": "oxygen", "atm_nonox": "vacuum"},
    NOMADMethodFamily.PHYSICAL_VAPOR_DEPOSITION_OTHER.value: {"T_med": 500.0, "P_def": 10.0, "P_range": (1e-4, 500.0), "atm_oxide": "vacuum", "atm_nonox": "vacuum"},
}


class ProcessProtocolPredictor:
    """Inference wrapper for ProcessProtocolNet."""

    def __init__(
        self,
        feat_mean: np.ndarray,
        feat_std: np.ndarray,
        cond_mean: np.ndarray,
        cond_std: np.ndarray,
        state_dict: dict[str, Any] | None = None,
        hidden: int = 384,
    ):
        self.feat_mean = feat_mean.astype(np.float32)
        self.feat_std = feat_std.astype(np.float32)
        self.cond_mean = cond_mean.astype(np.float32)
        self.cond_std = cond_std.astype(np.float32)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net = ProcessProtocolNet(in_dim=N_PROCESS_INPUT_DIMS, hidden=hidden).to(self.device)
        if state_dict is not None:
            self.net.load_state_dict(state_dict)
        self.net.eval()

    @torch.no_grad()
    def predict(
        self,
        target: str,
        desired_product_form: str = "unknown",
        max_temp_C: float | None = None,
        override_method_family: str | None = None,
        atmosphere_override: str | None = None,
        pressure_override_mtorr: float | None = None,
    ) -> ProcessPrediction:
        eff_form = desired_product_form
        if override_method_family is not None and desired_product_form == "unknown":
            eff_form = (
                "bulk_powder"
                if override_method_family == NOMADMethodFamily.BULK_SOLID_STATE.value
                else "thin_film"
            )
        vec = build_process_features(target, desired_product_form=eff_form, max_temp_C=max_temp_C)
        if vec is None:
            raise ValueError(f"Cannot featurize target {target!r} for process prediction.")
        x_norm = np.nan_to_num((vec - self.feat_mean) / self.feat_std, nan=0.0)
        xt = torch.tensor(x_norm[None, :], dtype=torch.float32, device=self.device)
        out = self.net(xt)

        m_probs = torch.softmax(out["method_logits"][0], dim=0).cpu().numpy()
        a_probs = torch.softmax(out["atm_logits"][0], dim=0).cpu().numpy()
        o_probs = torch.sigmoid(out["ops_logits"][0]).cpu().numpy()
        c_raw = out["cond_pred"][0].cpu().numpy() * self.cond_std + self.cond_mean

        best_m_idx = int(np.argmax(m_probs))
        raw_best_m = METHOD_FAMILIES[best_m_idx]
        eff_m = override_method_family if (override_method_family in METHOD_TO_IDX) else raw_best_m
        method_conditioned = bool(override_method_family is not None and eff_m != raw_best_m)
        best_a = atmosphere_override or ATMOSPHERE_CLASSES[int(np.argmax(a_probs))]

        t_primary = float(np.clip(c_raw[0], 50.0, 2200.0))
        if method_conditioned:
            # Propagate overridden method into Stage 1 T/P/atmosphere preserving target-relative offset
            parsed_t, _ = try_parse(target)
            is_oxide = bool(parsed_t and ("O" in parsed_t.elements))
            raw_prior = _METHOD_CONDITION_PRIORS.get(raw_best_m, {})
            eff_prior = _METHOD_CONDITION_PRIORS.get(eff_m, {})
            t_raw_ref = float(raw_prior.get("T_med", t_primary))
            t_eff_ref = float(eff_prior.get("T_med", t_primary))
            t_primary = float(np.clip(t_eff_ref + 0.5 * (t_primary - t_raw_ref), 50.0, 2200.0))

            if atmosphere_override is None:
                if eff_m == NOMADMethodFamily.BULK_SOLID_STATE.value and best_a == "vacuum":
                    best_a = str(eff_prior.get("atm_oxide" if is_oxide else "atm_nonox", "air"))
                elif eff_m != NOMADMethodFamily.BULK_SOLID_STATE.value and best_a == "air":
                    best_a = str(eff_prior.get("atm_oxide" if is_oxide else "atm_nonox", "vacuum"))

        if max_temp_C is not None:
            t_primary = min(t_primary, float(max_temp_C))
        t_pre = float(np.clip(c_raw[1], 100.0, t_primary))
        dur_min = float(10.0 ** np.clip(c_raw[2], 0.0, 5.0))

        if eff_m == NOMADMethodFamily.BULK_SOLID_STATE.value:
            p_mtorr = None
        elif pressure_override_mtorr is not None:
            p_mtorr = float(pressure_override_mtorr)
        else:
            p_raw = float(10.0 ** np.clip(c_raw[3], -7.0, 6.0))
            eff_prior = _METHOD_CONDITION_PRIORS.get(eff_m, {})
            p_rng = eff_prior.get("P_range")
            # Enforce method-specific chamber pressure envelope unconditionally on neural predictions
            if p_rng is not None and (p_raw < float(p_rng[0]) or p_raw > float(p_rng[1])):
                p_mtorr = float(eff_prior["P_def"])
            else:
                p_mtorr = p_raw

        gpc = float(np.clip(c_raw[4], 0.05, 10.0)) if eff_m == NOMADMethodFamily.ATOMIC_LAYER_DEPOSITION.value else None

        op_prob_dict = {name: float(o_probs[i]) for i, name in enumerate(PROTOCOL_OP_NAMES)}
        steps: list[str] = []
        if eff_m == NOMADMethodFamily.BULK_SOLID_STATE.value:
            if op_prob_dict["mechanical_mixing"] >= 0.5:
                steps.append("mechanical_mixing")
            if op_prob_dict["solution_mixing"] >= 0.5:
                steps.append("solution_mixing_drying")
            if op_prob_dict["pre_calcination"] >= 0.5:
                steps.append("preliminary_calcination")
            if op_prob_dict["shaping_pellet"] >= 0.5:
                steps.append("pellet_shaping")
            steps.append("high_temperature_reaction")
            if op_prob_dict["cooling_stage"] >= 0.5:
                steps.append("controlled_cooling")
        else:
            steps.append(f"{eff_m}_chamber_prep")
            steps.append(f"{eff_m}_deposition")
            if op_prob_dict["pre_calcination"] >= 0.5:
                steps.append("post_deposition_anneal")

        return ProcessPrediction(
            target=target,
            method_family=eff_m,
            raw_neural_method_family=raw_best_m,
            method_conditioned=method_conditioned,
            method_probabilities={METHOD_FAMILIES[i]: float(m_probs[i]) for i in range(len(METHOD_FAMILIES))},
            atmosphere_kind=best_a,
            atmosphere_probabilities={ATMOSPHERE_CLASSES[i]: float(a_probs[i]) for i in range(len(ATMOSPHERE_CLASSES))},
            operation_probabilities=op_prob_dict,
            predicted_steps=steps,
            primary_temperature_C=t_primary,
            pre_heating_temperature_C=t_pre if op_prob_dict["pre_calcination"] >= 0.5 else None,
            primary_duration_min=dur_min,
            growth_pressure_mtorr=p_mtorr,
            growth_per_cycle_A=gpc,
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "feat_mean": self.feat_mean,
                "feat_std": self.feat_std,
                "cond_mean": self.cond_mean,
                "cond_std": self.cond_std,
                "state_dict": self.net.state_dict(),
            },
            path,
        )

    @classmethod
    def load(cls, path: Path) -> "ProcessProtocolPredictor":
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        return cls(
            feat_mean=ckpt["feat_mean"],
            feat_std=ckpt["feat_std"],
            cond_mean=ckpt["cond_mean"],
            cond_std=ckpt["cond_std"],
            state_dict=ckpt["state_dict"],
        )


def train_process_predictor(
    df_records: list[dict[str, Any]],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    epochs: int = 25,
    batch_size: int = 512,
    lr: float = 1e-3,
    seed: int = 42,
) -> tuple[ProcessProtocolPredictor, dict[str, Any]]:
    """Train ProcessProtocolNet with balanced method weighting & form-dropout."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = require_cuda()

    # Build raw numeric arrays cleanly
    N = len(df_records)
    X_base = np.zeros((N, n_features() + 6), dtype=np.float32)
    form_idx = np.zeros(N, dtype=np.int64)
    y_method = np.zeros(N, dtype=np.int64)
    y_atm = np.full(N, -1, dtype=np.int64)
    y_ops = np.zeros((N, len(PROTOCOL_OP_NAMES)), dtype=np.float32)
    y_ops_mask = np.zeros(N, dtype=np.float32)
    y_cond = np.zeros((N, 5), dtype=np.float32)
    y_cond_mask = np.zeros((N, 5), dtype=np.float32)

    valid_mask = np.zeros(N, dtype=bool)
    for i, r in enumerate(df_records):
        vec = _target_physics_scalars(r["target_material"])
        if vec is None:
            continue
        mf = r["method_family"]
        if mf not in METHOD_TO_IDX:
            continue
        valid_mask[i] = True
        X_base[i] = vec
        y_method[i] = METHOD_TO_IDX[mf]
        pf = r.get("product_form", "unknown")
        form_idx[i] = FORM_TO_IDX.get(pf, 0)
        y_atm[i] = normalize_atmosphere_label(r.get("atmosphere_kind"), mf)

        ops = r.get("ops_flags")
        if ops is not None:
            y_ops[i] = np.array(ops, dtype=np.float32)
            y_ops_mask[i] = 1.0

        t_c = r.get("primary_temperature_C")
        if t_c is not None and np.isfinite(t_c) and 0.0 <= float(t_c) <= 2500.0:
            y_cond[i, 0] = float(t_c)
            y_cond_mask[i, 0] = 1.0
        t_pre = r.get("pre_heating_temperature_C")
        if t_pre is not None and np.isfinite(t_pre) and 0.0 <= float(t_pre) <= 2500.0:
            y_cond[i, 1] = float(t_pre)
            y_cond_mask[i, 1] = 1.0
        dur = r.get("primary_duration_min")
        if dur is not None and np.isfinite(dur) and float(dur) > 0.0:
            y_cond[i, 2] = math.log10(float(dur))
            y_cond_mask[i, 2] = 1.0
        p_mtorr = r.get("growth_pressure_mtorr")
        if p_mtorr is not None and np.isfinite(p_mtorr) and float(p_mtorr) > 0.0:
            y_cond[i, 3] = math.log10(float(p_mtorr))
            y_cond_mask[i, 3] = 1.0
        gpc = r.get("growth_per_cycle_A")
        if gpc is not None and np.isfinite(gpc) and float(gpc) > 0.0:
            y_cond[i, 4] = float(gpc)
            y_cond_mask[i, 4] = 1.0

    train_idx = train_idx[valid_mask[train_idx]]
    val_idx = val_idx[valid_mask[val_idx]]

    # Construct full feature matrix (initially with true form, dropout applied during training batches)
    def _assemble_X(idxs: np.ndarray, force_unknown_form: bool = False) -> np.ndarray:
        M = len(idxs)
        ctx = np.zeros((M, 5), dtype=np.float32)
        if force_unknown_form:
            ctx[:, 0] = 1.0
        else:
            for k, row_i in enumerate(idxs):
                ctx[k, form_idx[row_i]] = 1.0
        return np.concatenate([X_base[idxs], ctx], axis=1)

    X_tr_raw = _assemble_X(train_idx, force_unknown_form=False)
    # Normalization statistics computed ONLY from training split
    with np.errstate(invalid="ignore"):
        feat_mean = np.nanmean(X_tr_raw, axis=0)
        feat_std = np.nanstd(X_tr_raw, axis=0)
    feat_mean = np.where(np.isfinite(feat_mean), feat_mean, 0.0).astype(np.float32)
    feat_std = np.where(np.isfinite(feat_std) & (feat_std > 1e-6), feat_std, 1.0).astype(np.float32)
    # Keep form one-hot unscaled? Standardizing works smoothly, or keep form dims clean: standardize all consistently with build_process_features!

    cond_mean = np.zeros(5, dtype=np.float32)
    cond_std = np.ones(5, dtype=np.float32)
    for j in range(5):
        m = y_cond_mask[train_idx, j] > 0.5
        if m.sum() >= 2:
            cond_mean[j] = float(y_cond[train_idx[m], j].mean())
            s = float(y_cond[train_idx[m], j].std())
            cond_std[j] = s if s > 1e-4 else 1.0

    # Balanced power-scaled class weights so minority thin-film methods (ALD, MBE, PLD) learn cleanly
    counts = np.bincount(y_method[train_idx], minlength=len(METHOD_FAMILIES)).astype(np.float32)
    m_weights = np.where(counts > 0, (counts.max() / np.maximum(counts, 1.0)) ** 0.78, 1.0)
    m_weights = m_weights / m_weights.mean()
    method_criterion = nn.CrossEntropyLoss(weight=torch.tensor(m_weights, device=device))
    atm_criterion = nn.CrossEntropyLoss(ignore_index=-1)
    bce_criterion = nn.BCEWithLogitsLoss(reduction="none")
    huber_criterion = nn.HuberLoss(reduction="none", delta=1.0)

    net = ProcessProtocolNet(in_dim=N_PROCESS_INPUT_DIMS, hidden=384).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    # Pre-normalize base arrays on CPU; dynamically drop form to "unknown" 50% of time
    X_base_norm = X_base.copy()
    base_d = X_base.shape[1]
    X_base_norm = np.nan_to_num((X_base_norm - feat_mean[:base_d]) / feat_std[:base_d], nan=0.0)
    y_cond_norm = (y_cond - cond_mean) / cond_std

    best_val_loss = 1e9
    best_state = None
    history = []

    for ep in range(1, epochs + 1):
        net.train()
        perm = np.random.permutation(train_idx)
        ep_loss = 0.0
        n_batches = 0
        for start in range(0, len(perm), batch_size):
            b_idx = perm[start : start + batch_size]
            # 50% of training samples drop desired_form -> "unknown" so blind composition->method generalizes!
            drop_mask = np.random.rand(len(b_idx)) < 0.5
            ctx_raw = np.zeros((len(b_idx), 5), dtype=np.float32)
            for k, r_i in enumerate(b_idx):
                f_k = 0 if drop_mask[k] else form_idx[r_i]
                ctx_raw[k, f_k] = 1.0
            ctx_norm = (ctx_raw - feat_mean[base_d:]) / feat_std[base_d:]
            xb = torch.tensor(np.concatenate([X_base_norm[b_idx], ctx_norm], axis=1), dtype=torch.float32, device=device)

            ym = torch.tensor(y_method[b_idx], dtype=torch.long, device=device)
            ya = torch.tensor(y_atm[b_idx], dtype=torch.long, device=device)
            yo = torch.tensor(y_ops[b_idx], dtype=torch.float32, device=device)
            yom = torch.tensor(y_ops_mask[b_idx], dtype=torch.float32, device=device).unsqueeze(1)
            yc = torch.tensor(y_cond_norm[b_idx], dtype=torch.float32, device=device)
            ycm = torch.tensor(y_cond_mask[b_idx], dtype=torch.float32, device=device)

            out = net(xb)
            loss_m = method_criterion(out["method_logits"], ym)
            loss_a = atm_criterion(out["atm_logits"], ya) if (ya >= 0).any() else torch.tensor(0.0, device=device)
            ops_el = bce_criterion(out["ops_logits"], yo) * yom
            loss_o = ops_el.sum() / yom.sum().clamp_min(1.0)
            cond_el = huber_criterion(out["cond_pred"], yc) * ycm
            loss_c = cond_el.sum() / ycm.sum().clamp_min(1.0)

            loss = loss_m + 0.5 * loss_a + 0.5 * loss_o + 0.8 * loss_c
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            ep_loss += float(loss.item())
            n_batches += 1
        sched.step()

        # Validation evaluation (evaluate both blind and form-conditioned method accuracy)
        net.eval()
        with torch.no_grad():
            ctx_val = np.zeros((len(val_idx), 5), dtype=np.float32)
            ctx_val[:, 0] = 1.0  # Blind composition-only evaluation!
            ctx_val_norm = (ctx_val - feat_mean[base_d:]) / feat_std[base_d:]
            xv = torch.tensor(np.concatenate([X_base_norm[val_idx], ctx_val_norm], axis=1), dtype=torch.float32, device=device)
            out_v = net(xv)
            ym_v = torch.tensor(y_method[val_idx], dtype=torch.long, device=device)
            val_loss = float(method_criterion(out_v["method_logits"], ym_v).item())
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

        if ep in (1, epochs // 2, epochs):
            preds_v = out_v["method_logits"].argmax(dim=1).cpu().numpy()
            acc_v = float((preds_v == y_method[val_idx]).mean()) if len(val_idx) else 0.0
            history.append({"epoch": ep, "train_loss": round(ep_loss / max(n_batches, 1), 4), "val_blind_method_loss": round(val_loss, 4), "val_blind_method_acc": round(acc_v, 4)})
            log.info("Epoch %2d/%d: train_loss=%.4f val_blind_method_loss=%.4f val_blind_method_acc=%.4f", ep, epochs, ep_loss / max(n_batches, 1), val_loss, acc_v)

    predictor = ProcessProtocolPredictor(
        feat_mean=feat_mean,
        feat_std=feat_std,
        cond_mean=cond_mean,
        cond_std=cond_std,
        state_dict=best_state or net.state_dict(),
    )
    return predictor, {"history": history, "best_val_method_loss": round(best_val_loss, 4), "n_train": int(len(train_idx)), "n_val": int(len(val_idx))}
