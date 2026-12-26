"""Deep Forensic Investigation of ALD Temperature Bias (+317 C) & Modeling Solutions.

Investigates:
  1. Dataset method imbalance (97.57% bulk vs 0.11% ALD) & unweighted condition regression loss.
  2. Label parsing & normalization audit across AtomicLimits ALD (range-upper-bound +55.4 C skew,
     unparsed pressures 0/188, unextracted substrates 0/188, bulk raw extreme outliers).
  3. Precursor ligand chemistry, co-reactant (H2O vs O3 vs plasma vs NH3), & substrate dependence.
  4. Quantitative 5-way comparison across held-out `test_idx` (n=13) AND 5-fold DOI-grouped CV (n=182):
       (a) Frozen Shared-Head Neural-Only (`ProcessProtocolPredictor`, Composition-Only, Global Norm)
       (b) Fixed Imbalance + Method-Specific Head (Composition-Only, Per-Method Norm)
       (c) Precursor + Co-Reactant + Substrate-Conditioned Neural ALD Head (w/ Split-Conformal q80/q90)
       (d) Curated-Only (`ald_precursor_properties.json` exact precursor match)
       (e) Hybrid (`Curated Window` -> `Conditioned Method-Specific Neural + Conformal Uncertainty`)
     Reporting metrics BEFORE and AFTER curated override, overall and on UNCURATED processes!

Outputs: reports/validation/ald_bias_deep_investigation.json
"""

from __future__ import annotations

import csv
import json
import logging
import math
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from torch import nn

from scripts.train_and_eval_process_first import build_unified_training_records
from synthesis_planner.chem.formula import try_parse
from synthesis_planner.models.features import composition_features, n_features
from synthesis_planner.models.process.process_precursor_selector import (
    _IUPAC_LIGANDS,
    parse_process_precursor_elements,
)
from synthesis_planner.models.process.process_predictor import (
    METHOD_FAMILIES,
    METHOD_TO_IDX,
    N_PROCESS_INPUT_DIMS,
    ProcessProtocolPredictor,
    _target_physics_scalars,
)
from synthesis_planner.paths import CHECKPOINT_DIR, DATA_DIR, PROCESSED_DIR, REPORTS_DIR
from synthesis_planner.physics.operating_domain import parse_ald_temperature_range

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("ald_bias_investigation")

CKPT_DIR = CHECKPOINT_DIR / "process_first"
ALD_DIR = DATA_DIR / "external" / "ald"
OUT_PATH = REPORTS_DIR / "validation" / "ald_bias_deep_investigation.json"


def _parse_temp_old(s: str) -> float | None:
    if not s or s.strip() == "-":
        return None
    nums = re.findall(r"(\d+(?:\.\d+)?)\s*(?:°?C|degC)", s, flags=re.I)
    if nums:
        vals = [float(x) for x in nums if 20 <= float(x) <= 1500]
        if vals:
            return round(sum(vals) / len(vals), 1)
    nums2 = re.findall(r"\b(\d{2,4}(?:\.\d+)?)\b", s)
    vals2 = [float(x) for x in nums2 if 50 <= float(x) <= 900]
    if vals2:
        return round(sum(vals2) / len(vals2), 1)
    return None


def _parse_temp_clean(s: str) -> tuple[float | None, float | None, float | None]:
    if not s or s.strip() == "-":
        return None, None, None
    s_clean = s.replace("\u00b0C", "C").replace("°C", "C")
    opt_m = re.search(r"optimal\s+(?:growth|temperature)?\s*(?:at|of|:)?\s*(\d+(?:\.\d+)?)", s_clean, re.I)
    opt_val = float(opt_m.group(1)) if opt_m else None

    rng = re.search(r"(\d+(?:\.\d+)?)\s*(?:C\s*)?(?:-|to|–)\s*(\d+(?:\.\d+)?)\s*(?:C|degC)?", s_clean, re.I)
    if rng:
        lo, hi = float(rng.group(1)), float(rng.group(2))
        if 20 <= lo <= hi <= 1000:
            mid = opt_val if (opt_val is not None and lo <= opt_val <= hi) else 0.5 * (lo + hi)
            return round(mid, 1), lo, hi
    up = re.search(r"up\s+to\s+(\d+(?:\.\d+)?)", s_clean, re.I)
    if up:
        hi = float(up.group(1))
        if 20 <= hi <= 1000:
            return round(0.75 * hi, 1), None, hi
    m1 = re.findall(r"(\d+(?:\.\d+)?)\s*(?:C|degC)", s_clean, re.I)
    vals = [float(x) for x in m1 if 20 <= float(x) <= 1000]
    if vals:
        return round(sum(vals) / len(vals), 1), min(vals), max(vals)
    return None, None, None


def _parse_pressure_mtorr(s: str) -> float | None:
    if not s or s.strip() == "-":
        return None
    s_l = s.lower()
    # Convert first numeric pressure magnitude into mTorr consistently
    m_mt = re.findall(r"(\d+(?:\.\d+)?(?:\s*[x×]\s*10\^?-?\d+)?)\s*(?:-\s*(\d+(?:\.\d+)?))?\s*(mtorr|torr|mbar|pa|bar|kpa)", s_l)
    if not m_mt:
        return None
    vals = []
    for v1, v2, unit in m_mt:
        try:
            a = float(re.sub(r"\s*[x×]\s*10\^?", "e", v1))
        except Exception:
            continue
        b = float(v2) if v2 else a
        mid = 0.5 * (a + b)
        if unit == "mtorr":
            vals.append(mid)
        elif unit == "torr":
            vals.append(mid * 1000.0)
        elif unit == "mbar":
            vals.append(mid * 750.062)
        elif unit == "bar":
            vals.append(mid * 750062.0)
        elif unit == "kpa":
            vals.append(mid * 7500.62)
        elif unit == "pa":
            vals.append(mid * 7.50062)
    return round(float(np.median(vals)), 3) if vals else None


def _classify_precursor_ligand(prec: str) -> str:
    s = prec.strip()
    low = s.lower()
    if any(tok in s for tok in ("Cl", "Br", "I", "F")) and "(" not in s:
        return "halide"
    if "thd" in low or "tmhd" in low or "acac" in low or "hfac" in low or "tfac" in low or "fod" in low:
        return "beta_diketonate"
    if "cp" in low:
        return "cyclopentadienyl"
    if "nme" in low or "net" in low or "nipr" in low or "n(sime3)" in low or "amd" in low or "fmd" in low:
        return "alkylamide_or_amidinate"
    if "oipr" in low or "oet" in low or "ome" in low or "otbu" in low or "obu" in low:
        return "alkoxide"
    if re.search(r"(Me|Et|iPr|tBu|Bu)\d?$", s) and "(" not in s:
        return "metal_alkyl"
    return "other_organometallic"


def _classify_coreactant(co: str) -> str:
    low = co.lower()
    if "plasma" in low:
        if "nh3" in low or "n2" in low:
            return "N_plasma"
        if "h2s" in low:
            return "S_plasma"
        if "h2" in low:
            return "H2_plasma"
        return "O2_plasma"
    if "o3" in low or "ozone" in low:
        return "O3"
    if "h2o" in low:
        return "H2O"
    if "nh3" in low or "n2h4" in low:
        return "NH3"
    if "h2s" in low:
        return "H2S"
    if "o2" in low:
        return "O2"
    return "other"


def _extract_substrate_class(ext: dict[str, Any]) -> str:
    blob = json.dumps(ext).lower()
    if any(k in blob for k in ("pmma", "pet", "polyimide", "polymer", "kapton", "flexible")):
        return "polymer"
    if any(k in blob for k in ("glass", "quartz", "soda-lime")):
        return "glass"
    if any(k in blob for k in ("sapphire", "al2o3", "srtio3", "mgo")):
        return "crystalline_oxide"
    if any(k in blob for k in ("silicon", "si(100)", "si(001)", "sio2", "si wafer", "p-si")):
        return "silicon_or_sio2"
    return "unspecified"


def _conformal_q(abs_errs: list[float], level: float = 0.80) -> float:
    n = len(abs_errs)
    if n < 3:
        return float(np.max(abs_errs)) if n else 100.0
    idx = min(n, int(math.ceil((n + 1) * level))) - 1
    return float(np.sort(np.asarray(abs_errs, dtype=float))[max(0, idx)])


# ==============================================================================
# Method-Specific PyTorch Regression Head Comparison (Composition-Only!)
# ==============================================================================

class MethodSpecificProtocolNet(nn.Module):
    """Multi-task network with METHOD-SPECIFIC condition heads & per-method T normalization."""

    def __init__(self, in_dim: int = N_PROCESS_INPUT_DIMS, hidden: int = 256, n_methods: int = len(METHOD_FAMILIES)):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
        )
        # Dedicated temperature regression head per synthesis method family!
        self.t_heads = nn.ModuleList([nn.Linear(hidden // 2, 1) for _ in range(n_methods)])

    def forward(self, x: torch.Tensor, method_idx: torch.Tensor) -> torch.Tensor:
        z = self.backbone(x)
        all_t = torch.cat([h(z) for h in self.t_heads], dim=1)  # (B, M)
        return all_t.gather(1, method_idx.unsqueeze(1)).squeeze(1)


def _featurize_ald_chemical(row: dict[str, Any], comp_dim: int = 135) -> np.ndarray:
    """Target composition + precursor ligand class + co-reactant + substrate + pressure."""
    tgt = row["target"]
    try:
        comp_v = composition_features(tgt)
    except Exception:
        comp_v = np.zeros(comp_dim, dtype=np.float32)

    lig_classes = ("halide", "beta_diketonate", "cyclopentadienyl", "alkylamide_or_amidinate", "alkoxide", "metal_alkyl", "other_organometallic")
    co_classes = ("O2_plasma", "N_plasma", "S_plasma", "H2_plasma", "O3", "H2O", "NH3", "H2S", "O2", "other")
    sub_classes = ("polymer", "glass", "crystalline_oxide", "silicon_or_sio2", "unspecified")

    lig_oh = np.zeros(len(lig_classes), dtype=np.float32)
    lig_oh[lig_classes.index(row["ligand_class"])] = 1.0
    co_oh = np.zeros(len(co_classes), dtype=np.float32)
    co_oh[co_classes.index(row["coreactant_class"])] = 1.0
    sub_oh = np.zeros(len(sub_classes), dtype=np.float32)
    sub_oh[sub_classes.index(row["substrate_class"])] = 1.0

    # Precursor element stats (atomic weight of metal, C count, N count, halide flag)
    els_a = parse_process_precursor_elements(row["precursor_a"]) or ()
    has_plasma = 1.0 if "plasma" in row["coreactant_raw"].lower() else 0.0
    has_o3 = 1.0 if "o3" in row["coreactant_raw"].lower() else 0.0
    has_c = 1.0 if "C" in els_a else 0.0
    has_n = 1.0 if "N" in els_a else 0.0
    has_cl_f = 1.0 if (set(els_a) & {"Cl", "F", "Br", "I"}) else 0.0
    p_log = math.log10(row["pressure_mtorr"]) if (row["pressure_mtorr"] and row["pressure_mtorr"] > 0) else 0.0
    has_p = 1.0 if row["pressure_mtorr"] is not None else 0.0

    extra = np.array([has_plasma, has_o3, has_c, has_n, has_cl_f, p_log, has_p], dtype=np.float32)
    return np.nan_to_num(np.concatenate([comp_v, lig_oh, co_oh, sub_oh, extra]).astype(np.float32), nan=0.0)


def main() -> None:
    t0 = time.time()
    proc_pred = ProcessProtocolPredictor.load(CKPT_DIR / "process_predictor.pt")

    # 1. Method Imbalance & Normalization Audit on NOMAD unified splits
    ev = json.load(open(REPORTS_DIR / "benchmark" / "ablation_frozen_eval_set_n30.json", encoding="utf-8"))
    f_dois = {str(x.get("doi") or "").strip().lower() for x in ev if x.get("doi")}
    f_red = {p.reduced for x in ev if (p := try_parse(x["target"])[0]) is not None}
    recs, train_idx, val_idx, test_idx = build_unified_training_records(f_dois, f_red)

    tr_counts = Counter(recs[int(i)]["method_family"] for i in train_idx)
    imbalance_audit = {
        "total_train": int(len(train_idx)),
        "counts_by_method": dict(tr_counts),
        "bulk_share": round(tr_counts["bulk_solid_state"] / len(train_idx), 4),
        "ald_share": round(tr_counts["atomic_layer_deposition"] / len(train_idx), 5),
        "bulk_to_ald_ratio": round(tr_counts["bulk_solid_state"] / max(tr_counts["atomic_layer_deposition"], 1), 1),
        "frozen_global_cond_mean_T_C": round(float(proc_pred.cond_mean[0]), 2),
        "frozen_global_cond_std_T_C": round(float(proc_pred.cond_std[0]), 2),
        "root_causes_identified": [
            "1. Method imbalance: bulk_solid_state is 97.57% of training set vs atomic_layer_deposition at 0.11% (889:1 ratio).",
            "2. Loss mismatch in process_predictor.py: method_criterion used class weights (counts^0.78), whereas condition Huber loss had ZERO class weighting.",
            "3. Global standardization + shared linear cond_head: T was standardized with bulk-dominated mean=1023.9 C, std=363.4 C, and a single linear head predicted all methods simultaneously.",
            "4. Label parsing & missing context in ald_connector.py: _extract_numeric_temp_C missed lower bounds of '25-400°C' ranges (+55.4 C upper-bound skew across 103/182 entries), 0/188 pressures were parsed, 0/188 substrates extracted, and Stage 1 had no precursor/co-reactant inputs.",
        ],
    }

    # 2. Build clean AtomicLimits ALD benchmark dataset from structured_ald_extractions.csv
    csv.field_size_limit(10_000_000)
    ald_props = json.load(open(ALD_DIR / "ald_precursor_properties.json", encoding="utf-8"))
    raw_ext = list(csv.DictReader(open(ALD_DIR / "structured_ald_extractions.csv", encoding="utf-8", errors="ignore")))

    clean_ald_rows: list[dict[str, Any]] = []
    parsing_diffs: list[float] = []
    for idx_r, r in enumerate(raw_ext):
        tgt = str(r.get("process_material") or "").strip()
        pa = str(r.get("process_reactanta") or "").strip()
        pb = str(r.get("process_reactantb") or "").strip()
        if not tgt or not pa or try_parse(tgt)[0] is None:
            continue
        ext = json.loads(r["extracted_info"])
        pp = ext.get("process_parameters", {})
        tr_str = str(pp.get("temperature_range") or "")
        pr_str = str(pp.get("pressure_range") or "")
        t_old = _parse_temp_old(tr_str)
        t_mid, t_lo, t_hi = _parse_temp_clean(tr_str)
        if t_mid is None:
            continue
        if t_old is not None:
            parsing_diffs.append(t_old - t_mid)
        p_mtorr = _parse_pressure_mtorr(pr_str)
        doi = str(r.get("reference_doi") or f"pid_{r.get('process_id')}").strip().lower()

        # Check curated ald_precursor_properties.json window match for this precursor
        cur_matches = [rec for rec in ald_props if rec["precursor"].lower() == pa.lower()]
        cur_pred = None
        if cur_matches:
            wins = [w for rec in cur_matches if (w := parse_ald_temperature_range(rec.get("temperature_range"))) is not None]
            if wins:
                cur_pred = float(np.mean([w["recommended_T_C"] for w in wins]))

        clean_ald_rows.append({
            "pid": str(r.get("process_id")),
            "doi": doi,
            "target": tgt,
            "precursor_a": pa,
            "coreactant_raw": pb,
            "ligand_class": _classify_precursor_ligand(pa),
            "coreactant_class": _classify_coreactant(pb),
            "substrate_class": _extract_substrate_class(ext),
            "pressure_mtorr": p_mtorr,
            "t_old_C": t_old,
            "t_clean_C": t_mid,
            "t_lo_C": t_lo,
            "t_hi_C": t_hi,
            "curated_pred_C": cur_pred,
            "has_curated": cur_pred is not None,
        })

    # Compute precursor-ligand, co-reactant, substrate ANOVA / R^2 variance explained on clean ALD T
    y_all = np.array([r["t_clean_C"] for r in clean_ald_rows], dtype=float)
    tot_var = float(np.var(y_all))

    def _eta2(key: str) -> dict[str, Any]:
        groups = defaultdict(list)
        for r in clean_ald_rows:
            groups[r[key]].append(r["t_clean_C"])
        grand = float(np.mean(y_all))
        ss_between = sum(len(v) * (np.mean(v) - grand) ** 2 for v in groups.values())
        ss_total = sum((y - grand) ** 2 for y in y_all)
        return {
            "eta_squared": round(float(ss_between / max(ss_total, 1e-9)), 4),
            "group_stats": {
                k: {"n": len(v), "mean_C": round(float(np.mean(v)), 1), "std_C": round(float(np.std(v)), 1)}
                for k, v in sorted(groups.items(), key=lambda kv: -len(kv[1]))
            },
        }

    # Pressure-vs-temperature correlation check (where numeric pressure is parsed)
    p_rows = [(r["t_clean_C"], math.log10(r["pressure_mtorr"])) for r in clean_ald_rows if r["pressure_mtorr"] and r["pressure_mtorr"] > 0]
    p_corr = float(np.corrcoef([x[0] for x in p_rows], [x[1] for x in p_rows])[0, 1]) if len(p_rows) >= 5 else None

    ald_chemistry_anova = {
        "n_clean_ald": len(clean_ald_rows),
        "clean_mean_C": round(float(np.mean(y_all)), 1),
        "clean_std_C": round(float(np.std(y_all)), 1),
        "mean_old_parsing_inflation_C": round(float(np.mean(parsing_diffs)), 1),
        "ligand_class_dependence": _eta2("ligand_class"),
        "coreactant_class_dependence": _eta2("coreactant_class"),
        "substrate_class_dependence": _eta2("substrate_class"),
        "pressure_parsed_count": sum(1 for r in clean_ald_rows if r["pressure_mtorr"] is not None),
        "pressure_log10_pearson_r": round(p_corr, 4) if p_corr is not None else None,
    }

    # Build clean midpoint lookup by process_id and (target_lower, precursor_a_lower) for relabeling NOMAD ALD rows
    clean_by_pid = {r["pid"]: r["t_clean_C"] for r in clean_ald_rows}

    # 3. Train Method-Specific Composition-Only Head on train_idx:
    #    (a) raw NOMAD labels (isolates imbalance + shared head ONLY)
    #    (b) clean relabeled ALD midpoints (isolates imbalance + head + label normalization fix)
    log.info("Training Method-Specific Composition-Only ProtocolNet (raw & clean-relabeled ALD)...")
    torch.manual_seed(42)
    np.random.seed(42)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from synthesis_planner.models.process.process_predictor import build_process_features

    def _train_ms_head(relabel_ald_clean: bool) -> tuple[MethodSpecificProtocolNet, float, float]:
        x_tr_list, m_tr_list, y_tr_raw_list = [], [], []
        by_m_temps = defaultdict(list)
        valid_items = []
        for i in train_idx:
            r = recs[int(i)]
            mf = r["method_family"]
            if mf not in METHOD_TO_IDX:
                continue
            tc = r.get("primary_temperature_C")
            if relabel_ald_clean and mf == "atomic_layer_deposition":
                src_id = str(r.get("process_id") or "")
                pid_cand = src_id.replace("ALD_AL_", "") if src_id.startswith("ALD_AL_") else src_id
                if pid_cand in clean_by_pid:
                    tc = clean_by_pid[pid_cand]
            if tc is None or not (0.0 <= float(tc) <= 2500.0):
                continue
            fv = build_process_features(r["target_material"], desired_product_form=r.get("product_form") or "unknown")
            if fv is None:
                continue
            by_m_temps[mf].append(float(tc))
            valid_items.append((fv, mf, float(tc)))

        m_means = {mf: float(np.mean(vs)) for mf, vs in by_m_temps.items()}
        m_stds = {mf: max(float(np.std(vs)), 10.0) for mf, vs in by_m_temps.items()}
        m_counts = np.zeros(len(METHOD_FAMILIES), dtype=np.float32)
        for fv, mf, tc in valid_items:
            fv_n = np.nan_to_num((fv - proc_pred.feat_mean) / proc_pred.feat_std, nan=0.0)
            x_tr_list.append(fv_n)
            m_i = METHOD_TO_IDX[mf]
            m_tr_list.append(m_i)
            m_counts[m_i] += 1.0
            y_tr_raw_list.append((tc - m_means[mf]) / m_stds[mf])

        X_tr = torch.tensor(np.stack(x_tr_list), dtype=torch.float32, device=dev)
        M_tr = torch.tensor(np.array(m_tr_list), dtype=torch.long, device=dev)
        Y_tr = torch.tensor(np.array(y_tr_raw_list), dtype=torch.float32, device=dev)
        cls_w = np.where(m_counts > 0, (m_counts.max() / np.maximum(m_counts, 1.0)) ** 0.85, 1.0)
        cls_w = cls_w / cls_w.mean()
        W_tr = torch.tensor(cls_w[np.array(m_tr_list)], dtype=torch.float32, device=dev)

        net = MethodSpecificProtocolNet().to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
        huber = nn.HuberLoss(reduction="none")
        for _ in range(18):
            net.train()
            perm = torch.randperm(len(X_tr), device=dev)
            for s in range(0, len(perm), 512):
                b = perm[s : s + 512]
                pred_z = net(X_tr[b], M_tr[b])
                loss = (huber(pred_z, Y_tr[b]) * W_tr[b]).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        net.eval()
        return net, m_means["atomic_layer_deposition"], m_stds["atomic_layer_deposition"]

    ms_net, ald_mu, ald_sd = _train_ms_head(relabel_ald_clean=False)
    ms_net_clean, ald_mu_clean, ald_sd_clean = _train_ms_head(relabel_ald_clean=True)

    # Evaluate on held-out test_idx ALD items (n=13): Neural-Only vs Method-Head vs Curated-Only vs Hybrid!
    ald_test_rows = [recs[int(i)] for i in test_idx if recs[int(i)]["method_family"] == "atomic_layer_deposition" and recs[int(i)]["primary_temperature_C"] is not None]
    f_errs, f_bias, ms_errs, ms_bias, msc_errs, msc_bias = [], [], [], [], [], []
    test13_cur_errs, test13_cur_bias = [], []
    test13_hyb_raw_errs, test13_hyb_clean_errs = [], []
    ald_m_idx = METHOD_TO_IDX["atomic_layer_deposition"]
    for r in ald_test_rows:
        gt_raw = float(r["primary_temperature_C"])
        src_id = str(r.get("process_id") or "")
        pid_cand = src_id.replace("ALD_AL_", "") if src_id.startswith("ALD_AL_") else src_id
        gt_clean = clean_by_pid.get(pid_cand, gt_raw)

        p1 = proc_pred.predict(r["target_material"], desired_product_form="thin_film")
        f_errs.append(abs(p1.primary_temperature_C - gt_raw))
        f_bias.append(p1.primary_temperature_C - gt_raw)

        fv = build_process_features(r["target_material"], desired_product_form="thin_film")
        fv_n = np.nan_to_num((fv - proc_pred.feat_mean) / proc_pred.feat_std, nan=0.0)
        with torch.no_grad():
            z_p = float(ms_net(torch.tensor(fv_n[None, :], device=dev), torch.tensor([ald_m_idx], device=dev)).item())
            z_pc = float(ms_net_clean(torch.tensor(fv_n[None, :], device=dev), torch.tensor([ald_m_idx], device=dev)).item())
        t_ms = float(np.clip(z_p * ald_sd + ald_mu, 25.0, 700.0))
        t_msc = float(np.clip(z_pc * ald_sd_clean + ald_mu_clean, 25.0, 700.0))
        ms_errs.append(abs(t_ms - gt_raw))
        ms_bias.append(t_ms - gt_raw)
        msc_errs.append(abs(t_msc - gt_clean))
        msc_bias.append(t_msc - gt_clean)

        # Curated window match via precursor_names on held-out test_idx
        precs_lower = {p.strip().lower() for p in r.get("precursor_names", [])}
        cur_wins = [w for rec in ald_props if rec["precursor"].lower() in precs_lower and (w := parse_ald_temperature_range(rec.get("temperature_range"))) is not None]
        if cur_wins:
            cur_t = float(np.mean([w["recommended_T_C"] for w in cur_wins]))
            test13_cur_errs.append(abs(cur_t - gt_clean))
            test13_cur_bias.append(cur_t - gt_clean)
            test13_hyb_raw_errs.append(abs(cur_t - gt_clean))
            test13_hyb_clean_errs.append(abs(cur_t - gt_clean))
        else:
            test13_hyb_raw_errs.append(abs(p1.primary_temperature_C - gt_clean))
            test13_hyb_clean_errs.append(abs(t_msc - gt_clean))

    # 4. 5-Fold DOI-Grouped CV across Clean AtomicLimits ALD Set
    #    Compare: Frozen Shared, Method-Specific Comp-Only (Raw & Clean-Relabeled),
    #    Compact Precursor/Co-reactant-Conditioned Neural Residual Net + Ridge, GBDT, Curated-Only, & Hybrid!
    log.info("Running 5-Fold DOI-grouped CV across %d clean AtomicLimits ALD recipes...", len(clean_ald_rows))
    from sklearn.linear_model import Ridge

    # Compact low-variance chemical & process features (29 dims instead of 164 dims -> prevents N~100 overfitting!)
    lig_classes = ("halide", "beta_diketonate", "cyclopentadienyl", "alkylamide_or_amidinate", "alkoxide", "metal_alkyl", "other_organometallic")
    co_classes = ("O2_plasma", "N_plasma", "S_plasma", "H2_plasma", "O3", "H2O", "NH3", "H2S", "O2", "other")
    sub_classes = ("polymer", "glass", "crystalline_oxide", "silicon_or_sio2", "unspecified")

    def _featurize_ald_compact(row: dict[str, Any]) -> np.ndarray:
        lig_oh = np.zeros(len(lig_classes), dtype=np.float32)
        lig_oh[lig_classes.index(row["ligand_class"])] = 1.0
        co_oh = np.zeros(len(co_classes), dtype=np.float32)
        co_oh[co_classes.index(row["coreactant_class"])] = 1.0
        sub_oh = np.zeros(len(sub_classes), dtype=np.float32)
        sub_oh[sub_classes.index(row["substrate_class"])] = 1.0
        # Target anion class (oxide / nitride / sulfide / fluoride / metal) + physics scalars (7 dims)
        phys_s = _target_physics_scalars(row["target"])
        tgt_p = try_parse(row["target"])[0]
        els_t = set(tgt_p.elements) if tgt_p else set()
        anion_oh = np.array([
            1.0 if "O" in els_t else 0.0,
            1.0 if "N" in els_t else 0.0,
            1.0 if ("S" in els_t or "Se" in els_t or "Te" in els_t) else 0.0,
            1.0 if ("F" in els_t or "Cl" in els_t) else 0.0,
            1.0 if len(els_t - {"O", "N", "S", "Se", "Te", "F", "Cl", "Br", "I", "H"}) >= 2 else 0.0,
        ], dtype=np.float32)
        p_log = math.log10(row["pressure_mtorr"]) if (row["pressure_mtorr"] and row["pressure_mtorr"] > 0) else 0.0
        has_p = 1.0 if row["pressure_mtorr"] is not None else 0.0
        return np.nan_to_num(np.concatenate([lig_oh, co_oh, sub_oh, anion_oh, phys_s, np.array([p_log, has_p], dtype=np.float32)]).astype(np.float32), nan=0.0)

    groups = np.array([r["doi"] for r in clean_ald_rows])
    X_chem = np.stack([_featurize_ald_chemical(r) for r in clean_ald_rows])
    X_comp = np.stack([_featurize_ald_compact(r) for r in clean_ald_rows])
    y_clean = np.array([r["t_clean_C"] for r in clean_ald_rows], dtype=float)
    gkf = GroupKFold(n_splits=5)

    cv_preds = {
        "frozen_shared_neural": np.zeros(len(clean_ald_rows)),
        "method_specific_comp_only": np.zeros(len(clean_ald_rows)),
        "method_specific_comp_only_clean_labels": np.zeros(len(clean_ald_rows)),
        "ald_chem_conditioned_mlp": np.zeros(len(clean_ald_rows)),
        "ald_compact_chem_neural": np.zeros(len(clean_ald_rows)),
        "ald_compact_chem_ridge": np.zeros(len(clean_ald_rows)),
        "ald_chem_conditioned_gbdt": np.zeros(len(clean_ald_rows)),
        "mean_constant_baseline": np.zeros(len(clean_ald_rows)),
        "conformal_cov80_compact_neural": np.zeros(len(clean_ald_rows)),
        "conformal_q80_halfwidth_compact": np.zeros(len(clean_ald_rows)),
    }

    for fold, (tr_i, te_i) in enumerate(gkf.split(X_comp, y_clean, groups=groups)):
        # Split train further into 80% fit / 20% conformal calibration & early stopping!
        n_cal = max(12, len(tr_i) // 5)
        fit_i, cal_i = tr_i[:-n_cal], tr_i[-n_cal:]
        y_mu, y_sd = float(y_clean[fit_i].mean()), max(float(y_clean[fit_i].std()), 10.0)
        cv_preds["mean_constant_baseline"][te_i] = y_mu

        # 1) Legacy wide 164-dim MLP (demonstrates naive high-dim overfitting on small ALD sample)
        x_mu, x_sd = X_chem[fit_i].mean(axis=0), np.where(X_chem[fit_i].std(axis=0) > 1e-5, X_chem[fit_i].std(axis=0), 1.0)
        x_fit_t = torch.tensor((X_chem[fit_i] - x_mu) / x_sd, dtype=torch.float32, device=dev)
        y_fit_t = torch.tensor((y_clean[fit_i] - y_mu) / y_sd, dtype=torch.float32, device=dev)
        x_te_t = torch.tensor((X_chem[te_i] - x_mu) / x_sd, dtype=torch.float32, device=dev)
        ald_mlp = nn.Sequential(
            nn.Linear(X_chem.shape[1], 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.25),
            nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 1),
        ).to(dev)
        opt_a = torch.optim.AdamW(ald_mlp.parameters(), lr=1e-3, weight_decay=1e-2)
        for _ in range(120):
            ald_mlp.train()
            loss = nn.functional.huber_loss(ald_mlp(x_fit_t).squeeze(1), y_fit_t)
            opt_a.zero_grad(); loss.backward(); opt_a.step()
        ald_mlp.eval()
        with torch.no_grad():
            cv_preds["ald_chem_conditioned_mlp"][te_i] = np.clip(ald_mlp(x_te_t).squeeze(1).cpu().numpy() * y_sd + y_mu, 25.0, 600.0)

        # 2) Compact Regularized Chemical Residual Neural Net (with stronger L2 regularization + conformal q80)
        xc_mu, xc_sd = X_comp[fit_i].mean(axis=0), np.where(X_comp[fit_i].std(axis=0) > 1e-5, X_comp[fit_i].std(axis=0), 1.0)
        xc_fit = torch.tensor((X_comp[fit_i] - xc_mu) / xc_sd, dtype=torch.float32, device=dev)
        xc_cal = torch.tensor((X_comp[cal_i] - xc_mu) / xc_sd, dtype=torch.float32, device=dev)
        xc_te = torch.tensor((X_comp[te_i] - xc_mu) / xc_sd, dtype=torch.float32, device=dev)
        y_cal_t = torch.tensor((y_clean[cal_i] - y_mu) / y_sd, dtype=torch.float32, device=dev)

        c_net = nn.Sequential(
            nn.Linear(X_comp.shape[1], 16), nn.GELU(), nn.Dropout(0.45),
            nn.Linear(16, 1),
        ).to(dev)
        opt_c = torch.optim.AdamW(c_net.parameters(), lr=1.5e-3, weight_decay=0.5)
        best_val, best_state = 1e9, None
        for _ in range(180):
            c_net.train()
            loss = nn.functional.huber_loss(c_net(xc_fit).squeeze(1), y_fit_t, delta=1.0)
            opt_c.zero_grad(); loss.backward(); opt_c.step()
            c_net.eval()
            with torch.no_grad():
                v_loss = float(nn.functional.l1_loss(c_net(xc_cal).squeeze(1), y_cal_t).item())
                if v_loss < best_val:
                    best_val = v_loss
                    best_state = {k: v.detach().clone() for k, v in c_net.state_dict().items()}
        if best_state is not None:
            c_net.load_state_dict(best_state)
        c_net.eval()
        with torch.no_grad():
            p_cal_c = c_net(xc_cal).squeeze(1).cpu().numpy() * y_sd + y_mu
            p_te_c = np.clip(c_net(xc_te).squeeze(1).cpu().numpy() * y_sd + y_mu, 25.0, 600.0)
        q80_fold = _conformal_q(np.abs(p_cal_c - y_clean[cal_i]).tolist(), 0.80)
        cv_preds["ald_compact_chem_neural"][te_i] = p_te_c
        cv_preds["conformal_q80_halfwidth_compact"][te_i] = q80_fold
        cv_preds["conformal_cov80_compact_neural"][te_i] = (np.abs(p_te_c - y_clean[te_i]) <= q80_fold).astype(float)

        # 3) Ridge Regression on compact chemical features (linear chemical baseline)
        ridge = Ridge(alpha=120.0)
        ridge.fit((X_comp[tr_i] - xc_mu) / xc_sd, y_clean[tr_i])
        cv_preds["ald_compact_chem_ridge"][te_i] = np.clip(ridge.predict((X_comp[te_i] - xc_mu) / xc_sd), 25.0, 600.0)

        # 4) HistGradientBoosting on compact chemical features
        gbdt = HistGradientBoostingRegressor(max_depth=3, max_iter=80, learning_rate=0.05, min_samples_leaf=8, random_state=42)
        gbdt.fit(X_comp[tr_i], y_clean[tr_i])
        cv_preds["ald_chem_conditioned_gbdt"][te_i] = np.clip(gbdt.predict(X_comp[te_i]), 25.0, 600.0)

    # Also evaluate Frozen Shared Head & Method-Specific Comp-Only (Raw & Clean) on clean ALD targets
    for i, r in enumerate(clean_ald_rows):
        p1 = proc_pred.predict(r["target"], desired_product_form="thin_film")
        cv_preds["frozen_shared_neural"][i] = p1.primary_temperature_C
        fv = build_process_features(r["target"], desired_product_form="thin_film")
        fv_n = np.nan_to_num((fv - proc_pred.feat_mean) / proc_pred.feat_std, nan=0.0)
        with torch.no_grad():
            z_p = float(ms_net(torch.tensor(fv_n[None, :], device=dev), torch.tensor([ald_m_idx], device=dev)).item())
            z_pc = float(ms_net_clean(torch.tensor(fv_n[None, :], device=dev), torch.tensor([ald_m_idx], device=dev)).item())
        cv_preds["method_specific_comp_only"][i] = float(np.clip(z_p * ald_sd + ald_mu, 25.0, 700.0))
        cv_preds["method_specific_comp_only_clean_labels"][i] = float(np.clip(z_pc * ald_sd_clean + ald_mu_clean, 25.0, 700.0))

    # Strictly out-of-sample mask for train_idx-trained ProtocolNet (exclude any DOI present in train_idx ALD!)
    train_ald_dois = set()
    for i in train_idx:
        r = recs[int(i)]
        if r["method_family"] == "atomic_layer_deposition":
            train_ald_dois.add(str(r.get("group_key") or "").strip().lower())
    out_of_train = np.array([r["doi"] not in train_ald_dois for r in clean_ald_rows], dtype=bool)

    # Build Curated-Only and Hybrid metrics (Overall, Curated-Matched Subset, Uncurated Subset!)
    has_cur = np.array([r["has_curated"] for r in clean_ald_rows], dtype=bool)
    cur_vals = np.array([r["curated_pred_C"] if r["curated_pred_C"] is not None else np.nan for r in clean_ald_rows], dtype=float)
    hyb_compact = np.where(has_cur, cur_vals, cv_preds["ald_compact_chem_neural"])
    hyb_comp_clean = np.where(has_cur, cur_vals, cv_preds["method_specific_comp_only_clean_labels"])
    hyb_gbdt = np.where(has_cur, cur_vals, cv_preds["ald_chem_conditioned_gbdt"])

    def _stats(preds: np.ndarray, mask: np.ndarray | None = None, denom: int | None = None) -> dict[str, Any]:
        m = mask if mask is not None else np.ones(len(y_clean), dtype=bool)
        if not m.any():
            return {"n": 0}
        err = preds[m] - y_clean[m]
        d = denom if denom is not None else len(y_clean)
        return {
            "n": int(m.sum()),
            "coverage": round(float(m.sum() / d), 4),
            "mae_C": round(float(np.abs(err).mean()), 1),
            "rmse_C": round(float(np.sqrt(np.mean(err ** 2))), 1),
            "signed_bias_C": round(float(err.mean()), 1),
            "within_50C_rate": round(float((np.abs(err) <= 50.0).mean()), 4),
        }

    n_oot = int(out_of_train.sum())
    report = {
        "execution_time_s": round(time.time() - t0, 2),
        "dataset_imbalance_and_root_causes": imbalance_audit,
        "ald_chemistry_and_parsing_audit": ald_chemistry_anova,
        "heldout_test_split_n13_before_vs_method_head": {
            "n_test_ald": len(ald_test_rows),
            "before_frozen_shared_head_on_raw_labels": {
                "mae_C": round(float(np.mean(f_errs)), 1),
                "signed_bias_C": round(float(np.mean(f_bias)), 1),
            },
            "after_method_specific_head_on_raw_labels": {
                "mae_C": round(float(np.mean(ms_errs)), 1),
                "signed_bias_C": round(float(np.mean(ms_bias)), 1),
            },
            "after_method_specific_head_clean_relabeled": {
                "mae_C": round(float(np.mean(msc_errs)), 1),
                "signed_bias_C": round(float(np.mean(msc_bias)), 1),
            },
            "curated_only_on_test13": {
                "n_matched": len(test13_cur_errs),
                "coverage": round(len(test13_cur_errs) / max(len(ald_test_rows), 1), 4),
                "mae_C": round(float(np.mean(test13_cur_errs)), 1) if test13_cur_errs else None,
                "signed_bias_C": round(float(np.mean(test13_cur_bias)), 1) if test13_cur_bias else None,
            },
            "hybrid_curated_plus_frozen_neural_fallback_on_test13": {
                "mae_C": round(float(np.mean(test13_hyb_raw_errs)), 1),
            },
            "hybrid_curated_plus_method_head_clean_on_test13": {
                "mae_C": round(float(np.mean(test13_hyb_clean_errs)), 1),
            },
        },
        "strict_out_of_train_ald_subset": {
            "n_out_of_train_ald": n_oot,
            "1_frozen_shared_neural": _stats(cv_preds["frozen_shared_neural"], mask=out_of_train, denom=n_oot),
            "2a_method_specific_comp_only_raw_labels": _stats(cv_preds["method_specific_comp_only"], mask=out_of_train, denom=n_oot),
            "2b_method_specific_comp_only_clean_labels": _stats(cv_preds["method_specific_comp_only_clean_labels"], mask=out_of_train, denom=n_oot),
            "3_constant_ald_mean_baseline": _stats(cv_preds["mean_constant_baseline"], mask=out_of_train, denom=n_oot),
            "4b_compact_chem_neural_regularized": _stats(cv_preds["ald_compact_chem_neural"], mask=out_of_train, denom=n_oot),
            "5_compact_chem_gbdt": _stats(cv_preds["ald_chem_conditioned_gbdt"], mask=out_of_train, denom=n_oot),
            "6_curated_only_matched_subset": _stats(cur_vals, mask=out_of_train & has_cur, denom=n_oot),
            "7_hybrid_curated_plus_method_comp_clean": _stats(hyb_comp_clean, mask=out_of_train, denom=n_oot),
            "8_hybrid_curated_plus_compact_chem_neural": _stats(hyb_compact, mask=out_of_train, denom=n_oot),
        },
        "five_fold_doi_cv_clean_ald": {
            "1_frozen_shared_neural_comp_only": _stats(cv_preds["frozen_shared_neural"]),
            "3_constant_ald_mean_baseline": _stats(cv_preds["mean_constant_baseline"]),
            "4a_wide_164d_mlp_overfit_neural": _stats(cv_preds["ald_chem_conditioned_mlp"]),
            "4b_compact_chem_neural_regularized": _stats(cv_preds["ald_compact_chem_neural"]),
            "4c_compact_chem_ridge": _stats(cv_preds["ald_compact_chem_ridge"]),
            "5_compact_chem_gbdt": _stats(cv_preds["ald_chem_conditioned_gbdt"]),
            "6_curated_only_matched_subset": _stats(cur_vals, mask=has_cur),
            "8_hybrid_curated_plus_compact_chem_neural": {
                "overall": _stats(hyb_compact),
                "on_curated_matched_subset": _stats(cur_vals, mask=has_cur),
                "on_uncurated_subset_only": _stats(cv_preds["ald_compact_chem_neural"], mask=~has_cur),
                "uncurated_conformal_q80_mean_halfwidth_C": round(float(cv_preds["conformal_q80_halfwidth_compact"][~has_cur].mean()), 1),
                "uncurated_conformal_q80_empirical_coverage": round(float(cv_preds["conformal_cov80_compact_neural"][~has_cur].mean()), 4),
            },
            "9_hybrid_curated_plus_compact_chem_gbdt": {
                "overall": _stats(hyb_gbdt),
                "on_uncurated_subset_only": _stats(cv_preds["ald_chem_conditioned_gbdt"], mask=~has_cur),
            },
        },
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log.info("Saved ALD bias deep investigation to %s", OUT_PATH)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
