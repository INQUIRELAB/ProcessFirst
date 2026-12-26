"""Continuous Convex-Hull, Configurational Mixing & Process-Coupled Thermodynamics.

Eliminates exact-stoichiometry lookup cliffs for solid solutions, doped phases,
and thin-film regimes without hardcoding compound rules:
1. Builds local chemical-system PhaseDiagrams over cached Materials Project DFT
   entries (`mp_cache.sqlite` + `mp_phase_stability.parquet`), automatically adding
   elemental reference states so arbitrary compositions decompose cleanly onto the
   nearest competing phase facet.
2. Computes continuous sublattice/atomic configurational mixing entropy:
       ΔS_conf = -R * Σ_{non-anion mixing} n_total * x_i * ln(x_i)
   giving finite-T solid-solution stabilization ΔG_mix(T) = ΔH_hull - T ΔS_conf.
3. Evaluates process-pressure-coupled reaction free energy ΔrG_eff(T, P_chamber)
   using actual process partial pressures (mTorr vacuum, ALD pulsed vapor, MBE UHV,
   air/O2 flow, or sealed ampoule equilibrium) rather than assuming 1 bar bulk ceramic.
"""

from __future__ import annotations

import json
import logging
import math
import sqlite3
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd
from pymatgen.analysis.phase_diagram import PDEntry, PhaseDiagram
from pymatgen.core import Composition

from synthesis_planner.chem.formula import balance_reaction, balance_with_optional, parse_formula, try_parse
from synthesis_planner.data.nomad_process_schema import NOMADMethodFamily
from synthesis_planner.paths import INTERIM_DIR, PROCESSED_DIR
from synthesis_planner.physics.kinetics.melting_points import get_precursor_melting_point_K
from synthesis_planner.physics.thermodynamics.janaf import R, default_db
from synthesis_planner.physics.thermodynamics.mp_client import (
    COMMON_GAS_HF_KJ_MOL,
    EV_PER_ATOM_TO_KJ_PER_MOL,
    get_mp_client,
)
from synthesis_planner.physics.thermodynamics.reactions import SpeciesSpec, reaction_gibbs

log = logging.getLogger(__name__)

GAS_SPECIES = frozenset({
    "O2", "CO2", "H2O", "N2", "NH3", "NO2", "SO2", "SO3", "H2S", "H2", "CO", "HCl", "Cl2", "HF", "O3"
})
ANION_FRAMEWORK = frozenset({"O", "S", "Se", "Te", "F", "Cl", "Br", "I", "N", "C", "H"})
MTORR_TO_BAR = 1.333223684e-6


@dataclass
class HullResidualDistribution:
    """Empirical LOO DFT convex-hull residual distribution (residual = E_f,true - E_hull,proxy in eV/atom)."""

    n_compounds: int
    mean_residual_eV_atom: float
    mae_eV_atom: float
    rmse_eV_atom: float
    frac_negative: float
    quantiles_eV_atom: dict[str, float]
    residuals_eV_atom: tuple[float, ...] = field(default_factory=tuple, repr=False)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "n_compounds": self.n_compounds,
            "residual_definition": "true_Ef_minus_loo_hull_Ef_eV_atom",
            "mean_residual_eV_atom": round(self.mean_residual_eV_atom, 4),
            "mae_eV_atom": round(self.mae_eV_atom, 4),
            "rmse_eV_atom": round(self.rmse_eV_atom, 4),
            "frac_negative": round(self.frac_negative, 4),
            "quantiles_eV_atom": {k: round(v, 4) for k, v in self.quantiles_eV_atom.items()},
            "is_symmetric_mae_valid": False,
        }


@dataclass
class ConvexHullThermoEstimate:
    formula: str
    status: str  # "exact_dft" | "convex_hull_mixing" | "janaf_cea_ref" | "elemental_ref" | "missing"
    tier: str
    delta_H_f_kJ_mol: float | None
    delta_H_f_eV_atom: float | None
    delta_S_conf_J_mol_K: float
    delta_G_mix_kJ_mol: float | None
    hull_decomp_phases: dict[str, float] = field(default_factory=dict)
    n_chemsys_entries: int = 0
    note: str = ""
    n_atoms: float = 1.0
    delta_H_f_interval_80_kJ_mol: tuple[float, float] | None = None
    delta_H_f_interval_90_kJ_mol: tuple[float, float] | None = None
    uncertainty_mode: str = "exact_or_reference"

    def to_dict(self) -> dict[str, Any]:
        return {
            "formula": self.formula,
            "status": self.status,
            "tier": self.tier,
            "n_atoms": round(self.n_atoms, 4),
            "delta_H_f_kJ_mol": round(self.delta_H_f_kJ_mol, 2) if self.delta_H_f_kJ_mol is not None else None,
            "delta_H_f_eV_atom": round(self.delta_H_f_eV_atom, 4) if self.delta_H_f_eV_atom is not None else None,
            "delta_S_conf_J_mol_K": round(self.delta_S_conf_J_mol_K, 3),
            "delta_G_mix_kJ_mol": round(self.delta_G_mix_kJ_mol, 2) if self.delta_G_mix_kJ_mol is not None else None,
            "delta_H_f_interval_80_kJ_mol": [round(self.delta_H_f_interval_80_kJ_mol[0], 2), round(self.delta_H_f_interval_80_kJ_mol[1], 2)] if self.delta_H_f_interval_80_kJ_mol is not None else None,
            "delta_H_f_interval_90_kJ_mol": [round(self.delta_H_f_interval_90_kJ_mol[0], 2), round(self.delta_H_f_interval_90_kJ_mol[1], 2)] if self.delta_H_f_interval_90_kJ_mol is not None else None,
            "uncertainty_mode": self.uncertainty_mode,
            "hull_decomp_phases": {k: round(v, 4) for k, v in self.hull_decomp_phases.items()},
            "n_chemsys_entries": self.n_chemsys_entries,
            "note": self.note,
        }


@lru_cache(maxsize=1)
def _load_unified_dft_pool() -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Load all cached Materials Project DFT entries once into memory for rapid PhaseDiagram construction."""
    by_formula: dict[str, dict[str, Any]] = {}

    # 1. Parquet curated reference
    parquet_path = PROCESSED_DIR / "physics_reference" / "mp_phase_stability.parquet"
    if parquet_path.exists():
        df = pd.read_parquet(parquet_path)
        for row in df.to_dict("records"):
            fmla = str(row.get("formula_pretty") or "")
            ef = row.get("formation_energy_per_atom")
            if not fmla or ef is None or pd.isna(ef):
                continue
            try:
                comp = Composition(fmla)
                red = comp.reduced_formula
            except Exception:
                continue
            els_raw = row.get("elements")
            els = list(els_raw) if (els_raw is not None and hasattr(els_raw, "__len__") and len(els_raw) > 0) else [str(e) for e in comp.elements]
            by_formula[red] = {
                "formula": red,
                "comp": comp,
                "ef_eV_atom": float(ef),
                "ehull": float(row["energy_above_hull"]) if pd.notna(row.get("energy_above_hull")) else 0.0,
                "elements": frozenset(str(e) for e in (els or comp.elements)),
                "material_id": str(row.get("material_id") or ""),
                "source": "mp_phase_stability.parquet",
            }

    # 2. SQLite persistent MP cache (includes queried chemsys and seeded phases)
    sqlite_path = INTERIM_DIR / "mp_cache" / "mp_cache.sqlite"
    if sqlite_path.exists():
        try:
            conn = sqlite3.connect(sqlite_path, timeout=15.0)
            for (data_json,) in conn.execute("SELECT data_json FROM materials").fetchall():
                doc = json.loads(data_json)
                if doc.get("_not_found"):
                    continue
                fmla = doc.get("formula_pretty")
                ef = doc.get("formation_energy_per_atom_eV")
                if not fmla or ef is None:
                    continue
                try:
                    comp = Composition(fmla)
                    red = comp.reduced_formula
                except Exception:
                    continue
                ehull = doc.get("energy_above_hull_eV_atom")
                prev = by_formula.get(red)
                if prev is None or (ehull is not None and ehull < prev.get("ehull", 999.0)):
                    by_formula[red] = {
                        "formula": red,
                        "comp": comp,
                        "ef_eV_atom": float(ef),
                        "ehull": float(ehull) if ehull is not None else 0.0,
                        "elements": frozenset(str(e) for e in comp.elements),
                        "material_id": str(doc.get("material_id") or ""),
                        "source": "mp_cache.sqlite",
                    }
            conn.close()
        except Exception as exc:
            log.warning("Could not load mp_cache.sqlite entries into hull pool: %s", exc)

    entries_list = list(by_formula.values())
    return by_formula, entries_list


@lru_cache(maxsize=1)
def get_hull_residual_distribution() -> HullResidualDistribution:
    """Return empirical LOO DFT convex-hull residual distribution (residual = E_f,true - E_hull,proxy)."""
    cache_path = PROCESSED_DIR / "physics_reference" / "hull_residual_distribution.json"
    if cache_path.exists():
        try:
            doc = json.loads(cache_path.read_text(encoding="utf-8"))
            res_vals = tuple(float(x) for x in doc.get("residuals_true_minus_hull_eV_atom", ()))
            if res_vals:
                arr = np.asarray(res_vals, dtype=float)
                qs = {
                    f"q{int(round(q * 100)):02d}": float(np.quantile(arr, q))
                    for q in (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)
                }
                return HullResidualDistribution(
                    n_compounds=len(res_vals),
                    mean_residual_eV_atom=float(arr.mean()),
                    mae_eV_atom=float(np.abs(arr).mean()),
                    rmse_eV_atom=float(np.sqrt(np.mean(arr ** 2))),
                    frac_negative=float((arr <= 0.0).mean()),
                    quantiles_eV_atom=qs,
                    residuals_eV_atom=tuple(sorted(res_vals)),
                )
        except Exception as exc:
            log.warning("Failed to read cached hull residual distribution (%s); recomputing.", exc)

    _, all_entries = _load_unified_dft_pool()
    candidates = [d for d in all_entries if len(d["elements"]) >= 3 and abs(d["ehull"]) <= 0.05]
    residuals: list[float] = []
    for d in candidates[:250]:
        red = d["formula"]
        el_syms = d["elements"]
        sub_docs = [x for x in all_entries if x["formula"] != red and x["elements"].issubset(el_syms)]
        if not any(len(x["elements"]) >= 2 for x in sub_docs):
            continue
        pd_entries: list[PDEntry] = []
        present_els: set[str] = set()
        for sd in sub_docs:
            c = sd["comp"]
            pd_entries.append(PDEntry(c, sd["ef_eV_atom"] * c.num_atoms, name=sd["formula"]))
            if len(sd["elements"]) == 1:
                present_els.update(sd["elements"])
        for el in el_syms:
            if el not in present_els:
                pd_entries.append(PDEntry(Composition(el), 0.0, name=el))
        try:
            hull_ev_atom = float(PhaseDiagram(pd_entries).get_hull_energy_per_atom(d["comp"]))
        except Exception:
            continue
        residuals.append(float(d["ef_eV_atom"]) - hull_ev_atom)

    if not residuals:
        # Neutral degenerate empty safeguard if DFT cache is absent in isolated unit tests
        residuals = [0.0]
    arr = np.asarray(sorted(residuals), dtype=float)
    qs = {
        f"q{int(round(q * 100)):02d}": float(np.quantile(arr, q))
        for q in (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)
    }
    return HullResidualDistribution(
        n_compounds=len(residuals),
        mean_residual_eV_atom=float(arr.mean()),
        mae_eV_atom=float(np.abs(arr).mean()),
        rmse_eV_atom=float(np.sqrt(np.mean(arr ** 2))),
        frac_negative=float((arr <= 0.0).mean()),
        quantiles_eV_atom=qs,
        residuals_eV_atom=tuple(float(v) for v in arr),
    )


def propagate_hull_residual_uncertainty(
    base_dG_kJ_mol: float,
    weighted_hull_proxy_terms: list[tuple[str, float, float]],
    dist: HullResidualDistribution | None = None,
) -> dict[str, Any]:
    """Propagate asymmetric LOO hull residuals across non-exact convex-hull species in a reaction.

    Each entry in `weighted_hull_proxy_terms` is `(formula, signed_stoich_coeff, n_atoms)` for species
    evaluated via `convex_hull_mixing` (`+nu` for products, `-nu` for reactants).
    """
    if not weighted_hull_proxy_terms:
        return {
            "uncertainty_mode": "exact_janaf_or_dft_no_hull_proxy",
            "hull_proxy_species": [],
            "delta_G_interval_80_kJ_mol": [round(base_dG_kJ_mol, 2), round(base_dG_kJ_mol, 2)],
            "delta_G_interval_90_kJ_mol": [round(base_dG_kJ_mol, 2), round(base_dG_kJ_mol, 2)],
            "delta_G_median_shifted_kJ_mol": round(base_dG_kJ_mol, 2),
        }

    dist = dist or get_hull_residual_distribution()
    emp = np.asarray(dist.residuals_eV_atom, dtype=float)
    sensitivities = [nu * n_at * EV_PER_ATOM_TO_KJ_PER_MOL for _, nu, n_at in weighted_hull_proxy_terms]
    if len(sensitivities) == 1:
        w = sensitivities[0]
        deltas = np.sort(w * emp)
    else:
        rng = np.random.default_rng(42)
        draws = rng.choice(emp, size=(4096, len(sensitivities)), replace=True)
        deltas = np.sort(draws @ np.asarray(sensitivities, dtype=float))

    q05, q10, q50, q90, q95 = (float(np.quantile(deltas, q)) for q in (0.05, 0.10, 0.50, 0.90, 0.95))
    return {
        "uncertainty_mode": "asymmetric_empirical_loo_residual_distribution",
        "hull_proxy_species": [f for f, _, _ in weighted_hull_proxy_terms],
        "delta_G_interval_80_kJ_mol": [round(base_dG_kJ_mol + q10, 2), round(base_dG_kJ_mol + q90, 2)],
        "delta_G_interval_90_kJ_mol": [round(base_dG_kJ_mol + q05, 2), round(base_dG_kJ_mol + q95, 2)],
        "delta_G_median_shifted_kJ_mol": round(base_dG_kJ_mol + q50, 2),
        "hull_residual_reference": dist.to_summary_dict(),
    }


def compute_configurational_entropy(comp: Composition) -> float:
    """Compute ideal configurational mixing entropy ΔS_conf (J / (mol f.u. * K)).

    Evaluated over fractional sublattice/cation mixing atoms (excluding full-site framework anions
    unless multiple anions share an anion sublattice with fractional disorder).
    """
    el_amt = comp.get_el_amt_dict()
    cations = {el: amt for el, amt in el_amt.items() if el not in ANION_FRAMEWORK}
    anions = {el: amt for el, amt in el_amt.items() if el in ANION_FRAMEWORK}

    def _sublattice_s(sub: dict[str, float]) -> float:
        tot = sum(sub.values())
        if tot <= 0 or len(sub) <= 1:
            return 0.0
        # Only non-integer stoichiometry or multi-species disordered occupation contributes mixing entropy
        fracs = [v / tot for v in sub.values() if v > 0]
        return -R * tot * sum(x * math.log(x) for x in fracs if x > 0)

    # Only fractional composition disorder (substitutional solid solutions / doped alloys)
    # contributes configurational site-mixing entropy; ordered integer stoichiometries do not.
    has_fractional = any(abs(v - round(v)) > 1e-4 for v in el_amt.values())
    if not has_fractional:
        return 0.0
    # For pure metallic alloys/intermetallics where no anions exist, compute over all elements
    if not anions:
        return _sublattice_s(el_amt)
    return _sublattice_s(cations)


@lru_cache(maxsize=2048)
def _get_chemsys_phase_diagram(el_key: tuple[str, ...]) -> tuple[PhaseDiagram | None, int]:
    """Construct and memoize PyMatGen PhaseDiagram once per unique chemical system."""
    _, all_entries = _load_unified_dft_pool()
    el_syms = set(el_key)
    sub_docs = [d for d in all_entries if d["elements"].issubset(el_syms)]
    if not sub_docs:
        return None, 0
    pd_entries: list[PDEntry] = []
    present_els: set[str] = set()
    for d in sub_docs:
        c = d["comp"]
        pd_entries.append(PDEntry(c, d["ef_eV_atom"] * c.num_atoms, name=d["formula"]))
        if len(d["elements"]) == 1:
            present_els.update(d["elements"])
    for el in el_syms:
        if el not in present_els:
            pd_entries.append(PDEntry(Composition(el), 0.0, name=el))
    try:
        return PhaseDiagram(pd_entries), len(sub_docs)
    except Exception as exc:
        log.debug("PhaseDiagram construction failed for %s: %s", el_key, exc)
        return None, len(sub_docs)


def estimate_compound_thermo(formula: str, T_K: float = 1073.15) -> ConvexHullThermoEstimate:
    """Estimate formation enthalpy and mixing free energy for any composition cleanly."""
    if formula in COMMON_GAS_HF_KJ_MOL:
        return ConvexHullThermoEstimate(
            formula=formula,
            status="janaf_cea_ref",
            tier="Standard Gas Formation Reference",
            delta_H_f_kJ_mol=COMMON_GAS_HF_KJ_MOL[formula],
            delta_H_f_eV_atom=None,
            delta_S_conf_J_mol_K=0.0,
            delta_G_mix_kJ_mol=COMMON_GAS_HF_KJ_MOL[formula],
            note="Standard gas formation enthalpy (298.15 K)",
        )

    parsed, _ = try_parse(formula)
    if parsed is None:
        return ConvexHullThermoEstimate(
            formula=formula, status="missing", tier="Unparseable",
            delta_H_f_kJ_mol=None, delta_H_f_eV_atom=None, delta_S_conf_J_mol_K=0.0,
            delta_G_mix_kJ_mol=None, note="Could not parse chemical formula",
        )
    comp = parsed.composition
    el_syms = frozenset(str(e) for e in comp.elements)
    n_atoms = float(comp.num_atoms)
    s_conf = compute_configurational_entropy(comp)

    if len(el_syms) == 1:
        return ConvexHullThermoEstimate(
            formula=formula, status="elemental_ref", tier="Elemental Reference State",
            delta_H_f_kJ_mol=0.0, delta_H_f_eV_atom=0.0, delta_S_conf_J_mol_K=0.0,
            delta_G_mix_kJ_mol=0.0, note="Pure element reference state (ΔHf = 0)",
        )

    by_formula, all_entries = _load_unified_dft_pool()
    red = comp.reduced_formula

    # 1. Exact DFT entry match
    if red in by_formula:
        doc = by_formula[red]
        dh_kj = doc["ef_eV_atom"] * n_atoms * EV_PER_ATOM_TO_KJ_PER_MOL
        dg_mix = dh_kj - T_K * (s_conf / 1000.0)
        return ConvexHullThermoEstimate(
            formula=formula,
            status="exact_dft",
            tier="Tier 2 (Materials Project Exact 0K DFT)",
            delta_H_f_kJ_mol=dh_kj,
            delta_H_f_eV_atom=doc["ef_eV_atom"],
            delta_S_conf_J_mol_K=s_conf,
            delta_G_mix_kJ_mol=dg_mix,
            hull_decomp_phases={red: 1.0},
            n_chemsys_entries=1,
            note=f"Exact MP entry {doc.get('material_id')}",
            n_atoms=n_atoms,
            delta_H_f_interval_80_kJ_mol=(dh_kj, dh_kj),
            delta_H_f_interval_90_kJ_mol=(dh_kj, dh_kj),
            uncertainty_mode="exact_dft_no_hull_proxy",
        )

    # 2. Check live MP API ONLY if API key is configured (SQLite cache already loaded in _load_unified_dft_pool)
    mp = get_mp_client()
    if mp.api_key:
        live_entry = mp.get_entry(formula)
        if live_entry and live_entry.get("formation_energy_per_atom_eV") is not None:
            ef_ev = float(live_entry["formation_energy_per_atom_eV"])
            dh_kj = ef_ev * n_atoms * EV_PER_ATOM_TO_KJ_PER_MOL
            return ConvexHullThermoEstimate(
                formula=formula,
                status="exact_dft",
                tier="Tier 2 (Materials Project Exact 0K DFT)",
                delta_H_f_kJ_mol=dh_kj,
                delta_H_f_eV_atom=ef_ev,
                delta_S_conf_J_mol_K=s_conf,
                delta_G_mix_kJ_mol=dh_kj - T_K * (s_conf / 1000.0),
                hull_decomp_phases={red: 1.0},
                n_chemsys_entries=1,
                note=f"Live/SQLite MP entry {live_entry.get('material_id')}",
                n_atoms=n_atoms,
                delta_H_f_interval_80_kJ_mol=(dh_kj, dh_kj),
                delta_H_f_interval_90_kJ_mol=(dh_kj, dh_kj),
                uncertainty_mode="exact_dft_no_hull_proxy",
            )

    # 3. Cached convex-hull PhaseDiagram decomposition over chemical sub-system entries
    el_key = tuple(sorted(el_syms))
    diag, n_sub_docs = _get_chemsys_phase_diagram(el_key)
    if diag is not None:
        try:
            hull_entry = PDEntry(comp, 0.0)
            decomp, _ = diag.get_decomp_and_e_above_hull(hull_entry, allow_negative=True)
            ef_hull_ev_atom = float(diag.get_hull_energy_per_atom(comp))
            dh_kj = ef_hull_ev_atom * n_atoms * EV_PER_ATOM_TO_KJ_PER_MOL
            dg_mix = dh_kj - T_K * (s_conf / 1000.0)
            decomp_map = {e.name: float(w) for e, w in decomp.items() if w > 1e-4}
            dist = get_hull_residual_distribution()
            qs = dist.quantiles_eV_atom
            conv = n_atoms * EV_PER_ATOM_TO_KJ_PER_MOL
            iv80 = (dh_kj + qs["q10"] * conv, dh_kj + qs["q90"] * conv)
            iv90 = (dh_kj + qs["q05"] * conv, dh_kj + qs["q95"] * conv)
            return ConvexHullThermoEstimate(
                formula=formula,
                status="convex_hull_mixing",
                tier="Tier 2B (MP Convex-Hull + Configurational Mixing Proxy)",
                delta_H_f_kJ_mol=dh_kj,
                delta_H_f_eV_atom=ef_hull_ev_atom,
                delta_S_conf_J_mol_K=s_conf,
                delta_G_mix_kJ_mol=dg_mix,
                hull_decomp_phases=decomp_map,
                n_chemsys_entries=n_sub_docs,
                note=f"Convex-hull projection over {n_sub_docs} cached DFT phases + ΔS_conf",
                n_atoms=n_atoms,
                delta_H_f_interval_80_kJ_mol=iv80,
                delta_H_f_interval_90_kJ_mol=iv90,
                uncertainty_mode="asymmetric_empirical_loo_residual_distribution",
            )
        except Exception as exc:
            log.debug("PhaseDiagram construction failed for %s: %s", formula, exc)

    # 4. Fallback: check JANAF standard formation enthalpy at 298.15 K if present
    try:
        jdb = default_db()
        tbl = jdb.get(formula, "cond", T=min(max(T_K, 298.15), 2000.0))
        df_g = tbl.dfG_at(min(max(T_K, tbl.T_range[0]), tbl.T_range[1]))
        df_h = tbl.dfH_at(min(max(T_K, tbl.T_range[0]), tbl.T_range[1]))
        return ConvexHullThermoEstimate(
            formula=formula,
            status="janaf_cea_ref",
            tier="Tier 1 (NIST-JANAF Finite-T)",
            delta_H_f_kJ_mol=float(df_h),
            delta_H_f_eV_atom=float(df_h) / (n_atoms * EV_PER_ATOM_TO_KJ_PER_MOL),
            delta_S_conf_J_mol_K=s_conf,
            delta_G_mix_kJ_mol=float(df_g) - T_K * (s_conf / 1000.0),
            note=f"JANAF table {tbl.table_id}",
        )
    except Exception:
        pass

    return ConvexHullThermoEstimate(
        formula=formula, status="missing", tier="No Cached Sub-System Entries",
        delta_H_f_kJ_mol=None, delta_H_f_eV_atom=None, delta_S_conf_J_mol_K=s_conf,
        delta_G_mix_kJ_mol=None, n_chemsys_entries=n_sub_docs,
        note=f"No DFT sub-system or JANAF entry found for chemical system {'-'.join(sorted(el_syms))}",
    )


def process_chamber_partial_pressures(
    method_family: str | NOMADMethodFamily,
    atmosphere_kind: str = "air",
    pressure_mtorr: float | None = None,
) -> dict[str, float]:
    """Compute physical gas partial pressures (bar) from actual process regime & pressure."""
    mf = method_family.value if isinstance(method_family, NOMADMethodFamily) else str(method_family)
    atm = (atmosphere_kind or "unspecified").lower()

    if pressure_mtorr is not None and pressure_mtorr > 0:
        p_tot_bar = float(pressure_mtorr) * MTORR_TO_BAR
    elif mf == NOMADMethodFamily.MOLECULAR_BEAM_EPITAXY.value:
        p_tot_bar = 1e-9  # ~1e-6 Torr MBE UHV default
    elif mf in (NOMADMethodFamily.PULSED_LASER_DEPOSITION.value, NOMADMethodFamily.SPUTTER_DEPOSITION.value):
        p_tot_bar = 5e-5  # ~40 mTorr typical PVD background
    elif mf == NOMADMethodFamily.ATOMIC_LAYER_DEPOSITION.value:
        p_tot_bar = 1e-3  # ~1 Torr / ~1 mbar ALD reactor
    elif "vacuum" in atm or "ampoule" in atm:
        p_tot_bar = 1e-5
    elif "air" in atm:
        p_tot_bar = 1.01325
    else:
        p_tot_bar = 1.0

    pp: dict[str, float] = {}
    if "air" in atm:
        pp["O2"] = 0.2095 * p_tot_bar
        pp["N2"] = 0.7809 * p_tot_bar
        pp["CO2"] = max(4e-4 * p_tot_bar, 1e-6)
        pp["H2O"] = max(1e-2 * p_tot_bar, 1e-6)
    elif "oxygen" in atm or "o2" in atm or "o3" in atm:
        pp["O2"] = p_tot_bar
        pp["O3"] = 0.1 * p_tot_bar
        pp["CO2"] = max(4e-4 * p_tot_bar, 1e-6)
        pp["H2O"] = max(1e-4 * p_tot_bar, 1e-6)
    elif "inert" in atm or "argon" in atm or "nitrogen" in atm or "vacuum" in atm or "uhv" in atm:
        # Residual trace gas activity in inert/vacuum chamber drives carbonate/volatile gas release
        pp["O2"] = min(1e-6, 0.05 * p_tot_bar)
        pp["CO2"] = min(1e-6, 0.05 * p_tot_bar)
        pp["H2O"] = min(1e-6, 0.05 * p_tot_bar)
    elif "h2" in atm or "forming" in atm or "reduc" in atm:
        pp["H2"] = 0.05 * p_tot_bar
        pp["H2O"] = min(1e-5, 1e-5 * p_tot_bar)
        pp["O2"] = 1e-18
        pp["CO2"] = min(1e-6, 0.05 * p_tot_bar)

    # Default any evolved byproduct gas in the reactor to total chamber pressure scale (not fixed 1 bar!)
    pp["_default_evolved_bar"] = min(max(p_tot_bar, 1e-8), 1.0)
    return pp


def evaluate_process_physics(
    target: str,
    precursors: list[str],
    method_family: str | NOMADMethodFamily = NOMADMethodFamily.BULK_SOLID_STATE,
    T_C: float | None = 900.0,
    duration_min: float | None = 600.0,
    pressure_mtorr: float | None = None,
    atmosphere_kind: str = "air",
    optional_species: tuple[str, ...] | None = None,
    containment_kind: str | None = None,
    optional_reactants: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Unified, zero-hardcoded-rule process-physics evaluation over NOMAD method families."""
    T_eval_C = float(T_C) if T_C is not None else 800.0
    T_K = max(T_eval_C + 273.15, 298.15)
    mf = method_family.value if isinstance(method_family, NOMADMethodFamily) else str(method_family)
    atm_low = (atmosphere_kind or "").lower()
    bal_atm = (
        "reducing_H2" if ("reduc" in atm_low or "h2" in atm_low or "forming" in atm_low)
        else "air" if "air" in atm_low
        else "oxygen" if ("oxygen" in atm_low or "o2" in atm_low or "o3" in atm_low)
        else "vacuum" if ("vac" in atm_low or "uhv" in atm_low)
        else "inert" if ("inert" in atm_low or "argon" in atm_low or "nitrogen" in atm_low)
        else None
    )

    # 1. Stoichiometric mass conservation
    balanced = None
    bal_error = None
    if precursors:
        try:
            kwargs: dict[str, Any] = {"atmosphere_kind": bal_atm, "containment_kind": containment_kind}
            if optional_species is not None:
                kwargs["optional_species"] = optional_species
                kwargs["check_plausibility"] = False
            if optional_reactants is not None:
                kwargs["optional_reactants"] = optional_reactants
            balanced = balance_with_optional(precursors, target, **kwargs)
        except Exception:
            try:
                balanced = balance_reaction(precursors, [target], target=target)
            except Exception as exc:
                bal_error = str(exc)

    # 2. Process-pressure partial pressures
    pp = process_chamber_partial_pressures(mf, atmosphere_kind=atmosphere_kind, pressure_mtorr=pressure_mtorr)
    default_gas_p = pp.pop("_default_evolved_bar", 1.0)

    # 3. Evaluate Tier-1 Finite-T JANAF/CEA AND Tier-2/2B Convex-Hull + Configurational Mixing
    target_hull = estimate_compound_thermo(target, T_K=T_K)
    dG_eff_kJ: float | None = None
    dH_0k_kJ: float | None = None
    thermo_tier = target_hull.tier
    finite_T_dG: float | None = None
    missing_species: list[str] = []
    thermo_uncertainty: dict[str, Any] | None = None

    if balanced is not None:
        reac = balanced.reactants
        prod = balanced.products

        # Attempt finite-T JANAF/CEA first
        spec = lambda f: SpeciesSpec(f, "gas" if f in GAS_SPECIES and f != target else "condensed")
        coeff = {**{f: -c for f, c in reac.items()}, **prod}
        gas_pp = {
            g: pp.get(g, default_gas_p)
            for g in coeff
            if spec(g).phase == "gas"
        }
        r_ft = reaction_gibbs([spec(f) for f in reac], [spec(f) for f in prod], [T_K],
                              gas_partial_pressures_bar=gas_pp, coefficients=coeff, target=target)
        if r_ft.status in ("ok", "partial") and r_ft.dG_kJ and r_ft.dG_kJ[0] is not None:
            finite_T_dG = float(r_ft.dG_kJ[0])
            dG_eff_kJ = finite_T_dG
            thermo_tier = r_ft.tier

        # Compute Convex-Hull + Configurational Mixing reaction free energy across reactants & products
        tot_reac_H = 0.0
        tot_prod_G = 0.0
        hull_ok = True
        species_tiers = []
        proxy_terms: list[tuple[str, float, float]] = []
        for f, nu in reac.items():
            est = estimate_compound_thermo(f, T_K=T_K)
            if est.delta_H_f_kJ_mol is None:
                hull_ok = False
                missing_species.append(f)
            else:
                tot_reac_H += nu * est.delta_H_f_kJ_mol
                species_tiers.append(est.status)
                if est.status == "convex_hull_mixing":
                    proxy_terms.append((f, -float(nu), est.n_atoms))
        for f, nu in prod.items():
            est = estimate_compound_thermo(f, T_K=T_K)
            if est.delta_H_f_kJ_mol is None:
                hull_ok = False
                missing_species.append(f)
            else:
                # For gas products include standard gas entropy (~130 J/(mol*K) ~ -TΔS_gas + RT ln(p))
                if f in GAS_SPECIES and f != target:
                    p_g = max(pp.get(f, default_gas_p), 1e-12)
                    g_est = est.delta_H_f_kJ_mol - T_K * 0.130 + (R * T_K / 1000.0) * math.log(p_g)
                else:
                    g_est = est.delta_G_mix_kJ_mol if est.delta_G_mix_kJ_mol is not None else est.delta_H_f_kJ_mol
                tot_prod_G += nu * g_est
                species_tiers.append(est.status)
                if est.status == "convex_hull_mixing":
                    proxy_terms.append((f, float(nu), est.n_atoms))

        if hull_ok:
            # Subtract gas-reactant RT ln p contribution for O2/H2/CO2 consumed from chamber
            gas_reac_corr = 0.0
            for f, nu in reac.items():
                if f in GAS_SPECIES:
                    p_g = max(pp.get(f, default_gas_p), 1e-12)
                    gas_reac_corr += nu * ((R * T_K / 1000.0) * math.log(p_g) - T_K * 0.130)
            dH_0k_kJ = tot_prod_G - tot_reac_H
            hull_rxn_dG = (tot_prod_G - (tot_reac_H + gas_reac_corr))
            if dG_eff_kJ is None:
                dG_eff_kJ = hull_rxn_dG
                thermo_tier = (
                    "Tier 2 (Exact DFT + Chamber P-Coupling)"
                    if target_hull.status == "exact_dft"
                    else target_hull.tier
                )
                thermo_uncertainty = propagate_hull_residual_uncertainty(dG_eff_kJ, proxy_terms)
            else:
                thermo_uncertainty = propagate_hull_residual_uncertainty(dG_eff_kJ, [])

    # 4. Homologous melting / transport kinetics ratio (pure physical ratio T / Tm, zero thresholds)
    tms = []
    for p in precursors:
        tm_k = get_precursor_melting_point_K(p)
        if tm_k and tm_k > 0:
            tms.append(tm_k)
    refractory_tm_K = max(tms) if tms else None
    homologous_ratio = (T_K / refractory_tm_K) if refractory_tm_K else None

    # Estimate chamber mean-free-path / pressure regime scale for vapor deposition
    p_bar_eff = pp.get("O2") or pp.get("H2") or default_gas_p
    return {
        "target": target,
        "method_family": mf,
        "T_C": T_eval_C,
        "T_K": T_K,
        "balanced_ok": balanced is not None,
        "balance_error": bal_error,
        "balanced_reaction": (
            {"reactants": balanced.reactants, "products": balanced.products} if balanced else None
        ),
        "target_thermo": target_hull.to_dict(),
        "delta_G_eff_kJ_mol": round(dG_eff_kJ, 2) if dG_eff_kJ is not None else None,
        "delta_G_finite_T_janaf_kJ_mol": round(finite_T_dG, 2) if finite_T_dG is not None else None,
        "thermo_tier": thermo_tier,
        "thermo_uncertainty": thermo_uncertainty,
        "missing_species": missing_species,
        "effective_chamber_gas_bar": p_bar_eff,
        "refractory_precursor_Tm_K": round(refractory_tm_K, 1) if refractory_tm_K else None,
        "homologous_T_over_Tm": round(homologous_ratio, 3) if homologous_ratio else None,
        "duration_min": duration_min,
    }
