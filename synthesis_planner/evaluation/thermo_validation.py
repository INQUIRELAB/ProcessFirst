"""Validation of the thermodynamic backend.

1. JANAF internal consistency: ΔfG°(T) recomputed as ΔfH°(T) − T[S°(T) − Σ ν_el S°_el,ref(T)]
   for every compound with element reference tables available (checks parsing/interpretation).
2. Interpolation error: drop every second tabulated temperature, interpolate, compare.
3. Gibbs minimiser vs closed-form single-reaction equilibrium (CaCO3 = CaO + CO2 in Ar).
4. Gibbs minimiser vs Cantera multiphase equilibrium on identical JANAF data (independent
   algorithm, independent code base).
5. Redox predominance boundaries vs ΔrG°-derived equilibrium pO2 (two independent code paths).
Writes ``reports/validation/thermo_validation.json``.
"""

from __future__ import annotations

import json
import logging
import math

import numpy as np

from synthesis_planner.paths import REPORTS_DIR
from synthesis_planner.physics.thermodynamics.gibbs import minimize_gibbs, system_species
from synthesis_planner.physics.thermodynamics.janaf import R, JanafDatabase, MissingThermoData, OutOfRangeError, default_db
from synthesis_planner.physics.thermodynamics.potentials import GasPotentialSpec, predominance
from synthesis_planner.physics.thermodynamics.reactions import SpeciesSpec, reaction_gibbs

log = logging.getLogger(__name__)


def janaf_internal_consistency(db: JanafDatabase, temps=(298.15, 1000.0)) -> dict:
    refs = {}
    for (red, state), tabs in db.by_formula.items():
        if state == "ref" and len(tabs[0].composition) == 1:
            el, n = next(iter(tabs[0].composition.items()))
            refs[el] = (tabs[0], n)
    devs, n_checked, skipped = [], 0, 0
    worst = []
    for t in db.tables.values():
        if t.state == "ref" or not t.composition or not set(t.composition) <= set(refs):
            skipped += 1
            continue
        for T in temps:
            try:
                dS = t.S_at(T) - sum(a * refs[e][0].S_at(T) / refs[e][1] for e, a in t.composition.items())
                calc = t.dfH_at(T) - T * dS
                tab = t.dfG_at(T)
            except (OutOfRangeError, MissingThermoData):
                continue
            if not (math.isfinite(calc) and math.isfinite(tab)):
                continue
            d = abs(calc - tab) / 1000.0
            devs.append(d)
            n_checked += 1
            worst.append((d, t.table_id, t.formula, t.state, T))
    worst.sort(reverse=True)
    devs = np.array(devs)
    return {"n_checks": n_checked, "median_abs_dev_kJ": float(np.median(devs)), "p99_abs_dev_kJ": float(np.percentile(devs, 99)),
            "max_abs_dev_kJ": float(devs.max()), "frac_below_0.1kJ": float((devs < 0.1).mean()),
            "worst10": [dict(zip(("dev_kJ", "table", "formula", "state", "T"), w)) for w in worst[:10]]}


def interpolation_error(db: JanafDatabase) -> dict:
    errs = []
    for t in db.tables.values():
        m = np.isfinite(t.dfG)
        T, G = t.T[m], t.dfG[m]
        sel = (T >= 300) & (T <= 3000)
        T, G = T[sel], G[sel]
        if T.size < 5:
            continue
        coarse_T, coarse_G = T[::2], G[::2]
        mid = T[1::2][:-1] if T.size % 2 == 0 else T[1::2]
        midG = G[1::2][:len(mid)]
        inside = (mid > coarse_T.min()) & (mid < coarse_T.max())
        pred = np.interp(mid[inside], coarse_T, coarse_G)
        errs.extend(np.abs(pred - midG[inside]) / 1000.0)
    e = np.array(errs)
    return {"description": "dfG interpolation error with doubled spacing (~200 K); error at native spacing ~1/4 of this",
            "n": int(e.size), "median_kJ": float(np.median(e)), "p99_kJ": float(np.percentile(e, 99)), "max_kJ": float(e.max())}


def carbonate_analytic(db: JanafDatabase) -> list[dict]:
    """Li2CO3(c) = Li2O(c) + CO2(g) in Ar at P = 1 bar; closed form n_CO2 = n_Ar x/(1−x), x = K/P."""
    out = []
    for T in (900.0, 1000.0, 1100.0, 1200.0, 1300.0):
        species = [db.get("Li2CO3", "condensed", T), db.get("Li2O", "condensed", T), db.get("CO2", "gas"), db.get("Ar", "gas")]
        n_ar, n_caco3, P = 1.0, 1.0, 1.0
        b = {"Li": 2 * n_caco3, "C": n_caco3, "O": 3 * n_caco3, "Ar": n_ar}
        eq = minimize_gibbs(species, b, T, P)
        rg = reaction_gibbs([SpeciesSpec("Li2CO3", "condensed")], [SpeciesSpec("Li2O", "condensed"), SpeciesSpec("CO2", "gas")], [T])
        K = 10 ** rg.log10K[0]                  # = pCO2_eq / p°
        x = min(K / P, 1.0)                      # CO2 mole fraction if the carbonate partially decomposes
        n_co2_analytic = min(n_ar * x / (1 - x), n_caco3) if x < 1 else n_caco3
        n_co2 = eq.moles[eq.species.index("CO2")]
        out.append({"T_K": T, "K": K, "n_CO2_analytic": n_co2_analytic, "n_CO2_minimizer": n_co2,
                    "rel_err": abs(n_co2 - n_co2_analytic) / max(n_co2_analytic, 1e-30), "status": eq.status,
                    "kkt_stationarity": eq.kkt_stationarity_max, "kkt_phase_min": eq.kkt_phase_stability_min})
    return out


def _cantera_equilibrium(species, b: dict[str, float], T: float, P_bar: float) -> dict:
    import cantera as ct

    def thermo_block(t):
        Ts = [x for x in t.T if t.T_range[0] <= x <= t.T_range[1] and x > 0 and np.isfinite(t.dfG_at(x))]
        data = {float(x): float(t.dfG_at(x)) for x in Ts}
        return {"model": "piecewise-Gibbs", "h0": float(t.dfH_at(298.15)), "T0": 298.15, "dimensionless": False,
                "data": data, "T-min": float(min(Ts)), "T-max": float(max(Ts)), "reference-pressure": 1e5}

    gas = [t for t in species if t.is_gas]
    cond = [t for t in species if t.is_condensed]
    name = lambda t: f"{t.formula}_{t.table_id}".replace("-", "_").replace(",", "_")
    sp_yaml = [{"name": name(t), "composition": {k: float(v) for k, v in t.composition.items()}, "thermo": thermo_block(t),
                **({"equation-of-state": {"model": "constant-volume", "molar-volume": 1e-5}} if t.is_condensed else {})}
               for t in species]
    elements = sorted({e for t in species for e in t.composition})
    phases = [{"name": "gas", "thermo": "ideal-gas", "elements": elements, "species": [name(t) for t in gas],
               "state": {"T": T, "P": P_bar * 1e5}}]
    for t in cond:
        phases.append({"name": f"c_{name(t)}", "thermo": "fixed-stoichiometry", "elements": elements,
                       "species": [name(t)], "state": {"T": T, "P": P_bar * 1e5}})
    import yaml

    doc = yaml.safe_dump({"units": {"energy": "J", "quantity": "mol", "length": "m", "pressure": "Pa"},
                          "phases": phases, "species": sp_yaml}, sort_keys=False)
    sols = [ct.Solution(yaml=doc, name=ph["name"]) for ph in phases]
    # Initial amounts: distribute element inventory on gas species (any feasible start works for 'gibbs').
    mix = ct.Mixture([(s, 0.0) for s in sols])
    mix.T = T
    mix.P = P_bar * 1e5
    # build feasible initial composition by least squares over all species
    A = np.array([[t.composition.get(e, 0.0) for t in gas + cond] for e in elements])
    bvec = np.array([b.get(e, 0.0) for e in elements])
    from scipy.optimize import nnls

    n0, _ = nnls(A, bvec)
    moles = np.concatenate([n0[:len(gas)], n0[len(gas):]])
    gas_sol = sols[0]
    if n0[:len(gas)].sum() > 0:
        gas_sol.TPX = T, P_bar * 1e5, {name(t): max(n, 1e-20) for t, n in zip(gas, n0[:len(gas)])}
    mix = ct.Mixture([(sols[0], max(n0[:len(gas)].sum(), 1e-20))] + [(s, float(n)) for s, n in zip(sols[1:], n0[len(gas):])])
    mix.T = T
    mix.P = P_bar * 1e5
    mix.equilibrate("TP", solver="gibbs", max_steps=5000, max_iter=500)
    out = {}
    for i, s in enumerate(sols):
        n_phase = mix.phase_moles(i)
        for k, spn in enumerate(s.species_names):
            out[spn.rsplit("_", 2)[0] if False else spn] = float(n_phase * s.X[k])
    return out


def cantera_crosscheck(db: JanafDatabase) -> list[dict]:
    cases = [
        ("Li-C-O-Ar", {"Li": 2.0, "C": 1.0, "O": 3.0, "Ar": 1.0}, 1100.0, 1.0, {"Li", "C", "O", "Ar"}),
        ("Pb-S-Ar (PbS volatilisation)", {"Pb": 1.0, "S": 1.0, "Ar": 2.0}, 1300.0, 1.0, {"Pb", "S", "Ar"}),
        ("Fe-O-Ar", {"Fe": 2.0, "O": 3.0, "Ar": 5.0}, 1600.0, 1.0, {"Fe", "O", "Ar"}),
        ("Cu-O-Ar", {"Cu": 2.0, "O": 2.0, "Ar": 3.0}, 1300.0, 1.0, {"Cu", "O", "Ar"}),
    ]
    out = []
    for label, b, T, P, els in cases:
        species = system_species(db, els, T)
        eq = minimize_gibbs(species, b, T, P)
        try:
            ct_res = _cantera_equilibrium(species, b, T, P)
            ct_err = None
        except Exception as exc:  # report, never hide
            ct_res, ct_err = {}, f"{type(exc).__name__}: {exc}"
        name = lambda t: f"{t.formula}_{t.table_id}".replace("-", "_").replace(",", "_")
        rows = []
        max_abs = 0.0
        for t, n in zip(species, eq.moles):
            nc = ct_res.get(name(t))
            if nc is None:
                continue
            significant = max(n, nc) > 1e-6 * sum(b.values())
            diff = abs(n - nc)
            if significant:
                max_abs = max(max_abs, diff / max(n, nc))
                rows.append({"species": f"{t.formula}({t.state})", "n_minimizer": n, "n_cantera": nc})
        out.append({"system": label, "T_K": T, "P_bar": P, "n_species": len(species), "minimizer_status": eq.status,
                    "kkt_stationarity": eq.kkt_stationarity_max, "kkt_phase_min": eq.kkt_phase_stability_min,
                    "cantera_error": ct_err, "max_rel_diff_significant_species": max_abs if ct_res else None,
                    "species": rows})
    return out


def redox_paths(db: JanafDatabase) -> list[dict]:
    out = []
    couples = [("Fe", "FeO", 1273.15), ("Cu2O", "CuO", 1273.15), ("Ni", "NiO", 1273.15), ("Co", "CoO", 1273.15)]
    for red, ox, T in couples:
        try:
            t_ox = db.get(ox, "condensed")
            t_red = db.get(red, "condensed")
        except MissingThermoData:
            continue

        # path A: ΔrG° of  a red + O2 -> b ox   gives pO2_eq = exp(ΔrG°/RT)
        rg = reaction_gibbs([SpeciesSpec(red, "condensed"), SpeciesSpec("O2", "gas")], [SpeciesSpec(ox, "condensed")], [T])
        if rg.status != "ok":
            out.append({"couple": f"{red}/{ox}", "T_K": T, "status": rg.status, "message": rg.message})
            continue
        nu_o2 = -rg.coefficients["O2"]
        ln_po2_A = (rg.dG0_kJ[0] * 1000.0 / nu_o2) / (R * T)
        # path B: predominance — bisect pO2 where stable phase switches
        cation = [e for e in t_ox.composition if e != "O"][0]
        lo, hi = -40.0, 5.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            r = predominance(cation, T, GasPotentialSpec({"O2": 10 ** mid}), candidate_phases=[red, ox], include_vapour=False)
            if r.stable_phase == t_ox.reduced:
                hi = mid
            else:
                lo = mid
        out.append({"couple": f"{red}/{ox}", "T_K": T, "log10_pO2_reaction_path": ln_po2_A / math.log(10),
                    "log10_pO2_predominance_path": 0.5 * (lo + hi),
                    "abs_diff_log10": abs(ln_po2_A / math.log(10) - 0.5 * (lo + hi))})
    return out


def experimental_checks(db: JanafDatabase) -> list[dict]:
    """Comparison with an established experimental phase boundary (pre-registered tolerance 30 K)."""
    from scipy.optimize import brentq

    def dG(T):
        r = reaction_gibbs([SpeciesSpec("FeS2", "condensed")], [SpeciesSpec("FeS", "condensed"), SpeciesSpec("S2", "gas")], [T], db=db)
        if r.status != "ok":
            raise RuntimeError(r.message)
        return r.dG0_kJ[0]

    T = brentq(dG, 700.0, 1399.0, xtol=1e-3)
    ref = 1016.15
    return [{"check": "pyrite upper stability limit, FeS2 = FeS + 1/2 S2 at pS2 = 1 bar",
             "computed_K": T, "reference_K": ref, "reference": "Kullerud & Yoder 1959, Econ. Geol. 54, 533 (743 °C)",
             "abs_err_K": abs(T - ref), "tolerance_K": 30.0, "passed": abs(T - ref) <= 30.0,
             "note": "JANAF FeS is stoichiometric; natural pyrrhotite is Fe1-xS. Fe0.877S table excluded (see EXTERNAL_EXCLUSIONS)."}]


def lp_vs_minimizer(db: JanafDatabase) -> list[dict]:
    """Closed-system LP vapour pressures vs full Gibbs minimisation with a trace inert gas.

    When the condensed assemblage pins every potential, the LP pressures are exact and must equal
    the minimiser's partial pressures (x_i·P) up to the perturbation from the trace gas.
    """
    from synthesis_planner.physics.thermodynamics.closed_system import assemblage_and_vapour_bounds
    from synthesis_planner.physics.thermodynamics.gibbs import minimize_gibbs, system_species
    out = []
    for inv, T, gas_check in (({"Fe": 1.5, "S": 2.5}, 900.0, "S2"), ({"Pb": 1.0, "S": 1.0, "Fe": 1.0}, 1100.0, "Pb"),
                              ({"Cu": 1.0, "O": 0.75}, 1300.0, "O2")):
        lp = assemblage_and_vapour_bounds(inv, T, db=db)
        # Trace inert gas only: a large gas volume would evaporate the volatile element and change the assemblage.
        b = dict(inv); b["Ar"] = 1e-6
        sp = system_species(db, set(b), T)
        eq = minimize_gibbs(sp, b, T, P_bar=1.0)
        p_min = eq.gas_mole_fractions.get(gas_check, 0.0) * 1.0
        lo, hi = lp.vapour_bounds_bar.get(gas_check, (float("nan"), float("nan")))
        out.append({"inventory": inv, "T_K": T, "gas": gas_check, "lp_status": lp.status,
                    "lp_assemblage": lp.assemblage_mol, "lp_potentials_determined": lp.potentials_determined,
                    "lp_bounds_bar": [lo, hi], "minimizer_status": eq.status, "minimizer_p_bar": p_min,
                    "minimizer_condensed": eq.stable_condensed(),
                    "within_bounds": bool(lo * (1 - 1e-3) <= p_min <= hi * (1 + 1e-3)) if lo == lo else False,
                    "rel_diff_if_determined": abs(p_min - hi) / hi if lp.potentials_determined and hi > 0 else None})
    return out


def run() -> dict:
    db = default_db()
    res = {"n_tables_loaded": len(db.tables),
           "quarantined_tables": db.quarantined,
           "n_quarantined": len(db.quarantined),
           "janaf_internal_consistency": janaf_internal_consistency(db),
           "interpolation_error": interpolation_error(db),
           "carbonate_analytic": carbonate_analytic(db),
           "cantera_crosscheck": cantera_crosscheck(db),
           "redox_paths": redox_paths(db),
           "experimental_checks": experimental_checks(db),
           "lp_vs_minimizer": lp_vs_minimizer(db)}
    d = REPORTS_DIR / "validation"
    d.mkdir(parents=True, exist_ok=True)
    (d / "thermo_validation.json").write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    return res


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    r = run()
    ic = r["janaf_internal_consistency"]
    print("tables used:", r["n_tables_loaded"], "quarantined:", r["n_quarantined"],
          sorted({v["formula"] for v in r["quarantined_tables"].values()})[:40])
    print("JANAF consistency (post-quarantine):", {k: ic[k] for k in ic if k != "worst10"})
    for w in ic["worst10"][:6]:
        print("   worst:", w)
    print("interpolation:", r["interpolation_error"])
    for c in r["carbonate_analytic"]:
        print(f"Li2CO3 T={c['T_K']:.0f} status={c['status']} rel_err={c['rel_err']:.2e} kkt={c['kkt_stationarity']:.1e}")
    for c in r["cantera_crosscheck"]:
        print(f"Cantera {c['system']}: minimizer={c['minimizer_status']} max_rel_diff={c['max_rel_diff_significant_species']} err={c['cantera_error']}")
    for c in r["redox_paths"]:
        print("redox", c)
    for c in r["experimental_checks"] + r["lp_vs_minimizer"]:
        print(c)
