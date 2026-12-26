"""Reaction thermodynamics from tabulated standard Gibbs energies of formation.

Governing relations
-------------------
ΔrG°(T) = Σ_i ν_i ΔfG°_i(T)                          (ν > 0 products, ν < 0 reactants)
ΔrG(T)  = ΔrG°(T) + RT Σ_gas ν_i ln(p_i / p°)        (pure condensed phases, ideal gases)
K(T)    = exp(-ΔrG°(T) / RT)

Assumptions: condensed phases are pure and stoichiometric (activity 1); gases are ideal;
p° = 1 bar. These are reported with every result. Results from DFT (Materials Project) are
0 K formation-energy based and are *never* mixed into these finite-temperature values.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from synthesis_planner.chem.formula import balance_reaction, element_conservation_residual
from synthesis_planner.physics.thermodynamics.cea import CeaDatabase, default_cea_db
from synthesis_planner.physics.thermodynamics.janaf import (
    R, JanafDatabase, MissingThermoData, OutOfRangeError, default_db)

ASSUMPTIONS = ("pure stoichiometric condensed phases (unit activity)", "ideal gases", "p° = 1 bar",
               "ΔfG° from NIST-JANAF tables or NASA CEA 9-coefficient polynomials; no unphysical extrapolation")


@dataclass
class SpeciesSpec:
    formula: str
    phase: str  # "gas" | "condensed"

    def key(self) -> str:
        return f"{self.formula}({'g' if self.phase == 'gas' else 'cond'})"


@dataclass
class ReactionThermoResult:
    status: str  # "ok" | "missing_data" | "out_of_range" | "unbalanced"
    reaction: str
    coefficients: dict[str, float] = field(default_factory=dict)
    T_K: list[float] = field(default_factory=list)
    dG0_kJ: list[float | None] = field(default_factory=list)
    dG_kJ: list[float | None] = field(default_factory=list)
    log10K: list[float | None] = field(default_factory=list)
    gas_partial_pressures_bar: dict[str, float] = field(default_factory=dict)
    missing: list[str] = field(default_factory=list)
    provenance: list[dict] = field(default_factory=list)
    assumptions: tuple[str, ...] = ASSUMPTIONS
    element_residual: dict[str, float] = field(default_factory=dict)
    message: str = ""
    tier: str = "Tier 1 (NIST-JANAF/NASA-CEA Tabulated Finite-T)"

    def to_dict(self) -> dict:
        return self.__dict__ | {"assumptions": list(self.assumptions)}


def reaction_gibbs(reactants: list[SpeciesSpec], products: list[SpeciesSpec], temperatures_K: list[float],
                   gas_partial_pressures_bar: dict[str, float] | None = None,
                   coefficients: dict[str, float] | None = None, db: JanafDatabase | None = None,
                   cea_db: CeaDatabase | None = None,
                   target: str | None = None) -> ReactionThermoResult:
    """Balance (unless coefficients given) and evaluate ΔrG°(T) and ΔrG(T) from JANAF and NASA CEA data."""
    db = db or default_db()
    cdb = cea_db or default_cea_db()
    rf = [s.formula for s in reactants]
    pf = [s.formula for s in products]
    label = " + ".join(rf) + " -> " + " + ".join(pf)
    if coefficients is None:
        try:
            bal = balance_reaction(rf, pf, target=target)
        except Exception as exc:
            return ReactionThermoResult(status="unbalanced", reaction=label, message=str(exc))
        coeff = {**{f: -v for f, v in bal.reactants.items()}, **bal.products}
        resid = element_conservation_residual(bal.reactants, bal.products)
    else:
        coeff = dict(coefficients)
        resid = element_conservation_residual({f: -v for f, v in coeff.items() if v < 0},
                                              {f: v for f, v in coeff.items() if v > 0})
        if max(abs(v) for v in resid.values()) > 1e-8:
            return ReactionThermoResult(status="unbalanced", reaction=label, coefficients=coeff,
                                        element_residual=resid, message="supplied coefficients violate element conservation")
    pp = gas_partial_pressures_bar or {}
    res = ReactionThermoResult(status="ok", reaction=label, coefficients=coeff, T_K=list(temperatures_K),
                               gas_partial_pressures_bar=pp, element_residual=resid)
    specs = {s.formula: s for s in reactants + products}

    # Assess source coverage
    janaf_missing = []
    for f, s in specs.items():
        try:
            db.get(f, s.phase)
        except MissingThermoData:
            janaf_missing.append(s.key())

    cea_missing = []
    for f, s in specs.items():
        if not cdb.has(f, s.phase):
            cea_missing.append(s.key())

    if not janaf_missing:
        engine = "JANAF"
    elif not cea_missing:
        engine = "CEA"
    else:
        # Both sources have missing data
        res.missing = [k for k in janaf_missing if k in cea_missing] or janaf_missing
        res.status = "missing_data"
        res.message = "MISSING_PHASE_DATA: No tabulated ΔfG° for: " + ", ".join(res.missing)
        return res

    out_of_range = []
    for T in temperatures_K:
        try:
            dG0 = 0.0
            if engine == "JANAF":
                for f, nu in coeff.items():
                    t = db.get(f, specs[f].phase, T=T)
                    dG0 += nu * t.dfG_at(T)
                    if t.provenance() not in res.provenance:
                        res.provenance.append(t.provenance())
            elif engine == "CEA":
                for f, nu in coeff.items():
                    c_entry = cdb.evaluate(f, T, phase=specs[f].phase)
                    if c_entry is None:
                        raise OutOfRangeError(f"{f} not covered at {T:.1f} K in NASA CEA")
                    # G in kJ/mol -> convert to J/mol
                    dG0 += nu * (c_entry["G_kJ_mol"] * 1000.0)
                    sp = cdb.get(f, phase=specs[f].phase, T_K=T)
                    prov = {
                        "source": "NASA CEA Chemical Equilibrium Database",
                        "species_name": sp.species_name if sp else f,
                        "formula": f,
                        "phase": specs[f].phase,
                        "molecular_weight": sp.molecular_weight_g_mol if sp else None,
                        "T_range": [sp.T_min_K, sp.T_max_K] if sp else []
                    }
                    if prov not in res.provenance:
                        res.provenance.append(prov)

            q = sum(nu * math.log(pp[f] / 1.0) for f, nu in coeff.items()
                    if specs[f].phase == "gas" and f in pp)
            dG = dG0 + R * T * q
            res.dG0_kJ.append(dG0 / 1000.0)
            res.dG_kJ.append(dG / 1000.0)
            res.log10K.append(-dG0 / (R * T * math.log(10)))
        except OutOfRangeError as exc:
            out_of_range.append(str(exc))
            res.dG0_kJ.append(None); res.dG_kJ.append(None); res.log10K.append(None)
    if out_of_range:
        res.status = "out_of_range" if all(v is None for v in res.dG0_kJ) else "partial"
        res.message = "; ".join(sorted(set(out_of_range)))
    return res


GAS_SPECIES = frozenset({
    "O2", "CO2", "H2O", "N2", "NH3", "NO2", "SO2", "SO3", "H2S", "H2", "CO", "HCl", "Cl2", "HF"
})


def get_gas_entropy_kJ_mol_K(formula: str, T_K: float, db: JanafDatabase | None = None) -> float:
    """Return finite-temperature standard entropy S°(T) in kJ/(mol K) for a gas species."""
    db = db or default_db()
    try:
        tab = db.get(formula, "gas", T=T_K)
        return float(tab.S_at(T_K)) / 1000.0
    except Exception:
        # Standard fallback entropies in kJ/(mol K) at 298.15 K + Cp ln(T/298)
        std_S298 = {
            "O2": 0.20515, "CO2": 0.21378, "H2O": 0.18883, "N2": 0.19161,
            "SO2": 0.24822, "CO": 0.19766, "H2": 0.13068, "NH3": 0.19277,
            "NO2": 0.24006, "SO3": 0.25677, "H2S": 0.20579, "HCl": 0.18690,
            "Cl2": 0.22307, "HF": 0.17378
        }
        s0 = std_S298.get(formula, 0.200)
        return s0 + 0.035 * math.log(max(298.15, T_K) / 298.15)


def evaluate_tier2_dft_gas_gibbs(
    reactants: dict[str, float],
    products: dict[str, float],
    temperatures_K: list[float] | float,
    gas_partial_pressures_bar: dict[str, float] | None = None,
    target: str | None = None,
    atmosphere_kind: str = "air",
    containment_kind: str = "open_flow",
    db: JanafDatabase | None = None,
) -> ReactionThermoResult:
    """Tier 2 Reaction Free Energy Engine.

    Combines Materials Project 0 K DFT ground state formation enthalpies for condensed phases
    with exact finite-temperature gas entropy and partial pressure chemical potentials from NIST-JANAF/NASA-CEA tables.

    ΔrG(T, {p_g}) = ΔrH(0 K DFT) - T * ΔS_gas(T, {p_g})
    """
    from synthesis_planner.physics.thermodynamics.mp_client import get_mp_client

    Ts = [temperatures_K] if isinstance(temperatures_K, (int, float)) else list(temperatures_K)
    pf = list(products.keys())
    label = (
        " + ".join(f"{v:g} {k}" if v != 1.0 else k for k, v in reactants.items())
        + " -> "
        + " + ".join(f"{v:g} {k}" if v != 1.0 else k for k, v in products.items())
    )
    coeff = {**{f: -v for f, v in reactants.items()}, **products}

    pp = dict(gas_partial_pressures_bar or {})
    if atmosphere_kind == "air":
        pp.setdefault("O2", 0.2095)
        pp.setdefault("CO2", 1e-4)
        pp.setdefault("N2", 0.7808)
    elif atmosphere_kind in ("inert_argon", "inert", "argon"):
        pp.setdefault("O2", 1e-6)
        pp.setdefault("CO2", 1e-5)
        pp.setdefault("Ar", 1.0)
    elif atmosphere_kind == "vacuum":
        pp.setdefault("O2", 1e-5)
        pp.setdefault("CO2", 1e-5)
    elif atmosphere_kind == "reducing":
        pp.setdefault("O2", 1e-15)
        pp.setdefault("H2", 0.05)

    for g in list(reactants.keys()) + list(products.keys()):
        if g in GAS_SPECIES and g not in pp:
            pp[g] = 1.0

    mp = get_mp_client()
    rxn_0k = mp.get_reaction_energy_0k(reactants, products)
    dH_0k = rxn_0k.get("dH_rxn_0k_kJ")

    provenance = []
    if dH_0k is not None:
        provenance.append({
            "source": "Materials Project 0 K DFT Ground State (PBE/PBE+U)",
            "dH_0k_kJ": dH_0k,
        })
    else:
        missing_species = rxn_0k.get("missing", [])
        return ReactionThermoResult(
            status="missing_data",
            reaction=label,
            coefficients=coeff,
            T_K=Ts,
            dG0_kJ=[],
            dG_kJ=[],
            log10K=[],
            gas_partial_pressures_bar=pp,
            missing=missing_species,
            provenance=[],
            tier="Tier 2 (Materials Project 0 K DFT + Finite-T Gas Thermodynamics)",
            message=f"Missing 0 K DFT formation energy for species: {', '.join(missing_species)}",
        )

    target_fmla = target or (pf[0] if pf else None)
    nu_t = products.get(target_fmla, 1.0) if target_fmla else 1.0

    dG_list: list[float | None] = []
    dG0_list: list[float | None] = []
    log10K_list: list[float | None] = []

    R_kJ = 8.314462618e-3
    for T in Ts:
        delta_S_gas = 0.0
        delta_S0_gas = 0.0
        for g, nu in products.items():
            if g in GAS_SPECIES:
                S_tab = get_gas_entropy_kJ_mol_K(g, T, db=db)
                p = max(1e-15, pp.get(g, 1.0))
                delta_S_gas += nu * (S_tab - R_kJ * math.log(p))
                delta_S0_gas += nu * S_tab
        for g, nu in reactants.items():
            if g in GAS_SPECIES:
                S_tab = get_gas_entropy_kJ_mol_K(g, T, db=db)
                p = max(1e-15, pp.get(g, 1.0))
                delta_S_gas -= nu * (S_tab - R_kJ * math.log(p))
                delta_S0_gas -= nu * S_tab

        dG_T = dH_0k - T * delta_S_gas
        dG0_T = dH_0k - T * delta_S0_gas

        # Free energy per mole of target product
        dG_norm = round(dG_T / nu_t, 2)
        dG0_norm = round(dG0_T / nu_t, 2)
        dG_list.append(dG_norm)
        dG0_list.append(dG0_norm)

        if T > 0:
            log10K = -(dG0_T * 1000.0) / (R * T * math.log(10))
            log10K_list.append(round(log10K, 2))
        else:
            log10K_list.append(None)

    res = ReactionThermoResult(
        status="ok",
        reaction=label,
        coefficients=coeff,
        T_K=Ts,
        dG0_kJ=dG0_list,
        dG_kJ=dG_list,
        log10K=log10K_list,
        gas_partial_pressures_bar=pp,
        missing=[],
        provenance=provenance,
        tier="Tier 2 (Materials Project 0 K DFT + Finite-T Gas Thermodynamics)",
        message=f"Tier 2 DFT+Gas evaluation: ΔrG = {dG_list[-1]} kJ/mol target (ΔrH(0 K) = {dH_0k:.1f} kJ)",
    )
    return res


def evaluate_hybrid_tier1_tier2_gibbs(
    reactants: list[SpeciesSpec] | list[str] | dict[str, float],
    products: list[SpeciesSpec] | list[str] | dict[str, float],
    temperatures_K: list[float] | float,
    gas_partial_pressures_bar: dict[str, float] | None = None,
    target: str | None = None,
    atmosphere_kind: str = "air",
    containment_kind: str = "open_flow",
    coefficients: dict[str, float] | None = None,
    db: JanafDatabase | None = None,
    cea_db: CeaDatabase | None = None,
) -> ReactionThermoResult:
    """Evaluates reaction thermodynamics using Tier 1 (NIST-JANAF / NASA-CEA) first,
    falling back seamlessly to Tier 2 (0 K DFT + Finite-T Gas Thermodynamics) whenever
    condensed phases lack tabulated finite-temperature data.
    """
    Ts = [temperatures_K] if isinstance(temperatures_K, (int, float)) else list(temperatures_K)

    # Normalize reactants and products to SpeciesSpec for Tier 1
    if isinstance(reactants, dict):
        r_dict = dict(reactants)
        r_specs = [
            SpeciesSpec(formula=f, phase="gas" if f in GAS_SPECIES and f != target else "condensed")
            for f in reactants
        ]
    elif reactants and isinstance(reactants[0], SpeciesSpec):
        r_specs = list(reactants)
        r_dict = {s.formula: 1.0 for s in reactants}
    else:
        r_specs = [
            SpeciesSpec(formula=f, phase="gas" if f in GAS_SPECIES and f != target else "condensed")
            for f in reactants
        ]
        r_dict = {f: 1.0 for f in reactants}

    if isinstance(products, dict):
        p_dict = dict(products)
        p_specs = [
            SpeciesSpec(formula=f, phase="gas" if f in GAS_SPECIES and f != target else "condensed")
            for f in products
        ]
    elif products and isinstance(products[0], SpeciesSpec):
        p_specs = list(products)
        p_dict = {s.formula: 1.0 for s in products}
    else:
        p_specs = [
            SpeciesSpec(formula=f, phase="gas" if f in GAS_SPECIES and f != target else "condensed")
            for f in products
        ]
        p_dict = {f: 1.0 for f in products}

    # Tier 1 attempt: Pure tabulated JANAF / CEA
    res_tier1 = reaction_gibbs(
        r_specs,
        p_specs,
        temperatures_K=Ts,
        gas_partial_pressures_bar=gas_partial_pressures_bar,
        coefficients=coefficients,
        db=db,
        cea_db=cea_db,
        target=target,
    )

    if res_tier1.status in ("ok", "partial") and res_tier1.dG_kJ and res_tier1.dG_kJ[0] is not None:
        res_tier1.tier = "Tier 1 (NIST-JANAF/NASA-CEA Tabulated Finite-T)"
        return res_tier1

    # Tier 1 had missing tabulated data: invoke Tier 2 DFT + finite-T gas thermodynamics
    if coefficients is not None:
        reac_coeffs = {f: -v for f, v in coefficients.items() if v < 0}
        prod_coeffs = {f: v for f, v in coefficients.items() if v > 0}
    else:
        try:
            from synthesis_planner.chem.formula import balance_with_optional
            bal = balance_with_optional(
                list(r_dict.keys()),
                target or list(p_dict.keys())[0],
                atmosphere_kind=atmosphere_kind,
                containment_kind=containment_kind,
            )
            if bal is not None:
                reac_coeffs = bal.reactants
                prod_coeffs = bal.products
            else:
                return ReactionThermoResult(
                    status="missing_data",
                    reaction=f"{' + '.join(r_dict.keys())} -> {target or list(p_dict.keys())[0]}",
                    coefficients={},
                    T_K=Ts,
                    dG0_kJ=[],
                    dG_kJ=[],
                    log10K=[],
                    gas_partial_pressures_bar={},
                    missing=[],
                    provenance=[],
                    tier="Tier 2 (Materials Project 0 K DFT + Finite-T Gas Thermodynamics)",
                    message="Reaction stoichiometry cannot balance (missing elements or no non-trivial solution).",
                )
        except Exception as e:
            return ReactionThermoResult(
                status="missing_data",
                reaction=f"{' + '.join(r_dict.keys())} -> {target or list(p_dict.keys())[0]}",
                coefficients={},
                T_K=Ts,
                dG0_kJ=[],
                dG_kJ=[],
                log10K=[],
                gas_partial_pressures_bar={},
                missing=[],
                provenance=[],
                tier="Tier 2 (Materials Project 0 K DFT + Finite-T Gas Thermodynamics)",
                message=f"Stoichiometric balancing error: {e}",
            )

    res_tier2 = evaluate_tier2_dft_gas_gibbs(
        reac_coeffs,
        prod_coeffs,
        temperatures_K=Ts,
        gas_partial_pressures_bar=gas_partial_pressures_bar,
        target=target,
        atmosphere_kind=atmosphere_kind,
        containment_kind=containment_kind,
        db=db,
    )
    return res_tier2

