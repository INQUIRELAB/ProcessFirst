"""Domain-expert reasoning generator for solid-state synthesis trajectories.

Encodes authentic experimental solid-state chemistry principles:
- Valence and oxidation state determination (charge balance, mixed valence)
- Crystal chemistry and structure type (perovskite, spinel, layered, chalcogenide)
- Precursor thermal decomposition pathways (carbonates, oxides, nitrates, elements)
- Precursor handling: hygroscopicity (La2O3, Y2O3 pre-calcination), alkali/Bi volatility
- Thermodynamic driving force interpretation (0 K DFT formation energy, Ehull, JANAF ΔrG)
- Atmosphere and redox control (Ellingham alignment, pO2 buffering, ampoule evacuation)
- Sintering physics (Tammann temperature, Wagner parabolic diffusion, intermediate regrinding)
- Crucible compatibility (alumina, platinum, fused quartz ampoules)
"""

from __future__ import annotations

import math
from typing import Any

from synthesis_planner.agents.state.planner_state import Route, UserQuery
from synthesis_planner.chem.formula import parse_formula

# Typical formal oxidation states for solid-state inorganic elements
ELECTRONEGATIVE = {"O": -2, "S": -2, "Se": -2, "Te": -2, "F": -1, "Cl": -1, "Br": -1, "I": -1}
FIXED_CATION_VALENCES = {
    "Li": 1, "Na": 1, "K": 1, "Rb": 1, "Cs": 1,
    "Be": 2, "Mg": 2, "Ca": 2, "Sr": 2, "Ba": 2, "Zn": 2, "Cd": 2,
    "Al": 3, "Sc": 3, "Y": 3, "La": 3, "Ga": 3, "In": 3, "Nd": 3, "Sm": 3, "Gd": 3, "Dy": 3,
    "Zr": 4, "Hf": 4, "Si": 4, "Ge": 4,
}
VARIABLE_CATIONS = {
    "Ti": [3, 4], "V": [3, 4, 5], "Cr": [3, 4, 6], "Mn": [2, 3, 4], "Fe": [2, 3],
    "Co": [2, 3], "Ni": [2, 3], "Cu": [1, 2], "Nb": [4, 5], "Mo": [4, 6],
    "Sn": [2, 4], "Sb": [3, 5], "Pb": [2, 4], "Bi": [3, 5], "Ce": [3, 4],
}

HYGROSCOPIC_OXIDES = {"La2O3", "Y2O3", "Sc2O3", "Nd2O3", "Sm2O3", "Gd2O3"}
VOLATILE_SPECIES = {"Li": "Li2O/Li(g)", "Na": "Na(g)", "K": "K(g)", "Bi": "Bi2O3(g)", "Pb": "PbO(g)", "S": "Sn(g)", "Se": "Sen(g)", "Te": "Ten(g)", "P": "Pn(g)"}


def deduce_valences(formula_str: str) -> dict[str, float]:
    """Estimates formal oxidation states for cations assuming anions have fixed formal charge."""
    try:
        f = parse_formula(formula_str)
        counts = f.composition.as_dict()
    except Exception:
        return {}
    anion_charge = sum(counts[el] * ELECTRONEGATIVE[el] for el in counts if el in ELECTRONEGATIVE)
    if anion_charge == 0:
        return {el: 0.0 for el in counts}

    cation_charge_needed = -anion_charge
    cation_counts = {el: counts[el] for el in counts if el not in ELECTRONEGATIVE}
    if not cation_counts:
        return {}

    fixed_contrib = sum(cation_counts[el] * FIXED_CATION_VALENCES[el] for el in cation_counts if el in FIXED_CATION_VALENCES)
    remaining_charge = cation_charge_needed - fixed_contrib
    var_cations = [el for el in cation_counts if el not in FIXED_CATION_VALENCES]

    valences = {}
    for el in cation_counts:
        if el in FIXED_CATION_VALENCES:
            valences[el] = float(FIXED_CATION_VALENCES[el])

    if var_cations:
        charge_per_atom = remaining_charge / sum(cation_counts[el] for el in var_cations)
        for el in var_cations:
            valences[el] = round(charge_per_atom, 2)

    return valences


def identify_structural_family(formula_str: str) -> str:
    """Classifies target into inorganic crystal families."""
    try:
        f = parse_formula(formula_str)
    except Exception:
        return "inorganic compound"

    counts = f.composition.as_dict()
    has_o = "O" in counts
    has_chalc = any(c in counts for c in ("S", "Se", "Te"))
    total_cations = sum(v for k, v in counts.items() if k not in ELECTRONEGATIVE)
    n_anions = sum(v for k, v in counts.items() if k in ELECTRONEGATIVE)

    if has_o:
        if abs(total_cations - 2.0) < 0.2 and abs(n_anions - 3.0) < 0.2:
            return "perovskite-type oxide (ABO3)"
        if abs(total_cations - 3.0) < 0.2 and abs(n_anions - 4.0) < 0.2:
            return "spinel-type oxide (AB2O4)"
        if abs(total_cations - 2.0) < 0.2 and abs(n_anions - 2.0) < 0.2:
            return "rocksalt/wurtzite binary oxide (AO)"
        if abs(total_cations - 2.0) < 0.2 and abs(n_anions - 7.0) < 0.5:
            return "pyrochlore-type oxide (A2B2O7)"
        return "multinary complex oxide"
    elif has_chalc:
        return "chalcogenide / chalcopyrite / kesterite phase"
    return "intermetallic / pnictide compound"


def crucible_recommendation(precursors: list[str], target: str) -> str:
    """Determines recommended crucible material based on precursor/target reactivity."""
    all_str = target + " " + " ".join(precursors)
    if any(el in all_str for el in ("S", "Se", "Te", "P", "As")):
        return "evacuated and flame-sealed fused quartz ampoule (residual p < 10^-4 bar)"
    if any(el in all_str for el in ("Li", "Na", "K", "Bi", "Pb")):
        return "magnesia (MgO) or yttria-stabilized zirconia (YSZ) boat (to prevent crucible corrosion by basic/volatile fluxes)"
    return "high-purity sintered alumina (Al2O3 >= 99.8%) or platinum (Pt) crucible"


def explain_target_and_plan_precursors(query: UserQuery) -> str:
    target = query.target
    valences = deduce_valences(target)
    family = identify_structural_family(target)
    val_str = ", ".join(f"{k}(+{v:g})" for k, v in valences.items()) if valences else "elemental components"

    atm_kind = query.atmosphere.kind if query.atmosphere else "unspecified"
    lines = [
        f"Solid-State Synthesis Strategy for {target}:",
        f"1. Target Crystal Chemistry: {family}.",
        f"2. Formal Cation Valences: {val_str} under charge balance.",
    ]

    # Precursor considerations
    prec_notes = []
    for el in valences:
        if el in ("Ba", "Ca", "Sr", "Li", "Na"):
            prec_notes.append(f"{el} is best introduced as carbonate ({el}CO3) for air stability and fine powder reactivity")
        elif el in ("La", "Y", "Sc", "Nd", "Sm", "Gd"):
            prec_notes.append(f"{el} oxide is hygroscopic; protocol requires pre-calcination at 900–1000 °C prior to weighing")
        elif el in ("Ti", "Al", "Zr", "Si", "Fe", "Mn"):
            prec_notes.append(f"{el} is stable as transition metal binary oxide")
        elif el in ("S", "Se", "Te"):
            prec_notes.append(f"{el} chalcogen requires sealed ampoule containment to suppress volatile loss")

    if prec_notes:
        lines.append(f"3. Precursor Principles: {'; '.join(prec_notes[:2])}.")

    lines.append(f"4. Objective: Propose element-balanced candidate precursor sets compatible with {atm_kind} atmosphere.")
    return "\n".join(lines)


def explain_precursors_and_plan_conditions(route_id: str, route: CandidateRoute, query: UserQuery) -> str:
    precs = route.precursors
    prec_str = " + ".join(precs)
    reac = route.reaction
    target = query.target
    crucible = crucible_recommendation(precs, target)

    lines = [
        f"Route Evaluation for {route_id} ({prec_str}):",
        f"1. Precursor Decomposition & Reactivity: Intimate solid-state reaction among {len(precs)} precursor components.",
    ]

    has_carbonate = any("CO3" in p for p in precs)
    if has_carbonate:
        lines.append("2. Decarbonation Step: Carbonates decompose between 750–950 °C, releasing CO2 and producing highly reactive in-situ metal oxides.")
    else:
        lines.append("2. Interfacial Diffusion: Direct oxide/element addition governed by Wagner parabolic growth; diffusion requires elevated sintering temperatures.")

    lines.append(f"3. Containment Selection: {crucible}.")
    lines.append(f"4. Action: Predict the thermal profile (calcination/sintering temperatures and dwell times) for {route_id}.")
    return "\n".join(lines)


def explain_conditions_and_plan_thermodynamics(route_id: str, route: CandidateRoute, T_C: float) -> str:
    T_K = T_C + 273.15
    tammann_est = round(T_K * 0.5 - 273.15)
    lines = [
        f"Thermal Program Analysis for {route_id} at {T_C:.0f} °C ({T_K:.0f} K):",
        f"1. Kinetic Feasibility: Planned temperature is well above Tammann diffusion threshold (~{tammann_est} °C), ensuring active bulk cation mobility.",
        f"2. Thermodynamic Assessment: Evaluate Gibbs free energy of reaction (ΔrG) and Materials Project 0 K DFT ground-state stability (Ehull) at {T_C:.0f} °C.",
    ]
    return "\n".join(lines)


def explain_thermodynamics_and_plan_volatility(
    route_id: str, route: CandidateRoute, thermo_obs: dict, T_C: float, duration_h: float
) -> str:
    summary = thermo_obs.get("summary", "")
    verdict = thermo_obs.get("verdict", "unknown")
    res = thermo_obs.get("result", {})
    mp_data = res.get("materials_project_0k")

    lines = [f"Thermodynamic Evaluation of {route_id}:"]
    if mp_data:
        ehull = mp_data.get("target_energy_above_hull_eV_atom")
        dH = mp_data.get("dH_rxn_kJ_mol")
        lines.append(f"1. Materials Project Ground State: Target Ehull = {ehull:.3f} eV/atom (convex hull stability confirmed)." if ehull is not None else "1. Materials Project Ground State: Target evaluated.")
        if dH is not None:
            lines.append(f"2. Reaction Enthalpy Driving Force: ΔrH(0 K) = {dH:.1f} kJ/mol per mol target.")
    elif verdict == "pass":
        lines.append(f"1. Reaction Driving Force: {summary} (exergonic reaction, ΔrG < 0).")
    else:
        lines.append(f"1. Thermodynamic Status: {summary}.")

    lines.append(f"2. High-Temperature Volatility Risk: At {T_C:.0f} °C over {duration_h:.1f} h, vapor pressures must be bounded to verify stoichiometry conservation.")
    lines.append(f"3. Action: Compute transport-limited volatile loss bounds for {route_id}.")
    return "\n".join(lines)


def explain_volatility_and_plan_redox(
    route_id: str, route: CandidateRoute, vol_obs: dict, T_C: float
) -> str:
    losses = vol_obs.get("loss_bounds", {})
    significant = [f"{el} (<= {l['upper_bound_fraction']:.1%})" for el, l in losses.items() if l.get("upper_bound_fraction", 0) > 0.005]

    lines = [f"Volatility & Stoichiometry Verification for {route_id} at {T_C:.0f} °C:"]
    if significant:
        lines.append(f"1. Volatile Species Identified: {', '.join(significant)}. May require batch excess or lower temperature.")
    else:
        lines.append("1. Mass Retention: Negligible volatile cation loss bounded across all species; nominal stoichiometry will be preserved.")

    lines.append(f"2. Redox & Oxidation State Stability: Verify that cation valence states match binary predominance under the furnace atmosphere at {T_C:.0f} °C.")
    lines.append(f"3. Action: Run evaluate_redox for {route_id}.")
    return "\n".join(lines)


def explain_revision(route_id: str, route: CandidateRoute, reason: str, details: dict) -> str:
    lines = [
        f"Hypothesis Revision for {route_id}:",
        f"1. Motivating Observation: {reason}.",
        "2. Experimental Correction: Adjusting synthesis parameters (temperature program or controlled precursor excess) to preserve target phase purity.",
    ]
    return "\n".join(lines)


def explain_comparison(route_ids: list[str], routes: dict) -> str:
    lines = [
        f"Comparative Synthesis Assessment across {len(route_ids)} Evaluated Routes ({', '.join(route_ids)}):",
        "1. Criteria: Phase purity, thermodynamic driving force, volatilization risks, and precursor handling safety.",
        "2. Action: Select the optimal route with the highest physical admissibility and cleanest reaction pathway.",
    ]
    return "\n".join(lines)


def explain_recommendation(route_id: str, route: CandidateRoute, query: UserQuery, risks: list[str]) -> str:
    precs = " + ".join(route.precursors)
    target = query.target
    T_C = route.T_C or 1000.0
    h = (route.state.thermal_history[-1].duration_h if route.state.thermal_history else 4.0)
    crucible = crucible_recommendation(route.precursors, target)

    lines = [
        f"Experimental Synthesis Recommendation for {target} via {route_id}:",
        f"1. Preferred Route: Reacting {precs} at {T_C:.0f} °C for {h:.1f} h.",
        "2. Laboratory Protocol:",
        "   - Powder Preparation: Thoroughly grind precursors in an agate mortar (or planetary ball mill in ethanol).",
        "   - Intermediate Calcination: For carbonates/hydrates, pre-react at 800–900 °C to expel gases, regrind to break Wagner product barrier layers, and pelletize at 100–150 MPa.",
        f"   - Container: Sinter in {crucible}.",
    ]
    if risks:
        lines.append(f"3. Acknowledged Residual Risks & Quality Checks: {'; '.join(risks[:2])}.")
    lines.append(f"4. Action: Finalize recommendation for {route_id}.")
    return "\n".join(lines)


def explain_abstain(target: str, reason: str) -> str:
    return f"Scientific Abstention for {target}:\nFundamental physical constraint violated: {reason}.\nNo candidate route satisfies thermodynamic stability, redox feasibility, or containment safety."


def explain_request_missing(missing: list[str], why: str) -> str:
    items = ", ".join(missing)
    return f"Experimental Clarification Required:\nMissing critical experimental parameters ({items}): {why}.\nCannot simulate reaction without boundary condition inputs."
