"""Regression tests for gas-phase boundary conditions, reaction plausibility, and elemental conservation.

Enforces:
1. Oxygen-assisted oxide formation in air (e.g., Li0.95CoO2, Fe2O3).
2. Proper handling/rejection when required oxygen is unsupplied in inert or sealed environments.
3. Carbonate decomposition in open air emitting CO2 without artificial CO generation.
4. Deterministic rejection (HARD_BLOCK) of chemically contradictory pathways,
   such as unreduced carbonates forming oxygen-free metallic carbides.
5. Strict element conservation (< 1e-8 residual) across all balanced equations.
6. Legitimate sealed-tube solid-state reactions (chalcogenides, halides) remain admissible.
7. Separation of HARD_BLOCK, UNKNOWN (missing thermochemistry), and ADMISSIBLE.
"""

import pytest

from synthesis_planner.agents.state.physical_state import Atmosphere, Containment
from synthesis_planner.agents.state.planner_state import PlannerState, Route, UserQuery
from synthesis_planner.agents.tools.executor import ToolExecutor
from synthesis_planner.chem.formula import (
    balance_with_optional,
    check_reaction_pathway_plausibility,
)
from synthesis_planner.physics.thermodynamics.verification import verify_route_physics

pytestmark = pytest.mark.data


def _executor(**q):
    st = PlannerState(query=UserQuery(**q))
    return st, ToolExecutor(st, resources=None)


def test_oxygen_assisted_oxide_formation_in_air():
    """Case A: Li0.95CoO2 from Li2CO3 + Co3O4 in air absorbs O2 and releases CO2 without CO."""
    target = "Li0.95CoO2"
    precursors = ["Li2CO3", "Co3O4"]

    bal = balance_with_optional(precursors, target, atmosphere_kind="air", containment_kind="static_open")
    assert bal is not None, "Reaction balancing failed for Li0.95CoO2 in air"
    assert bal.max_element_residual < 1e-8

    # O2 must be a reactant, CO2 must be a product, CO must NOT be present
    assert "O2" in bal.reactants, f"Expected O2 uptake, got reactants: {bal.reactants}"
    assert bal.reactants["O2"] > 0
    assert "CO2" in bal.products, f"Expected CO2 release, got products: {bal.products}"
    assert "CO" not in bal.products, f"Disallowed artificial CO in air: {bal.products}"

    # Plausibility check must pass
    ok, msg = check_reaction_pathway_plausibility(
        reactants=bal.reactants,
        products=bal.products,
        target=target,
        atmosphere_kind="air",
        containment_kind="static_open",
    )
    assert ok, f"Plausibility failed unexpectedly: {msg}"

    # Verify physical verification pipeline
    rep = verify_route_physics(
        target=target,
        precursors=precursors,
        balanced_reaction={"reactants": bal.reactants, "products": bal.products},
        T_C=900,
        atmosphere_kind="air",
        containment_kind="static_open",
    )
    # The route must not be blocked for physical inadmissibility
    assert rep.overall_verification["status"] != "BLOCKED_PHYSICALLY_INADMISSIBLE"


def test_inert_environment_refuses_unsupplied_oxygen():
    """In inert or sealed environments without an oxygen supply, O2 uptake cannot occur."""
    target = "Li0.95CoO2"
    precursors = ["Li2CO3", "Co3O4"]

    # In inert atmosphere, O2 is not an environmental reactant
    bal = balance_with_optional(precursors, target, atmosphere_kind="inert", containment_kind="sealed_ampoule")
    if bal is not None:
        # If balanced, O2 must not be consumed as an unsupplied reactant
        assert "O2" not in bal.reactants, "O2 cannot be consumed from an inert atmosphere"

    # Executor guard check: Fe + O2 -> Fe2O3 in sealed/inert atmosphere
    st, ex = _executor(
        target="Fe2O3",
        atmosphere=Atmosphere(kind="inert"),
        containment=Containment(kind="sealed_ampoule", ampoule_volume_cm3=10.0),
        sample_mass_g=1.0,
    )
    route, why = ex._make_route(["Fe"], origin="test")
    if route is None:
        assert "cannot form Fe2O3" in why or "inert" in why
    else:
        ex.execute("revise_hypothesis", {"route_id": route.route_id, "reason": "set T", "new_T_C": 800, "new_duration_h": 5})
        obs = ex.execute("recommend_route", {"route_id": route.route_id, "justification": "Oxidize Fe in sealed ampoule."})
        assert obs["status"] == "blocked"
        assert any("consumes ['O2']" in m or "oxygen" in m.lower() for m in obs["guard_messages"])


def test_carbonate_decomposition_in_air_emits_co2_no_co():
    """Carbonate decomposition in air generates CO2, strictly forbidding artificial CO."""
    oxides = [
        ("Li2TiO3", ["Li2CO3", "TiO2"]),
        ("SrTiO3", ["SrCO3", "TiO2"]),
        ("CaTiO3", ["CaCO3", "TiO2"]),
        ("BaTiO3", ["BaCO3", "TiO2"]),
    ]

    for target, precs in oxides:
        bal = balance_with_optional(precs, target, atmosphere_kind="air", containment_kind="static_open")
        assert bal is not None, f"Balancing failed for {target}"
        assert bal.max_element_residual < 1e-8
        assert "CO2" in bal.products, f"CO2 missing in {target} products: {bal.products}"
        assert "CO" not in bal.products, f"Artificial CO emitted for {target}: {bal.products}"

        ok, msg = check_reaction_pathway_plausibility(
            reactants=bal.reactants,
            products=bal.products,
            target=target,
            atmosphere_kind="air",
            containment_kind="static_open",
        )
        assert ok, f"Plausibility check failed for {target}: {msg}"


def test_carbonate_to_carbide_pathway_rejected_hard_block():
    """Case B: MnCO3 + Ni + Sn -> Mn2.8Ni0.2SnC is an unphysical reduction and must be a HARD_BLOCK."""
    target = "Mn2.8Ni0.2SnC"
    precs = ["MnCO3", "Ni", "Sn"]

    # 1. Balancing engine refuses unassisted O2-evolving reduction in inert atmosphere
    bal = balance_with_optional(precs, target, atmosphere_kind="inert", containment_kind="sealed_ampoule")
    assert bal is None, "Balancing should refuse unassisted reduction of carbonate in inert atmosphere"

    # 2. Plausibility check deterministically rejects hypothetical equation
    reactants_hypothetical = {"MnCO3": 2.8, "Ni": 0.2, "Sn": 1.0}
    products_hypothetical = {target: 1.0, "CO2": 1.8, "O2": 2.4}
    ok, msg = check_reaction_pathway_plausibility(
        reactants=reactants_hypothetical,
        products=products_hypothetical,
        target=target,
        atmosphere_kind="inert",
        containment_kind="sealed_ampoule",
    )
    assert not ok, "Expected plausibility check to reject carbonate carbon source for carbide without reductant"
    assert "carbonate reduction" in msg.lower() or "oxygen-free" in msg.lower()

    # 3. Route physics verification strictly issues BLOCKED_PHYSICALLY_INADMISSIBLE
    rep = verify_route_physics(
        target=target,
        precursors=precs,
        balanced_reaction={"reactants": reactants_hypothetical, "products": products_hypothetical},
        T_C=800,
        atmosphere_kind="inert",
        containment_kind="sealed_ampoule",
    )
    assert rep.overall_verification["status"] == "BLOCKED_PHYSICALLY_INADMISSIBLE"
    assert any("Chemical pathway plausibility violation" in r for r in rep.overall_verification["open_risks"])

    # 4. ToolExecutor guard strictly blocks recommend_route
    st, ex = _executor(
        target=target,
        atmosphere=Atmosphere(kind="inert"),
        containment=Containment(kind="sealed_ampoule"),
    )
    rid = st.new_route_id()
    phys_st = st.new_physical_state({"MnCO3": 2.8, "Ni": 0.2, "Sn": 1.0}, 800, 10)
    phys_st.atmosphere = Atmosphere(kind="inert")
    phys_st.containment = Containment(kind="sealed_ampoule")
    route = Route(
        route_id=rid,
        precursors=precs,
        state=phys_st,
        origin="test",
        reaction={"reactants": reactants_hypothetical, "products": products_hypothetical},
    )
    st.routes[rid] = route
    ex.execute("revise_hypothesis", {"route_id": rid, "reason": "set T", "new_T_C": 800, "new_duration_h": 10})
    ex.execute("evaluate_thermodynamics", {"route_id": rid, "temperatures_C": [800]})
    ex.execute("evaluate_volatility", {"route_id": rid, "T_C": 800, "duration_h": 10})
    ex.execute("evaluate_redox", {"route_id": rid, "T_C": 800})

    obs = ex.execute("recommend_route", {"route_id": rid, "justification": "Synthesize carbide from carbonate."})
    assert obs["status"] == "blocked"
    assert any("reaction pathway" in m.lower() or "carbonate" in m.lower() for m in obs["guard_messages"])


def test_element_conservation_strictly_enforced():
    """All balanced reactions must conserve elements to residual < 1e-8."""
    test_cases = [
        ("Li0.95CoO2", ["Li2CO3", "Co3O4"], "air", "static_open"),
        ("Li2TiO3", ["Li2CO3", "TiO2"], "air", "static_open"),
        ("Ba0.5Sr0.5Co0.8Fe0.2O3", ["BaCO3", "SrCO3", "Co3O4", "Fe2O3"], "air", "static_open"),
        ("Rb0.95Nb1.375Mo0.625O5.79", ["RbNO3", "Nb2O5", "MoO3"], "air", "static_open"),
        ("In0.01Bi1.99S3", ["Bi2S3", "In2S3"], "inert", "sealed_ampoule"),
        ("Sr2TlCl5", ["SrCl2", "TlCl"], "inert", "sealed_ampoule"),
    ]

    for target, precs, atm, cont in test_cases:
        bal = balance_with_optional(precs, target, atmosphere_kind=atm, containment_kind=cont)
        assert bal is not None, f"Failed balancing for {target}"
        assert bal.max_element_residual < 1e-8, f"Element residual too high for {target}: {bal.max_element_residual}"


def test_sealed_tube_reactions_admit_valid_targets():
    """Legitimate sealed-tube solid-state routes (chalcogenides, halides) remain admissible."""
    sealed_cases = [
        ("In0.01Bi1.99S3", ["Bi2S3", "In2S3"]),
        ("Sr2TlCl5", ["SrCl2", "TlCl"]),
        ("Zn0.75Fe0.25Cu2SnS4", ["ZnS", "FeS", "Cu2S", "SnS2"]),
    ]

    for target, precs in sealed_cases:
        bal = balance_with_optional(precs, target, atmosphere_kind="inert", containment_kind="sealed_ampoule")
        assert bal is not None, f"Failed balancing for sealed case {target}"
        assert bal.max_element_residual < 1e-8

        # No gas exchange required
        gas_reactants = [k for k in bal.reactants if k in {"O2", "CO2", "H2O", "N2", "CO"}]
        assert len(gas_reactants) == 0, f"Sealed route {target} unexpectedly consumed gases: {gas_reactants}"

        ok, msg = check_reaction_pathway_plausibility(
            reactants=bal.reactants,
            products=bal.products,
            target=target,
            atmosphere_kind="inert",
            containment_kind="sealed_ampoule",
        )
        assert ok, f"Sealed tube route {target} failed plausibility: {msg}"

        rep = verify_route_physics(
            target=target,
            precursors=precs,
            balanced_reaction={"reactants": bal.reactants, "products": bal.products},
            T_C=600,
            atmosphere_kind="inert",
            containment_kind="sealed_ampoule",
        )
        assert rep.overall_verification["status"] != "BLOCKED_PHYSICALLY_INADMISSIBLE"


def test_verdict_separation_hard_block_vs_unknown_vs_admissible():
    """Strictly preserve the separation between:
    - HARD_BLOCK (BLOCKED_PHYSICALLY_INADMISSIBLE): chemically unfeasible, e.g. carbonate -> carbide
    - UNKNOWN: novel composition missing tabulated finite-T thermochemistry
    - ADMISSIBLE: physically valid route without fatal physical contradictions
    """
    # 1. Hard Block: unreduced carbonate to carbide
    rep_blocked = verify_route_physics(
        target="Mn2.8Ni0.2SnC",
        precursors=["MnCO3", "Ni", "Sn"],
        balanced_reaction={
            "reactants": {"MnCO3": 2.8, "Ni": 0.2, "Sn": 1.0},
            "products": {"Mn2.8Ni0.2SnC": 1.0, "CO2": 1.8, "O2": 2.4},
        },
        T_C=800,
        atmosphere_kind="inert",
        containment_kind="sealed_ampoule",
    )
    assert rep_blocked.overall_verification["status"] == "BLOCKED_PHYSICALLY_INADMISSIBLE"

    # 2. Unknown thermochemistry on valid novel multinary composition (Tier 3)
    # Target In0.01Bi1.99S3 has no tabulated JANAF ΔfG°
    bal_novel = balance_with_optional(["Bi2S3", "In2S3"], "In0.01Bi1.99S3", atmosphere_kind="inert", containment_kind="sealed_ampoule")
    assert bal_novel is not None
    rep_unknown = verify_route_physics(
        target="In0.01Bi1.99S3",
        precursors=["Bi2S3", "In2S3"],
        balanced_reaction={"reactants": bal_novel.reactants, "products": bal_novel.products},
        T_C=500,
        atmosphere_kind="inert",
        containment_kind="sealed_ampoule",
    )
    # Finite-T thermochemistry must report unknown without fabricating numbers
    assert rep_unknown.finite_T_thermodynamics["status"] == "unknown"
    assert rep_unknown.finite_T_thermodynamics["verdict"] == "unknown"
    # But overall status must NOT be blocked, it is ADMISSIBLE_REQUIRES_HUMAN_REVIEW
    assert rep_unknown.overall_verification["status"] == "ADMISSIBLE_REQUIRES_HUMAN_REVIEW"
    assert "Tier 3" in rep_unknown.overall_verification["confidence_tier"]
