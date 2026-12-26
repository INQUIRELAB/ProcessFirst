"""Regression tests for multi-tier thermodynamic and physical verification of synthesis routes.

Verifies:
1. Materials Project 0 K hull energies are recorded as 0 K phase-stability evidence,
   NEVER as proof that a proposed reaction has finite-temperature ΔrG(T) <= 0.
2. Ti7Al2O15 reaction energy (+900.3 kJ/mol) is verified from MP entries and normalized,
   correcting the unsupported claim that oxygen entropy makes it favorable at 1288 °C.
   Finite-T thermodynamics is retained as UNKNOWN with a known thermodynamic disadvantage.
3. Materials Project-covered metastable compounds (La2TiZnO6, Ti7Al2O15) are classified in
   Tier 2B (0 K Metastable Phase), NEVER described as absent from the database.
4. Screening thresholds are explicitly configurable heuristics, not universal proofs
   of synthesis impossibility.
5. 0 K ground state, near-hull metastability, favorable finite-T, unknown finite-T,
   and known thermodynamic disadvantages are distinctly separated.
"""

import pytest

from synthesis_planner.agents.state.physical_state import Atmosphere
from synthesis_planner.agents.state.planner_state import PlannerState, UserQuery
from synthesis_planner.agents.tools.executor import ToolExecutor
from synthesis_planner.chem.formula import balance_with_optional
from synthesis_planner.physics.thermodynamics.mp_client import get_mp_client
from synthesis_planner.physics.thermodynamics.verification import (
    DEFAULT_EHULL_GROUND_STATE_TOL,
    DEFAULT_EHULL_NEAR_HULL_HEURISTIC,
    DEFAULT_EHULL_METASTABLE_HEURISTIC,
    RouteVerificationReport,
    is_species_in_cea,
    verify_route_physics,
)

pytestmark = pytest.mark.data


def test_ehull_zero_recorded_as_0k_stability_not_finite_t_pass():
    """LaAs2 has Ehull = 0.0 in MP, but lacks finite-T JANAF data.

    The verification must record:
    - mp_0k_stability: verdict = pass, Ehull = 0.0, classification = stable
    - finite_T_thermodynamics: status = unknown, verdict = unknown (never pass)
    - overall_verification: ADMISSIBLE_REQUIRES_HUMAN_REVIEW (Tier 2A)
    """
    target = "LaAs2"
    precs = ["As", "La"]
    T_C = 1070.0
    bal = balance_with_optional(precs, target)
    assert bal is not None

    rep = verify_route_physics(
        target=target,
        precursors=precs,
        balanced_reaction={"reactants": bal.reactants, "products": bal.products},
        T_C=T_C,
        atmosphere_kind="inert",
    )

    # 1. Finite-T reaction thermodynamics MUST be unknown
    assert rep.finite_T_thermodynamics["status"] == "unknown"
    assert rep.finite_T_thermodynamics["verdict"] == "unknown"
    assert rep.finite_T_thermodynamics["dG_kJ_mol_target"] is None
    assert "LaAs2" in rep.finite_T_thermodynamics["missing_species"]

    # 2. 0 K MP DFT ground state stability MUST be pass and classified as stable
    assert rep.mp_0k_stability["target_in_materials_project"] is True
    assert rep.mp_0k_stability["classification"] == "stable"
    assert rep.mp_0k_stability["verdict"] == "pass"
    assert rep.mp_0k_stability["target_Ehull_eV_atom"] == 0.0
    assert rep.mp_0k_stability["target_is_stable_0k"] is True
    assert rep.mp_0k_stability["material_id"] == "mp-1102055"
    assert rep.mp_0k_stability["crystal_system"] == "Monoclinic"
    assert rep.mp_0k_stability["space_group"] == "P2_1/c"
    assert rep.mp_0k_stability["dH_rxn_0k_kJ_mol_target"] is not None
    assert rep.mp_0k_stability["dH_rxn_0k_kJ_mol_target"] < 0  # Exothermic at 0 K
    assert rep.mp_0k_stability["known_thermodynamic_disadvantage"] is False

    # 3. Overall verification MUST require human review in Tier 2A
    assert rep.overall_verification["status"] == "ADMISSIBLE_REQUIRES_HUMAN_REVIEW"
    assert rep.overall_verification["confidence_tier"] == "Tier 2A (Materials Project 0 K Ground State Stable)"
    assert any("Finite-T reaction thermodynamics unknown" in r for r in rep.overall_verification["open_risks"])


def test_ti7al2o15_reaction_energy_verification_and_unsupported_entropy_correction():
    """Verify Ti7Al2O15 +900.3 kJ/mol reaction energy and correct the oxygen entropy claim.

    Reaction: Al2O3 + 7 TiO2 -> Ti7Al2O15 + O2
    - Verified from MP: dH(0 K) = +900.3 kJ/mol target (+37.5 kJ/mol-atom over 24 atoms).
    - Oxygen gas entropy at 1288 °C (TΔS ~ 403 kJ/mol) does NOT overcome +900.3 kJ/mol (ΔG > +490 kJ/mol).
    - Finite-T ΔrG must be retained as UNKNOWN (no calorimetric table for Ti7Al2O15).
    - Route has a known thermodynamic disadvantage (attempted reduction in air without reducing agent).
    """
    target = "Ti7Al2O15"
    precs = ["Al2O3", "TiO2"]
    T_C = 1288.0
    bal = balance_with_optional(precs, target)
    assert bal is not None
    assert bal.reactants == {"Al2O3": 1.0, "TiO2": 7.0}
    assert bal.products == {"Ti7Al2O15": 1.0, "O2": 1.0}

    # Verify directly against Materials Project client
    mp = get_mp_client()
    e_target = mp.get_entry(target)
    assert e_target is not None
    assert e_target["material_id"] == "mp-15397"
    assert abs(e_target["energy_above_hull_eV_atom"] - 0.0125) < 1e-3

    rxn_mp = mp.get_reaction_energy_0k(bal.reactants, bal.products)
    assert rxn_mp["status"] == "ok"
    dh_0k = rxn_mp["dH_rxn_0k_kJ"]
    assert abs(dh_0k - 900.3) < 1.0  # +900.3 kJ/mol target

    rep = verify_route_physics(
        target=target,
        precursors=precs,
        balanced_reaction={"reactants": bal.reactants, "products": bal.products},
        T_C=T_C,
        atmosphere_kind="air",
    )

    # 1. 0 K DFT ground state: Target is near-hull metastable in MP
    assert rep.mp_0k_stability["target_in_materials_project"] is True
    assert rep.mp_0k_stability["material_id"] == "mp-15397"
    assert rep.mp_0k_stability["classification"] == "near_hull_metastable"
    assert rep.mp_0k_stability["dH_rxn_0k_kJ_mol_target"] == pytest.approx(900.3, rel=1e-2)
    assert rep.mp_0k_stability["dH_rxn_0k_kJ_mol_atom"] == pytest.approx(37.51, rel=1e-2)
    assert rep.mp_0k_stability["known_thermodynamic_disadvantage"] is True

    # 2. Finite-T reaction: MUST be unknown (missing tables for Ti7Al2O15) with known disadvantage
    assert rep.finite_T_thermodynamics["verdict"] == "unknown"
    assert rep.finite_T_thermodynamics["status"] == "known_disadvantage"
    assert "Ti7Al2O15" in rep.finite_T_thermodynamics["missing_species"]

    # 3. Evidence tier: MUST be Tier 2B (0 K Metastable Phase), NOT Tier 3 (absent)
    assert rep.overall_verification["confidence_tier"] == "Tier 2B (Materials Project 0 K Metastable Phase)"
    assert rep.overall_verification["known_thermodynamic_disadvantage"] is True
    assert any("Severe 0 K reaction endothermicity" in r for r in rep.overall_verification["open_risks"])


def test_mp_covered_metastable_la2tizno6_not_described_as_absent():
    """La2TiZnO6 is indexed in MP (mp-558528, Ehull=0.0431 eV/atom).

    It must be classified in Tier 2B (Materials Project 0 K Metastable Phase),
    and NEVER described as absent from the database.
    """
    target = "La2TiZnO6"
    precs = ["La2O3", "TiO2", "ZnO"]
    T_C = 1346.0
    bal = balance_with_optional(precs, target)
    assert bal is not None

    rep = verify_route_physics(
        target=target,
        precursors=precs,
        balanced_reaction={"reactants": bal.reactants, "products": bal.products},
        T_C=T_C,
        atmosphere_kind="air",
    )

    assert rep.mp_0k_stability["target_in_materials_project"] is True
    assert rep.mp_0k_stability["material_id"] == "mp-558528"
    assert rep.mp_0k_stability["classification"] == "metastable"
    assert rep.mp_0k_stability["target_Ehull_eV_atom"] == pytest.approx(0.0431, rel=1e-2)
    assert rep.mp_0k_stability["dH_rxn_0k_kJ_mol_target"] < 0  # Exothermic: -48.4 kJ/mol

    # MUST be Tier 2B, NOT Tier 3
    assert rep.overall_verification["confidence_tier"] == "Tier 2B (Materials Project 0 K Metastable Phase)"
    # Open risks must NOT claim phase is absent from MP
    assert not any("absent from Materials Project" in r for r in rep.overall_verification["open_risks"])
    assert not any("unindexed in Materials Project" in r for r in rep.overall_verification["open_risks"])


def test_missing_novel_material_preserves_unknown_no_fabrication():
    """Li0.75La3Zr1.75Nb0.25O12 is a novel doped garnet absent from MP and JANAF.

    Must preserve unknown for both finite-T and 0 K, classified in Tier 3.
    """
    target = "Li0.75La3Zr1.75Nb0.25O12"
    precs = ["La2O3", "LiNO3", "Nb2O5", "ZrO2"]
    T_C = 1051.0
    bal = balance_with_optional(precs, target)
    assert bal is not None

    rep = verify_route_physics(
        target=target,
        precursors=precs,
        balanced_reaction={"reactants": bal.reactants, "products": bal.products},
        T_C=T_C,
        atmosphere_kind="air",
    )

    assert rep.finite_T_thermodynamics["status"] == "unknown"
    assert rep.finite_T_thermodynamics["verdict"] == "unknown"
    assert rep.mp_0k_stability["target_in_materials_project"] is False
    assert rep.mp_0k_stability["classification"] == "unknown"
    assert rep.mp_0k_stability["verdict"] == "unknown"
    assert rep.mp_0k_stability["target_Ehull_eV_atom"] is None
    assert rep.overall_verification["status"] == "ADMISSIBLE_REQUIRES_HUMAN_REVIEW"
    assert rep.overall_verification["confidence_tier"] == "Tier 3 (Novel Phase Uncatalogued in Materials Project)"
    assert any("unindexed in Materials Project" in r for r in rep.overall_verification["open_risks"])


def test_ehull_screening_heuristic_not_universal_impossibility():
    """Screening heuristics (0.030 near-hull, 0.080 metastable) warn rather than universally failing."""
    target = "La2TiZnO6"  # Ehull = 0.0431 eV/atom > 0.030 eV/atom
    precs = ["La2O3", "TiO2", "ZnO"]
    bal = balance_with_optional(precs, target)

    rep = verify_route_physics(
        target=target,
        precursors=precs,
        balanced_reaction={"reactants": bal.reactants, "products": bal.products},
        T_C=1346.0,
        atmosphere_kind="air",
    )

    # Verdict warns for metastability, but route remains admissible (not blocked)
    assert rep.mp_0k_stability["verdict"] == "warn"
    assert rep.overall_verification["status"] == "ADMISSIBLE_REQUIRES_HUMAN_REVIEW"
    heuristics = rep.mp_0k_stability["heuristic_screening_parameters"]
    assert heuristics["near_hull_heuristic_eV_atom"] == DEFAULT_EHULL_NEAR_HULL_HEURISTIC
    assert heuristics["metastable_warn_heuristic_eV_atom"] == DEFAULT_EHULL_METASTABLE_HEURISTIC
    assert "Configurable screening heuristics" in heuristics["note"]


def test_nasa_cea_species_lookup():
    """NASA CEA covers common precursors (e.g. LiNO3, CaCO3, Sn) absent from JANAF."""
    assert is_species_in_cea("LiNO3")
    assert is_species_in_cea("CaCO3")
    assert is_species_in_cea("Sn")
    assert is_species_in_cea("TiO2")
    # Novel complex target is NOT in CEA
    assert not is_species_in_cea("Li0.75La3Zr1.75Nb0.25O12")


def test_executor_guard_records_mp_0k_without_finite_t_conflation():
    """ToolExecutor evaluate_thermodynamics must record 0 K DFT ground state under

    materials_project_0k, while route.checks['thermodynamics'].verdict remains 'unknown'
    when finite-T JANAF data is unavailable.
    """
    st = PlannerState(query=UserQuery(target="LaAs2", atmosphere=Atmosphere(kind="inert")))
    ex = ToolExecutor(st, resources=None)
    route, why = ex._make_route(["La", "As"], origin="test")
    assert route is not None, why

    obs = ex.execute("evaluate_thermodynamics", {"route_id": route.route_id, "temperatures_C": [1070]})
    assert obs["status"] == "missing_data"
    assert obs["verdict"] == "unknown"
    assert "materials_project_0k" in obs["result"]
    assert obs["result"]["materials_project_0k"]["verdict"] == "pass"
    assert obs["result"]["materials_project_0k"]["target_energy_above_hull_eV_atom"] == 0.0
    assert obs["result"]["materials_project_0k"]["classification"] == "stable"

    c = st.routes[route.route_id].checks["thermodynamics"]
    assert c.verdict == "unknown"
    assert "0 K DFT ground state" in c.summary
