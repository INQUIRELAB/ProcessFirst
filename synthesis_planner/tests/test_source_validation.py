"""Regression tests for source-to-chemistry verification and data integrity.

Verifies:
1. Five-record provenance audit:
   - MgNbO6 is correctly mapped to DOI 10.1016/j.ceramint.2021.09.177 (record B:6096),
     discrediting the prior erroneous Nd-Fe-B DOI (10.1016/j.jallcom.2021.163351), and classified
     as a text-extraction error with chemical plausibility failure.
   - V1B1H1S1.5 is correctly mapped to DOI 10.1016/j.ceramint.2020.10.194 (record B:47654),
     discrediting the prior supercapacitor DOI (10.1016/j.jallcom.2020.155412), and classified
     as a glass batch acronym ('TBVS1.5') extraction error.
   - Li6.4La3Zr2Ta0.6O12 is confirmed as an ERROR IN SOURCE PUBLICATION (the journal explicitly printed
     nominal Li6.4La3Zr2Ta0.6O12, accurately extracted), with charge surplus and training leakage.
   - Li0.75La3Zr1.75Nb0.25O12 is confirmed as an OCR dropped-digit extraction error with training leakage.
   - Ti7Al2O15 is confirmed as an interfacial surface phase on LiCoO2 (DOI 10.1016/j.apsusc.2022.154776)
     with physical guard disqualification (+900.3 kJ/mol unassisted reduction in air).
2. Advanced Chemistry Gate:
   - Nitrides enforce strict N(3-) valence balance: AlN, TiN, Si3N4 pass; unphysical Al2N and MgN fail.
   - Known metallic alloys composed of metals (La12Al5CuNi2, Li7Sn3, Fe4Ni, ZnPPt5) are accepted.
   - Pnictides, arsenides, carbides, borides: LaAs2, ZnPPt5, and Ti2FeNiSb2 pass via structural evidence
     or polar valence balance.
   - Indeterminate mixed bonding preserves UNKNOWN rather than guessing PASS or FAIL.
   - Legitimate mixed-valence (Fe3O4, Co3O4, Ba3NaIr2O9, NMC cathode) and nonstoichiometries pass.
3. Physical Guard Hardening:
   - Serious unresolved physical warnings unconditionally block recommendations.
"""

import pytest

from synthesis_planner.agents.state.physical_state import Atmosphere
from synthesis_planner.agents.state.planner_state import PlannerState, UserQuery
from synthesis_planner.agents.tools.executor import ToolExecutor
from synthesis_planner.chem.formula import balance_with_optional
from synthesis_planner.chem.source_validation import (
    KNOWN_CORRUPTED_EXTRACTIONS,
    validate_chemical_plausibility,
    validate_extraction_integrity,
    validate_novelty_and_leakage,
    validate_source_record,
    validate_synthesis_scope,
)
from synthesis_planner.physics.thermodynamics.verification import verify_route_physics

pytestmark = pytest.mark.data


# -----------------------------------------------------------------------------
# Part A: Five-Record Provenance and Defect Locus Tests
# -----------------------------------------------------------------------------

def test_mgnbo6_provenance_and_defect_classification():
    """MgNbO6 is mapped to Ceramics International DOI 10.1016/j.ceramint.2021.09.177 (record B:6096).

    Discredits the prior Nd-Fe-B magnet DOI (10.1016/j.jallcom.2021.163351).
    Classified as TEXT_EXTRACTION_ERROR on columbite MgNb2O6 precursor with chemical plausibility failure.
    """
    ext = validate_extraction_integrity("MgNbO6")
    assert ext["valid"] is False
    assert ext["record_id"] == "B:6096"
    assert ext["doi"] == "10.1016/j.ceramint.2021.09.177"
    assert ext["discredited_doi"] == "10.1016/j.jallcom.2021.163351"
    assert ext["error_locus"] == "TEXT_EXTRACTION_ERROR"
    assert ext["corrected_formula"] == "MgNb2O6"

    # Chemical plausibility fails (Nb would need +10)
    plaus = validate_chemical_plausibility("MgNbO6")
    assert plaus["valid"] is False
    assert plaus["status"] == "EXTRACTION_CORRUPTION_UNPHYSICAL_CHARGE"
    assert plaus["deficit"] == pytest.approx(5.0, abs=1e-3)


def test_v1b1h1s15_tbvs_provenance_and_acronym_classification():
    """V1B1H1S1.5 is mapped to Ceramics International DOI 10.1016/j.ceramint.2020.10.194 (record B:47654).

    Discredits the prior supercapacitor DOI (10.1016/j.jallcom.2020.155412).
    Classified as TEXT_EXTRACTION_ERROR where glass batch acronym 'TBVS1.5' (TeO2-B2O3-V2O5-Sm2O3)
    was misparsed into chemical element symbols.
    """
    ext = validate_extraction_integrity("V1B1H1S1.5")
    assert ext["valid"] is False
    assert ext["record_id"] == "B:47654"
    assert ext["doi"] == "10.1016/j.ceramint.2020.10.194"
    assert ext["discredited_doi"] == "10.1016/j.jallcom.2020.155412"
    assert ext["error_locus"] == "TEXT_EXTRACTION_ERROR"
    assert "TBVS" in ext["reason"]


def test_li64_error_present_in_source_publication():
    """Li6.4La3Zr2Ta0.6O12 (DOI 10.1016/j.jechem.2022.12.047, record B:31727):

    Publisher source explicitly printed nominal Li6.4La3Zr2Ta0.6O12 without adjusting Zr (2 - 0.6 = 1.4).
    The extractor accurately extracted the text; error locus is ERROR_IN_SOURCE_PUBLICATION.
    """
    ext = validate_extraction_integrity("Li6.4La3Zr2Ta0.6O12")
    assert ext["valid"] is False
    assert ext["record_id"] == "B:31727"
    assert ext["doi"] == "10.1016/j.jechem.2022.12.047"
    assert ext["error_locus"] == "ERROR_IN_SOURCE_PUBLICATION"
    assert ext["corrected_formula"] == "Li6.4La3Zr1.4Ta0.6O12"

    # Chemical plausibility fails (cation surplus +2.40 e.u.)
    plaus = validate_chemical_plausibility("Li6.4La3Zr2Ta0.6O12")
    assert plaus["valid"] is False
    assert plaus["status"] == "EXTRACTION_CORRUPTION_UNPHYSICAL_CHARGE"
    assert plaus["surplus"] == pytest.approx(2.4, abs=1e-3)

    # Corrected garnet leaks into training
    leak = validate_novelty_and_leakage("Li6.4La3Zr2Ta0.6O12", ext["corrected_formula"])
    assert leak["is_novel"] is False
    assert leak["status"] == "TRAINING_LEAKAGE"


def test_li075_ocr_dropped_digit_and_training_leakage():
    """Li0.75La3Zr1.75Nb0.25O12 (DOI 10.1016/j.cej.2022.138993, record B:73464):

    OCR tokenization dropped digit '6' before decimal point from cubic garnet LLZN.
    Error locus is TEXT_EXTRACTION_ERROR, and corrected formula leaks into training.
    """
    ext = validate_extraction_integrity("Li0.75La3Zr1.75Nb0.25O12")
    assert ext["valid"] is False
    assert ext["record_id"] == "B:73464"
    assert ext["doi"] == "10.1016/j.cej.2022.138993"
    assert ext["error_locus"] == "TEXT_EXTRACTION_ERROR"
    assert ext["corrected_formula"] == "Li6.75La3Zr1.75Nb0.25O12"

    plaus = validate_chemical_plausibility("Li0.75La3Zr1.75Nb0.25O12")
    assert plaus["valid"] is False
    assert plaus["status"] == "EXTRACTION_CORRUPTION_UNPHYSICAL_CHARGE"
    assert plaus["deficit"] == pytest.approx(6.0, abs=1e-3)

    leak = validate_novelty_and_leakage("Li0.75La3Zr1.75Nb0.25O12", ext["corrected_formula"])
    assert leak["is_novel"] is False
    assert leak["status"] == "TRAINING_LEAKAGE"


def test_ti7al2o15_scope_and_guard_disqualification():
    """Ti7Al2O15 (DOI 10.1016/j.apsusc.2022.154776, record B:65485):

    Accurately extracted, but excluded due to BENCHMARK_SCOPE (interfacial surface coating on LiCoO2)
    and PHYSICAL_GUARD failure (+900.3 kJ/mol unassisted reduction in oxidizing atmosphere).
    """
    target = "Ti7Al2O15"
    doi = "10.1016/j.apsusc.2022.154776"

    scope = validate_synthesis_scope(target, doi=doi)
    assert scope["valid"] is False
    assert scope["is_standalone_bulk"] is False
    assert scope["status"] == "SURFACE_OR_INTERFACIAL_PHASE"

    rep = verify_route_physics(
        target=target,
        precursors=["Al2O3", "TiO2"],
        balanced_reaction={"reactants": {"Al2O3": 1.0, "TiO2": 7.0}, "products": {"Ti7Al2O15": 1.0, "O2": 1.0}},
        T_C=1288.0,
        atmosphere_kind="air",
    )
    assert rep.overall_verification["status"] == "DISQUALIFIED_PHYSICAL_DISADVANTAGE"
    assert rep.overall_verification["known_thermodynamic_disadvantage"] is True


# -----------------------------------------------------------------------------
# Part B: Chemistry Gate Classification (Nitrides, Pnictides, Alloys, Indeterminate)
# -----------------------------------------------------------------------------

def test_nitrides_enforce_strict_valence_balance():
    """Nitrides act as N(3-) anions and enforce strict physical valence envelopes."""
    # Valid nitrides
    for n_tgt in ["AlN", "TiN", "Si3N4", "GaN", "Ba3N2"]:
        res = validate_chemical_plausibility(n_tgt)
        assert res["valid"] is True, f"Failed on valid nitride {n_tgt}: {res}"
        assert res["status"] == "PASS"

    # Unphysical nitrides must fail
    res_surplus = validate_chemical_plausibility("Al2N")  # Al(3+) * 2 = +6 vs N(3-) -> surplus +3
    assert res_surplus["valid"] is False
    assert res_surplus["status"] == "EXTRACTION_CORRUPTION_UNPHYSICAL_CHARGE"

    res_deficit = validate_chemical_plausibility("MgN")   # Mg(2+) = +2 vs N(3-) -> deficit -1
    assert res_deficit["valid"] is False
    assert res_deficit["status"] == "EXTRACTION_CORRUPTION_UNPHYSICAL_CHARGE"


def test_pure_metallic_alloys_accepted():
    """Compounds composed strictly of metallic elements are accepted as METALLIC_ALLOY_ACCEPTED."""
    alloys = [
        "Fe4Ni",
        "Li7Sn3",
        "La12Al5CuNi2",
        "GdAl2Pd5",
        "Nd3Rh2",
        "La1.25Gd0.25Mg0.5Ni7",
        "Mn28Zn1.5Ga20.5Ni50",
        "Zr20Sc22Ti24(NbV)17",
    ]
    for alloy in alloys:
        res = validate_chemical_plausibility(alloy)
        assert res["valid"] is True, f"Failed on alloy {alloy}: {res}"
        assert res["status"] == "METALLIC_ALLOY_ACCEPTED"
        assert res["is_metallic"] is True


def test_pnictides_carbides_and_borides_classification():
    """Phosphides, arsenides, carbides, and borides are evaluated using structural evidence

    or polar valence balance, without improperly classifying non-metals as metallic alloys.
    """
    # Structurally verified in Materials Project
    for p_tgt in ["LaAs2", "ZnPPt5", "Ti2FeNiSb2"]:
        res = validate_chemical_plausibility(p_tgt)
        assert res["valid"] is True, f"Failed on pnictide {p_tgt}: {res}"
        assert res["status"] == "PASS"
        assert res["classification"] == "structurally_verified_phase"
        assert res["is_metallic"] is False

    # Polar covalent pnictides/carbides
    for c_tgt in ["GaAs", "InP", "TiC"]:
        res = validate_chemical_plausibility(c_tgt)
        assert res["valid"] is True
        assert res["status"] == "PASS"
        assert res["is_metallic"] is False

    # Indeterminate mixed bonding: uncatalogued complex borocarbide preserves UNKNOWN
    res_indet = validate_chemical_plausibility("Nb9Ta7B13C5")
    assert res_indet["valid"] is True
    assert res_indet["status"] == "UNKNOWN"
    assert res_indet["classification"] == "indeterminate_mixed_bonding"
    assert "indeterminate formal oxidation states" in res_indet["message"]


def test_legitimate_mixed_valence_and_nonstoichiometries_pass():
    """Legitimate mixed-valence materials must NOT be falsely rejected."""
    mixed_valence = [
        "Fe3O4",
        "Co3O4",
        "Ba3NaIr2O9",
        "Li1.4Mn0.61Al0.03Co0.18Ni0.18O2.4",
        "Sr0.4Ca0.3La0.3Al1Fe11.85Co0.15O19",
        "Fe0.95O",
    ]
    for tgt in mixed_valence:
        res = validate_chemical_plausibility(tgt)
        assert res["valid"] is True
        assert res["status"] == "PASS"


# -----------------------------------------------------------------------------
# Part C: Physical Guard Hardening Test
# -----------------------------------------------------------------------------

def test_guard_unconditionally_blocks_unphysical_or_disadvantaged_routes():
    """ToolExecutor recommend_route blocks unphysical target compositions regardless of key_risks."""
    st = PlannerState(query=UserQuery(target="MgNbO6", atmosphere=Atmosphere(kind="air")))
    ex = ToolExecutor(st, resources=None)
    route, why = ex._make_route(["MgO", "Nb2O5"], origin="test")
    assert route is not None, why
    rid = ex.execute("revise_hypothesis", {"route_id": route.route_id, "reason": "program",
                                           "new_T_C": 1100, "new_duration_h": 10})["route_id"]

    ex.execute("evaluate_thermodynamics", {"route_id": rid, "temperatures_C": [1100]})
    ex.execute("evaluate_volatility", {"route_id": rid, "T_C": 1100, "duration_h": 10})
    ex.execute("evaluate_redox", {"route_id": rid, "T_C": 1100})

    obs = ex.execute("recommend_route", {
        "route_id": rid,
        "justification": "Attempting synthesis despite redox warning.",
        "key_risks": ["redox", "oxidation state warning acknowledged"],
    })
    assert obs["status"] == "blocked", obs
    assert any("unphysical target composition" in m for m in obs["guard_messages"])
