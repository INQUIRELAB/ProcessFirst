import math

import pytest

from synthesis_planner.physics.thermodynamics.janaf import EXTERNAL_EXCLUSIONS, OutOfRangeError, default_db

pytestmark = pytest.mark.data


@pytest.fixture(scope="module")
def db():
    return default_db()


def test_out_of_range_is_not_extrapolated(db):
    t = db.get("FeS2", "condensed")
    with pytest.raises(OutOfRangeError):
        t.dfG_at(t.T_range[1] + 50)


def test_external_exclusion_applied(db):
    for tid in EXTERNAL_EXCLUSIONS:
        assert tid not in db.tables and tid in db.quarantined


def test_gas_species_not_collapsed_by_reduced_formula(db):
    from synthesis_planner.physics.thermodynamics.gibbs import system_species
    gases = {t.formula for t in system_species(db, {"S"}, 1000.0, include_condensed=False)}
    assert {"S2", "S8"} <= gases


def test_pyrite_decomposition_matches_experiment(db):
    from synthesis_planner.evaluation.thermo_validation import experimental_checks
    c = experimental_checks(db)[0]
    assert c["passed"], c


def test_lp_bounds_equal_minimizer_when_buffered(db):
    from synthesis_planner.evaluation.thermo_validation import lp_vs_minimizer
    for c in lp_vs_minimizer(db):
        assert c["within_bounds"], c
        if c["rel_diff_if_determined"] is not None:
            assert c["rel_diff_if_determined"] < 1e-6


def test_closed_system_unbuffered_gives_interval(db):
    from synthesis_planner.physics.thermodynamics.closed_system import assemblage_and_vapour_bounds
    r = assemblage_and_vapour_bounds({"Fe": 1.0, "S": 2.0}, 800.0, db=db)
    lo, hi = r.vapour_bounds_bar["S2"]
    assert r.status == "ok" and not r.potentials_determined and 0 < lo < hi


def test_redox_two_paths_agree(db):
    from synthesis_planner.evaluation.thermo_validation import redox_paths
    for c in redox_paths(db):
        if "abs_diff_log10" in c:
            assert c["abs_diff_log10"] < 1e-8


def test_reaction_gibbs_reports_missing_data(db):
    from synthesis_planner.physics.thermodynamics.reactions import SpeciesSpec, reaction_gibbs
    r = reaction_gibbs([SpeciesSpec("ZnO", "condensed"), SpeciesSpec("H2S", "gas")],
                       [SpeciesSpec("ZnS", "condensed"), SpeciesSpec("H2O", "gas")], [1000.0], db=db)
    assert r.status == "missing_data" and r.dG0_kJ == []


def test_li2co3_decomposition_sign(db):
    from synthesis_planner.physics.thermodynamics.reactions import SpeciesSpec, reaction_gibbs
    r = reaction_gibbs([SpeciesSpec("Li2CO3", "condensed")], [SpeciesSpec("Li2O", "condensed"), SpeciesSpec("CO2", "gas")],
                       [900.0], db=db)
    assert r.status == "ok" and r.dG0_kJ[0] > 0 and math.isfinite(r.log10K[0])
