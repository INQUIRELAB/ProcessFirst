import pytest

from synthesis_planner.chem.formula import (FormulaError, balance_with_optional, chemical_family, has_variable,
                                            parse_formula, try_parse)


def test_parse_basic_and_hydrate():
    assert parse_formula("Cu2ZnSnS4").reduced == "ZnCu2SnS4"
    p = parse_formula("Fe(NO3)3*9H2O")
    assert p.composition.get_el_amt_dict()["H"] == pytest.approx(18)


@pytest.mark.parametrize("f", ["Li1+xMn2-xO4", "", "YAG", "NDs", "Mt", "SDs"])
def test_unparseable_raises(f):
    with pytest.raises(FormulaError):
        parse_formula(f)


def test_normalisations_are_recorded():
    p = parse_formula("YBa2Cu3O7-δ")
    assert p.composition.get_el_amt_dict()["O"] == pytest.approx(7)
    assert "oxygen_nonstoichiometry_nominal" in p.normalizations
    q = parse_formula("Ba(Mg1/3Ta2/3)O3")
    assert q.composition.get_el_amt_dict()["Mg"] == pytest.approx(1 / 3, rel=1e-8)
    assert try_parse("Li1/0O")[0] is None


def test_has_variable():
    assert has_variable("Li1+xCoO2") and not has_variable("LiCoO2")


def test_family():
    assert chemical_family({"Cu", "S"}) == "sulfide"
    assert chemical_family({"Li", "Ti", "O"}) == "oxide"
    assert chemical_family({"Ba", "S", "O"}) == "oxysulfide_or_sulfate"


def test_balance_with_optional_gases():
    b = balance_with_optional(["Li2CO3", "TiO2"], "Li2TiO3")
    assert b is not None
    assert b.products["CO2"] == pytest.approx(1.0)
    assert b.reactants["Li2CO3"] == pytest.approx(1.0)
    # oxidation requires O2 from the gas phase
    b2 = balance_with_optional(["Fe"], "Fe2O3")
    assert b2.reactants["O2"] == pytest.approx(1.5) and b2.reactants["Fe"] == pytest.approx(2.0)


def test_balance_impossible_returns_none():
    assert balance_with_optional(["Li2CO3"], "Li2TiO3") is None
