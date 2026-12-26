import os
import pytest
from synthesis_planner.physics.thermodynamics.mp_client import MPClient, get_mp_client


def test_mp_client_init_and_cache(tmp_path):
    client = MPClient(api_key="test_dummy_key", cache_dir=tmp_path)
    assert client.db_path.exists()


def test_mp_client_elemental_formation_energy(tmp_path):
    client = MPClient(cache_dir=tmp_path)
    # Pure elements in standard state have ΔHf = 0
    assert client.get_formation_energy_kJ_mol("O2") == 0.0
    assert client.get_formation_energy_kJ_mol("Fe") == 0.0
    assert client.get_formation_energy_kJ_mol("S") == 0.0


def test_mp_client_get_entry_from_cache(tmp_path):
    client = MPClient(cache_dir=tmp_path)
    # Al2O3 should be pre-seeded from raw data if raw data exists
    entry = client.get_entry("Al2O3")
    if entry is not None:
        assert entry["formula_pretty"] == "Al2O3"
        assert entry["formation_energy_per_atom_eV"] < 0
        assert "energy_above_hull_eV_atom" in entry


def test_mp_client_live_query_if_key_available():
    api_key = os.environ.get("MP_API_KEY")
    if not api_key:
        pytest.skip("MP_API_KEY not set")

    client = get_mp_client()
    entry = client.get_entry("BaTiO3")
    assert entry is not None
    assert entry["formula_pretty"] == "BaTiO3"
    assert entry["energy_above_hull_eV_atom"] is not None
    assert entry["energy_above_hull_eV_atom"] <= 0.01  # ground state perovskite
    assert entry["formation_energy_per_atom_eV"] < -3.0

    # Reaction energy 0 K test: BaO + TiO2 -> BaTiO3
    rxn = client.get_reaction_energy_0k(
        reactants={"BaO": 1.0, "TiO2": 1.0},
        products={"BaTiO3": 1.0}
    )
    assert rxn["status"] == "ok"
    # BaO + TiO2 -> BaTiO3 is exothermic
    assert rxn["dH_rxn_0k_kJ"] < 0

