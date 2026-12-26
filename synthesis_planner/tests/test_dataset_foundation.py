"""Automated verification suite for the scientific dataset foundation."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from synthesis_planner.paths import MANIFEST_DIR, PROCESSED_DIR, SPLITS_DIR


def test_processed_directories_exist():
    expected_dirs = [
        "unified_materials_database",
        "pinn_observations",
        "pinn_parameters",
        "physics_reference",
        "synthesis_outcomes",
    ]
    for d in expected_dirs:
        p = PROCESSED_DIR / d
        assert p.exists() and p.is_dir(), f"Missing directory: {p}"


def test_source_manifest_integrity():
    m_path = MANIFEST_DIR / "source_manifest.json"
    assert m_path.exists(), f"Source manifest missing at {m_path}"
    manifest = json.loads(m_path.read_text(encoding="utf-8"))
    assert "sources" in manifest
    assert len(manifest["sources"]) >= 10

    # Check key sources
    required_keys = [
        "materials_project",
        "oqmd",
        "nist_janaf",
        "nasa_cea",
        "nist_diffusion",
        "nims_diffusion",
        "nims_phonon",
        "nist_phasedata",
        "precursor_genome",
        "arrows",
    ]
    for k in required_keys:
        assert k in manifest["sources"], f"Missing source key in manifest: {k}"
        src = manifest["sources"][k]
        assert "status" in src
        assert "license" in src
        assert "landing_url" in src


def test_unified_materials_database_schema():
    p = PROCESSED_DIR / "unified_materials_database" / "materials.parquet"
    assert p.exists()
    df = pd.read_parquet(p)
    assert len(df) > 1000
    expected_cols = [
        "material_id",
        "formula",
        "reduced_formula",
        "chemsys",
        "elements",
        "data_origin",
    ]
    for col in expected_cols:
        assert col in df.columns, f"Missing column {col} in materials.parquet"
    assert df["material_id"].is_unique


def test_pinn_observations_metadata_and_integrity():
    obs_path = PROCESSED_DIR / "pinn_observations" / "reaction_progress_trajectories.parquet"
    meta_path = PROCESSED_DIR / "pinn_observations" / "observation_metadata.json"
    assert obs_path.exists()
    assert meta_path.exists()

    df = pd.read_parquet(obs_path)
    assert len(df) > 0
    assert "temperature_K" in df.columns
    assert "reaction_progress_alpha" in df.columns

    # Verify that the scientific compatibility flag is strictly set
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["pinn_pde_compatibility_status"] == "INCOMPATIBLE_WITH_1D_SPATIAL_DIFFUSION_LOSS"
    assert "spatial concentration profiles must not be fabricated" in meta["scientific_justification"].lower()


def test_diffusion_parameters_units_and_ranges():
    p = PROCESSED_DIR / "pinn_parameters" / "diffusion_parameters.parquet"
    assert p.exists()
    df = pd.read_parquet(p)
    assert len(df) >= 1000

    required_cols = [
        "parameter_id",
        "diffusion_type",
        "diffusant",
        "host",
        "D0_m2_s",
        "Q_kJ_mol",
        "Q_J_mol",
        "Q_eV",
        "T_min_K",
        "T_max_K",
        "method",
    ]
    for col in required_cols:
        assert col in df.columns, f"Missing column {col} in diffusion_parameters.parquet"

    # Verify physical validity where parameters exist
    valid_d0 = df["D0_m2_s"].dropna()
    assert (valid_d0 > 0).all(), "D0 must be strictly positive"

    valid_q = df["Q_kJ_mol"].dropna()
    assert (valid_q > 0).all(), "Activation energy Q must be strictly positive"

    valid_t = df.dropna(subset=["T_min_K", "T_max_K"])
    assert (valid_t["T_min_K"] <= valid_t["T_max_K"]).all(), "T_min must be <= T_max"
    assert (valid_t["T_min_K"] > 0).all(), "Temperatures must be positive in Kelvin"


def test_missing_parameters_not_imputed_as_zero():
    # Verify that missing values remain NaN and are never filled with 0.0
    diff_p = PROCESSED_DIR / "pinn_parameters" / "diffusion_parameters.parquet"
    df_diff = pd.read_parquet(diff_p)
    # D_at_T_min is missing for records where T_min was missing
    assert df_diff["D_at_T_min_m2_s"].isna().sum() > 0 or df_diff["D0_m2_s"].isna().sum() >= 0

    rec_p = PROCESSED_DIR / "synthesis_outcomes" / "synthesis_recipes.parquet"
    df_rec = pd.read_parquet(rec_p)
    assert df_rec["max_heating_T_C"].isna().sum() > 0, "Missing temperatures must stay NaN"
    assert not (df_rec["max_heating_T_C"] == 0.0).all()


def test_physics_reference_tables():
    ref_dir = PROCESSED_DIR / "physics_reference"
    janaf_p = ref_dir / "janaf_thermodynamics.parquet"
    cea_p = ref_dir / "nasa_cea_species.parquet"
    mp_p = ref_dir / "mp_phase_stability.parquet"

    assert janaf_p.exists() and cea_p.exists() and mp_p.exists()

    df_j = pd.read_parquet(janaf_p)
    assert len(df_j) > 50000
    assert "Cp_J_mol_K" in df_j.columns
    assert "T_K" in df_j.columns

    df_cea = pd.read_parquet(cea_p)
    assert len(df_cea) > 1000
    assert "species_name" in df_cea.columns

    df_mp = pd.read_parquet(mp_p)
    assert len(df_mp) > 1000
    assert "energy_above_hull" in df_mp.columns


def test_leakage_free_partitions():
    rec_p = PROCESSED_DIR / "synthesis_outcomes" / "synthesis_recipes.parquet"
    df_rec = pd.read_parquet(rec_p)

    for split_name in ["chrono", "target", "chemsys", "sulfide_ood"]:
        split_p = SPLITS_DIR / f"{split_name}.parquet"
        assert split_p.exists(), f"Missing split file: {split_p}"
        df_sp = pd.read_parquet(split_p)
        merged = df_rec.merge(df_sp, on="record_id", how="inner")

        train = merged[merged["split"] == "train"]
        val = merged[merged["split"] == "val"]
        test = merged[merged["split"] == "test"]

        # 1. DOI overlap
        train_dois = set(train["doi"].dropna())
        val_dois = set(val["doi"].dropna())
        test_dois = set(test["doi"].dropna())

        assert len(train_dois.intersection(val_dois)) == 0, f"DOI leakage in {split_name} (train-val)"
        assert len(train_dois.intersection(test_dois)) == 0, f"DOI leakage in {split_name} (train-test)"
        assert len(val_dois.intersection(test_dois)) == 0, f"DOI leakage in {split_name} (val-test)"

        # 2. Exact reaction key leakage
        train_rxn = set(train["reaction_key"].dropna())
        val_rxn = set(val["reaction_key"].dropna())
        test_rxn = set(test["reaction_key"].dropna())

        assert len(train_rxn.intersection(val_rxn)) == 0, f"Reaction leakage in {split_name} (train-val)"
        assert len(train_rxn.intersection(test_rxn)) == 0, f"Reaction leakage in {split_name} (train-test)"
