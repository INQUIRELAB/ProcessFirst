"""Build the complete standardized scientific dataset foundation."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd

from synthesis_planner.chem.formula import chemical_family, chemical_system, try_parse
from synthesis_planner.data.manifest_builder import build_source_manifest
from synthesis_planner.data.parsers.arrows_data import parse_arrows_data
from synthesis_planner.data.parsers.janaf_thermo import parse_janaf_catalog_and_tables
from synthesis_planner.data.parsers.nasa_cea_thermo import parse_nasa_cea_thermo
from synthesis_planner.data.parsers.nist_diffusion import parse_nist_diffusion
from synthesis_planner.data.parsers.precursor_genome import parse_precursor_genome
from synthesis_planner.paths import PROCESSED_DIR, RAW_DIR, SPLITS_DIR

log = logging.getLogger(__name__)


def build_unified_materials_database(out_dir: Path, raw_dir: Path) -> pd.DataFrame:
    """Build unified materials table standardizing compositions, crystal symmetry, and thermochemical origins."""
    out_dir.mkdir(parents=True, exist_ok=True)
    records = []

    # 1. Materials Project records
    mp_path = raw_dir / "materials_project" / "materials_summary.json"
    if mp_path.exists():
        mp_data = json.loads(mp_path.read_text(encoding="utf-8"))
        for d in mp_data:
            formula = d.get("formula_pretty")
            tp, _ = try_parse(formula)
            records.append({
                "material_id": d.get("material_id"),
                "formula": formula,
                "reduced_formula": tp.reduced if tp else formula,
                "chemsys": d.get("chemsys") or (chemical_system(tp.elements) if tp else None),
                "elements": d.get("elements") or (sorted(tp.elements) if tp else []),
                "nelements": d.get("nelements") or (len(tp.elements) if tp else 0),
                "family": chemical_family(tp.element_set) if tp else "unknown",
                "density_g_cm3": d.get("density"),
                "volume_A3": d.get("volume"),
                "spacegroup_number": d.get("spacegroup_number"),
                "spacegroup_symbol": d.get("spacegroup_symbol"),
                "crystal_system": d.get("crystal_system"),
                "formation_energy_per_atom_eV": d.get("formation_energy_per_atom"),
                "energy_above_hull_eV": d.get("energy_above_hull"),
                "is_stable": d.get("is_stable", False),
                "band_gap_eV": d.get("band_gap"),
                "data_origin": "materials_project_dft",
                "source_doi": "10.1063/1.4812323"
            })

    # 2. JANAF unique species
    janaf_cat = raw_dir / "E_nist_janaf" / "catalog.json"
    if janaf_cat.exists():
        janaf_data = json.loads(janaf_cat.read_text(encoding="utf-8"))
        for d in janaf_data:
            formula = d.get("formula", "").strip()
            if not formula:
                continue
            tp, _ = try_parse(formula)
            records.append({
                "material_id": f"janaf:{d.get('table')}",
                "formula": formula,
                "reduced_formula": tp.reduced if tp else formula,
                "chemsys": chemical_system(tp.elements) if tp else None,
                "elements": sorted(tp.elements) if tp else [],
                "nelements": len(tp.elements) if tp else 0,
                "family": chemical_family(tp.element_set) if tp else "unknown",
                "density_g_cm3": None,
                "volume_A3": None,
                "spacegroup_number": None,
                "spacegroup_symbol": None,
                "crystal_system": None,
                "formation_energy_per_atom_eV": None,
                "energy_above_hull_eV": None,
                "is_stable": None,
                "band_gap_eV": None,
                "data_origin": "nist_janaf_experimental",
                "source_doi": "10.18434/T42S31"
            })

    df = pd.DataFrame(records)
    # Deduplicate material_id
    df = df.drop_duplicates(subset=["material_id"]).reset_index(drop=True)
    out_file = out_dir / "materials.parquet"
    df.to_parquet(out_file, index=False)

    schema_info = {
        "record_count": len(df),
        "columns": list(df.columns),
        "unique_reduced_formulas": int(df["reduced_formula"].nunique()),
        "unique_chemical_systems": int(df["chemsys"].nunique()),
        "data_origins": df["data_origin"].value_counts().to_dict(),
        "units": {
            "density_g_cm3": "g/cm^3",
            "volume_A3": "angstrom^3",
            "formation_energy_per_atom_eV": "eV/atom",
            "energy_above_hull_eV": "eV/atom",
            "band_gap_eV": "eV"
        }
    }
    (out_dir / "schema_info.json").write_text(json.dumps(schema_info, indent=2), encoding="utf-8")
    log.info("Built unified materials database: %d materials -> %s", len(df), out_file)
    return df


def build_pinn_observations(out_dir: Path, raw_dir: Path) -> pd.DataFrame:
    """Build PINN observation dataset and document mathematical PDE compatibility."""
    out_dir.mkdir(parents=True, exist_ok=True)
    df_arrows = parse_arrows_data(raw_dir / "arrows")

    # In situ reaction trajectories from ARROWS
    records = []
    for _, row in df_arrows.iterrows():
        # calculate target formation progress alpha(T) if product fractions are available
        products = row["products"]
        weights = row["product_weight_fractions"]
        alpha = None
        if products and weights and len(products) == len(weights):
            tot = sum(weights)
            if tot > 0:
                # fraction of last product (typically the target phase)
                alpha = float(weights[-1]) / float(tot)
        records.append({
            "observation_id": row["trajectory_id"],
            "system": row["system"],
            "precursors": row["precursors"],
            "temperature_C": row["temperature_C"],
            "temperature_K": row["temperature_K"],
            "heating_rate": row["heating_rate"],
            "atmosphere": row["atmosphere"],
            "reaction_progress_alpha": alpha,
            "measured_products": products,
            "product_weight_fractions": weights,
            "has_xrd_spectrum": row["has_xrd_spectrum"],
            "n_xrd_points": row["n_xrd_points"],
            "observation_type": "in_situ_reaction_progress_0D",
            "mathematical_model_scope": "lumped_solid_state_kinetics_ODE",
            "data_origin": "arrows_in_situ_xrd"
        })

    df_obs = pd.DataFrame(records)
    out_file = out_dir / "reaction_progress_trajectories.parquet"
    df_obs.to_parquet(out_file, index=False)

    metadata = {
        "observation_record_count": len(df_obs),
        "systems_covered": df_obs["system"].unique().tolist() if not df_obs.empty else [],
        "observation_type": "in_situ_reaction_progress_0D",
        "pinn_pde_compatibility_status": "INCOMPATIBLE_WITH_1D_SPATIAL_DIFFUSION_LOSS",
        "scientific_justification": (
            "The reaction-diffusion PINN models a spatially-resolved 1D continuum field u(xi, tau) "
            "subject to boundary fluxes. The available experimental synthesis datasets (Kononova 2019, "
            "Lee 2025, Precursor Genome, ARROWS) measure bulk/powder X-ray diffraction and phase "
            "evolution alpha(t), which represent spatially lumped 0D reaction extents governed by "
            "solid-state kinetic rate laws (e.g., Avrami-Erofeev or Jander diffusion models), NOT spatial "
            "concentration fields u(x, t). Spatial concentration profiles must NOT be fabricated from "
            "powder reaction products. True spatially-resolved EPMA/SIMS diffusion couple profiles remain "
            "absent from text-mined powder recipe corpora."
        ),
        "reusability": (
            "Reaction progress trajectories can be used for lumped solid-state kinetic parameter "
            "estimation (rate constant k(T), activation energy E_a) to evaluate dimensionless Damköhler "
            "numbers Da = k * L^2 / D, but CANNOT be used as spatial collocation targets for PINN loss."
        )
    }
    (out_dir / "observation_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    log.info("Built PINN observation view: %d records -> %s", len(df_obs), out_file)
    return df_obs


def build_pinn_parameters(out_dir: Path, raw_dir: Path) -> pd.DataFrame:
    """Build standardized PINN diffusion and kinetic parameter database with documented SI units."""
    out_dir.mkdir(parents=True, exist_ok=True)
    df_diff = parse_nist_diffusion(raw_dir / "nist_diffusion")
    out_file = out_dir / "diffusion_parameters.parquet"
    df_diff.to_parquet(out_file, index=False)

    valid_q = df_diff[df_diff["Q_kJ_mol"].notna()]
    valid_d0 = df_diff[df_diff["D0_m2_s"].notna()]

    summary = {
        "total_diffusion_records": len(df_diff),
        "impurity_diffusion_records": int((df_diff["diffusion_type"] == "impurity").sum()),
        "self_diffusion_records": int((df_diff["diffusion_type"] == "self").sum()),
        "records_with_D0": int(len(valid_d0)),
        "records_with_Q": int(len(valid_q)),
        "records_with_complete_arrhenius": int(len(df_diff[df_diff["D0_m2_s"].notna() & df_diff["Q_kJ_mol"].notna()])),
        "experimental_records": int((df_diff["method"] == "experimental").sum()),
        "first_principles_dft_records": int((df_diff["method"] == "first_principles_dft").sum()),
        "unique_diffusant_elements": int(df_diff["diffusant"].nunique()),
        "unique_host_elements": int(df_diff["host"].nunique()),
        "units": {
            "D0": "m^2 / s",
            "Q_kJ_mol": "kJ / mol",
            "Q_J_mol": "J / mol",
            "Q_eV": "eV",
            "T_min_K": "Kelvin (K)",
            "T_max_K": "Kelvin (K)",
            "D_at_T_min": "m^2 / s",
            "D_at_T_max": "m^2 / s"
        },
        "statistical_ranges": {
            "Q_kJ_mol_median": float(valid_q["Q_kJ_mol"].median()) if not valid_q.empty else None,
            "Q_kJ_mol_p10": float(valid_q["Q_kJ_mol"].quantile(0.10)) if not valid_q.empty else None,
            "Q_kJ_mol_p90": float(valid_q["Q_kJ_mol"].quantile(0.90)) if not valid_q.empty else None,
            "D0_m2_s_median": float(valid_d0["D0_m2_s"].median()) if not valid_d0.empty else None,
        },
        "quality_rule": "Missing kinetic/diffusion parameters remain NaN and are NEVER imputed as zero."
    }
    (out_dir / "parameter_catalog.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log.info("Built PINN parameter database: %d diffusion entries -> %s", len(df_diff), out_file)
    return df_diff


def build_physics_reference(out_dir: Path, raw_dir: Path) -> dict:
    """Build physics reference tables: JANAF thermochemistry, NASA CEA polynomials, MP phase stability."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. NIST-JANAF
    df_janaf_species, df_janaf_points = parse_janaf_catalog_and_tables(raw_dir / "E_nist_janaf")
    df_janaf_points.to_parquet(out_dir / "janaf_thermodynamics.parquet", index=False)
    df_janaf_species.to_parquet(out_dir / "janaf_species.parquet", index=False)

    # 2. NASA CEA
    df_cea = parse_nasa_cea_thermo(raw_dir / "nasa_cea")
    df_cea.to_parquet(out_dir / "nasa_cea_species.parquet", index=False)

    # 3. Materials Project phase stability
    mp_path = raw_dir / "materials_project" / "materials_summary.json"
    df_mp = pd.DataFrame()
    if mp_path.exists():
        mp_records = json.loads(mp_path.read_text(encoding="utf-8"))
        df_mp = pd.DataFrame(mp_records)
        df_mp.to_parquet(out_dir / "mp_phase_stability.parquet", index=False)

    summary = {
        "janaf_species_count": len(df_janaf_species),
        "janaf_temperature_points": len(df_janaf_points),
        "nasa_cea_species_count": len(df_cea),
        "materials_project_phases": len(df_mp),
        "units": {
            "temperature": "Kelvin (K)",
            "Cp": "J / (mol * K)",
            "entropy_S": "J / (mol * K)",
            "enthalpy_H": "kJ / mol (JANAF) or J / mol (CEA)",
            "gibbs_energy_G": "kJ / mol",
            "energy_above_hull": "eV / atom",
            "formation_energy": "eV / atom"
        }
    }
    (out_dir / "physics_reference_metadata.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log.info("Built physics reference tables (JANAF: %d points, CEA: %d species, MP: %d phases).",
             len(df_janaf_points), len(df_cea), len(df_mp))
    return summary


def build_synthesis_outcomes(out_dir: Path, raw_dir: Path) -> dict:
    """Build unified synthesis outcomes dataset combining Kononova 2019, Lee 2025, Precursor Genome, and ARROWS."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Precursor Genome experiments
    df_pg = parse_precursor_genome(raw_dir / "precursor_genome")
    df_pg.to_parquet(out_dir / "precursor_genome_experiments.parquet", index=False)

    # 2. ARROWS phase evolution
    df_arrows = parse_arrows_data(raw_dir / "arrows")
    df_arrows.to_parquet(out_dir / "arrows_phase_evolution.parquet", index=False)

    # 3. Canonical synthesis recipes (from processed/records.parquet)
    rec_path = PROCESSED_DIR / "records.parquet"
    df_rec = pd.DataFrame()
    if rec_path.exists():
        df_rec = pd.read_parquet(rec_path)
        df_rec.to_parquet(out_dir / "synthesis_recipes.parquet", index=False)

    # 4. Canonical splits
    split_path = SPLITS_DIR / "chrono.parquet"
    df_split = pd.DataFrame()
    if split_path.exists():
        df_split = pd.read_parquet(split_path)
        df_split.to_parquet(out_dir / "splits.parquet", index=False)

    summary = {
        "text_mined_recipes_count": len(df_rec),
        "canonical_usable_recipes": int(df_rec["is_canonical"].sum()) if not df_rec.empty and "is_canonical" in df_rec else 0,
        "precursor_genome_experiments": len(df_pg),
        "arrows_phase_points": len(df_arrows),
        "split_records": len(df_split),
        "units": {
            "temperature": "Celsius (C) and Kelvin (K)",
            "duration": "hours (h), minutes (min), seconds (s)",
            "weights": "weight percentage (%) or mass (g)"
        }
    }
    (out_dir / "synthesis_outcomes_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log.info("Built synthesis outcomes view (Recipes: %d, PG: %d, ARROWS: %d).",
             len(df_rec), len(df_pg), len(df_arrows))
    return summary


def run_full_pipeline() -> dict:
    """Execute complete dataset integration pipeline."""
    log.info("=== Starting complete dataset foundation pipeline ===")
    t0 = datetime.now(timezone.utc)

    # 1. Source manifest
    manifest = build_source_manifest()

    # 2. View 1: Unified Materials Database
    v1_dir = PROCESSED_DIR / "unified_materials_database"
    build_unified_materials_database(v1_dir, RAW_DIR)

    # 3. View 2: PINN Observations
    v2_dir = PROCESSED_DIR / "pinn_observations"
    build_pinn_observations(v2_dir, RAW_DIR)

    # 4. View 3: PINN Parameters
    v3_dir = PROCESSED_DIR / "pinn_parameters"
    build_pinn_parameters(v3_dir, RAW_DIR)

    # 5. View 4: Physics Reference
    v4_dir = PROCESSED_DIR / "physics_reference"
    build_physics_reference(v4_dir, RAW_DIR)

    # 6. View 5: Synthesis Outcomes
    v5_dir = PROCESSED_DIR / "synthesis_outcomes"
    build_synthesis_outcomes(v5_dir, RAW_DIR)

    elapsed_s = (datetime.now(timezone.utc) - t0).total_seconds()
    log.info("=== Completed complete dataset foundation pipeline in %.2f s ===", elapsed_s)
    return {"status": "SUCCESS", "elapsed_seconds": elapsed_s}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run_full_pipeline()

