"""Phase 1 T01-T05 Live Verification + T06 Cryptographic Freeze Manifest.

Records:
  - Live verification outputs of T01-T05 with frozen Phase 1 models (`checkpoints/process_first/`)
  - Code module SHA-256 hashes (workspace has no `.git` repository; exact cryptographic hashes lock source state)
  - Checkpoint identifiers & SHA-256 hashes (`process_first/` & `matched_partition/`)
  - Physical database identifiers & SHA-256 hashes
  - Active Phase 1 configuration constants & thresholds

Outputs:
  - reports/validation/phase1_frozen_manifest.json
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from synthesis_planner.agents.planner.process_first_planner import ProcessFirstSynthesisPlanner
from synthesis_planner.chem.formula import balance_with_optional
from synthesis_planner.models.process.process_precursor_selector import ProcessPrecursorSelector
from synthesis_planner.models.process.process_predictor import _METHOD_CONDITION_PRIORS, ProcessProtocolPredictor
from synthesis_planner.paths import CHECKPOINT_DIR, DATA_DIR, INTERIM_DIR, PROCESSED_DIR, REPORTS_DIR

ROOT = Path(__file__).resolve().parents[1]
from synthesis_planner.physics.operating_domain import (
    CLAMP_THERMO_THRESHOLD_KJ_PER_ATOM,
    METHOD_DOMAIN_SPEC,
    SUPPORTED_IN_DOMAIN_METHODS,
    THERMO_BLOCK_THRESHOLD_KJ_PER_ATOM,
    classify_open_system_pvd_conservation,
    normalize_reaction_energy_basis,
)
from synthesis_planner.physics.process_representations import (
    DEFAULT_SCORE_WEIGHTS,
    GATE_PENALTY_LAMBDA,
    build_process_physical_representation,
)
from synthesis_planner.physics.thermodynamics.solution_thermo import (
    _load_unified_dft_pool,
    get_hull_residual_distribution,
)

OUT_JSON = REPORTS_DIR / "validation" / "phase1_frozen_manifest.json"


def _sha256_file(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"path": path.relative_to(ROOT).as_posix(), "exists": False}
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return {
        "path": path.relative_to(ROOT).as_posix(),
        "exists": True,
        "size_bytes": path.stat().st_size,
        "sha256": h.hexdigest(),
    }


def _verify_live_phase1() -> dict[str, Any]:
    proc_pred = ProcessProtocolPredictor.load(CHECKPOINT_DIR / "process_first" / "process_predictor.pt")
    cond_sel = ProcessPrecursorSelector.load(CHECKPOINT_DIR / "process_first" / "process_precursor_selector.pt")
    planner = ProcessFirstSynthesisPlanner(proc_pred, cond_sel)

    # T01 & T02 live verification: SrTiO3 PLD & BaTiO3 PLD
    r_sto_pld = planner.plan("SrTiO3", desired_product_form="epitaxial_thin_film", override_method_family="pulsed_laser_deposition", substrate_material="Al2O3", pressure_mtorr=50.0)
    r_bto_pld = planner.plan("BaTiO3", desired_product_form="thin_film", override_method_family="pulsed_laser_deposition", substrate_material="Al2O3")

    # T03 live verification: LiFePO4 inert with oxalate + carbonate + ammonium phosphate
    bal_lfp = balance_with_optional(["FeH4(CO3)2", "Li2CO3", "PH6NO4"], "LiFePO4", atmosphere_kind="inert")
    r_lfp = planner.plan("LiFePO4", desired_product_form="bulk_powder", atmosphere_kind="inert")
    r_lfp_canon = build_process_physical_representation("LiFePO4", ["FeH4(CO3)2", "Li2CO3", "PH6NO4"], "bulk_solid_state", 715.0, 360.0, atmosphere_kind="inert")

    # T04 live verification: missing vs zero vs incident/incorporated vs adsorption-controlled
    f_miss = classify_open_system_pvd_conservation("CuInSe2", ["Cu", "In", "Se"], True, "argon", "sputter_deposition", {"Cu": 1.0, "In": 1.0})
    f_zero = classify_open_system_pvd_conservation("CuInSe2", ["Cu", "In", "Se"], True, "argon", "sputter_deposition", {"Cu": 1.0, "In": 1.0, "Se": 0.0})
    f_inc = classify_open_system_pvd_conservation("GaAs", ["Ga", "As"], True, "vacuum", "molecular_beam_epitaxy", {"Ga": 1.0, "As": 5.0}, incorporation_efficiencies={"Ga": 1.0, "As": 0.2})
    f_ads = classify_open_system_pvd_conservation("CuInSe2", ["Cu", "In", "Se"], True, "argon", "sputter_deposition", {"Cu": 1.0, "In": 1.0, "Se": 6.0}, adsorption_controlled=True)

    # T05 live verification: constant-scaling invariance across k=1, k=2, and formula doubling
    t1 = normalize_reaction_energy_basis(18.0, "LiFePO4", 1000.0, reaction_scale_factor=1.0)
    t2 = normalize_reaction_energy_basis(36.0, "LiFePO4", 1000.0, reaction_scale_factor=2.0)
    b1 = normalize_reaction_energy_basis(20.0, "BaTiO3", 1200.0, reaction_scale_factor=1.0)
    b2 = normalize_reaction_energy_basis(40.0, "Ba2Ti2O6", 1200.0, reaction_scale_factor=1.0)

    return {
        "T01_T02_SrTiO3_PLD": {
            "status": r_sto_pld["status"],
            "stage1_method": r_sto_pld["stage1_process_prediction"]["method_family"],
            "stage1_T_C": r_sto_pld["stage1_process_prediction"]["primary_temperature_C"],
            "stage1_P_mtorr": r_sto_pld["stage1_process_prediction"]["growth_pressure_mtorr"],
            "stage1_atm": r_sto_pld["stage1_process_prediction"]["atmosphere_kind"],
            "best_precursors": r_sto_pld["best_route"]["precursors"],
            "source_compatibility_ok": r_sto_pld["best_route"]["physics_report"]["process_observables"]["source_compatibility"]["compatible"],
        },
        "T01_T02_BaTiO3_PLD": {
            "status": r_bto_pld["status"],
            "stage1_method": r_bto_pld["stage1_process_prediction"]["method_family"],
            "stage1_raw_neural_method": r_bto_pld["stage1_process_prediction"]["raw_neural_method_family"],
            "stage1_T_C": r_bto_pld["stage1_process_prediction"]["primary_temperature_C"],
            "stage1_P_mtorr": r_bto_pld["stage1_process_prediction"]["growth_pressure_mtorr"],
            "best_precursors": r_bto_pld["best_route"]["precursors"],
            "source_compatibility_ok": r_bto_pld["best_route"]["physics_report"]["process_observables"]["source_compatibility"]["compatible"],
        },
        "T03_LiFePO4_inert": {
            "canonical_balanced_equation": str(bal_lfp) if bal_lfp else None,
            "canonical_accepted": r_lfp_canon.accepted,
            "canonical_balanced_ok": r_lfp_canon.balanced_ok,
            "planner_live_status": r_lfp["status"],
            "planner_live_precursors": r_lfp["best_route"]["precursors"],
            "planner_live_accepted": r_lfp["best_route"]["accepted"],
        },
        "T04_open_system_flux": {
            "missing_flux_reason": f_miss["rejection_reason"],
            "zero_flux_reason": f_zero["rejection_reason"],
            "sticking_incorporated_status": f_inc["conservation_status"],
            "sticking_incident_vs_incorporated": {
                "incident": f_inc.get("incident_flux_fractions"),
                "incorporated": f_inc.get("incorporated_composition_fractions"),
            },
            "adsorption_controlled_status": f_ads["conservation_status"],
            "excess_volatile_sources": f_ads.get("excess_volatile_sources"),
        },
        "T05_scale_invariance": {
            "LiFePO4_x1_vs_x2_invariant": (t1 == t2),
            "LiFePO4_dG_per_atom_kJ": t1["delta_G_kJ_per_mol_atom"],
            "LiFePO4_thermo_blocked": t1["thermo_blocked"],
            "BaTiO3_vs_Ba2Ti2O6_invariant": (b1["delta_G_kJ_per_mol_atom"] == b2["delta_G_kJ_per_mol_atom"] and b1["thermo_blocked"] == b2["thermo_blocked"]),
            "BaTiO3_dG_per_atom_kJ": b1["delta_G_kJ_per_mol_atom"],
            "BaTiO3_thermo_blocked": b1["thermo_blocked"],
        },
    }


def _freeze_physical_resources_r08() -> dict[str, Any]:
    """R08: Materialize & freeze hull_residual_distribution.json + inspect expanded mp_cache.sqlite."""
    hull_path = PROCESSED_DIR / "physics_reference" / "hull_residual_distribution.json"
    dist = get_hull_residual_distribution()
    payload = {
        **dist.to_summary_dict(),
        "residuals_true_minus_hull_eV_atom": list(dist.residuals_eV_atom),
    }
    hull_path.parent.mkdir(parents=True, exist_ok=True)
    hull_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    sq_path = INTERIM_DIR / "mp_cache" / "mp_cache.sqlite"
    sq_stats: dict[str, Any] = {"exists": sq_path.exists()}
    if sq_path.exists():
        conn = sqlite3.connect(sq_path, timeout=15.0)
        sq_stats.update({
            "materials_total_rows": int(conn.execute("SELECT COUNT(*) FROM materials").fetchone()[0]),
            "materials_found_rows": int(conn.execute("SELECT COUNT(*) FROM materials WHERE data_json NOT LIKE '%\"_not_found\"%'").fetchone()[0]),
            "chemsys_cached_rows": int(conn.execute("SELECT COUNT(*) FROM chemsys").fetchone()[0]),
        })
        conn.close()
    by_f, all_e = _load_unified_dft_pool()
    return {
        "mp_cache_sqlite_stats": sq_stats,
        "unified_dft_pool_unique_formulas": len(by_f),
        "unified_dft_pool_entries": len(all_e),
        "hull_residual_summary": dist.to_summary_dict(),
    }


def main() -> None:
    t0 = time.time()
    phys_resource_state = _freeze_physical_resources_r08()
    verif = _verify_live_phase1()

    code_paths = [
        ROOT / "synthesis_planner" / "chem" / "formula.py",
        ROOT / "synthesis_planner" / "models" / "process" / "process_predictor.py",
        ROOT / "synthesis_planner" / "models" / "process" / "process_precursor_selector.py",
        ROOT / "synthesis_planner" / "agents" / "planner" / "process_first_planner.py",
        ROOT / "synthesis_planner" / "physics" / "operating_domain.py",
        ROOT / "synthesis_planner" / "physics" / "process_representations.py",
        ROOT / "synthesis_planner" / "physics" / "process_graph.py",
        ROOT / "synthesis_planner" / "physics" / "thermodynamics" / "solution_thermo.py",
        ROOT / "synthesis_planner" / "physics" / "thermodynamics" / "reactions.py",
        ROOT / "synthesis_planner" / "physics" / "kinetics" / "verification.py",
    ]
    ckpt_paths = [
        CHECKPOINT_DIR / "process_first" / "process_predictor.pt",
        CHECKPOINT_DIR / "process_first" / "process_precursor_selector.pt",
        CHECKPOINT_DIR / "process_first" / "agnostic_precursor_selector.pt",
        CHECKPOINT_DIR / "matched_partition" / "element_selector" / "element_selector.pt",
        CHECKPOINT_DIR / "matched_partition" / "conditions" / "xgb_T_C.json",
        CHECKPOINT_DIR / "matched_partition" / "conditions" / "xgb_T_C.conformal.json",
        CHECKPOINT_DIR / "matched_partition" / "conditions" / "xgb_atmosphere.json",
        CHECKPOINT_DIR / "matched_partition" / "impurity" / "xgb_impurity_clean.json",
        CHECKPOINT_DIR / "matched_partition" / "impurity" / "isotonic_clean.pkl",
    ]
    db_paths = [
        PROCESSED_DIR / "nomad_unified_processes.parquet",
        PROCESSED_DIR / "records.parquet",
        PROCESSED_DIR / "physics_reference" / "janaf_thermodynamics.parquet",
        PROCESSED_DIR / "physics_reference" / "nasa_cea_species.parquet",
        PROCESSED_DIR / "physics_reference" / "mp_phase_stability.parquet",
        PROCESSED_DIR / "physics_reference" / "nist_diffusion_extracted.parquet",
        PROCESSED_DIR / "physics_reference" / "hull_residual_distribution.json",
        INTERIM_DIR / "mp_cache" / "mp_cache.sqlite",
        DATA_DIR / "raw" / "materials_project" / "materials_summary.json",
        DATA_DIR / "external" / "ald" / "ald_precursor_properties.json",
    ]

    manifest = {
        "phase": "Frozen Implementation & Complete Physical Resource State (Phase 1 + R03/R04/R08)",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "execution_time_s": round(time.time() - t0, 2),
        "vcs_status": "no_git_repository_present_source_locked_via_sha256",
        "tasks_completed": ["T01", "T02", "T03", "T04", "T05", "T06", "R03", "R04", "R08"],
        "physical_resource_state_r08": phys_resource_state,
        "phase1_verification_checks": verif,
        "code_module_hashes": [_sha256_file(p) for p in code_paths],
        "checkpoint_identifiers": [_sha256_file(p) for p in ckpt_paths],
        "physical_and_training_databases": [_sha256_file(p) for p in db_paths],
        "frozen_configuration": {
            "supported_in_domain_methods": sorted(SUPPORTED_IN_DOMAIN_METHODS),
            "thermo_block_threshold_kJ_per_mol_atom": THERMO_BLOCK_THRESHOLD_KJ_PER_ATOM,
            "clamp_thermo_threshold_kJ_per_mol_atom": CLAMP_THERMO_THRESHOLD_KJ_PER_ATOM,
            "default_score_weights": DEFAULT_SCORE_WEIGHTS,
            "gate_penalty_lambda": GATE_PENALTY_LAMBDA,
            "method_condition_priors": _METHOD_CONDITION_PRIORS,
            "method_domain_spec": METHOD_DOMAIN_SPEC,
        },
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Frozen Phase 1 manifest written to {OUT_JSON} ({time.time() - t0:.2f}s)")


if __name__ == "__main__":
    main()
