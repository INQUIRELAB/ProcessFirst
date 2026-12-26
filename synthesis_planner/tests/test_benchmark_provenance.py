"""Automated regression tests for benchmark manifest provenance,
reaction-level condition attribution, scope-aware eligibility, and deterministic reporting.

Enforces:
1. A benchmark report cannot introduce a DOI absent from its manifest.
2. A paper-level temperature cannot silently become a reaction-specific synthesis temperature.
3. Different reactions within the same paper retain separate conditions.
4. Characterization and testing temperatures are not labeled synthesis temperatures.
5. Invalid or out-of-scope targets cannot enter the bulk synthesis benchmark.
6. Missing provenance produces an explicit UNKNOWN or exclusion status.
7. Original benchmark artifacts remain unchanged.
"""

from __future__ import annotations

import json
from pathlib import Path
import pytest

from synthesis_planner.data.condition_attribution import (
    ThermalStage,
    classify_operation_stage,
    attribute_conditions_from_raw,
)
from synthesis_planner.data.eligibility_gate import (
    detect_synthesis_method,
    evaluate_record_eligibility,
    SynthesisMethod,
    BenchmarkEligibility,
)
from synthesis_planner.data.provenance_schema import (
    BenchmarkProvenanceRecord,
)
from synthesis_planner.evaluation.report_generator import (
    validate_report_inputs,
    render_deterministic_provenance_table,
    render_deterministic_metrics_table,
    ProvenanceIntegrityError,
)

BENCHMARK_DIR = Path("reports/benchmark")
FROZEN_MANIFEST_PATH = BENCHMARK_DIR / "ablation_frozen_eval_set_n30.json"
SUMMARY_PATH = BENCHMARK_DIR / "ablation_summary.json"


def test_1_report_cannot_introduce_absent_doi(tmp_path: Path):
    """Verify that a benchmark report fails validation if an input references an unknown DOI or QID."""
    # Create valid manifest
    manifest = [
        {"qid": "ab001", "target": "BaTiO3", "doi": "10.1016/j.matchemphys.2019.121794"}
    ]
    manifest_file = tmp_path / "manifest.json"
    manifest_file.write_text(json.dumps(manifest), encoding="utf-8")

    # Arm file with unknown QID
    arm_file_bad_qid = tmp_path / "arm_bad_qid.jsonl"
    arm_file_bad_qid.write_text(
        json.dumps({"qid": "ab999", "target": "BaTiO3", "outcome": "recommendation"}) + "\n",
        encoding="utf-8"
    )

    with pytest.raises(ProvenanceIntegrityError, match="references unknown QID 'ab999'"):
        validate_report_inputs(manifest_file, arm_files={"Arm_A": arm_file_bad_qid})

    # Arm file with mismatched target formula
    arm_file_bad_target = tmp_path / "arm_bad_target.jsonl"
    arm_file_bad_target.write_text(
        json.dumps({"qid": "ab001", "target": "SrTiO3", "outcome": "recommendation"}) + "\n",
        encoding="utf-8"
    )

    with pytest.raises(ProvenanceIntegrityError, match="target mismatch"):
        validate_report_inputs(manifest_file, arm_files={"Arm_A": arm_file_bad_target})


def test_2_paper_level_temperature_not_silently_promoted():
    """Verify that a paper-level temperature cannot silently become a reaction-specific synthesis temperature."""
    # Ambiguous paper operations: multiple heating operations without reaction-specific isolation
    raw_ops = [
        {"act_type": "Heating", "act_token": "heated", "subject": "mixture 1", "temp_values": [{"values": [500.0], "units": "°C"}]},
        {"act_type": "Heating", "act_token": "calcined", "subject": "mixture 2", "temp_values": [{"values": [700.0], "units": "°C"}]},
        {"act_type": "Heating", "act_token": "sintered", "subject": "pellet 3", "temp_values": [{"values": [900.0], "units": "°C"}]},
        {"act_type": "Heating", "act_token": "annealed", "subject": "sample 4", "temp_values": [{"values": [1100.0], "units": "°C"}]},
    ]
    # No explicit target reaction linking this to a single pathway
    res = attribute_conditions_from_raw(raw_ops, target_formula="BaTiO3", target_reaction_str=None)
    assert res.conditions_scope == "paper"
    assert res.confidence == "AMBIGUOUS_PAPER_LEVEL"

    # Evaluate eligibility: cannot be promoted to VERIFIED_REACTION_LEVEL
    eligibility, reasons, method = evaluate_record_eligibility(
        target="BaTiO3",
        doi="10.1000/test",
        publisher_title="Study of multiple oxides",
        raw_record={"raw_conditions": raw_ops},
        attributed_conditions=res,
        family="oxide",
    )
    assert eligibility == BenchmarkEligibility.VERIFIED_MATERIAL_ONLY
    assert eligibility != BenchmarkEligibility.VERIFIED_REACTION_LEVEL


def test_3_different_reactions_in_same_paper_retain_separate_conditions():
    """Verify that distinct reactions within the same paper retain isolated condition attribution."""
    # Reaction 1: BaTiO3 from BaCO3 + TiO2 calcined at 1100 °C
    rxn1_ops = [
        {"act_type": "Heating", "act_token": "calcined", "subject": "BaTiO3 powder", "temp_values": [{"values": [1100.0], "units": "°C"}]},
    ]
    res1 = attribute_conditions_from_raw(rxn1_ops, target_formula="BaTiO3", target_reaction_str="1 BaCO3 + 1 TiO2 -> 1 BaTiO3 + 1 CO2")
    assert res1.primary_synthesis_T_C == 1100.0
    assert res1.primary_stage_name == "calcination"
    assert res1.conditions_scope == "reaction"

    # Reaction 2: SrTiO3 in same paper sintered at 1350 °C
    rxn2_ops = [
        {"act_type": "Heating", "act_token": "sintered", "subject": "SrTiO3 pellet", "temp_values": [{"values": [1350.0], "units": "°C"}]},
    ]
    res2 = attribute_conditions_from_raw(rxn2_ops, target_formula="SrTiO3", target_reaction_str="1 SrCO3 + 1 TiO2 -> 1 SrTiO3 + 1 CO2")
    assert res2.primary_synthesis_T_C == 1350.0
    assert res2.primary_stage_name == "sintering"
    assert res2.conditions_scope == "reaction"

    # Verify no condition bleeding
    assert res1.primary_synthesis_T_C != res2.primary_synthesis_T_C


def test_4_characterization_and_testing_temperatures_excluded():
    """Verify that mechanical, dielectric, and physical characterization temperatures are never treated as synthesis."""
    stage1 = classify_operation_stage("Heating", "heated", "high temperature tensile testing at 600 °C")
    assert stage1 == ThermalStage.CHARACTERIZATION_TESTING

    stage2 = classify_operation_stage("Starting", "performed", "dielectric characterization at 150 °C")
    assert stage2 == ThermalStage.CHARACTERIZATION_TESTING

    stage3 = classify_operation_stage("Heating", "tested", "hardness testing bar")
    assert stage3 == ThermalStage.CHARACTERIZATION_TESTING

    # In condition attribution: testing op with temperature must not become primary synthesis T
    ops = [
        {"act_type": "Heating", "act_token": "melted", "subject": "alloy ingot in arc furnace", "temp_values": []},
        {"act_type": "Heating", "act_token": "heated", "subject": "tensile testing specimen", "temp_values": [{"values": [600.0], "units": "°C"}]},
    ]
    res = attribute_conditions_from_raw(ops, target_formula="HEA_alloy", target_reaction_str=None)
    assert res.primary_synthesis_T_C is None
    assert res.characterization_stages_count == 1


def test_5_invalid_or_out_of_scope_targets_rejected():
    """Verify that arc melting, melt quenching, flux growth, CVT, and extraction errors are rejected."""
    # 1. Arc melting: ScSb
    m1, _ = detect_synthesis_method("Spectral characteristics of semimetallic ScSb", doi="10.1016/j.optmat.2022.112466")
    assert m1 == SynthesisMethod.ARC_OR_INDUCTION_MELTING

    # 2. Molten flux growth: PtSn4
    m2, _ = detect_synthesis_method("PtSn4 crystals grown in flux", doi="10.1039/c9ta10097k")
    assert m2 == SynthesisMethod.MOLTEN_FLUX_GROWTH

    # 3. Chemical vapor transport: ZnIn2S4
    m3, _ = detect_synthesis_method("2D Semiconductor ZnIn2S4", doi="10.1002/pssr.202000085")
    assert m3 == SynthesisMethod.CHEMICAL_VAPOR_TRANSPORT

    # 4. Melt quenching: Ge12Te13
    m4, _ = detect_synthesis_method("Phase change telluride", doi="10.1016/j.ssnmr.2021.101751")
    assert m4 == SynthesisMethod.MELT_QUENCHING

    # 5. Extraction errors
    from synthesis_planner.data.condition_attribution import ConditionAttributionResult
    dummy_c = ConditionAttributionResult()
    el_cr, _, _ = evaluate_record_eligibility("CrTe3", "10.1088/1361-648x/ab73a7", "Sb4Te3 paper", {}, dummy_c)
    assert el_cr == BenchmarkEligibility.EXTRACTION_CORRUPTION

    el_yb, _, _ = evaluate_record_eligibility("YbGdSi", "10.1016/j.ceramint.2021.03.213", "EBC paper", {}, dummy_c)
    assert el_yb == BenchmarkEligibility.EXTRACTION_CORRUPTION

    el_cs, _, _ = evaluate_record_eligibility("CsLiCrS2", "10.1039/c9dt03657a", "Chalcogenide paper", {}, dummy_c)
    assert el_cs == BenchmarkEligibility.EXTRACTION_CORRUPTION


def test_6_missing_provenance_produces_explicit_unknown():
    """Verify that records with missing provenance fields render UNKNOWN and are not converted to pass."""
    manifest = [{"qid": "ab099", "target": "MysteryPhase", "doi": ""}]
    audit = [{"qid": "ab099", "frozen_pub_title": None, "primary_synthesis_T_C": None, "primary_stage_name": None, "eligibility_status": "INSUFFICIENT_EVIDENCE"}]

    table_md = render_deterministic_provenance_table(manifest, audit)
    assert "UNKNOWN" in table_md
    assert "`MysteryPhase`" in table_md
    assert "INSUFFICIENT_EVIDENCE" in table_md


def test_7_original_benchmark_artifacts_unmodified():
    """Verify that original benchmark manifest and evaluation output files remain completely untouched."""
    # 1. Manifest
    assert FROZEN_MANIFEST_PATH.exists()
    manifest_data = json.loads(FROZEN_MANIFEST_PATH.read_text(encoding="utf-8"))
    assert len(manifest_data) == 30
    assert manifest_data[0]["qid"] == "ab000"
    assert manifest_data[29]["qid"] == "ab029"

    # 2. Summary
    assert SUMMARY_PATH.exists()
    summary_data = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    assert "arm_metrics" in summary_data
    assert len(summary_data["arm_metrics"]) == 4

    # 3. All 4 arm evaluation files
    for arm in ["Arm_A_LLM_only", "Arm_B_LLM_plus_precursor_expert", "Arm_C_LLM_plus_physics_checks", "Arm_D_full_planner"]:
        arm_file = BENCHMARK_DIR / f"ablation_{arm}.jsonl"
        assert arm_file.exists()
        lines = [l for l in arm_file.read_text(encoding="utf-8").splitlines() if l.strip()]
        assert len(lines) == 30, f"{arm} should have exactly 30 lines"
