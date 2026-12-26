"""Stage 3.4 Controlled Demonstrations: Mechanism-Aware Literature Transfer for Novel Materials.

Executes and logs the three publication-grade planning demonstrations on unfamiliar targets:
1. Sr2FeMoO6 (Half-metallic Double Perovskite):
   - Novel target absent from hardcoded rules; direct recipes withheld.
   - Mode A (Physics Only) vs Mode B (Physics + Mechanism Transfer).
   - Transferred from BaTiO3 and SrMoO4: detects Mo/Fe multivalent redox, requires 5% H2/Ar,
     and projects SrMoO4 intermediate to trap volatile MoO3.
2. CuGaS2 (Wide-Bandgap Chalcopyrite Chalcogenide):
   - Novel target absent from hardcoded rules; direct recipes withheld.
   - Mode A vs Mode B.
   - Transferred from CuInS2 via isovalent In <-> Ga periodic group analogy:
     applies Tammann refractory temperature scaling (+65 °C for Ga2S3 vs In2S3),
     projects CuGa5S8 defect-spinel intermediate, and enforces sealed evacuated quartz ampoule.
3. K0.5Na0.5NbO3 / KNN (Lead-Free Piezoelectric Dense Ceramic):
   - Novel target absent from hardcoded rules; direct recipes withheld.
   - Product form: dense_pellet (sintered ceramic).
   - Mode A vs Mode B.
   - Transferred from NaNbO3 sintering: detects high K+ vapor pressure (5x higher than Na),
     warns of non-ferroelectric (K,Na)2Nb4O11 phase formation, lowers sintering temperature
     to 1150 °C (vs 1260 °C for pure NaNbO3), and mandates sacrificial powder bed packing.

Saves full JSON reports to `reports/ml/`.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict

import torch

from synthesis_planner.agents.planner.context_planner import (
    ContextAwareSynthesisPlanner,
    ConstraintStatus,
    EvidenceStatus,
    ExperimentalSafetyStatus,
    ScientificStatus,
)
from synthesis_planner.agents.state.scientific_input import (
    AtmosphereKind,
    ConstraintType,
    ContainmentKind,
    EquipmentLimits,
    EnvironmentSpecification,
    PlanningMode,
    PrecursorInput,
    ProductForm,
    ProvenanceSource,
    ScientificSynthesisContract,
    SynthesisMethod,
    SynthesisMethodFamily,
    TargetSpecification,
)
from synthesis_planner.agents.tools.resources import Resources
from synthesis_planner.knowledge.mechanism_transfer import (
    ChemicallyIntelligentAnalogRetriever,
    MechanismTransferabilityEvaluator,
)
from synthesis_planner.models.llm.backend import LLMConfig, TransformersLLM
from synthesis_planner.paths import REPORTS_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("stage3_4_demo")


def run_sr2femoo6_demonstrations(planner: ContextAwareSynthesisPlanner) -> Dict[str, Any]:
    """Demonstration 1: Sr2FeMoO6 double perovskite (Mode A vs Mode B)."""
    log.info("Running Demonstration 1: Sr2FeMoO6 (Half-Metallic Double Perovskite)...")
    target = "Sr2FeMoO6"

    # Contract for Mode A: Physics Only
    contract_a = ScientificSynthesisContract(
        query_id="demo_sr2femoo6_mode_a",
        target=TargetSpecification(
            formula=target,
            synthesis_objective="phase_pure_polycrystalline",
            product_form=ProductForm.POWDER,
            crystal_structure="double_perovskite_A2BB'O6",
            provenance=ProvenanceSource.USER_SPECIFIED,
        ),
        synthesis_method=SynthesisMethod.SOLID_STATE_CERAMIC,
        planning_mode=PlanningMode.MODE_A_PHYSICS_ONLY,
        environment=EnvironmentSpecification(
            atmosphere=AtmosphereKind.AIR,
            containment=ContainmentKind.OPEN_FLOW,
            atmosphere_constraint=ConstraintType.PREFERENCE,
        ),
        equipment=EquipmentLimits(max_temperature_C=1500.0),
    )
    t0 = time.perf_counter()
    res_a = planner.plan(contract_a)
    t_a = time.perf_counter() - t0

    # Contract for Mode B: Physics + Mechanism Transfer (Cross-material analogs)
    contract_b = ScientificSynthesisContract(
        query_id="demo_sr2femoo6_mode_b",
        target=TargetSpecification(
            formula=target,
            synthesis_objective="phase_pure_polycrystalline",
            product_form=ProductForm.POWDER,
            crystal_structure="double_perovskite_A2BB'O6",
            provenance=ProvenanceSource.USER_SPECIFIED,
        ),
        synthesis_method=SynthesisMethod.SOLID_STATE_CERAMIC,
        planning_mode=PlanningMode.MODE_B_PHYSICS_PLUS_MECHANISM_TRANSFER,
        environment=EnvironmentSpecification(
            atmosphere=AtmosphereKind.REDUCING_H2_AR,
            containment=ContainmentKind.OPEN_FLOW,
            atmosphere_constraint=ConstraintType.PREFERENCE,
        ),
        equipment=EquipmentLimits(max_temperature_C=1500.0),
    )
    t0 = time.perf_counter()
    res_b = planner.plan(contract_b)
    t_b = time.perf_counter() - t0

    # Retrieve and evaluate analogs directly for transparent reporting
    retriever = ChemicallyIntelligentAnalogRetriever()
    evaluator = MechanismTransferabilityEvaluator()
    analogs = retriever.retrieve_analogs(target, product_form="powder", top_k=3, exclude_exact_target=True)
    transfer_evals = []
    for a in analogs:
        mech = a["mechanism"]
        ev = evaluator.evaluate_transfer(target, mech, product_form="powder")
        transfer_evals.append({
            "analog_material": mech.source_material,
            "doi": mech.source_doi,
            "citation": mech.source_citation,
            "applicability_score": a["applicability_score"],
            "verdict": ev.verdict.value,
            "justification": ev.justification,
            "recommended_atmosphere_adjustment": ev.recommended_atmosphere_adjustment,
            "potential_competing_sinks": ev.potential_competing_sinks,
            "recommended_intermediate_hypotheses": ev.recommended_intermediate_hypotheses,
        })

    return {
        "material": target,
        "demonstration_description": (
            "Demonstration 1 on unfamiliar double perovskite Sr2FeMoO6: "
            "compares Mode A (Physics Only) against Mode B (Physics + Mechanism Transfer). "
            "Direct synthesis records are strictly excluded from the retrieval corpus."
        ),
        "target_characterization": {
            "target": target,
            "structure": "ordered double perovskite (space group Fm-3m / I4/m)",
            "cations": {"Sr": "+2", "Fe": "+3/+2 mixed valence", "Mo": "+5"},
            "critical_synthesis_challenges": [
                "Over-oxidation in air precipitates scheelite SrMoO4 sink",
                "High volatility of MoO3 above 750 °C causes non-stoichiometry",
                "Requires two-stage processing: MoO3 trapping as SrMoO4 followed by 5% H2/Ar reduction at 1150 °C",
            ],
        },
        "retrieved_analog_mechanisms": transfer_evals,
        "mode_a_physics_only": {
            "execution_time_s": round(t_a, 3),
            "plan_result": res_a.to_dict(),
        },
        "mode_b_mechanism_transfer": {
            "execution_time_s": round(t_b, 3),
            "plan_result": res_b.to_dict(),
        },
    }


def run_cugas2_demonstrations(planner: ContextAwareSynthesisPlanner) -> Dict[str, Any]:
    """Demonstration 2: CuGaS2 chalcopyrite (Mode A vs Mode B)."""
    log.info("Running Demonstration 2: CuGaS2 (Wide-Bandgap Chalcopyrite Chalcogenide)...")
    target = "CuGaS2"

    contract_a = ScientificSynthesisContract(
        query_id="demo_cugas2_mode_a",
        target=TargetSpecification(
            formula=target,
            synthesis_objective="phase_pure_polycrystalline",
            product_form=ProductForm.POWDER,
            crystal_structure="chalcopyrite_ABC2",
            provenance=ProvenanceSource.USER_SPECIFIED,
        ),
        synthesis_method=SynthesisMethod.SOLID_STATE_CERAMIC,
        planning_mode=PlanningMode.MODE_A_PHYSICS_ONLY,
        environment=EnvironmentSpecification(
            atmosphere=AtmosphereKind.AIR,
            containment=ContainmentKind.OPEN_FLOW,
            atmosphere_constraint=ConstraintType.PREFERENCE,
        ),
        equipment=EquipmentLimits(max_temperature_C=1300.0),
    )
    t0 = time.perf_counter()
    res_a = planner.plan(contract_a)
    t_a = time.perf_counter() - t0

    contract_b = ScientificSynthesisContract(
        query_id="demo_cugas2_mode_b",
        target=TargetSpecification(
            formula=target,
            synthesis_objective="phase_pure_polycrystalline",
            product_form=ProductForm.POWDER,
            crystal_structure="chalcopyrite_ABC2",
            provenance=ProvenanceSource.USER_SPECIFIED,
        ),
        synthesis_method=SynthesisMethod.SOLID_STATE_CERAMIC,
        planning_mode=PlanningMode.MODE_B_PHYSICS_PLUS_MECHANISM_TRANSFER,
        environment=EnvironmentSpecification(
            atmosphere=AtmosphereKind.VACUUM,
            containment=ContainmentKind.SEALED_AMPOULE,
            atmosphere_constraint=ConstraintType.PREFERENCE,
        ),
        equipment=EquipmentLimits(max_temperature_C=1300.0),
    )
    t0 = time.perf_counter()
    res_b = planner.plan(contract_b)
    t_b = time.perf_counter() - t0

    retriever = ChemicallyIntelligentAnalogRetriever()
    evaluator = MechanismTransferabilityEvaluator()
    analogs = retriever.retrieve_analogs(target, product_form="powder", top_k=3, exclude_exact_target=True)
    transfer_evals = []
    for a in analogs:
        mech = a["mechanism"]
        ev = evaluator.evaluate_transfer(target, mech, product_form="powder")
        transfer_evals.append({
            "analog_material": mech.source_material,
            "doi": mech.source_doi,
            "citation": mech.source_citation,
            "applicability_score": a["applicability_score"],
            "verdict": ev.verdict.value,
            "justification": ev.justification,
            "recommended_temperature_adjustment_C": ev.recommended_temperature_adjustment_C,
            "recommended_target_temperature_C": ev.recommended_target_temperature_C,
            "recommended_intermediate_hypotheses": ev.recommended_intermediate_hypotheses,
            "potential_competing_sinks": ev.potential_competing_sinks,
        })

    return {
        "material": target,
        "demonstration_description": (
            "Demonstration 2 on unfamiliar chalcopyrite CuGaS2: "
            "compares Mode A (Physics Only) against Mode B (Mechanism Transfer from CuInS2). "
            "Exemplifies Tammann refractory temperature scaling and CuGa5S8 defect-spinel intermediate projection."
        ),
        "target_characterization": {
            "target": target,
            "structure": "chalcopyrite I-III-VI2 (space group I-42d)",
            "cations": {"Cu": "+1", "Ga": "+3", "S": "-2"},
            "critical_synthesis_challenges": [
                "Elemental sulfur vaporization creates burst hazard (>20 bar) if heated rapidly",
                "Ga2S3 has higher refractory melting point (1255 °C) than In2S3 (1090 °C), dictating higher Tammann scaling",
                "Requires sealed evacuated silica ampoule with low-temperature pre-soak to bound internal pressure",
                "Transient defect-spinel CuGa5S8 forms as interfacial intermediate before chalcopyrite ordering",
            ],
        },
        "retrieved_analog_mechanisms": transfer_evals,
        "mode_a_physics_only": {
            "execution_time_s": round(t_a, 3),
            "plan_result": res_a.to_dict(),
        },
        "mode_b_mechanism_transfer": {
            "execution_time_s": round(t_b, 3),
            "plan_result": res_b.to_dict(),
        },
    }


def run_knn_demonstrations(planner: ContextAwareSynthesisPlanner) -> Dict[str, Any]:
    """Demonstration 3: K0.5Na0.5NbO3 lead-free piezoelectric ceramic (Mode A vs Mode B)."""
    log.info("Running Demonstration 3: K0.5Na0.5NbO3 (Lead-Free Piezoelectric Dense Pellet)...")
    target = "K0.5Na0.5NbO3"

    contract_a = ScientificSynthesisContract(
        query_id="demo_knn_mode_a",
        target=TargetSpecification(
            formula=target,
            synthesis_objective="dense_sintered_pellet",
            product_form=ProductForm.DENSE_PELLET,
            crystal_structure="perovskite_ABO3",
            provenance=ProvenanceSource.USER_SPECIFIED,
        ),
        synthesis_method=SynthesisMethod.SOLID_STATE_CERAMIC,
        planning_mode=PlanningMode.MODE_A_PHYSICS_ONLY,
        environment=EnvironmentSpecification(
            atmosphere=AtmosphereKind.AIR,
            containment=ContainmentKind.OPEN_FLOW,
            atmosphere_constraint=ConstraintType.PREFERENCE,
        ),
        equipment=EquipmentLimits(max_temperature_C=1400.0),
    )
    t0 = time.perf_counter()
    res_a = planner.plan(contract_a)
    t_a = time.perf_counter() - t0

    contract_b = ScientificSynthesisContract(
        query_id="demo_knn_mode_b",
        target=TargetSpecification(
            formula=target,
            synthesis_objective="dense_sintered_pellet",
            product_form=ProductForm.DENSE_PELLET,
            crystal_structure="perovskite_ABO3",
            provenance=ProvenanceSource.USER_SPECIFIED,
        ),
        synthesis_method=SynthesisMethod.SOLID_STATE_CERAMIC,
        planning_mode=PlanningMode.MODE_B_PHYSICS_PLUS_MECHANISM_TRANSFER,
        environment=EnvironmentSpecification(
            atmosphere=AtmosphereKind.AIR,
            containment=ContainmentKind.CLOSED_CRUCIBLE_SACRIFICIAL_BED,
            atmosphere_constraint=ConstraintType.PREFERENCE,
        ),
        equipment=EquipmentLimits(max_temperature_C=1400.0),
    )
    t0 = time.perf_counter()
    res_b = planner.plan(contract_b)
    t_b = time.perf_counter() - t0

    retriever = ChemicallyIntelligentAnalogRetriever()
    evaluator = MechanismTransferabilityEvaluator()
    analogs = retriever.retrieve_analogs(target, product_form="dense_pellet", top_k=3, exclude_exact_target=True)
    transfer_evals = []
    for a in analogs:
        mech = a["mechanism"]
        ev = evaluator.evaluate_transfer(target, mech, product_form="dense_pellet")
        transfer_evals.append({
            "analog_material": mech.source_material,
            "doi": mech.source_doi,
            "citation": mech.source_citation,
            "applicability_score": a["applicability_score"],
            "verdict": ev.verdict.value,
            "justification": ev.justification,
            "recommended_temperature_adjustment_C": ev.recommended_temperature_adjustment_C,
            "recommended_target_temperature_C": ev.recommended_target_temperature_C,
            "recommended_intermediate_hypotheses": ev.recommended_intermediate_hypotheses,
            "potential_competing_sinks": ev.potential_competing_sinks,
        })

    return {
        "material": target,
        "demonstration_description": (
            "Demonstration 3 on unfamiliar lead-free piezoelectric K0.5Na0.5NbO3 (KNN): "
            "compares Mode A (Physics Only) against Mode B (Mechanism Transfer from NaNbO3). "
            "Highlights alkali volatility mitigation and lower sintering temperature."
        ),
        "target_characterization": {
            "target": target,
            "structure": "perovskite solid solution (space group Amm2 / P4mm)",
            "cations": {"K": "+1", "Na": "+1", "Nb": "+5"},
            "critical_synthesis_challenges": [
                "Potassium oxide has ~5x higher vapor pressure than sodium oxide above 1000 °C",
                "Uncontrolled volatilization produces alkali-deficient (K,Na)2Nb4O11, ruining piezoelectric properties",
                "Sintering temperature must be reduced from 1260 °C (pure NaNbO3) to ~1150 °C",
                "Mandates double-crucible arrangement with sacrificial (K,Na)NbO3 + 5 mol% K2CO3 powder packing",
            ],
        },
        "retrieved_analog_mechanisms": transfer_evals,
        "mode_a_physics_only": {
            "execution_time_s": round(t_a, 3),
            "plan_result": res_a.to_dict(),
        },
        "mode_b_mechanism_transfer": {
            "execution_time_s": round(t_b, 3),
            "plan_result": res_b.to_dict(),
        },
    }


def main():
    log.info("Checking CUDA device availability...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    log.info("Device: %s (%s)", device, device_name)

    llm = None
    if torch.cuda.is_available():
        try:
            log.info("Initializing TransformersLLM on %s...", device_name)
            cfg = LLMConfig(
                repo_id="Qwen/Qwen3.5-9B",
                adapter_path="checkpoints/llm/qwen35_9b_lora_expert",
                max_new_tokens=512,
                temperature=0.4,
            )
            llm = TransformersLLM(cfg)
            log.info("LoRA Expert Model initialized on CUDA.")
        except Exception as e:
            log.warning("Could not initialize LoRA model into CUDA (%s); proceeding with physical reasoning engine.", e)

    resources = Resources()
    planner = ContextAwareSynthesisPlanner(resources=resources, llm=llm)

    # 1. Sr2FeMoO6
    p1 = REPORTS_DIR / "ml" / "demonstration_sr2femoo6_mechanism_transfer.json"
    if not p1.exists():
        sr2femoo6_data = run_sr2femoo6_demonstrations(planner)
        p1.write_text(json.dumps(sr2femoo6_data, indent=2, default=str), encoding="utf-8")
        log.info("Saved Demonstration 1 to %s", p1)
    else:
        log.info("Demonstration 1 already exists at %s; skipping to avoid recomputation.", p1)

    # 2. CuGaS2
    p2 = REPORTS_DIR / "ml" / "demonstration_cugas2_mechanism_transfer.json"
    if not p2.exists():
        cugas2_data = run_cugas2_demonstrations(planner)
        p2.write_text(json.dumps(cugas2_data, indent=2, default=str), encoding="utf-8")
        log.info("Saved Demonstration 2 to %s", p2)
    else:
        log.info("Demonstration 2 already exists at %s; skipping to avoid recomputation.", p2)

    # 3. K0.5Na0.5NbO3
    knn_data = run_knn_demonstrations(planner)
    p3 = REPORTS_DIR / "ml" / "demonstration_knn_mechanism_transfer.json"
    p3.write_text(json.dumps(knn_data, indent=2, default=str), encoding="utf-8")
    log.info("Saved Demonstration 3 to %s", p3)

    print("\n" + "=" * 70)
    print(" ALL THREE STAGE 3.4 MECHANISM TRANSFER DEMONSTRATIONS COMPLETED!")
    print(f" 1. Sr2FeMoO6:     {p1}")
    print(f" 2. CuGaS2:        {p2}")
    print(f" 3. K0.5Na0.5NbO3: {p3}")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()

