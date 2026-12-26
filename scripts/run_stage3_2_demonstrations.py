"""Stage 3.2 Controlled Demonstrations: Objective-Aware, Multi-Route Scientific Planning.

Executes and logs the three publication-grade planning demonstrations:
1. CuInS2: Bulk Polycrystalline Chalcopyrite vs Thin-Film Photovoltaic Absorber.
2. NaNbO3: Phase-Pure Ceramic Powder vs Dense Piezoelectric Ceramic Pellet.
3. Cu2ZnSnS4 (CZTS): Unfamiliar Material with Substrate Boundaries and Multi-Method Comparison.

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
    PrecursorInput,
    ProductForm,
    ProvenanceSource,
    ScientificSynthesisContract,
    SynthesisMethod,
    SynthesisMethodFamily,
    TargetSpecification,
)
from synthesis_planner.agents.tools.resources import Resources
from synthesis_planner.models.llm.backend import LLMConfig, TransformersLLM
from synthesis_planner.paths import REPORTS_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("stage3_2_demo")


def run_cuins2_demonstrations(planner: ContextAwareSynthesisPlanner) -> Dict[str, Any]:
    log.info("Running Demonstration 1: CuInS2 (Bulk Chalcopyrite vs Thin-Film Absorber)...")

    # --- Case 1A: Bulk Polycrystalline Chalcopyrite for Thermoelectric Characterization ---
    contract_bulk = ScientificSynthesisContract(
        query_id="demo_cuins2_bulk_polycrystalline",
        target=TargetSpecification(
            formula="CuInS2",
            desired_phase="condensed_solid",
            product_form=ProductForm.POWDER,
            synthesis_objective="bulk_polycrystalline_reference",
            provenance=ProvenanceSource.USER_SPECIFIED,
        ),
        synthesis_method=SynthesisMethod.SOLID_STATE_CERAMIC,
        environment=EnvironmentSpecification(
            atmosphere=AtmosphereKind.VACUUM,
            containment=ContainmentKind.SEALED_AMPOULE,
            containment_constraint=ConstraintType.PREFERENCE,
        ),
        equipment=EquipmentLimits(
            max_temperature_C=1200.0,
            available_methods=[SynthesisMethodFamily.CONVENTIONAL_SOLID_STATE, SynthesisMethodFamily.THIN_FILM_DEPOSITION],
        ),
    )
    res_bulk = planner.plan(contract_bulk)

    # --- Case 1B: Thin-Film Photovoltaic Absorber on Mo-Substrate ---
    contract_film = ScientificSynthesisContract(
        query_id="demo_cuins2_thin_film_absorber",
        target=TargetSpecification(
            formula="CuInS2",
            desired_phase="thin_film",
            product_form=ProductForm.THIN_FILM,
            morphology="photovoltaic_absorber_layer",
            synthesis_objective="thin_film_solar_absorber",
            provenance=ProvenanceSource.USER_SPECIFIED,
        ),
        synthesis_method=SynthesisMethod.THIN_FILM_DEPOSITION,
        environment=EnvironmentSpecification(
            atmosphere=AtmosphereKind.INERT_NITROGEN,
            containment=ContainmentKind.OPEN_FLOW,
            containment_constraint=ConstraintType.PREFERENCE,
        ),
        equipment=EquipmentLimits(
            max_temperature_C=550.0,  # Bound by glass substrate softening
            available_methods=[SynthesisMethodFamily.CONVENTIONAL_SOLID_STATE, SynthesisMethodFamily.THIN_FILM_DEPOSITION],
        ),
    )
    res_film = planner.plan(contract_film)

    return {
        "material": "CuInS2",
        "demonstration_description": "Objective-aware comparison between bulk powder chalcopyrite vs thin-film solar absorber.",
        "objective_A_bulk": res_bulk.to_dict(),
        "objective_B_thin_film": res_film.to_dict(),
    }


def run_nanbo3_demonstrations(planner: ContextAwareSynthesisPlanner) -> Dict[str, Any]:
    log.info("Running Demonstration 2: NaNbO3 (Powder Calcination vs Dense Functional Pellet)...")

    # --- Case 2A: Phase-Pure Ceramic Powder for Dielectric / Catalyst Study ---
    contract_powder = ScientificSynthesisContract(
        query_id="demo_nanbo3_powder",
        target=TargetSpecification(
            formula="NaNbO3",
            desired_phase="polycrystalline_ceramic",
            product_form=ProductForm.POWDER,
            synthesis_objective="phase_pure_catalyst_powder",
            provenance=ProvenanceSource.USER_SPECIFIED,
        ),
        synthesis_method=SynthesisMethod.SOLID_STATE_CERAMIC,
        environment=EnvironmentSpecification(
            atmosphere=AtmosphereKind.AIR,
            containment=ContainmentKind.OPEN_FLOW,
        ),
        equipment=EquipmentLimits(max_temperature_C=1400.0),
    )
    res_powder = planner.plan(contract_powder)

    # --- Case 2B: Dense Functional Ceramic Pellet for Piezoelectric Characterization ---
    contract_pellet = ScientificSynthesisContract(
        query_id="demo_nanbo3_dense_pellet",
        target=TargetSpecification(
            formula="NaNbO3",
            desired_phase="polycrystalline_ceramic",
            product_form=ProductForm.DENSE_PELLET,
            cooling_final_phase="orthorhombic_Pbma",
            synthesis_objective="dense_sintered_piezoelectric_pellet",
            provenance=ProvenanceSource.USER_SPECIFIED,
        ),
        synthesis_method=SynthesisMethod.SOLID_STATE_CERAMIC,
        environment=EnvironmentSpecification(
            atmosphere=AtmosphereKind.AIR,
            containment=ContainmentKind.STATIC_OPEN,
        ),
        equipment=EquipmentLimits(max_temperature_C=1400.0),
    )
    res_pellet = planner.plan(contract_pellet)

    return {
        "material": "NaNbO3",
        "demonstration_description": "Comparison between phase-pure loose powder synthesis vs dense ceramic pellet sintering with alkali loss mitigation.",
        "objective_A_powder": res_powder.to_dict(),
        "objective_B_dense_pellet": res_pellet.to_dict(),
    }


def run_czts_demonstrations(planner: ContextAwareSynthesisPlanner) -> Dict[str, Any]:
    log.info("Running Demonstration 3: Unfamiliar Material Cu2ZnSnS4 / CZTS (Kesterite Solar Absorber)...")

    # Target: Thin-film CZTS on soda-lime glass with 600 °C boundary and mixed precursor inventory
    contract_czts = ScientificSynthesisContract(
        query_id="demo_czts_thin_film_absorber",
        target=TargetSpecification(
            formula="Cu2ZnSnS4",
            desired_phase="thin_film",
            product_form=ProductForm.THIN_FILM,
            crystal_structure="kesterite",
            space_group="I-42m",
            synthesis_objective="photovoltaic_absorber_thin_film",
            provenance=ProvenanceSource.USER_SPECIFIED,
        ),
        precursors=[
            PrecursorInput(formula="Cu(CH3COO)2", in_lab_inventory=True),
            PrecursorInput(formula="Zn(CH3COO)2", in_lab_inventory=True),
            PrecursorInput(formula="SnCl2", in_lab_inventory=True),
            PrecursorInput(formula="SC(NH2)2", in_lab_inventory=True),
            PrecursorInput(formula="Cu", in_lab_inventory=True),
            PrecursorInput(formula="ZnS", in_lab_inventory=True),
            PrecursorInput(formula="SnS", in_lab_inventory=True),
            PrecursorInput(formula="S", in_lab_inventory=True),
        ],
        environment=EnvironmentSpecification(
            atmosphere=AtmosphereKind.INERT_ARGON,
            containment=ContainmentKind.OPEN_FLOW,
        ),
        equipment=EquipmentLimits(
            max_temperature_C=600.0,  # Bound by soda lime glass substrate softening
            available_methods=[SynthesisMethodFamily.CONVENTIONAL_SOLID_STATE, SynthesisMethodFamily.THIN_FILM_DEPOSITION],
        ),
    )
    res_czts = planner.plan(contract_czts)

    return {
        "material": "Cu2ZnSnS4",
        "demonstration_description": "Demonstration on unfamiliar quaternary chalcogenide kesterite: evaluates sol-gel spin coating vs bulk quartz ampoule with substrate boundary.",
        "plan_result": res_czts.to_dict(),
    }


def main():
    log.info("Checking CUDA device availability...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    log.info("Device: %s (%s)", device, device_name)

    # Load LLM if CUDA RTX 5090 is available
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

    # 1. CuInS2
    cuins2_data = run_cuins2_demonstrations(planner)
    p1 = REPORTS_DIR / "ml" / "demonstration_cuins2_objective_aware.json"
    p1.write_text(json.dumps(cuins2_data, indent=2, default=str), encoding="utf-8")
    log.info("Saved Demonstration 1 to %s", p1)

    # 2. NaNbO3
    nanbo3_data = run_nanbo3_demonstrations(planner)
    p2 = REPORTS_DIR / "ml" / "demonstration_nanbo3_objective_aware.json"
    p2.write_text(json.dumps(nanbo3_data, indent=2, default=str), encoding="utf-8")
    log.info("Saved Demonstration 2 to %s", p2)

    # 3. CZTS
    czts_data = run_czts_demonstrations(planner)
    p3 = REPORTS_DIR / "ml" / "demonstration_unfamiliar_czts_objective_aware.json"
    p3.write_text(json.dumps(czts_data, indent=2, default=str), encoding="utf-8")
    log.info("Saved Demonstration 3 to %s", p3)

    print("\n" + "=" * 65)
    print(" ALL THREE STAGE 3.2 DEMONSTRATIONS COMPLETED SUCCESSFULLY!")
    print(f" 1. CuInS2: {p1}")
    print(f" 2. NaNbO3: {p2}")
    print(f" 3. CZTS:   {p3}")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    main()

