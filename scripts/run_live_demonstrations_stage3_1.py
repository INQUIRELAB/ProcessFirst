#!/usr/bin/env python3
"""Execute Live Physics-Grounded LLM Reasoning Demonstrations on RTX 5090.

Demonstration A: NaNbO3 (untabulated finite-T JANAF/CEA, 0 K DFT ground state proxy, Na/Nb intermediates)
Demonstration B: CuInS2 (unfamiliar chalcopyrite, sulfur volatilization, ampoule containment, EXPERIMENTAL_SAFETY_REVIEW_REQUIRED)
"""

import json
import logging
import os
import sys
import time
from pathlib import Path

import torch

# Ensure synthesis_planner is importable
repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo_root))

from synthesis_planner.agents.planner.context_planner import (
    ContextAwareSynthesisPlanner,
    ScientificDecisionOutcome,
)
from synthesis_planner.agents.state.scientific_input import (
    AtmosphereKind,
    ConstraintType,
    ContainmentKind,
    EnvironmentSpecification,
    EquipmentLimits,
    ScientificSynthesisContract,
    TargetSpecification,
)
from synthesis_planner.models.llm.backend import LLMConfig, TransformersLLM

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
log = logging.getLogger("live_demo_stage3_1")


def run_demonstrations():
    log.info("Starting Live LLM Scientific Reasoning Demonstrations...")
    assert torch.cuda.is_available(), "CUDA is required for live reasoning demonstration"
    device_name = torch.cuda.get_device_name(0)
    total_mem_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    log.info("CUDA Device: %s (Total VRAM: %.1f GB)", device_name, total_mem_gb)

    # 1. Initialize Expert Qwen 3.5 9B Model
    cfg = LLMConfig(
        repo_id="Qwen/Qwen3.5-9B",
        adapter_path="checkpoints/llm/qwen35_9b_lora_expert",
        max_new_tokens=512,
        temperature=0.0,
    )
    t0_load = time.time()
    llm = TransformersLLM(cfg)
    load_time = time.time() - t0_load
    mem_after_load = torch.cuda.memory_allocated() / (1024 ** 3)
    log.info("Model loaded in %.1f s. Allocated VRAM: %.2f GB", load_time, mem_after_load)

    planner = ContextAwareSynthesisPlanner(llm=llm)

    # -------------------------------------------------------------------------
    # DEMONSTRATION A: NaNbO3
    # -------------------------------------------------------------------------
    log.info("\n" + "=" * 80)
    log.info("RUNNING DEMONSTRATION A: NaNbO3")
    log.info("=" * 80)

    contract_a = ScientificSynthesisContract(
        query_id="nanbo3_live_expert",
        target=TargetSpecification(
            formula="NaNbO3",
            desired_phase="condensed_solid",
            polymorph_name="orthorhombic_perovskite",
            synthesis_objective="Lead-free piezoelectric ceramics with high dielectric permittivity",
        ),
        environment=EnvironmentSpecification(
            atmosphere=AtmosphereKind.AIR,
            atmosphere_constraint=ConstraintType.PREFERENCE,
            containment=ContainmentKind.OPEN_FLOW,
            containment_constraint=ConstraintType.PREFERENCE,
        ),
        equipment=EquipmentLimits(
            max_temperature_C=1300.0,
            heating_rate_C_min=5.0,
            cooling_rate_C_min=5.0,
        ),
    )

    t0_a = time.time()
    res_a = planner.plan(contract_a, k_candidates=5)
    dur_a = time.time() - t0_a

    log.info("Demonstration A Completed in %.2f s", dur_a)
    log.info("Summary: %s", res_a.execution_summary)
    if res_a.ranked_recommendations:
        top_a = res_a.ranked_recommendations[0]
        log.info("Top Recommendation: %s -> %s", " + ".join(top_a.precursors), top_a.target_formula)
        log.info("Decision Outcome: %s (Readiness: %s)", top_a.scientific_decision_outcome, top_a.laboratory_readiness_status)
        log.info("Delta G: %s", top_a.delta_G_normalized_kJ_mol)
        log.info("Thermal stages: %s", top_a.thermal_stages)

    # Save Demonstration A JSON
    out_dir = repo_root / "reports" / "ml"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file_a = out_dir / "live_reasoning_demonstration_nanbo3.json"
    with open(out_file_a, "w", encoding="utf-8") as f:
        json.dump(res_a.to_dict(), f, indent=2, default=str)
    log.info("Saved Demonstration A to %s", out_file_a)

    # -------------------------------------------------------------------------
    # DEMONSTRATION B: CuInS2
    # -------------------------------------------------------------------------
    log.info("\n" + "=" * 80)
    log.info("RUNNING DEMONSTRATION B: CuInS2 (Unfamiliar chalcopyrite, volatile sulfur)")
    log.info("=" * 80)

    contract_b = ScientificSynthesisContract(
        query_id="cuins2_live_expert",
        target=TargetSpecification(
            formula="CuInS2",
            desired_phase="condensed_solid",
            polymorph_name="chalcopyrite_tetragonal",
            synthesis_objective="Direct bandgap chalcopyrite photovoltaic absorber",
        ),
        environment=EnvironmentSpecification(
            atmosphere=AtmosphereKind.VACUUM,
            atmosphere_constraint=ConstraintType.PREFERENCE,
            containment=ContainmentKind.OPEN_FLOW,
            containment_constraint=ConstraintType.PREFERENCE,
        ),
        equipment=EquipmentLimits(
            max_temperature_C=1100.0,
            heating_rate_C_min=3.0,
            cooling_rate_C_min=3.0,
        ),
    )

    t0_b = time.time()
    res_b = planner.plan(contract_b, k_candidates=5)
    dur_b = time.time() - t0_b

    log.info("Demonstration B Completed in %.2f s", dur_b)
    log.info("Summary: %s", res_b.execution_summary)
    if res_b.ranked_recommendations:
        top_b = res_b.ranked_recommendations[0]
        log.info("Top Recommendation: %s -> %s", " + ".join(top_b.precursors), top_b.target_formula)
        log.info("Decision Outcome: %s (Readiness: %s)", top_b.scientific_decision_outcome, top_b.laboratory_readiness_status)
        log.info("Atmosphere: %s | Containment: %s", top_b.atmosphere, top_b.containment)
        log.info("Refinements: %s", top_b.refinements_applied)
        log.info("Risks: %s", top_b.known_risks_and_limitations)

    # Save Demonstration B JSON
    out_file_b = out_dir / "live_reasoning_demonstration_cuins2.json"
    with open(out_file_b, "w", encoding="utf-8") as f:
        json.dump(res_b.to_dict(), f, indent=2, default=str)
    log.info("Saved Demonstration B to %s", out_file_b)

    log.info("\n" + "=" * 80)
    log.info("ALL LIVE DEMONSTRATIONS COMPLETED SUCCESSFULLY ON RTX 5090")
    log.info("=" * 80)


if __name__ == "__main__":
    run_demonstrations()

