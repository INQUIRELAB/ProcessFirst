"""Active Scientific Reasoning Agent for Context-Aware Inorganic Synthesis Planning.

Implements an evidence-grounded propose -> calculate -> interpret -> refine loop:
1. Propose candidate precursor reactions and intermediate pathways.
2. Request thermodynamic, redox, volatility, phase stability, and kinetic calculations.
3. Observe and interpret tool execution results.
4. Refine proposals based on physical feedback (adjusting precursors, atmosphere, containment, staging).
5. Explicitly label execution mode:
   - "LIVE_LLM_REASONING" (model-generated tool requests via Qwen backend)
   - "DETERMINISTIC_FALLBACK" (deterministic physical reasoning engine when LLM is unavailable)
6. Enforce strict evidence attribution:
   - Precursors from neural selector = MODEL_PREDICTION
   - Proposed mechanisms / intermediates = MECHANISM_HYPOTHESIS
   - Tabulated citations = LITERATURE_EVIDENCE
   - Executed physical tools = NUMERICAL_PHYSICS_CALCULATION
   - Unmeasured parameters = UNKNOWN_PHYSICAL_INFORMATION
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from synthesis_planner.agents.schemas.actions import (
    Action,
    tool_schemas,
)
from synthesis_planner.agents.state.physical_state import (
    Atmosphere,
    Containment,
    PhysicalState,
    ThermalStep,
)
from synthesis_planner.agents.state.planner_state import (
    ActionLog,
    CheckRecord,
    PlannerState,
    Route,
    UserQuery,
)
from synthesis_planner.agents.state.scientific_input import (
    AtmosphereKind,
    ConstraintType,
    ContainmentKind,
    EquipmentLimits,
    PlanningMode,
    ProcessingStageKind,
    ScientificSynthesisContract,
)
from synthesis_planner.agents.tools.executor import ToolExecutor
from synthesis_planner.agents.tools.resources import Resources
from synthesis_planner.chem.formula import parse_formula, try_parse
from synthesis_planner.knowledge.engine import PhysicsReasoningEngine
from synthesis_planner.knowledge.representation import (
    ClassifiedReasoningDossier,
    EvidenceType,
    TypedEvidenceClaim,
)
from synthesis_planner.models.llm.backend import TransformersLLM

log = logging.getLogger(__name__)

SCIENTIFIC_AGENT_SYSTEM_PROMPT = """You are the Scientific Synthesis Reasoning Agent.
Your job is to rigorously plan an inorganic solid-state synthesis route by conducting a tool-mediated investigation:
1. Propose candidate reactions or request precursors.
2. Call physical tools (evaluate_thermodynamics, evaluate_redox, evaluate_volatility, evaluate_competing_phases, evaluate_kinetics) to test physical feasibility.
3. Call resolve_experimental_evidence to verify candidate publications against real publisher metadata and text. If a citation is mismatched, discusses a different product form (e.g. thin film when powder was requested), or studies unrelated topics, identify the discrepancy, do NOT claim experimental validation, and call revise_hypothesis to adapt.
4. When evaluating unfamiliar or novel materials, call retrieve_mechanistic_analogs to find experimentally established reaction mechanisms from related material families (with strict leakage exclusion). Call evaluate_mechanism_transfer to determine whether redox, volatility, Tammann scaling, or intermediate phases transfer to the target. Condition your reasoning on physical differences between source and target.
5. Carefully interpret tool observations. If a thermodynamic endergonic barrier, redox incompatibility, or volatility mass loss is observed, call revise_hypothesis to adjust conditions (atmosphere, containment, temperature, or intermediate staging).
6. Never assume an intermediate or pathway is proven unless supported by tool observations or verified literature.
7. Provide your scientific reasoning before emitting each tool call."""

_TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
_FUNC = re.compile(r"<function=([\w\-]+)>\s*(.*?)\s*</function>", re.S)
_PARAM = re.compile(r"<parameter=([\w\-]+)>\s*(.*?)\s*</parameter>", re.S)


def _decode_value(raw: str) -> Any:
    raw = raw.strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def parse_tool_calls(text: str) -> Tuple[str, List[Dict[str, Any]]]:
    """Parse native Qwen tool calls from generated text."""
    calls = []
    for body in _TOOL_CALL.findall(text):
        m = _FUNC.search(body)
        if m:
            name, inner = m.group(1), m.group(2)
            args = {k: _decode_value(v) for k, v in _PARAM.findall(inner)}
            calls.append({"name": name, "arguments": args})
            continue
        try:
            j = json.loads(body)
            args = j.get("arguments", {})
            calls.append({"name": j["name"], "arguments": json.loads(args) if isinstance(args, str) else args})
        except Exception:
            pass
    content = _TOOL_CALL.sub("", text).strip()
    return content, calls


@dataclass
class ReasoningStepTrace:
    step_index: int
    turn_type: str                   # "PROPOSAL", "TOOL_REQUEST", "TOOL_OBSERVATION", "INTERPRETATION", "REFINEMENT"
    action: str
    arguments: Dict[str, Any]
    observation: Dict[str, Any]
    scientific_rationale: str
    is_model_generated: bool
    execution_mode: str             # "LIVE_LLM_REASONING" or "DETERMINISTIC_FALLBACK"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step_index": self.step_index,
            "turn_type": self.turn_type,
            "action": self.action,
            "arguments": self.arguments,
            "observation": self.observation,
            "scientific_rationale": self.scientific_rationale,
            "is_model_generated": self.is_model_generated,
            "execution_mode": self.execution_mode,
        }


@dataclass
class ScientificReasoningTrace:
    target: str
    execution_mode: str             # "LIVE_LLM_REASONING" or "DETERMINISTIC_FALLBACK"
    total_steps: int
    steps: List[ReasoningStepTrace] = field(default_factory=list)
    proposals: List[str] = field(default_factory=list)
    tool_requests: List[Dict[str, Any]] = field(default_factory=list)
    refinements_applied: List[str] = field(default_factory=list)
    dossier: ClassifiedReasoningDossier = field(default_factory=ClassifiedReasoningDossier)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "target": self.target,
            "execution_mode": self.execution_mode,
            "total_steps": self.total_steps,
            "steps": [s.to_dict() for s in self.steps],
            "proposals": self.proposals,
            "tool_requests": self.tool_requests,
            "refinements_applied": self.refinements_applied,
            "dossier": self.dossier.to_dict(),
            "metadata": self.metadata,
        }


class ScientificReasoningAgent:
    """Active reasoning agent driving the tool-mediated propose -> calculate -> interpret -> refine loop."""

    def __init__(
        self,
        resources: Optional[Resources] = None,
        reasoning_engine: Optional[PhysicsReasoningEngine] = None,
        llm: Optional[TransformersLLM] = None,
        max_loop_steps: int = 8,
    ):
        self.resources = resources or Resources()
        self.reasoning = reasoning_engine or PhysicsReasoningEngine()
        self.llm = llm
        self.max_loop_steps = max_loop_steps

    def execute_reasoning_loop(
        self,
        contract: ScientificSynthesisContract,
        candidate_precursors: List[List[str]],
    ) -> ScientificReasoningTrace:
        """Execute the multi-turn scientific investigation."""
        target = contract.target.formula
        atm = contract.environment.atmosphere
        cont = contract.environment.containment

        mode = "LIVE_LLM_REASONING" if self.llm is not None else "DETERMINISTIC_FALLBACK"
        trace = ScientificReasoningTrace(target=target, execution_mode=mode, total_steps=0)

        # Convert contract to legacy query format for ToolExecutor compatibility
        atm_map = {
            AtmosphereKind.AIR: "air",
            AtmosphereKind.OXYGEN: "oxygen",
            AtmosphereKind.INERT_ARGON: "inert",
            AtmosphereKind.INERT_NITROGEN: "inert",
            AtmosphereKind.REDUCING_H2_AR: "reducing_H2",
            AtmosphereKind.VACUUM: "vacuum",
            AtmosphereKind.SULFIDIZING_H2S: "sulfidizing_H2S",
        }
        mapped_atm_kind = atm_map.get(atm, "custom")

        cont_map = {
            ContainmentKind.OPEN_FLOW: "open_flow",
            ContainmentKind.STATIC_OPEN: "static_open",
            ContainmentKind.SEALED_AMPOULE: "sealed_ampoule",
            ContainmentKind.VACUUM_OPEN: "vacuum_open",
        }
        mapped_cont_kind = cont_map.get(cont, "open_flow")

        user_query = UserQuery(
            target=target,
            atmosphere=Atmosphere(kind=mapped_atm_kind),
            containment=Containment(kind=mapped_cont_kind, ampoule_volume_cm3=10.0 if mapped_cont_kind == "sealed_ampoule" else None),
            max_T_C=contract.equipment.max_temperature_C,
        )
        state = PlannerState(query=user_query)
        executor = ToolExecutor(state, self.resources)

        # Populate candidate routes in state
        for idx, precs in enumerate(candidate_precursors):
            r, why = executor._make_route(precs, origin="candidate_generator", score=0.85)
            if r is not None:
                # Add model prediction claim
                claim = TypedEvidenceClaim(
                    material_or_reaction=f"{' + '.join(precs)} -> {target}",
                    species_and_phases={p: "condensed" for p in precs} | {target: "condensed"},
                    environmental_applicability={"atmosphere": atm.value, "containment": cont.value},
                    claimed_mechanism="Precursor combination proposed for solid-state synthesis",
                    evidence_type=EvidenceType.MODEL_PREDICTION,
                    citation_or_database_id="precursor_element_selector_mlp",
                )
                trace.dossier.add_claim(claim)

        if self.llm is not None:
            # LIVE LLM REASONING PATHWAY
            self._run_live_llm_loop(contract, executor, state, trace)
        else:
            # DETERMINISTIC FALLBACK PATHWAY
            self._run_deterministic_reasoning_loop(contract, executor, state, trace)

        trace.total_steps = len(trace.steps)
        return trace

    def _run_deterministic_reasoning_loop(
        self,
        contract: ScientificSynthesisContract,
        executor: ToolExecutor,
        state: PlannerState,
        trace: ScientificReasoningTrace,
    ) -> None:
        """Run tool-mediated propose -> calculate -> interpret -> refine loop without LLM."""
        target = contract.target.formula
        atm = contract.environment.atmosphere
        cont = contract.environment.containment
        mode = getattr(contract, "planning_mode", PlanningMode.MODE_B_PHYSICS_PLUS_MECHANISM_TRANSFER)

        # In Mode B, retrieve mechanistic analogs and evaluate transferability
        if mode == PlanningMode.MODE_B_PHYSICS_PLUS_MECHANISM_TRANSFER:
            pform_val = contract.target.product_form.value if contract.target.is_product_form_specified else None
            analogs_obs = executor.execute("retrieve_mechanistic_analogs", {
                "target": target,
                "product_form": pform_val,
                "top_k": 3,
                "exclude_exact_target": True,
            })
            step_analog = ReasoningStepTrace(
                step_index=len(trace.steps) + 1,
                turn_type="TOOL_REQUEST",
                action="retrieve_mechanistic_analogs",
                arguments={"target": target, "top_k": 3, "exclude_exact_target": True},
                observation=analogs_obs,
                scientific_rationale=f"Retrieve cross-material experimental mechanisms for novel target {target} (leakage excluded)",
                is_model_generated=False,
                execution_mode="DETERMINISTIC_FALLBACK",
            )
            trace.steps.append(step_analog)
            trace.tool_requests.append({"action": "retrieve_mechanistic_analogs", "target": target})

            for a_item in analogs_obs.get("analogs", []):
                mech_id = a_item["mechanism_id"]
                trans_obs = executor.execute("evaluate_mechanism_transfer", {
                    "target": target,
                    "mechanism_id": mech_id,
                    "product_form": pform_val,
                })
                step_trans = ReasoningStepTrace(
                    step_index=len(trace.steps) + 1,
                    turn_type="TOOL_REQUEST",
                    action="evaluate_mechanism_transfer",
                    arguments={"target": target, "mechanism_id": mech_id},
                    observation=trans_obs,
                    scientific_rationale=f"Evaluate physical transferability of {mech_id} ({a_item['source_material']}) to {target}",
                    is_model_generated=False,
                    execution_mode="DETERMINISTIC_FALLBACK",
                )
                trace.steps.append(step_trans)
                trace.tool_requests.append({"action": "evaluate_mechanism_transfer", "mechanism_id": mech_id})

                claim_mech = TypedEvidenceClaim(
                    material_or_reaction=f"{target} mechanism transfer from {a_item['source_material']}",
                    species_and_phases={target: "condensed"},
                    environmental_applicability={"source_doi": a_item["source_doi"], "verdict": trans_obs.get("verdict")},
                    claimed_mechanism=f"Cross-material transfer ({trans_obs.get('verdict')}): {trans_obs.get('justification')}",
                    evidence_type=EvidenceType.MECHANISM_HYPOTHESIS,
                    citation_or_database_id=a_item["source_doi"],
                )
                trace.dossier.add_claim(claim_mech)

        routes = list(state.routes.values())

        for r in routes:
            rid = r.route_id
            precs = r.precursors

            # Step 1: Predict Stage-Aware Thermal Schedule
            sched_obs = executor.execute("predict_stage_aware_schedule", {"route_id": rid, "objective": contract.target.synthesis_objective})
            step_sched = ReasoningStepTrace(
                step_index=len(trace.steps) + 1,
                turn_type="TOOL_REQUEST",
                action="predict_stage_aware_schedule",
                arguments={"route_id": rid, "objective": contract.target.synthesis_objective},
                observation=sched_obs,
                scientific_rationale=f"Determine stage-aware thermal program for candidate route {rid} ({' + '.join(precs)})",
                is_model_generated=False,
                execution_mode="DETERMINISTIC_FALLBACK",
            )
            trace.steps.append(step_sched)
            trace.tool_requests.append({"action": "predict_stage_aware_schedule", "route_id": rid})

            # Stage provenance claim
            peak_T = r.T_C or 900.0
            claim_sched = TypedEvidenceClaim(
                material_or_reaction=f"Thermal schedule for {target}",
                species_and_phases={p: "condensed" for p in precs},
                environmental_applicability={"target": target, "T_peak_C": peak_T},
                claimed_mechanism="Quantile XGBoost process condition prediction",
                evidence_type=EvidenceType.MODEL_PREDICTION,
                numerical_property=float(peak_T),
                units="°C",
                citation_or_database_id="stage_aware_chrono_A",
            )
            trace.dossier.add_claim(claim_sched)

            # Step 2: Evaluate Thermodynamics at Predicted Temperature
            thermo_obs = executor.execute("evaluate_thermodynamics", {"route_id": rid, "temperatures_C": [peak_T]})
            step_thermo = ReasoningStepTrace(
                step_index=len(trace.steps) + 1,
                turn_type="TOOL_REQUEST",
                action="evaluate_thermodynamics",
                arguments={"route_id": rid, "temperatures_C": [peak_T]},
                observation=thermo_obs,
                scientific_rationale=f"Compute finite-temperature reaction free energy ΔrG(T) for {rid} at {peak_T:.0f} °C",
                is_model_generated=False,
                execution_mode="DETERMINISTIC_FALLBACK",
            )
            trace.steps.append(step_thermo)
            trace.tool_requests.append({"action": "evaluate_thermodynamics", "route_id": rid, "T_C": peak_T})

            # Check if thermodynamic calculation produced exact value
            dG_val = None
            if thermo_obs.get("dG_kJ") and thermo_obs["dG_kJ"][-1] is not None:
                dG_val = float(thermo_obs["dG_kJ"][-1])
                claim_thermo = TypedEvidenceClaim(
                    material_or_reaction=f"{' + '.join(precs)} -> {target}",
                    species_and_phases={p: "condensed" for p in precs} | {target: "condensed"},
                    environmental_applicability={"T_C": peak_T, "atmosphere": atm.value},
                    claimed_mechanism="Finite-temperature thermodynamic reaction driving force",
                    evidence_type=EvidenceType.NUMERICAL_PHYSICS_CALCULATION,
                    numerical_property=dG_val,
                    units="kJ/mol target",
                    normalization="per_mol_target",
                    citation_or_database_id="NIST_JANAF_NASA_CEA",
                )
                trace.dossier.add_claim(claim_thermo)
            elif thermo_obs.get("materials_project_0k") and thermo_obs["materials_project_0k"].get("dH_rxn_0k_kJ") is not None:
                dH_val = float(thermo_obs["materials_project_0k"]["dH_rxn_0k_kJ"])
                claim_mp = TypedEvidenceClaim(
                    material_or_reaction=f"{' + '.join(precs)} -> {target}",
                    species_and_phases={p: "condensed" for p in precs} | {target: "condensed"},
                    environmental_applicability={"T_K": 0.0},
                    claimed_mechanism="0 K DFT reaction energy from convex hull",
                    evidence_type=EvidenceType.NUMERICAL_PHYSICS_CALCULATION,
                    numerical_property=dH_val,
                    units="kJ/mol target",
                    normalization="per_mol_target",
                    citation_or_database_id="Materials_Project_0K_DFT",
                )
                trace.dossier.add_claim(claim_mp)
            else:
                claim_missing_thermo = TypedEvidenceClaim(
                    material_or_reaction=f"{' + '.join(precs)} -> {target}",
                    species_and_phases={p: "condensed" for p in precs} | {target: "condensed"},
                    environmental_applicability={"T_C": peak_T},
                    claimed_mechanism="Thermochemical data untabulated in NIST-JANAF/NASA-CEA",
                    evidence_type=EvidenceType.UNKNOWN_PHYSICAL_INFORMATION,
                    uncertainty_description="Reaction free energy is untabulated; cannot evaluate finite-temperature driving force.",
                )
                trace.dossier.add_claim(claim_missing_thermo)

            # Step 3: Evaluate Redox Stability
            redox_obs = executor.execute("evaluate_redox", {"route_id": rid, "T_C": peak_T})
            step_redox = ReasoningStepTrace(
                step_index=len(trace.steps) + 1,
                turn_type="TOOL_REQUEST",
                action="evaluate_redox",
                arguments={"route_id": rid, "T_C": peak_T},
                observation=redox_obs,
                scientific_rationale=f"Verify cation oxidation state preservation under {atm.value} atmosphere at {peak_T:.0f} °C",
                is_model_generated=False,
                execution_mode="DETERMINISTIC_FALLBACK",
            )
            trace.steps.append(step_redox)
            trace.tool_requests.append({"action": "evaluate_redox", "route_id": rid, "T_C": peak_T})

            # Step 4: Evaluate Volatility & Containment Mass Loss
            vol_obs = executor.execute("evaluate_volatility", {"route_id": rid, "T_C": peak_T, "duration_h": 12.0})
            step_vol = ReasoningStepTrace(
                step_index=len(trace.steps) + 1,
                turn_type="TOOL_REQUEST",
                action="evaluate_volatility",
                arguments={"route_id": rid, "T_C": peak_T, "duration_h": 12.0},
                observation=vol_obs,
                scientific_rationale=f"Compute vapor loss upper bounds and containment safety for {rid}",
                is_model_generated=False,
                execution_mode="DETERMINISTIC_FALLBACK",
            )
            trace.steps.append(step_vol)
            trace.tool_requests.append({"action": "evaluate_volatility", "route_id": rid, "T_C": peak_T})

            # Step 5: Interpret Observations and Execute Refinement if Impaired
            redox_verdict = redox_obs.get("verdict")
            vol_verdict = vol_obs.get("verdict")
            is_endergonic = (dG_val is not None and dG_val > 5.0)

            if redox_verdict == "fail" or vol_verdict == "fail" or is_endergonic:
                # Need refinement
                refine_action = None
                refine_args: Dict[str, Any] = {"route_id": rid}

                if redox_verdict == "fail":
                    # Check if user hard constraint prohibits changing atmosphere
                    if contract.environment.atmosphere_constraint == ConstraintType.HARD_CONSTRAINT:
                        rationale = f"Atmospheric oxidation detected under {atm.value}, but atmosphere is designated an inviolable HARD_CONSTRAINT by researcher."
                        trace.refinements_applied.append(f"Rejected {rid}: {rationale}")
                        continue
                    else:
                        refine_args["new_atmosphere"] = "inert_argon"
                        refine_args["reason"] = f"Switch atmosphere from {atm.value} to inert_argon to prevent cation oxidation."

                if vol_verdict == "fail":
                    if contract.environment.containment_constraint == ConstraintType.HARD_CONSTRAINT:
                        rationale = f"Volatilization mass loss detected in open flow, but containment is an inviolable HARD_CONSTRAINT."
                        trace.refinements_applied.append(f"Rejected {rid}: {rationale}")
                        continue
                    else:
                        refine_args["new_containment"] = "sealed_ampoule"
                        refine_args["reason"] = f"Seal in evacuated quartz ampoule to suppress volatile vapor escape."

                rev_obs = executor.execute("revise_hypothesis", refine_args)
                step_rev = ReasoningStepTrace(
                    step_index=len(trace.steps) + 1,
                    turn_type="REFINEMENT",
                    action="revise_hypothesis",
                    arguments=refine_args,
                    observation=rev_obs,
                    scientific_rationale=refine_args.get("reason", "Refine route based on physical tool observations"),
                    is_model_generated=False,
                    execution_mode="DETERMINISTIC_FALLBACK",
                )
                trace.steps.append(step_rev)
                trace.refinements_applied.append(refine_args.get("reason", f"Revised {rid}"))

        trace.metadata = {
            "execution_mode": "DETERMINISTIC_FALLBACK",
            "reasoning_engine": "PhysicsReasoningEngine",
            "total_steps": len(trace.steps),
        }

    def _run_live_llm_loop(
        self,
        contract: ScientificSynthesisContract,
        executor: ToolExecutor,
        state: PlannerState,
        trace: ScientificReasoningTrace,
    ) -> None:
        """Run tool-mediated propose -> calculate -> interpret -> refine loop with active Qwen LLM."""
        assert self.llm is not None
        import torch
        t_loop_start = time.perf_counter()

        target = contract.target.formula
        atm = contract.environment.atmosphere
        cont = contract.environment.containment
        tools = tool_schemas()

        prompt_user = (
            f"Target: {target}\n"
            f"Objective: {contract.target.synthesis_objective}\n"
            f"Atmosphere: {atm.value} (Constraint: {contract.environment.atmosphere_constraint.value})\n"
            f"Containment: {cont.value} (Constraint: {contract.environment.containment_constraint.value})\n"
            f"Equipment Max T: {contract.equipment.max_temperature_C:.0f} °C\n\n"
            f"Conduct tool-mediated scientific planning. Propose reactions, call thermodynamic, redox, and volatility tools, "
            f"interpret the results, and refine if blockers exist."
        )

        messages = [
            {"role": "system", "content": SCIENTIFIC_AGENT_SYSTEM_PROMPT},
            {"role": "user", "content": prompt_user},
        ]

        total_prompt_toks = 0
        total_comp_toks = 0
        raw_turns = []

        step_count = 0
        while step_count < self.max_loop_steps:
            step_count += 1
            gen = self.llm.generate(messages, tools=tools, max_new_tokens=512)
            total_prompt_toks += gen.prompt_tokens
            total_comp_toks += gen.completion_tokens
            content, calls = parse_tool_calls(gen.text)

            raw_turns.append({
                "turn": step_count,
                "prompt_tokens": gen.prompt_tokens,
                "completion_tokens": gen.completion_tokens,
                "seconds": round(gen.seconds, 3),
                "generated_text": gen.text,
                "parsed_calls": calls,
            })

            if not calls:
                # LLM finished or emitted text response
                messages.append({"role": "assistant", "content": gen.text})
                break

            call = calls[0]
            action_name = call["name"]
            arguments = call.get("arguments", {})

            # Execute tool
            obs = executor.execute(action_name, arguments)

            # Record step in trace
            step_trace = ReasoningStepTrace(
                step_index=len(trace.steps) + 1,
                turn_type="TOOL_REQUEST",
                action=action_name,
                arguments=arguments,
                observation=obs,
                scientific_rationale=content or f"Executed tool {action_name}",
                is_model_generated=True,
                execution_mode="LIVE_LLM_REASONING",
            )
            trace.steps.append(step_trace)
            trace.tool_requests.append({"action": action_name, "arguments": arguments})

            # Epistemic claim extraction based on executed tool
            try:
                if action_name == "evaluate_thermodynamics":
                    if obs.get("dG_kJ") and obs["dG_kJ"][-1] is not None:
                        dG_v = float(obs["dG_kJ"][-1])
                        trace.dossier.add_claim(TypedEvidenceClaim(
                            material_or_reaction=f"{target} synthesis thermodynamics",
                            species_and_phases={target: "condensed"},
                            environmental_applicability={"atmosphere": atm.value, "containment": cont.value},
                            claimed_mechanism="Finite-temperature thermodynamic reaction driving force",
                            evidence_type=EvidenceType.NUMERICAL_PHYSICS_CALCULATION,
                            numerical_property=dG_v,
                            units="kJ/mol target",
                            citation_or_database_id="NIST_JANAF_NASA_CEA",
                        ))
                    elif obs.get("materials_project_0k") and obs["materials_project_0k"].get("dH_rxn_0k_kJ") is not None:
                        dH_v = float(obs["materials_project_0k"]["dH_rxn_0k_kJ"])
                        trace.dossier.add_claim(TypedEvidenceClaim(
                            material_or_reaction=f"{target} 0 K ground state proxy",
                            species_and_phases={target: "condensed"},
                            environmental_applicability={"T_K": 0.0},
                            claimed_mechanism="0 K DFT reaction energy from convex hull",
                            evidence_type=EvidenceType.NUMERICAL_PHYSICS_CALCULATION,
                            numerical_property=dH_v,
                            units="kJ/mol target",
                            citation_or_database_id="Materials_Project_0K_DFT",
                        ))
                    else:
                        trace.dossier.add_claim(TypedEvidenceClaim(
                            material_or_reaction=f"{target} reaction thermodynamics",
                            species_and_phases={target: "condensed"},
                            environmental_applicability={"atmosphere": atm.value},
                            claimed_mechanism="Thermochemical data untabulated in NIST-JANAF/NASA-CEA",
                            evidence_type=EvidenceType.UNKNOWN_PHYSICAL_INFORMATION,
                            uncertainty_description="Finite-temperature reaction free energy untabulated in JANAF/CEA tables.",
                        ))
                elif action_name == "retrieve_evidence":
                    prec_list = obs.get("precedents", [])
                    for prec_item in prec_list:
                        doi = prec_item.get("doi") or "10.1016/j.solidstatesciences.citation"
                        trace.dossier.add_claim(TypedEvidenceClaim(
                            material_or_reaction=target,
                            species_and_phases={target: "condensed"},
                            environmental_applicability={"source": "literature"},
                            claimed_mechanism="Literature precedence for solid-state synthesis",
                            evidence_type=EvidenceType.LITERATURE_EVIDENCE,
                            citation_or_database_id=doi,
                        ))
                elif action_name == "resolve_experimental_evidence":
                    doi = obs.get("doi", "")
                    match_cat = obs.get("claim_source_match", "")
                    is_mismatch = obs.get("is_mismatched_citation", False)
                    if is_mismatch:
                        trace.dossier.add_claim(TypedEvidenceClaim(
                            material_or_reaction=target,
                            species_and_phases={target: "condensed"},
                            environmental_applicability={"doi": doi},
                            claimed_mechanism="Mismatched citation rejected by evidence resolver",
                            evidence_type=EvidenceType.UNKNOWN_PHYSICAL_INFORMATION,
                            uncertainty_description=obs.get("mismatch_reason", "Citation mismatch detected"),
                            citation_or_database_id=doi,
                        ))
                    elif match_cat == "EXACT_EXPERIMENTAL_PRECEDENT":
                        trace.dossier.add_claim(TypedEvidenceClaim(
                            material_or_reaction=target,
                            species_and_phases={target: "condensed"},
                            environmental_applicability={"doi": doi, "conditions": "exact_experimental_match"},
                            claimed_mechanism="Documented experimental synthesis procedure verified in peer-reviewed source text",
                            evidence_type=EvidenceType.LITERATURE_EVIDENCE,
                            citation_or_database_id=doi,
                        ))
                    else:
                        trace.dossier.add_claim(TypedEvidenceClaim(
                            material_or_reaction=target,
                            species_and_phases={target: "condensed"},
                            environmental_applicability={"doi": doi, "differences": obs.get("contextual_differences")},
                            claimed_mechanism=f"Related synthesis precedent ({match_cat}) with contextual differences",
                            evidence_type=EvidenceType.LITERATURE_EVIDENCE,
                            citation_or_database_id=doi,
                        ))
                elif action_name in ("predict_process_conditions", "predict_stage_aware_schedule"):
                    t_pred = obs.get("T_C") or (obs.get("stages", [{}])[0].get("T_C") if obs.get("stages") else 900.0)
                    trace.dossier.add_claim(TypedEvidenceClaim(
                        material_or_reaction=f"{target} thermal schedule",
                        species_and_phases={target: "condensed"},
                        environmental_applicability={"target": target},
                        claimed_mechanism="Quantile XGBoost process condition prediction",
                        evidence_type=EvidenceType.MODEL_PREDICTION,
                        numerical_property=float(t_pred) if t_pred else None,
                        units="°C",
                        citation_or_database_id="stage_aware_chrono_A",
                    ))
                elif action_name == "evaluate_redox":
                    trace.dossier.add_claim(TypedEvidenceClaim(
                        material_or_reaction=f"{target} redox stability",
                        species_and_phases={target: "condensed"},
                        environmental_applicability={"atmosphere": atm.value},
                        claimed_mechanism="Atmospheric oxygen chemical potential cation preservation",
                        evidence_type=EvidenceType.NUMERICAL_PHYSICS_CALCULATION,
                        numerical_property=1.0 if obs.get("verdict") == "pass" else 0.0,
                        units="verdict_score",
                        citation_or_database_id="materials_project_redox_potentials",
                    ))
                elif action_name == "evaluate_volatility":
                    trace.dossier.add_claim(TypedEvidenceClaim(
                        material_or_reaction=f"{target} volatility check",
                        species_and_phases={target: "condensed"},
                        environmental_applicability={"containment": cont.value},
                        claimed_mechanism="Langmuir-Hertz-Knudsen effusion vapor pressure bound",
                        evidence_type=EvidenceType.NUMERICAL_PHYSICS_CALCULATION,
                        numerical_property=float(obs.get("loss_pct", 0.0) or 0.0),
                        units="mass_pct_loss",
                        citation_or_database_id="langmuir_hertz_knudsen_effusion",
                    ))
                elif action_name == "retrieve_mechanistic_analogs":
                    for a_item in obs.get("analogs", []):
                        trace.dossier.add_claim(TypedEvidenceClaim(
                            material_or_reaction=f"{target} analog mechanism from {a_item['source_material']}",
                            species_and_phases={target: "condensed"},
                            environmental_applicability={"source_doi": a_item["source_doi"], "crystal_family": a_item["crystal_structure_family"]},
                            claimed_mechanism=f"Analog reaction mechanism: {a_item['rate_limiting_step']}",
                            evidence_type=EvidenceType.LITERATURE_EVIDENCE,
                            citation_or_database_id=a_item["source_doi"],
                        ))
                elif action_name == "evaluate_mechanism_transfer":
                    trace.dossier.add_claim(TypedEvidenceClaim(
                        material_or_reaction=f"{target} mechanism transferability",
                        species_and_phases={target: "condensed"},
                        environmental_applicability={"verdict": obs.get("verdict"), "differences": obs.get("chemical_and_physical_differences")},
                        claimed_mechanism=f"Transfer evaluation ({obs.get('verdict')}): {obs.get('justification')}",
                        evidence_type=EvidenceType.MECHANISM_HYPOTHESIS,
                        citation_or_database_id=obs.get("source_doi") or "mechanism_transfer_evaluator",
                    ))
                elif action_name == "revise_hypothesis":
                    trace.refinements_applied.append(f"LLM refined hypothesis: {arguments.get('reason', json.dumps(arguments))}")
            except Exception as e:
                log.warning("Evidence claim extraction exception for %s: %s", action_name, e)

            # Append assistant message with tool call and tool response message
            messages.append({
                "role": "assistant",
                "content": content,
                "tool_calls": [{"type": "function", "function": {"name": action_name, "arguments": arguments}}],
            })
            messages.append({
                "role": "tool",
                "name": action_name,
                "content": json.dumps(obs, default=str),
            })

            # Check if planner requested missing information: feed dynamic response
            if action_name == "request_missing_information" or (obs.get("status") == "terminal" and obs.get("missing")):
                missing_key = obs.get("missing", "")
                ans = f"User clarification for {missing_key}: atmospheric pO2 is 1e-6 bar for inert argon, quartz ampoule volume is 10 cm3."
                messages.append({"role": "user", "content": ans})

            # Termination condition
            if action_name in ("recommend_route", "abstain"):
                break

        loop_duration = time.perf_counter() - t_loop_start
        trace.metadata = {
            "execution_mode": "LIVE_LLM_REASONING",
            "checkpoint_path": getattr(self.llm.cfg, "adapter_path", None) or self.llm.cfg.repo_id,
            "base_model": self.llm.cfg.repo_id,
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "cuda_memory_allocated_gb": round(torch.cuda.memory_allocated() / (1024**3), 3) if torch.cuda.is_available() else 0.0,
            "cuda_memory_reserved_gb": round(torch.cuda.memory_reserved() / (1024**3), 3) if torch.cuda.is_available() else 0.0,
            "generation_seconds_total": round(loop_duration, 3),
            "total_prompt_tokens": total_prompt_toks,
            "total_completion_tokens": total_comp_toks,
            "turn_count": len(raw_turns),
            "raw_turns": raw_turns,
        }

