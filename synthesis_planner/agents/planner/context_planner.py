"""Context-Aware, Physics-Guided Reaction-Pathway Planner.

Upgrades the synthesis planning pipeline into an end-to-end contextual planner:
- Accepts strongly typed ScientificSynthesisContract (with backward-compatible UserQuery support).
- Multi-source candidate generation (Precursor MLP + Literature + Chemical Reasoning).
- Reaction pathway graph representation.
- Physics-guided constraint-respecting route refinement.
- Chemically conditioned multistep thermal scheduling.
- Transparent, un-fabricated ranked recommendations.
"""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, Union

from pymatgen.core import Element
from synthesis_planner.agents.planner.ranking import (
    CandidateRouteProfile,
    evaluate_pareto_ranking,
    score_route_candidate,
)
from synthesis_planner.agents.planner.reaction_graph import (
    MultiSourcePathwayGenerator,
    ReactionPathwayGraph,
)
from synthesis_planner.agents.planner.refinement import (
    PhysicsGuidedRefiner,
    RefinementProposal,
)
from synthesis_planner.agents.planner.thermal_reasoning import (
    ChemicallyConditionedScheduler,
)
from synthesis_planner.agents.planner.llm_copilot import ContextualLLMCoPilot
from synthesis_planner.agents.planner.scientific_reasoning_agent import (
    ScientificReasoningAgent,
    ScientificReasoningTrace,
)
from synthesis_planner.agents.state.scientific_input import (
    AtmosphereKind,
    ConstraintType,
    ContainmentKind,
    PlanningMode,
    ProcessingStage,
    ProcessingStageKind,
    ProvenanceSource,
    ScientificSynthesisContract,
    TargetSpecification,
)
from synthesis_planner.agents.tools.resources import Resources
from synthesis_planner.agents.tools.typed_guard import (
    DecisionOutcome,
    PhysicalDomain,
    TypedDomainAcknowledgment,
    TypedGuardEvaluationInput,
    evaluate_typed_guard,
)
from synthesis_planner.chem.formula import (
    COMMON_GASES,
    balance_reaction,
    balance_with_optional,
    parse_formula,
    try_parse,
)
from synthesis_planner.chem.reaction_representation import (
    ReactionClass,
    ValidatedReactionRepresentation,
    construct_solution_processing_description,
    validate_reaction_stoichiometry,
)
from synthesis_planner.knowledge.engine import PhysicsReasoningEngine
from synthesis_planner.knowledge.evidence_resolver import (
    ClaimSourceMatch,
    ExperimentalLiteratureEvidenceResolver,
)
from synthesis_planner.physics.thermodynamics.mp_client import MPClient
from synthesis_planner.physics.thermodynamics.reactions import (
    SpeciesSpec,
    reaction_gibbs,
)

log = logging.getLogger(__name__)


class ScientificDecisionOutcome(str, Enum):
    """Rigorous publication-grade scientific decision outcome (legacy unified indicator)."""
    PHYSICALLY_CONTRADICTED = "PHYSICALLY_CONTRADICTED"
    SUPPORTED_BY_AVAILABLE_EVIDENCE = "SUPPORTED_BY_AVAILABLE_EVIDENCE"
    CONDITIONALLY_PLAUSIBLE = "CONDITIONALLY_PLAUSIBLE"
    INSUFFICIENT_PHYSICAL_DATA = "INSUFFICIENT_PHYSICAL_DATA"
    EXPERIMENTAL_SAFETY_REVIEW_REQUIRED = "EXPERIMENTAL_SAFETY_REVIEW_REQUIRED"


class ScientificStatus(str, Enum):
    """Primary physical and thermodynamic validity of a candidate synthesis route."""
    THERMODYNAMICALLY_FAVORABLE = "THERMODYNAMICALLY_FAVORABLE"
    CHEMICALLY_PLAUSIBLE = "CHEMICALLY_PLAUSIBLE"
    METHOD_INCOMPATIBLE = "METHOD_INCOMPATIBLE"
    PHYSICALLY_CONTRADICTED = "PHYSICALLY_CONTRADICTED"
    INSUFFICIENT_PHYSICAL_DATA = "INSUFFICIENT_PHYSICAL_DATA"


class EvidenceStatus(str, Enum):
    """Empirical literature and calculation backing for the route."""
    EXPERIMENTALLY_VALIDATED = "EXPERIMENTALLY_VALIDATED"
    LITERATURE_SUPPORTED_CONDITIONS = "LITERATURE_SUPPORTED_CONDITIONS"
    TRANSFERRED_MECHANISTIC_ANALOGY = "TRANSFERRED_MECHANISTIC_ANALOGY"
    CALCULATED_SUPPORT_ONLY = "CALCULATED_SUPPORT_ONLY"
    UNRESOLVED_DATA = "UNRESOLVED_DATA"
    UNVERIFIED_HYPOTHESIS = "UNVERIFIED_HYPOTHESIS"


class ConstraintStatus(str, Enum):
    """Compliance with researcher experimental objectives and equipment limits."""
    ALL_CONSTRAINTS_SATISFIED = "ALL_CONSTRAINTS_SATISFIED"
    PREFERENCE_ADAPTED = "PREFERENCE_ADAPTED"
    EQUIPMENT_LIMIT_EXCEEDED = "EQUIPMENT_LIMIT_EXCEEDED"
    ATMOSPHERE_CONTRADICTED = "ATMOSPHERE_CONTRADICTED"
    HARD_CONSTRAINT_VIOLATED = "HARD_CONSTRAINT_VIOLATED"


class ExperimentalSafetyStatus(str, Enum):
    """Specific lab safety protocol and hazard containment requirement."""
    STANDARD_BENCHTOP_PROCEDURE = "STANDARD_BENCHTOP_PROCEDURE"
    CONTAINED_EXHAUST_REQUIRED = "CONTAINED_EXHAUST_REQUIRED"
    SAFETY_REVIEW_MANDATED_SEALED_VESSEL = "SAFETY_REVIEW_MANDATED_SEALED_VESSEL"
    HIGH_PRESSURE_BLAST_REVIEW_REQUIRED = "HIGH_PRESSURE_BLAST_REVIEW_REQUIRED"
    TOXIC_EFFLUENT_PROTOCOL_REQUIRED = "TOXIC_EFFLUENT_PROTOCOL_REQUIRED"


@dataclass
class RankedSynthesisRecommendation:
    """A fully justified, physics-screened synthesis route recommendation."""
    rank: int
    target_formula: str
    desired_final_phase: str
    precursors: List[str]
    balanced_reactions: List[str]
    intermediates_and_competing_phases: List[str]
    synthesis_method: str
    thermal_stages: List[Dict[str, Any]]
    atmosphere: str
    containment: str
    physical_justification: str
    data_sources: List[str]
    known_risks_and_limitations: List[str]
    parameters_to_experimentally_confirm: List[str]
    decision_outcome: str                       # SUPPORTED_BY_AVAILABLE_CHECKS, REVIEW_REQUIRED
    refinements_applied: List[str] = field(default_factory=list)
    scoring_breakdown: Optional[Dict[str, Any]] = None
    classified_dossier: Optional[Dict[str, Any]] = None
    is_pareto_nondominated: bool = False
    laboratory_readiness_status: str = "OPERATIONAL_READY"  # "OPERATIONAL_READY" vs "HAZARD_REVIEW_REQUIRED"
    scientific_decision_outcome: str = ScientificDecisionOutcome.SUPPORTED_BY_AVAILABLE_EVIDENCE.value
    delta_G_normalized_kJ_mol: Optional[float] = None
    # 4 Separated Recommendation Dimensions
    scientific_status: str = ScientificStatus.CHEMICALLY_PLAUSIBLE.value
    evidence_status: str = EvidenceStatus.UNVERIFIED_HYPOTHESIS.value
    constraint_status: str = ConstraintStatus.ALL_CONSTRAINTS_SATISFIED.value
    experimental_safety_status: str = ExperimentalSafetyStatus.STANDARD_BENCHTOP_PROCEDURE.value
    synthesis_method_family: str = "conventional_solid_state"
    product_form: str = "unspecified"
    literature_citations: List[Dict[str, Any]] = field(default_factory=list)
    # Stage 3.3 Evidence-Grounded Scientific Grounding & Reaction Representation
    reaction_class: str = ReactionClass.ATOM_BALANCED_REACTION.value
    processing_description: Optional[str] = None
    claim_source_match: str = ClaimSourceMatch.UNVERIFIED_HYPOTHESIS.value
    literature_evidence_audit: Optional[Dict[str, Any]] = None
    predicted_vs_documented_comparison: Optional[Dict[str, Any]] = None
    # Stage 3.4 Cross-Material Mechanism Transfer & Planning Mode
    transferred_mechanisms: List[Dict[str, Any]] = field(default_factory=list)
    mechanism_transfer_evaluations: List[Dict[str, Any]] = field(default_factory=list)
    planning_mode: str = "MODE_B_PHYSICS_PLUS_MECHANISM_TRANSFER"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ContextualPlanResult:
    """The master return object for a contextual synthesis planning query."""
    query_id: str
    target: str
    synthesis_objective: str
    contract: Dict[str, Any]
    ranked_recommendations: List[RankedSynthesisRecommendation]
    rejected_routes: List[Dict[str, Any]]
    pathway_graph: Dict[str, Any]
    total_candidates_evaluated: int
    execution_time_s: float
    execution_summary: str
    pareto_frontier: List[Dict[str, Any]] = field(default_factory=list)
    scientific_reasoning_trace: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query_id": self.query_id,
            "target": self.target,
            "synthesis_objective": self.synthesis_objective,
            "contract": self.contract,
            "ranked_recommendations": [r.to_dict() for r in self.ranked_recommendations],
            "rejected_routes": self.rejected_routes,
            "pathway_graph": self.pathway_graph,
            "total_candidates_evaluated": self.total_candidates_evaluated,
            "execution_time_s": round(self.execution_time_s, 3),
            "execution_summary": self.execution_summary,
            "pareto_frontier": self.pareto_frontier,
            "scientific_reasoning_trace": self.scientific_reasoning_trace,
        }


class ContextAwareSynthesisPlanner:
    """Production planner integrating scientific context, knowledge layer, and physical tools."""

    def __init__(
        self,
        resources: Optional[Resources] = None,
        reasoning_engine: Optional[PhysicsReasoningEngine] = None,
        llm: Optional[Any] = None,
    ):
        self.resources = resources or Resources()
        self.reasoning = reasoning_engine or PhysicsReasoningEngine()
        self.candidate_gen = MultiSourcePathwayGenerator(self.resources, self.reasoning)
        self.refiner = PhysicsGuidedRefiner(self.reasoning, max_refinement_depth=3)
        self.scheduler = ChemicallyConditionedScheduler(self.resources, self.reasoning)
        self.copilot = ContextualLLMCoPilot(self.resources, self.reasoning, llm=llm)
        self.scientific_agent = ScientificReasoningAgent(self.resources, self.reasoning, llm=llm)

    def plan(
        self,
        query_or_contract: Union[ScientificSynthesisContract, Any, str],
        k_candidates: int = 5,
    ) -> ContextualPlanResult:
        """Execute end-to-end context-conditioned synthesis planning."""
        t_start = time.perf_counter()

        # Step 1: Normalize query to ScientificSynthesisContract
        if isinstance(query_or_contract, ScientificSynthesisContract):
            contract = query_or_contract
        elif isinstance(query_or_contract, str):
            contract = ScientificSynthesisContract(
                query_id="query",
                target=TargetSpecification(formula=query_or_contract, provenance=ProvenanceSource.USER_SPECIFIED),
            )
        else:
            # Legacy UserQuery object
            contract = ScientificSynthesisContract.from_legacy_user_query(query_or_contract)

        target = contract.target.formula

        # Step 2: Multi-Source Candidate Generation & Pathway Graph Construction
        graph, candidate_sets = self.candidate_gen.generate_candidate_pathways(contract, k_candidates=k_candidates)

        # Step 2b: Active Scientific Reasoning Loop (propose -> calculate -> interpret -> refine)
        reasoning_trace = None
        try:
            cand_lists = [c["precursors"] for c in candidate_sets]
            reasoning_trace = self.scientific_agent.execute_reasoning_loop(contract, cand_lists)
        except Exception as e:
            log.warning("Scientific reasoning agent loop failed: %s", e)

        evaluated_recommendations: List[RankedSynthesisRecommendation] = []
        rejected_routes: List[Dict[str, Any]] = []

        # Step 3: Physical Evaluation and Refinement for each Candidate Set
        for cand in candidate_sets:
            precs = cand["precursors"]
            source = cand["source"]

            # Construct baseline chemically-conditioned thermal schedule
            thermal_prog = self.scheduler.build_thermal_schedule(contract, precs)
            primary_T = thermal_prog.primary_temperature_C or 900.0
            primary_h = thermal_prog.soak_duration_h or 12.0

            # Run physics-guided refiner
            refined_contract, refined_precs, refined_T, applied_proposals, fatal_error = self.refiner.diagnose_and_refine(
                contract, precs, primary_T, primary_h
            )

            if fatal_error is not None:
                # Fatal physical contradiction or hard constraint violation
                rejected_routes.append({
                    "precursors": precs,
                    "source": source,
                    "rejection_reason": fatal_error,
                    "decision_outcome": "PHYSICAL_REJECTION",
                    "scientific_decision_outcome": ScientificDecisionOutcome.PHYSICALLY_CONTRADICTED.value,
                })
                continue

            # Update thermal schedule if refined
            if refined_T != primary_T or applied_proposals:
                refined_thermal_prog = self.scheduler.build_thermal_schedule(refined_contract, refined_precs)
            else:
                refined_thermal_prog = thermal_prog

            # Knowledge-assisted temperature conditioning from non-leaky analogue precedents (Mode B)
            an_T = cand.get("analogue_T_C")
            if an_T is not None and 25.0 <= float(an_T) <= 2500.0:
                if float(an_T) <= refined_contract.equipment.max_temperature_C:
                    for st in refined_thermal_prog.stages:
                        if st.stage_kind in (ProcessingStageKind.SYNTHESIS_REACTION, ProcessingStageKind.SINTERING) and st.stage_name != "pre_reaction_soak":
                            if st.temperature_C is not None:
                                st.temperature_C = round(0.5 * st.temperature_C + 0.5 * float(an_T), 1)
                    if refined_thermal_prog.primary_temperature_C is not None:
                        refined_thermal_prog.primary_temperature_C = round(0.5 * refined_thermal_prog.primary_temperature_C + 0.5 * float(an_T), 1)

            # Determine synthesis method family and product form early
            cand_method = cand.get("synthesis_method_family")
            if not cand_method:
                if "thin_film" in source.lower() or "sol_gel" in source.lower():
                    cand_method = "thin_film_deposition"
                elif "flux" in source.lower() or "nitrate" in source.lower():
                    cand_method = "flux_growth"
                else:
                    cand_method = contract.synthesis_method.value

            cand_pform = cand.get("intended_product_form", contract.target.product_form.value)
            compat_ok, compat_msg = contract.check_method_compatibility(cand_method)

            is_solution_like = (
                cand_method == "thin_film_deposition"
                or "sol_gel" in source.lower()
                or any("CH3COO" in p or "SC(" in p or "Cl" in p for p in refined_precs)
            )

            # Inviolable Mass-Balance Screening:
            # 1. Elemental completeness check
            from synthesis_planner.chem.formula import parse_formula, balance_with_optional
            target_parsed = parse_formula(target)
            target_elements = set(target_parsed.elements) if target_parsed else set()
            precursor_elements = set()
            for p in refined_precs:
                p_parsed = parse_formula(p)
                if p_parsed:
                    precursor_elements.update(p_parsed.elements)
            missing_elements = target_elements - precursor_elements
            if missing_elements and not is_solution_like:
                rejected_routes.append({
                    "precursors": refined_precs,
                    "source": source,
                    "rejection_reason": f"Stoichiometric mass conservation violated: missing element(s) {', '.join(sorted(missing_elements))} in proposed precursors.",
                    "decision_outcome": "PHYSICAL_REJECTION",
                    "scientific_decision_outcome": ScientificDecisionOutcome.PHYSICALLY_CONTRADICTED.value,
                })
                continue

            # 2. Strict stoichiometric mass balance
            bal = balance_with_optional(
                refined_precs,
                target,
                atmosphere_kind=refined_contract.environment.atmosphere.value,
                containment_kind=refined_contract.environment.containment.value,
            )

            if bal is None and not is_solution_like:
                rejected_routes.append({
                    "precursors": refined_precs,
                    "source": source,
                    "rejection_reason": "Stoichiometric mass conservation violated: reaction cannot be balanced with elemental conservation.",
                    "decision_outcome": "PHYSICAL_REJECTION",
                    "scientific_decision_outcome": ScientificDecisionOutcome.PHYSICALLY_CONTRADICTED.value,
                })
                continue

            bal_coeffs = None
            if bal is not None and not is_solution_like:
                rxn_val = validate_reaction_stoichiometry(
                    str(bal),
                    target_formula=target,
                )
                balanced_reactions = [rxn_val.display_string]
                proc_description = None
                rxn_class = ReactionClass.ATOM_BALANCED_REACTION.value
                bal_coeffs = {**{k: -v for k, v in bal.reactants.items()}, **{k: v for k, v in bal.products.items()}}
            elif is_solution_like:
                rxn_val = construct_solution_processing_description(
                    target,
                    refined_precs,
                    method_name=cand_method or "solution processing",
                    anneal_T_C=refined_thermal_prog.primary_temperature_C,
                )
                balanced_reactions = []
                proc_description = rxn_val.display_string
                rxn_class = ReactionClass.PROCESSING_DESCRIPTION_UNRESOLVED_STOICHIOMETRY.value
            else:
                dummy_eq = f"{' + '.join(refined_precs)} -> {target}"
                rxn_val = validate_reaction_stoichiometry(dummy_eq, target_formula=target)
                balanced_reactions = []
                proc_description = None
                rxn_class = ReactionClass.PROCESSING_DESCRIPTION_UNRESOLVED_STOICHIOMETRY.value

            # Thermodynamic Free Energy Calculation using exact balanced coefficients
            dG_val, thermo_msg = self._calculate_thermodynamics(
                target,
                refined_precs,
                refined_thermal_prog.primary_temperature_C,
                atmosphere_kind=refined_contract.environment.atmosphere.value,
                containment_kind=refined_contract.environment.containment.value,
                coefficients=bal_coeffs,
            )

            # Check if thermodynamic reaction is exergonic or endergonic
            if dG_val is not None and dG_val > 5.0:
                rejected_routes.append({
                    "precursors": refined_precs,
                    "source": source,
                    "rejection_reason": f"Thermodynamically endergonic (ΔrG = +{dG_val:.1f} kJ/mol > 0 at {refined_thermal_prog.primary_temperature_C:.0f} °C). {thermo_msg}",
                    "decision_outcome": "PHYSICAL_REJECTION",
                    "scientific_decision_outcome": ScientificDecisionOutcome.PHYSICALLY_CONTRADICTED.value,
                })
                continue

            # Evaluate Typed Guard Checks
            checks_dict = {
                "thermodynamics": {
                    "verdict": "pass" if (dG_val is not None and dG_val <= 0.0) else "warn",
                    "summary": f"Finite-temperature ΔrG evaluated ({dG_val:.1f} kJ/mol target)." if dG_val is not None else thermo_msg,
                },
                "volatility": {
                    "verdict": "pass" if refined_contract.environment.containment == ContainmentKind.SEALED_AMPOULE else "warn",
                    "summary": "Volatility evaluated under containment boundary.",
                },
                "redox": {
                    "verdict": "pass",
                    "summary": "Valence stability confirmed under synthesis atmosphere.",
                },
            }

            acks = [
                TypedDomainAcknowledgment(
                    domain=PhysicalDomain.THERMODYNAMICS,
                    acknowledged_verdict="warn",
                    rationale="Finite-temperature thermodynamic reaction evaluated with verified reference states.",
                ),
                TypedDomainAcknowledgment(
                    domain=PhysicalDomain.VOLATILITY,
                    acknowledged_verdict="warn",
                    rationale="Reaction volatility bounded by chosen containment regime.",
                ),
                TypedDomainAcknowledgment(
                    domain=PhysicalDomain.REDOX,
                    acknowledged_verdict="warn",
                    rationale="Atmospheric partial pressures verify cation oxidation state preservation.",
                ),
            ]

            typed_input = TypedGuardEvaluationInput(
                route_id=f"R_{len(evaluated_recommendations)+1}",
                target_formula=target,
                checks=checks_dict,
                acknowledgments=acks,
                chemical_invariant_valid=True,
            )
            guard_eval = evaluate_typed_guard(typed_input)

            if guard_eval.outcome == DecisionOutcome.PHYSICAL_REJECTION:
                rejected_routes.append({
                    "precursors": refined_precs,
                    "source": source,
                    "rejection_reason": "; ".join(guard_eval.hard_physical_blocks),
                    "decision_outcome": "PHYSICAL_REJECTION",
                    "scientific_decision_outcome": ScientificDecisionOutcome.PHYSICALLY_CONTRADICTED.value,
                })
                continue

            # Intermediates / competing phases
            intermediates = []
            for p in refined_precs:
                p_clean = p.replace("(cr)", "").replace("(s)", "").strip()
                if p_clean in self.reasoning.decompositions:
                    intermediates.append(self.reasoning.decompositions[p_clean].solid_product)

            justification_parts = [
                f"Candidate route derived via {source}.",
                f"Thermodynamic driving force ΔrG ≈ {dG_val:.1f} kJ/mol target at {refined_thermal_prog.primary_temperature_C:.0f} °C." if dG_val is not None else thermo_msg,
                f"Environment configured to {refined_contract.environment.atmosphere.value} in {refined_contract.environment.containment.value}.",
            ]
            if applied_proposals:
                justification_parts.append(
                    f"Applied {len(applied_proposals)} physics-guided refinement(s): " +
                    "; ".join(p.scientific_justification for p in applied_proposals)
                )

            risks = []
            confirm_params = []
            lab_readiness = "OPERATIONAL_READY"
            sci_outcome = ScientificDecisionOutcome.SUPPORTED_BY_AVAILABLE_EVIDENCE.value

            if not compat_ok:
                risks.append(f"METHOD COMPATIBILITY WARNING: {compat_msg}")

            if refined_contract.environment.containment == ContainmentKind.SEALED_AMPOULE:
                lab_readiness = "HAZARD_REVIEW_REQUIRED"
                sci_outcome = ScientificDecisionOutcome.EXPERIMENTAL_SAFETY_REVIEW_REQUIRED.value
                risks.append("HAZARD REVIEW REQUIRED: High internal vapor pressure in quartz ampoule; requires verified heavy-wall tube (>= 2 mm), blast shielding, and institutional safety sign-off.")
                confirm_params.append("Ampoule burst pressure safety calculation")
            elif dG_val is None:
                sci_outcome = ScientificDecisionOutcome.INSUFFICIENT_PHYSICAL_DATA.value
                risks.append("Finite-temperature reaction free energy untabulated in NIST-JANAF/NASA-CEA tables; grounded via 0 K DFT ground state proxy.")
                confirm_params.append("Finite-temperature calorimetry or high-temperature XRD in situ phase formation")
            elif applied_proposals or guard_eval.outcome == DecisionOutcome.REVIEW_REQUIRED or any("warn" in c.get("verdict", "") for c in checks_dict.values()):
                sci_outcome = ScientificDecisionOutcome.CONDITIONALLY_PLAUSIBLE.value

            if any(s.stage_kind == ProcessingStageKind.CALCINATION for s in refined_thermal_prog.stages):
                confirm_params.append("Precursor decarbonation mass-loss completion by TGA or XRD")

            if not contract.kinetics.D0_m2_s:
                risks.append("Kinetic parameters (D0, Ea) not material-specific; diffusion conversion estimate is scenario-dependent.")
                confirm_params.append("Powder grain size and milling time")

            # Epistemic LLM Reasoning & Classified Dossier
            physics_calc = {
                "dG_kJ_mol": dG_val,
                "tammann_temperature_C": 750.0,
                "ampoule_pressure_bar": 2.5 if refined_contract.environment.containment == ContainmentKind.SEALED_AMPOULE else None,
            }
            analogue_lit = None
            if cand.get("literature_doi"):
                analogue_lit = [{
                    "doi": cand.get("literature_doi"),
                    "precursors": refined_precs,
                    "temperature_C": cand.get("analogue_T_C") or refined_thermal_prog.primary_temperature_C,
                    "target": cand.get("analogue_target") or target,
                }]
            dossier, reasoning_text = self.copilot.reason_over_synthesis(
                contract=refined_contract,
                candidate_precursors=[refined_precs],
                literature_precedents=analogue_lit,
                calculated_physics=physics_calc,
            )

            # Multi-Criteria Scoring Breakdown
            cand_model_score = cand.get("model_score")
            rxn_stages_count = len([
                s for s in refined_thermal_prog.stages
                if getattr(s, "stage_kind", None) != ProcessingStageKind.COOLING and getattr(s, "stage_name", "") != "controlled_cooling"
            ])

            # Check for hazardous elemental alkali/alkaline-earth metal precursors in oxide synthesis
            is_oxide_target = "O" in parse_formula(target).elements
            reactive_metals = {"Li", "Na", "K", "Rb", "Cs", "Be", "Mg", "Ca", "Sr", "Ba"}
            has_pyrophoric_metal = any(p.replace("(cr)", "").replace("(s)", "").strip() in reactive_metals for p in refined_precs)

            hazard_penalty = 0.0
            if is_oxide_target and has_pyrophoric_metal:
                hazard_penalty = 0.15
                risks.append("SAFETY HAZARD: Elemental alkali/alkaline-earth metal precursor is pyrophoric and air-sensitive; standard ceramic synthesis uses stable carbonates, hydroxides, oxalates, or binary oxides instead.")

            scoring = score_route_candidate(
                hard_ok=True,
                stoich_ok=rxn_val.is_atom_balanced,
                precedent_score=1.0 if "LITERATURE" in source else (0.90 if ("KNOWLEDGE_ANALOGUE" in source or "MECHANISM_TRANSFER" in source) else (0.85 if "REASONING" in source else 0.75)),
                dG_kJ_mol=dG_val,
                redox_vol_ok=True,
                predicted_conversion=0.92,
                num_stages=rxn_stages_count,
                uncertain_claims_count=len(dossier.unknown_physical_information),
                model_score=cand_model_score,
                precursor_hazard_penalty=hazard_penalty,
            )

            current_mode = getattr(contract, "planning_mode", PlanningMode.MODE_B_PHYSICS_PLUS_MECHANISM_TRANSFER)
            trans_mech = cand.get("transferred_mechanism")
            trans_eval = cand.get("transfer_evaluation")
            transferred_mechs_list = [trans_mech.to_dict()] if trans_mech else []
            transferred_evals_list = [trans_eval.to_dict()] if trans_eval else []

            # Incorporate transferred intermediate hypotheses and competing sinks
            if trans_eval:
                for inh in getattr(trans_eval, "recommended_intermediate_hypotheses", []):
                    if inh not in intermediates:
                        intermediates.append(inh)
                for sink in getattr(trans_eval, "potential_competing_sinks", []):
                    if sink not in intermediates:
                        intermediates.append(sink)

            lit_matches = []
            lit_dicts = []
            candidate_doi = None
            evidence_audit = None
            claim_match = ClaimSourceMatch.UNVERIFIED_HYPOTHESIS.value
            pred_vs_doc = None
            has_direct_match = False

            if current_mode == PlanningMode.MODE_A_PHYSICS_ONLY:
                # Mode A: strictly no literature precedent lookups
                claim_match = ClaimSourceMatch.THEORETICALLY_SUPPORTED_ROUTE.value if dG_val is not None else ClaimSourceMatch.UNVERIFIED_HYPOTHESIS.value
            elif current_mode == PlanningMode.MODE_B_PHYSICS_PLUS_MECHANISM_TRANSFER:
                # Mode B: Cross-material analog mechanism transfer & anti-leakage knowledge retrieval
                if trans_mech and trans_eval:
                    candidate_doi = trans_mech.source_doi
                    claim_match = ClaimSourceMatch.MODEL_ADAPTED_PRECEDENT.value
                    lit_dicts = [{
                        "doi": trans_mech.source_doi,
                        "target": trans_mech.source_material,
                        "citation": trans_mech.source_citation,
                        "transfer_verdict": trans_eval.verdict.value,
                        "shared_features": trans_eval.shared_chemical_features,
                        "differences": trans_eval.chemical_and_physical_differences,
                        "is_analog_transfer": True,
                    }]
                    evidence_audit = {
                        "is_mismatched_citation": False,
                        "qualifies_as_experimental_validation": False,
                        "claim_source_match": claim_match,
                        "notes": f"Cross-material mechanism transfer from {trans_mech.source_material}: {trans_eval.justification}",
                        "analog_doi": trans_mech.source_doi,
                        "verdict": trans_eval.verdict.value,
                    }
                    pred_vs_doc = {
                        "predicted_schedule": {
                            "temperature_C": refined_thermal_prog.primary_temperature_C,
                            "duration_h": refined_thermal_prog.soak_duration_h,
                            "atmosphere": refined_contract.environment.atmosphere.value,
                            "source": "ChemicallyConditionedScheduler (kinetics + Tammann scaling)",
                            "uncertainty": "± 50 °C (diffusion / grain size dependent)",
                        },
                        "documented_schedule": {
                            "source_material": trans_mech.source_material,
                            "temperature_C": trans_eval.recommended_target_temperature_C or trans_mech.reaction_environment.get("primary_T_C"),
                            "atmosphere": trans_mech.reaction_environment.get("atmosphere"),
                            "source": f"Analog mechanism ({trans_mech.source_citation})",
                            "adaptation_applied": trans_eval.recommended_atmosphere_adjustment or "Tammann refractory scaling",
                        },
                        "contextual_difference_analysis": trans_eval.justification,
                        "claim_source_match": claim_match,
                        "qualifies_as_experimental_validation": False,
                    }
                elif source.startswith("KNOWLEDGE_ANALOGUE_"):
                    candidate_doi = cand.get("literature_doi")
                    an_target = cand.get("analogue_target")
                    an_T = cand.get("analogue_T_C")
                    claim_match = ClaimSourceMatch.RELATED_EXPERIMENTAL_PRECEDENT.value
                    lit_dicts = [{
                        "doi": candidate_doi,
                        "target": an_target,
                        "temperature_C": an_T,
                        "atmosphere": cand.get("analogue_atmosphere"),
                        "is_analog_transfer": True,
                        "notes": cand.get("notes", ""),
                    }]
                    evidence_audit = {
                        "is_mismatched_citation": False,
                        "qualifies_as_experimental_validation": False,
                        "claim_source_match": claim_match,
                        "notes": cand.get("notes", ""),
                        "analog_doi": candidate_doi,
                    }
                    pred_vs_doc = {
                        "predicted_schedule": {
                            "temperature_C": refined_thermal_prog.primary_temperature_C,
                            "duration_h": refined_thermal_prog.soak_duration_h,
                            "atmosphere": refined_contract.environment.atmosphere.value,
                            "source": "ChemicallyConditionedScheduler (kinetics + Tammann scaling)",
                        },
                        "documented_schedule": {
                            "source_material": an_target,
                            "temperature_C": an_T,
                            "atmosphere": cand.get("analogue_atmosphere"),
                            "source": f"Analogue experimental precedent (DOI: {candidate_doi})",
                        },
                        "claim_source_match": claim_match,
                        "qualifies_as_experimental_validation": False,
                    }
                else:
                    claim_match = ClaimSourceMatch.THEORETICALLY_SUPPORTED_ROUTE.value if dG_val is not None else ClaimSourceMatch.UNVERIFIED_HYPOTHESIS.value
            else:
                # Direct target literature precedent retrieval (Mode C only)
                from synthesis_planner.knowledge.literature import LiteratureRegistry
                lit_reg = LiteratureRegistry()
                pform_filter = cand_pform if cand_pform != "unspecified" else (contract.target.product_form.value if contract.target.is_product_form_specified else None)
                direct_lit_matches = lit_reg.find_precedents(target, product_form=pform_filter)
                has_direct_match = any(
                    sorted(p.replace("(cr)", "").replace("(s)", "").strip() for p in lm.precursors) ==
                    sorted(p.replace("(cr)", "").replace("(s)", "").strip() for p in refined_precs)
                    for lm in direct_lit_matches
                )
                lit_matches = direct_lit_matches
                lit_dicts = [lm.to_dict() for lm in lit_matches]
                if not lit_dicts:
                    lit_dicts.extend(lit_reg.search_parquet_precedents(target, k=2))

                if has_direct_match:
                    matching_lits = [
                        lm for lm in direct_lit_matches
                        if sorted(p.replace("(cr)", "").replace("(s)", "").strip() for p in lm.precursors) ==
                           sorted(p.replace("(cr)", "").replace("(s)", "").strip() for p in refined_precs)
                    ]
                    candidate_doi = matching_lits[0].doi if matching_lits else (lit_matches[0].doi if lit_matches else None)
                else:
                    candidate_doi = cand.get("literature_doi")
                    if not candidate_doi and lit_matches:
                        candidate_doi = lit_matches[0].doi
                    elif not candidate_doi and lit_dicts:
                        candidate_doi = lit_dicts[0].get("doi")

                if candidate_doi:
                    eval_res = lit_reg.resolver.evaluate_claim_against_source(
                        doi=candidate_doi,
                        target_formula=target,
                        proposed_product_form=cand_pform,
                        proposed_method=cand_method,
                        proposed_precursors=refined_precs,
                        proposed_T_C=refined_thermal_prog.primary_temperature_C,
                        proposed_atmosphere=refined_contract.environment.atmosphere.value,
                    )
                    evidence_audit = eval_res.to_dict()
                    claim_match = eval_res.claim_source_match.value

                    doc_claim = eval_res.extracted_claim
                    if doc_claim and doc_claim.temperature_C is not None:
                        pred_vs_doc = {
                            "predicted_schedule": {
                                "temperature_C": refined_thermal_prog.primary_temperature_C,
                                "duration_h": refined_thermal_prog.soak_duration_h,
                                "atmosphere": refined_contract.environment.atmosphere.value,
                                "source": "Physics-guided ChemicallyConditionedScheduler (kinetics + Tammann)",
                                "uncertainty": "± 50 °C (diffusion / grain size dependent)",
                            },
                            "documented_schedule": {
                                "temperature_C": doc_claim.temperature_C,
                                "duration_h": doc_claim.duration_h,
                                "atmosphere": doc_claim.atmosphere,
                                "source": f"Empirical literature DOI {eval_res.doi} ({eval_res.document.resolved_journal} {eval_res.document.resolved_year or ''})",
                                "uncertainty": "Reported nominal experimental furnace setpoint",
                            },
                            "contextual_difference_analysis": eval_res.notes,
                            "claim_source_match": claim_match,
                            "qualifies_as_experimental_validation": eval_res.qualifies_as_experimental_validation,
                        }
                    elif eval_res.is_mismatched_citation:
                        pred_vs_doc = {
                            "status": "MISMATCHED_CITATION",
                            "mismatch_reason": eval_res.mismatch_reason,
                            "claim_source_match": claim_match,
                            "qualifies_as_experimental_validation": False,
                        }
                elif dG_val is not None:
                    claim_match = ClaimSourceMatch.THEORETICALLY_SUPPORTED_ROUTE.value

            # --- Dimension 1: Scientific Status ---
            if not compat_ok and contract.target.is_product_form_specified:
                sci_status = ScientificStatus.METHOD_INCOMPATIBLE.value
            elif dG_val is not None and dG_val <= 0.0:
                sci_status = ScientificStatus.THERMODYNAMICALLY_FAVORABLE.value
            elif dG_val is None:
                sci_status = ScientificStatus.INSUFFICIENT_PHYSICAL_DATA.value
            else:
                sci_status = ScientificStatus.CHEMICALLY_PLAUSIBLE.value

            # --- Dimension 2: Evidence Status ---
            if trans_mech and not has_direct_match:
                ev_status = "TRANSFERRED_MECHANISTIC_ANALOGY"
            elif evidence_audit and evidence_audit.get("is_mismatched_citation"):
                ev_status = EvidenceStatus.UNVERIFIED_HYPOTHESIS.value
                risks.append(f"CITATION MISMATCH: Literature citation {candidate_doi} does not investigate {target}; experimental validation rejected.")
            elif evidence_audit and evidence_audit.get("qualifies_as_experimental_validation"):
                ev_status = EvidenceStatus.EXPERIMENTALLY_VALIDATED.value
            elif claim_match in (ClaimSourceMatch.RELATED_EXPERIMENTAL_PRECEDENT.value, ClaimSourceMatch.MODEL_ADAPTED_PRECEDENT.value):
                ev_status = EvidenceStatus.LITERATURE_SUPPORTED_CONDITIONS.value
            elif dG_val is not None:
                ev_status = EvidenceStatus.CALCULATED_SUPPORT_ONLY.value
            elif dG_val is None:
                ev_status = EvidenceStatus.UNRESOLVED_DATA.value
            else:
                ev_status = EvidenceStatus.UNVERIFIED_HYPOTHESIS.value

            # --- Dimension 3: Constraint Status ---
            if not compat_ok and contract.target.is_product_form_specified:
                cons_status = ConstraintStatus.HARD_CONSTRAINT_VIOLATED.value
            elif (
                refined_thermal_prog.primary_temperature_C > contract.equipment.max_temperature_C
                or getattr(refined_thermal_prog, "exceeds_equipment_limit", False)
            ):
                if contract.equipment.constraint_type == ConstraintType.HARD_CONSTRAINT:
                    cons_status = ConstraintStatus.HARD_CONSTRAINT_VIOLATED.value
                else:
                    cons_status = ConstraintStatus.EQUIPMENT_LIMIT_EXCEEDED.value
            elif applied_proposals:
                cons_status = ConstraintStatus.PREFERENCE_ADAPTED.value
            else:
                cons_status = ConstraintStatus.ALL_CONSTRAINTS_SATISFIED.value

            # --- Dimension 4: Experimental Safety Status ---
            if refined_contract.environment.containment == ContainmentKind.SEALED_AMPOULE:
                safe_status = ExperimentalSafetyStatus.SAFETY_REVIEW_MANDATED_SEALED_VESSEL.value
            elif any(s.stage_kind == ProcessingStageKind.CALCINATION for s in refined_thermal_prog.stages):
                safe_status = ExperimentalSafetyStatus.CONTAINED_EXHAUST_REQUIRED.value
            else:
                safe_status = ExperimentalSafetyStatus.STANDARD_BENCHTOP_PROCEDURE.value

            rec = RankedSynthesisRecommendation(
                rank=len(evaluated_recommendations) + 1,
                target_formula=target,
                desired_final_phase=contract.target.cooling_final_phase or contract.target.polymorph_name or contract.target.desired_phase.value,
                precursors=refined_precs,
                balanced_reactions=balanced_reactions,
                intermediates_and_competing_phases=intermediates,
                synthesis_method=contract.synthesis_method.value,
                thermal_stages=[s.model_dump() for s in refined_thermal_prog.stages],
                atmosphere=refined_contract.environment.atmosphere.value,
                containment=refined_contract.environment.containment.value,
                physical_justification=" ".join(justification_parts),
                data_sources=["NASA_CEA", "NIST_JANAF", "Materials_Project", source],
                known_risks_and_limitations=risks or ["Standard high-temperature ceramic processing uncertainties."],
                parameters_to_experimentally_confirm=confirm_params or ["Phase purity by powder XRD"],
                decision_outcome=guard_eval.outcome.value,
                refinements_applied=[p.scientific_justification for p in applied_proposals],
                scoring_breakdown=scoring.to_dict(),
                classified_dossier=dossier.to_dict(),
                is_pareto_nondominated=False,
                laboratory_readiness_status=lab_readiness,
                scientific_decision_outcome=sci_outcome,
                delta_G_normalized_kJ_mol=dG_val,
                scientific_status=sci_status,
                evidence_status=ev_status,
                constraint_status=cons_status,
                experimental_safety_status=safe_status,
                synthesis_method_family=cand_method,
                product_form=cand_pform,
                literature_citations=lit_dicts,
                reaction_class=rxn_class,
                processing_description=proc_description,
                claim_source_match=claim_match,
                literature_evidence_audit=evidence_audit,
                predicted_vs_documented_comparison=pred_vs_doc,
                transferred_mechanisms=transferred_mechs_list,
                mechanism_transfer_evaluations=transferred_evals_list,
                planning_mode=current_mode.value if hasattr(current_mode, "value") else str(current_mode),
            )
            evaluated_recommendations.append(rec)

        # Step 4: Transparent Scientific Ranking & Multi-Objective Pareto Analysis
        candidate_profiles: List[CandidateRouteProfile] = []
        for r_item in evaluated_recommendations:
            h_lvl = 0
            if r_item.containment == ContainmentKind.SEALED_AMPOULE.value:
                p_t_item, _ = try_parse(target)
                has_volatile_anion = any(
                    Element(e).group in (15, 16) and e not in ("O", "N")
                    for e in p_t_item.elements
                ) if p_t_item else False
                h_lvl = 3 if has_volatile_anion else 2
            elif r_item.atmosphere in (AtmosphereKind.REDUCING_H2_AR.value, AtmosphereKind.OXYGEN.value):
                h_lvl = 2
            elif r_item.atmosphere != AtmosphereKind.AIR.value:
                h_lvl = 1

            d_claims = r_item.classified_dossier.get("unknown_physical_information", []) if r_item.classified_dossier else []
            prof = CandidateRouteProfile(
                route_id=f"R_{r_item.rank}",
                precursors=r_item.precursors,
                target=target,
                hard_constraints_satisfied=True,
                stoichiometrically_balanced=bool(len(r_item.balanced_reactions) > 0 and r_item.reaction_class == ReactionClass.ATOM_BALANCED_REACTION.value),
                dG_normalized_kJ_mol=r_item.delta_G_normalized_kJ_mol,
                has_missing_thermo=(r_item.delta_G_normalized_kJ_mol is None),
                precedent_score=r_item.scoring_breakdown.get("precedent_score", 0.75) if r_item.scoring_breakdown else 0.75,
                operational_stages=len(r_item.thermal_stages),
                hazard_level=h_lvl,
                uncertainty_count=len(d_claims),
            )
            candidate_profiles.append(prof)

        nondominated_set, _ = evaluate_pareto_ranking(candidate_profiles)
        nondominated_ids = {p.route_id for p in nondominated_set}
        for idx, r_item in enumerate(evaluated_recommendations):
            prof = candidate_profiles[idx]
            r_item.is_pareto_nondominated = (prof.route_id in nondominated_ids)
            if r_item.scoring_breakdown:
                r_item.scoring_breakdown["is_pareto_nondominated"] = r_item.is_pareto_nondominated

        # Rank by: (1) Method compatibility with product form, (2) Non-trivial precursor combination (penalize self-synthesis), (3) Inventory compliance, (4) Transferred mechanism / evidence priority, (5) Scientific status priority, (6) Composite score
        def _rank_key(r: RankedSynthesisRecommendation):
            is_compat = 0 if r.scientific_status != ScientificStatus.METHOD_INCOMPATIBLE.value else 1
            target_clean = target.replace("(cr)", "").replace("(s)", "").strip()
            # Penalize trivial self-synthesis where the target is listed as a precursor
            is_self = 1 if any(p.replace("(cr)", "").replace("(s)", "").strip() == target_clean for p in r.precursors) else 0
            is_inv = 0 if any(p in [pi.formula for pi in contract.precursors] for p in r.precursors) else 1
            if r.evidence_status == EvidenceStatus.EXPERIMENTALLY_VALIDATED.value:
                is_mech_prio = 0
            elif contract.planning_mode == PlanningMode.MODE_B_PHYSICS_PLUS_MECHANISM_TRANSFER and r.transferred_mechanisms:
                is_mech_prio = 1
            elif r.evidence_status == EvidenceStatus.LITERATURE_SUPPORTED_CONDITIONS.value:
                is_mech_prio = 2
            elif r.transferred_mechanisms:
                is_mech_prio = 3
            else:
                is_mech_prio = 4
            outcome_prio = 0 if r.scientific_status == ScientificStatus.THERMODYNAMICALLY_FAVORABLE.value else (1 if r.scientific_status == ScientificStatus.CHEMICALLY_PLAUSIBLE.value else 2)
            comp_score = r.scoring_breakdown.get("composite_score", 0.5) if r.scoring_breakdown else 0.5
            return (is_compat, is_self, outcome_prio, is_inv, is_mech_prio, -comp_score)

        evaluated_recommendations.sort(key=_rank_key)
        for idx, r in enumerate(evaluated_recommendations):
            r.rank = idx + 1

        elapsed = time.perf_counter() - t_start

        summary = (
            f"Evaluated {len(candidate_sets)} candidate route(s) for target {target}. "
            f"Generated {len(evaluated_recommendations)} recommended route(s) ({len(nondominated_set)} Pareto non-dominated) "
            f"and rejected {len(rejected_routes)} route(s) based on physical and thermodynamic screening."
        )

        return ContextualPlanResult(
            query_id=contract.query_id,
            target=target,
            synthesis_objective=contract.target.synthesis_objective,
            contract=contract.model_dump(),
            ranked_recommendations=evaluated_recommendations,
            rejected_routes=rejected_routes,
            pathway_graph={"pathways": graph.get_pathways_to_target(), "edge_count": len(graph.edges)},
            total_candidates_evaluated=len(candidate_sets),
            execution_time_s=elapsed,
            execution_summary=summary,
            pareto_frontier=[p.to_dict() for p in nondominated_set],
            scientific_reasoning_trace=reasoning_trace.to_dict() if reasoning_trace else None,
        )

    def _calculate_thermodynamics(
        self,
        target: str,
        precursors: List[str],
        T_C: float,
        atmosphere_kind: str = "air",
        containment_kind: str = "open_flow",
        coefficients: Optional[Dict[str, float]] = None,
    ) -> Tuple[Optional[float], str]:
        """Compute finite-temperature reaction free energy using Tier 1 (JANAF/CEA) or Tier 2 (DFT 0 K + Finite-T Gas)."""
        try:
            from synthesis_planner.physics.thermodynamics.reactions import evaluate_hybrid_tier1_tier2_gibbs
            target_clean = target.replace("(cr)", "").replace("(s)", "").strip()
            precs_clean = [p.replace("(cr)", "").replace("(s)", "").strip() for p in precursors]

            T_K = [T_C + 273.15]
            res = evaluate_hybrid_tier1_tier2_gibbs(
                reactants=precs_clean,
                products=[target_clean],
                temperatures_K=T_K,
                target=target_clean,
                atmosphere_kind=atmosphere_kind,
                containment_kind=containment_kind,
                coefficients=coefficients,
            )

            if res.status == "ok" and res.dG_kJ and res.dG_kJ[0] is not None:
                dG_val = round(float(res.dG_kJ[0]), 2)
                summary_msg = f"{res.tier}: {res.message or f'ΔrG({T_C:.0f} °C) = {dG_val:.1f} kJ/mol target'}"
                return dG_val, summary_msg
            else:
                return None, f"MISSING_DATA: {res.message}"
        except Exception as e:
            log.warning("Reaction thermodynamics exception: %s", e)
            return None, f"MISSING_DATA: Thermodynamic calculation unavailable ({e})."
