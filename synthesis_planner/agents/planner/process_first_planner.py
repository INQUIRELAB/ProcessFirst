"""End-to-End Process-First Synthesis Planner ("Process -> Precursor -> Process-Specific Physics").

Preserves frozen generative models (`ProcessProtocolPredictor`, `ProcessPrecursorSelector`)
and shared mathematical physics infrastructure while connecting them through typed
process-specific physical representations (`process_representations.py`):
  - Restores inviolable elemental-conservation acceptance gate + non-oxide C/N deficit recovery.
  - Restores precursor-coupled calcination specificity, sealed-ampoule containment,
    atmosphere predominance/redox compatibility, D4/Tammann kinetics, and polymorph cooling.
  - Propagates equipment, temperature, chamber pressure, atmosphere, substrate, and precursor
    availability constraints consistently across Stages 1–3.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable

from synthesis_planner.data.nomad_process_schema import NOMADMethodFamily
from synthesis_planner.models.process.process_precursor_selector import (
    ProcessPrecursorCandidate,
    ProcessPrecursorSelector,
)
from synthesis_planner.models.process.process_predictor import ProcessPrediction, ProcessProtocolPredictor
from synthesis_planner.physics.operating_domain import (
    METHOD_DOMAIN_SPEC,
    OUT_OF_DOMAIN_FORM_ALIASES,
    SUPPORTED_IN_DOMAIN_METHODS,
    check_domain_eligibility,
)
from synthesis_planner.physics.process_representations import (
    ProcessPhysicalRepresentation,
    build_process_physical_representation,
    evaluate_substrate_compatibility,
)

_FORM_ALIASES = {
    "epitaxial_film": "thin_film",
    "epitaxial film": "thin_film",
    "film": "thin_film",
    "coating": "thin_film",
    "thin_film": "thin_film",
    "powder": "bulk_powder",
    "pellet": "bulk_powder",
    "ceramic": "bulk_powder",
    "bulk_powder": "bulk_powder",
    "bulk": "bulk_powder",
}


def canonicalize_product_form(desired_product_form: str | None) -> str:
    s = (desired_product_form or "unknown").strip().lower()
    return _FORM_ALIASES.get(s, "unknown")


@dataclass
class RankedProcessRoute:
    target: str
    method_family: str
    raw_precursors: list[str]
    precursors: list[str]
    T_C: float | None
    duration_min: float
    pressure_mtorr: float | None
    atmosphere_kind: str
    containment_kind: str
    steps: list[str]
    neural_log_prob: float
    physics_score: float
    combined_score: float
    accepted: bool
    conservation_recovered: bool
    conditionally_accepted: bool = False
    conservation_status: str = "bulk_stoichiometric_conserved"
    growth_feasible: bool = True
    rejection_reasons: list[str] = field(default_factory=list)
    physics_report: dict[str, Any] = field(default_factory=dict)
    raw_neural_log_prob: float | None = None
    n_precursor_components: int = 0
    artifact_classification: str = "physically_screened_synthesis_route_proposal"
    executable_protocol_verified: bool = False
    process_graph: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "method_family": self.method_family,
            "raw_precursors": self.raw_precursors,
            "precursors": self.precursors,
            "n_precursor_components": self.n_precursor_components or len(self.precursors),
            "T_C": round(self.T_C, 1) if self.T_C is not None else None,
            "duration_min": round(self.duration_min, 1),
            "pressure_mtorr": round(self.pressure_mtorr, 4) if self.pressure_mtorr is not None else None,
            "atmosphere_kind": self.atmosphere_kind,
            "containment_kind": self.containment_kind,
            "steps": self.steps,
            "artifact_classification": self.artifact_classification,
            "executable_protocol_verified": self.executable_protocol_verified,
            "process_graph": self.process_graph,
            "neural_log_prob": round(self.neural_log_prob, 4),
            "raw_neural_log_prob": round(self.raw_neural_log_prob if self.raw_neural_log_prob is not None else self.neural_log_prob, 4),
            "physics_score": round(self.physics_score, 4),
            "combined_score": round(self.combined_score, 4),
            "accepted": self.accepted,
            "conditionally_accepted": self.conditionally_accepted,
            "conservation_status": self.conservation_status,
            "growth_feasible": self.growth_feasible,
            "conservation_recovered": self.conservation_recovered,
            "rejection_reasons": self.rejection_reasons,
            "physics_report": self.physics_report,
        }


def _score_physics_continuous(phys: dict[str, Any], method_family: str) -> float:
    """Backward-compatible continuous scoring helper for standalone diagnostics."""
    score = 0.0
    if phys.get("balanced_ok"):
        score += 1.5
    elif method_family in ("pulsed_laser_deposition", "sputter_deposition", "molecular_beam_epitaxy"):
        score += 0.2
    else:
        score -= 2.0

    dg = phys.get("delta_G_eff_kJ_mol")
    t_k = float(phys.get("T_K") or 1000.0)
    if dg is not None:
        rt_kj = 8.314462618 * t_k / 1000.0
        dim_dg = float(dg) / max(rt_kj, 1.0)
        if dim_dg <= 0.0:
            score += min(1.5, -0.05 * dim_dg)
        else:
            score -= min(4.0, 0.25 * dim_dg)

    t_over_tm = phys.get("homologous_T_over_Tm")
    if t_over_tm is not None:
        if method_family == "bulk_solid_state":
            if t_over_tm >= 0.45:
                score += 0.5 - 0.5 * max(0.0, t_over_tm - 1.15)
            else:
                score -= 2.0 * (0.45 - t_over_tm)
        else:
            score += 0.3 * math.exp(-((t_over_tm - 0.35) ** 2) / 0.12)
    return float(score)


def _propagate_constraints_to_stage1(
    proc_pred: ProcessPrediction,
    desired_form: str,
    eff_temp_ceiling_C: float | None,
    pressure_mtorr: float | None,
    atmosphere_kind: str | None,
    allowed_methods: list[str] | None,
    available_precursors: list[str] | None,
) -> tuple[str, dict[str, float]]:
    """Inject experimental constraints into Stage 1 method routing before Stage 2 generation."""
    probs = dict(proc_pred.method_probabilities)
    if not probs:
        return proc_pred.method_family, probs

    weights = {m: 1.0 for m in probs}
    # 0. Product-form compatibility filter (bulk powder -> bulk ceramic; thin_film -> vapor deposition)
    if desired_form == "bulk_powder":
        for m in list(weights):
            if m != NOMADMethodFamily.BULK_SOLID_STATE.value:
                weights[m] = 0.0
    elif desired_form == "thin_film":
        weights[NOMADMethodFamily.BULK_SOLID_STATE.value] = 0.0

    # 1. Equipment mask
    if allowed_methods is not None:
        allowed_in_dom = {m for m in allowed_methods if m in SUPPORTED_IN_DOMAIN_METHODS}
        for m in list(weights):
            if m not in allowed_in_dom:
                weights[m] = 0.0

    # 2. Chamber pressure regime prior (only active when caller explicitly constrains pressure)
    if pressure_mtorr is not None and pressure_mtorr > 0:
        if pressure_mtorr <= 1e-3:  # UHV regime -> MBE / vacuum PVD
            weights["molecular_beam_epitaxy"] = weights.get("molecular_beam_epitaxy", 1.0) * 12.0
            weights["sputter_deposition"] = weights.get("sputter_deposition", 1.0) * 2.5
            weights["bulk_solid_state"] = weights.get("bulk_solid_state", 1.0) * 0.02
        elif pressure_mtorr <= 500.0:  # Vacuum deposition window (PLD / Sputter / ALD)
            weights["sputter_deposition"] = weights.get("sputter_deposition", 1.0) * 3.0
            weights["pulsed_laser_deposition"] = weights.get("pulsed_laser_deposition", 1.0) * 3.0
            weights["atomic_layer_deposition"] = weights.get("atomic_layer_deposition", 1.0) * 2.5
            weights["bulk_solid_state"] = weights.get("bulk_solid_state", 1.0) * 0.05

    # 3. Thermal / substrate ceiling prior
    if eff_temp_ceiling_C is not None and eff_temp_ceiling_C <= 325.0:
        if desired_form in ("thin_film", "unknown"):
            weights["atomic_layer_deposition"] = weights.get("atomic_layer_deposition", 1.0) * 8.0
            weights["sputter_deposition"] = weights.get("sputter_deposition", 1.0) * 3.0
            weights["pulsed_laser_deposition"] = weights.get("pulsed_laser_deposition", 1.0) * 0.25
            weights["bulk_solid_state"] = weights.get("bulk_solid_state", 1.0) * 0.05

    # 4. Precursor inventory chemical-class hint (organometallic ALD ligands vs ceramic salts)
    if available_precursors:
        has_ald_ligand = any(
            any(tok in str(p) for tok in ("Me", "Et", "NiPr2", "NEt2", "NMe2", "OiPr", "OtBu", "Cp", "acac", "thd"))
            for p in available_precursors
        )
        if has_ald_ligand:
            weights["atomic_layer_deposition"] = weights.get("atomic_layer_deposition", 1.0) * 10.0

    # Combine with neural posterior; fall back cleanly if all allowed weights zeroed out
    reweighted = {m: max(probs.get(m, 0.0), 1e-6) * w for m, w in weights.items() if w > 0.0}
    if not reweighted:
        return proc_pred.method_family, probs
    norm = sum(reweighted.values())
    norm_probs = {m: v / max(norm, 1e-12) for m, v in reweighted.items()}

    # Preserve exact Stage 1 choice whenever no overriding constraints are active
    no_override_signals = (
        desired_form not in ("bulk_powder", "thin_film")
        and allowed_methods is None
        and pressure_mtorr is None
        and (eff_temp_ceiling_C is None or eff_temp_ceiling_C > 325.0)
        and not available_precursors
    )
    if no_override_signals:
        return proc_pred.method_family, probs
    selected = max(norm_probs, key=lambda m: norm_probs[m])
    return selected, norm_probs


class ProcessFirstSynthesisPlanner:
    """Joint Process -> Precursor -> Process-Specific Physics planner."""

    def __init__(
        self,
        process_predictor: ProcessProtocolPredictor,
        precursor_selector: ProcessPrecursorSelector,
    ):
        self.process_predictor = process_predictor
        self.precursor_selector = precursor_selector

    def plan(
        self,
        target: str,
        desired_product_form: str = "unknown",
        max_temp_C: float | None = None,
        override_method_family: str | None = None,
        allowed_methods: Iterable[str] | None = None,
        pressure_mtorr: float | None = None,
        atmosphere_kind: str | None = None,
        substrate_material: str | None = None,
        excluded_precursors: Iterable[str] | None = None,
        available_precursors: Iterable[str] | None = None,
        allow_conservation_recovery: bool = True,
        top_k_precursors: int = 8,
        source_fluxes: dict[str, float] | None = None,
        score_weights: dict[str, float] | None = None,
        length_normalize_neural: bool = True,
        excluded_ald_dois: Iterable[str] | None = None,
        incorporation_efficiencies: dict[str, float] | None = None,
        adsorption_controlled: bool | None = None,
    ) -> dict[str, Any]:
        # 0. Operating-domain boundary enforcement: never silently fall back OOD methods/forms to ceramic
        allowed_list = list(allowed_methods) if allowed_methods is not None else None
        elig = check_domain_eligibility(
            desired_product_form=desired_product_form,
            override_method_family=override_method_family,
            allowed_methods=allowed_list,
        )
        if not elig.eligible:
            return {
                "target": target,
                "status": elig.status,
                "artifact_classification": "physically_screened_synthesis_route_proposal",
                "executable_protocol_verified": False,
                "operating_domain": elig.to_dict(),
                "stage1_process_prediction": None,
                "raw_proposal_top1": None,
                "accepted_route": None,
                "conditional_route": None,
                "best_route": None,
                "candidate_routes": [],
                "abstained": True,
                "abstention_reasons": [elig.reason],
            }

        form_canon = canonicalize_product_form(desired_product_form)
        avail_list = [str(p).strip() for p in available_precursors] if available_precursors is not None else None
        excl_list = [str(p).strip() for p in excluded_precursors] if excluded_precursors is not None else None

        # Propagate substrate thermal limit BEFORE Stage 1 & Stage 2 candidate generation
        sub_ceiling_probe = evaluate_substrate_compatibility(substrate_material, 9999.0, form_canon)
        sub_max_t = sub_ceiling_probe.get("max_safe_T_C")
        ceiling_candidates = [x for x in (max_temp_C, sub_max_t) if x is not None]
        eff_temp_ceiling_C = min(ceiling_candidates) if ceiling_candidates else None

        proc_pred: ProcessPrediction = self.process_predictor.predict(
            target,
            desired_product_form=form_canon,
            max_temp_C=eff_temp_ceiling_C,
            override_method_family=override_method_family,
            atmosphere_override=atmosphere_kind,
            pressure_override_mtorr=pressure_mtorr,
        )
        unclamped_T_C = (
            self.process_predictor.predict(
                target,
                desired_product_form=form_canon,
                max_temp_C=None,
                override_method_family=override_method_family,
                atmosphere_override=atmosphere_kind,
                pressure_override_mtorr=pressure_mtorr,
            ).primary_temperature_C
            if eff_temp_ceiling_C is not None
            else proc_pred.primary_temperature_C
        )

        # Equipment / method resolution with constraint propagation into Stage 1
        if override_method_family is not None:
            method = override_method_family
            stage1_routed_probs = dict(proc_pred.method_probabilities)
        else:
            if allowed_list is not None:
                allowed_in_domain = {m for m in allowed_list if m in SUPPORTED_IN_DOMAIN_METHODS}
                if not any(m in proc_pred.method_probabilities for m in allowed_in_domain):
                    return {
                        "target": target,
                        "status": "NO_COMPATIBLE_EQUIPMENT",
                        "artifact_classification": "physically_screened_synthesis_route_proposal",
                        "executable_protocol_verified": False,
                        "operating_domain": {"tier": "TIER_4_OUT_OF_DOMAIN", "abstained": True},
                        "stage1_process_prediction": proc_pred.to_dict(),
                        "accepted_route": None,
                        "conditional_route": None,
                        "best_route": None,
                        "raw_proposal_top1": None,
                        "candidate_routes": [],
                        "abstained": True,
                        "abstention_reasons": ["No supported in-domain equipment available."],
                    }
            method, stage1_routed_probs = _propagate_constraints_to_stage1(
                proc_pred=proc_pred,
                desired_form=form_canon,
                eff_temp_ceiling_C=eff_temp_ceiling_C,
                pressure_mtorr=pressure_mtorr,
                atmosphere_kind=atmosphere_kind,
                allowed_methods=allowed_list,
                available_precursors=avail_list,
            )
            if method != proc_pred.method_family:
                proc_pred = self.process_predictor.predict(
                    target,
                    desired_product_form=form_canon,
                    max_temp_C=eff_temp_ceiling_C,
                    override_method_family=method,
                    atmosphere_override=atmosphere_kind,
                    pressure_override_mtorr=pressure_mtorr,
                )

        p_eval = pressure_mtorr if pressure_mtorr is not None else proc_pred.growth_pressure_mtorr
        atm_eval = atmosphere_kind if atmosphere_kind is not None else proc_pred.atmosphere_kind

        # Stage 2 Constrained Beam Search (propagates exclusions, inventory, atm, T_ceiling, & cardinality normalization!)
        cands: list[ProcessPrecursorCandidate] = self.precursor_selector.predict_sets(
            target=target,
            method_family=method,
            T_C=proc_pred.primary_temperature_C,
            pressure_mtorr=p_eval,
            k=top_k_precursors,
            excluded_precursors=excl_list,
            available_precursors=avail_list,
            atmosphere_kind=atm_eval,
            max_temp_C=eff_temp_ceiling_C,
            length_normalize=length_normalize_neural,
        )

        # Stage 3: Independent Process-Specific Physical Verification & Constrained Scoring
        ranked: list[RankedProcessRoute] = []
        for cand in cands:
            rep: ProcessPhysicalRepresentation = build_process_physical_representation(
                target=target,
                precursors=list(cand.precursors),
                method_family=method,
                T_C=proc_pred.primary_temperature_C,
                duration_min=proc_pred.primary_duration_min,
                pressure_mtorr=p_eval,
                atmosphere_kind=atm_eval,
                stage1_pred=proc_pred,
                substrate_material=substrate_material,
                allow_conservation_recovery=allow_conservation_recovery,
                requested_T_C=unclamped_T_C,
                max_temp_C=max_temp_C,
                source_fluxes=source_fluxes,
                score_weights=score_weights,
                excluded_ald_dois=excluded_ald_dois,
                incorporation_efficiencies=incorporation_efficiencies,
                adsorption_controlled=adsorption_controlled,
            )
            combined = cand.log_prob + rep.physics_score
            t_out = None if rep.temperature_recommendation.get("abstained") else rep.T_C
            graph_dict = rep.process_graph.to_dict() if rep.process_graph is not None else None
            ranked.append(
                RankedProcessRoute(
                    target=target,
                    method_family=method,
                    raw_precursors=rep.raw_precursors,
                    precursors=rep.effective_precursors,
                    T_C=t_out,
                    duration_min=rep.duration_min,
                    pressure_mtorr=rep.pressure_mtorr,
                    atmosphere_kind=rep.atmosphere_kind,
                    containment_kind=rep.containment_kind,
                    steps=rep.steps,
                    neural_log_prob=cand.log_prob,
                    raw_neural_log_prob=cand.raw_log_prob,
                    n_precursor_components=cand.n_components or len(cand.precursors),
                    physics_score=rep.physics_score,
                    combined_score=combined,
                    accepted=rep.accepted,
                    conditionally_accepted=rep.conditionally_accepted,
                    conservation_status=rep.conservation_status,
                    growth_feasible=rep.growth_feasible,
                    conservation_recovered=rep.conservation_recovered,
                    rejection_reasons=rep.rejection_reasons,
                    physics_report=rep.to_physics_dict(),
                    artifact_classification="physically_screened_synthesis_route_proposal",
                    executable_protocol_verified=False,
                    process_graph=graph_dict,
                )
            )

        raw_proposal_top1 = ranked[0].to_dict() if ranked else None
        # Hard feasibility separation first, then calibrated objective S = log P_norm + sum_j w_j*phi_j
        ranked.sort(key=lambda r: (2 if r.accepted else (1 if r.conditionally_accepted else 0), r.combined_score), reverse=True)

        domain_spec = dict(METHOD_DOMAIN_SPEC.get(method, {"tier": "TIER_3_EXPLORATORY_ONLY"}))
        # Separate verified accepted routes, conditional routes (open-system PVD / ALD abstained T), and blocked routes
        accepted_routes = [r for r in ranked if r.accepted]
        conditional_routes = [r for r in ranked if r.conditionally_accepted]
        accepted_route = accepted_routes[0].to_dict() if accepted_routes else None
        conditional_route = conditional_routes[0].to_dict() if conditional_routes else None

        if domain_spec.get("tier") == "TIER_3_EXPLORATORY_ONLY" and (accepted_route is not None or conditional_route is not None):
            status = "EXPLORATORY_PROPOSAL_ONLY"
            best_route = accepted_route or conditional_route
        elif accepted_route is not None:
            status = "RECOMMENDED"
            best_route = accepted_route
        elif conditional_route is not None:
            status = "CONDITIONAL_RECOMMENDATION"
            best_route = conditional_route
        elif ranked and any(not r.growth_feasible for r in ranked):
            status = "GROWTH_INFEASIBLE"
            best_route = ranked[0].to_dict()
        else:
            status = "GUARD_BLOCKED_UNBALANCED"
            best_route = ranked[0].to_dict() if ranked else None

        abstained_fields: list[str] = []
        if best_route and best_route["physics_report"].get("temperature_recommendation", {}).get("abstained"):
            abstained_fields.append("primary_temperature_C")

        return {
            "target": target,
            "status": status,
            "artifact_classification": "physically_screened_synthesis_route_proposal",
            "executable_protocol_verified": False,
            "operating_domain": {
                **domain_spec,
                "method_family": method,
                "abstained_fields": abstained_fields,
            },
            "constraint_propagation": {
                "effective_temp_ceiling_C": eff_temp_ceiling_C,
                "stage1_routed_method": method,
                "stage1_neural_method": proc_pred.method_family,
                "stage1_routed_probabilities": {k: round(float(v), 4) for k, v in stage1_routed_probs.items()},
                "stage2_constrained_beam": True,
                "length_normalized_neural_score": length_normalize_neural,
            },
            "stage1_process_prediction": proc_pred.to_dict(),
            "raw_proposal_top1": raw_proposal_top1,
            "accepted_route": accepted_route,
            "conditional_route": conditional_route,
            "best_route": best_route,
            "candidate_routes": [r.to_dict() for r in ranked],
        }
