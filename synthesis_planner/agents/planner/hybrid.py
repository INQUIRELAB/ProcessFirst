"""Conditional Hybrid Synthesis Planner (Configurations E, F, G).

Implements the fast-first execution policy:
- Configuration E (Static Baseline):
    Precursor expert generates top-K; highest-ranked candidate (R1) is evaluated
    with the physical guard once. If acceptable -> recommend; if blocked -> guard_blocked.
- Configuration F (Deterministic Recovery):
    Configuration E + bounded deterministic evaluation of remaining ranked candidates (R2..R_K)
    via CandidateRecoveryManager upon encountering a HARD_BLOCK. Zero LLM calls.
- Configuration G (Hybrid Recovery):
    Configuration F + one optional bounded LLM-assisted recovery attempt if and only if
    all deterministic candidates fail mandatory constraints.

Guarantees:
- Identical expert weights, initial candidate rankings, and physical tools across all configurations.
- Full preservation of scientific uncertainty (missing finite-T Gibbs energy is UNKNOWN, not FAIL).
- Zero tolerance for mandatory physical constraint violations (element balance, unsupplied gas consumption,
  guaranteed vapor losses exceeding stoichiometry).
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any

from synthesis_planner.agents.schemas.actions import Action
from synthesis_planner.agents.state.physical_state import Atmosphere, Containment
from synthesis_planner.agents.state.planner_state import PlannerState, Route, UserQuery
from synthesis_planner.agents.tools.executor import ToolExecutor
from synthesis_planner.agents.tools.resources import Resources
from synthesis_planner.agents.planner.recovery import (
    CandidateRecoveryManager,
    RecoveryBudgets,
    canonical_precursor_key,
    prescreen_route,
)
from synthesis_planner.evaluation.e2e_benchmark import BenchQuery, audit_route, literature_agreement

log = logging.getLogger(__name__)


@dataclass
class HybridPlanResult:
    """Strongly-typed evaluation record for a hybrid synthesis planning query."""
    qid: str
    target: str
    family: str
    config: str  # "E", "F", or "G"
    outcome: str  # "recommendation", "guard_blocked", "abstain"
    precursors: list[str]
    T_C: float | None
    duration_h: float | None
    justification: str
    first_pass_success: bool
    deterministic_recovery_success: bool
    llm_recovery_success: bool
    recovery_mode: str  # "none", "deterministic", "llm_assisted", "failed"
    evaluated_candidates_count: int
    llm_calls_count: int
    prompt_tokens: int
    completion_tokens: int
    total_seconds: float
    breakdown_seconds: dict[str, float] = field(default_factory=dict)
    failing_constraints: list[str] = field(default_factory=list)
    hard_blocked_routes: dict[str, list[str]] = field(default_factory=dict)
    audit: dict[str, Any] = field(default_factory=dict)
    literature: dict[str, Any] = field(default_factory=dict)
    uncertainties: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "qid": self.qid,
            "target": self.target,
            "family": self.family,
            "config": self.config,
            "outcome": self.outcome,
            "precursors": self.precursors,
            "T_C": self.T_C,
            "duration_h": self.duration_h,
            "justification": self.justification,
            "first_pass_success": self.first_pass_success,
            "deterministic_recovery_success": self.deterministic_recovery_success,
            "llm_recovery_success": self.llm_recovery_success,
            "recovery_mode": self.recovery_mode,
            "evaluated_candidates_count": self.evaluated_candidates_count,
            "llm_calls_count": self.llm_calls_count,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_seconds": round(self.total_seconds, 4),
            "breakdown_seconds": {k: round(v, 4) for k, v in self.breakdown_seconds.items()},
            "failing_constraints": self.failing_constraints,
            "hard_blocked_routes": self.hard_blocked_routes,
            "audit": self.audit,
            "literature": self.literature,
            "uncertainties": self.uncertainties,
        }


def _extract_json_block(text: str) -> dict | None:
    for m in re.finditer(r"\{.*?\}", text, re.S):
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict) and ("decision" in obj or "precursors" in obj):
                return obj
        except json.JSONDecodeError:
            continue
    return None


class HybridSynthesisPlanner:
    """Fast-first conditional hybrid synthesis planner."""

    def __init__(
        self,
        resources: Resources | None = None,
        llm: Any | None = None,
        k_candidates: int = 5,
    ):
        self.resources = resources or Resources()
        self.llm = llm
        self.k_candidates = k_candidates

    def plan_config_e(self, query: UserQuery, bq: BenchQuery | None = None) -> HybridPlanResult:
        """Configuration E: Static Baseline (Precursor Expert + One-Pass Physical Guard)."""
        return self._execute_plan(query, bq, allow_deterministic_recovery=False, allow_llm_recovery=False, config_label="E")

    def plan_config_f(self, query: UserQuery, bq: BenchQuery | None = None) -> HybridPlanResult:
        """Configuration F: Deterministic Recovery (Configuration E + Deterministic Top-K Evaluation)."""
        return self._execute_plan(query, bq, allow_deterministic_recovery=True, allow_llm_recovery=False, config_label="F")

    def plan_config_g(self, query: UserQuery, bq: BenchQuery | None = None) -> HybridPlanResult:
        """Configuration G: Hybrid Recovery (Configuration F + 1 Bounded LLM Recovery Attempt on Failure)."""
        return self._execute_plan(query, bq, allow_deterministic_recovery=True, allow_llm_recovery=True, config_label="G")

    def plan(self, query: UserQuery, config: str = "G", bq: BenchQuery | None = None) -> HybridPlanResult:
        cfg = config.upper()
        if cfg == "E":
            return self.plan_config_e(query, bq)
        elif cfg == "F":
            return self.plan_config_f(query, bq)
        elif cfg == "G":
            return self.plan_config_g(query, bq)
        else:
            raise ValueError(f"Unknown configuration '{config}'. Choose from 'E', 'F', 'G'.")

    def _execute_plan(
        self,
        query: UserQuery,
        bq: BenchQuery | None,
        allow_deterministic_recovery: bool,
        allow_llm_recovery: bool,
        config_label: str,
    ) -> HybridPlanResult:
        t_start = time.perf_counter()
        breakdown: dict[str, float] = {}

        qid = bq.qid if bq else "query"
        family = bq.family if bq else "unknown"

        state = PlannerState(query=query)
        ex = ToolExecutor(state, self.resources)
        rec_mgr = CandidateRecoveryManager(ex, RecoveryBudgets(max_candidate_evaluations=self.k_candidates))

        prompt_tokens = 0
        completion_tokens = 0
        llm_calls_count = 0

        # Step 1: Precursor Expert Generation
        t0 = time.perf_counter()
        gen_obs = ex.execute("generate_precursors", {"target": query.target, "k": self.k_candidates})
        breakdown["precursor_generation"] = time.perf_counter() - t0

        r1 = state.routes.get("R1")
        if r1 is None:
            # Precursor expert could not generate any candidates
            t0 = time.perf_counter()
            ex.execute("abstain", {"reason": f"Precursor expert could not generate candidates for {query.target}."})
            breakdown["final_resolution"] = time.perf_counter() - t0
            tot_sec = time.perf_counter() - t_start
            return HybridPlanResult(
                qid=qid, target=query.target, family=family, config=config_label, outcome="abstain",
                precursors=[], T_C=None, duration_h=None, justification="No candidates generated",
                first_pass_success=False, deterministic_recovery_success=False, llm_recovery_success=False,
                recovery_mode="none", evaluated_candidates_count=0, llm_calls_count=0,
                prompt_tokens=0, completion_tokens=0, total_seconds=tot_sec, breakdown_seconds=breakdown,
            )

        # Step 2: Physical Guard Evaluation on Highest-Ranked Candidate (R1)
        t0 = time.perf_counter()
        ex.execute("predict_process_conditions", {"route_id": "R1"})
        T1 = r1.T_C or 900.0
        h1 = r1.state.thermal_history[-1].duration_h if r1.state.thermal_history else 10.0

        ex.execute("evaluate_thermodynamics", {"route_id": "R1", "temperatures_C": [T1]})
        ex.execute("evaluate_volatility", {"route_id": "R1", "T_C": T1, "duration_h": h1})
        ex.execute("evaluate_redox", {"route_id": "R1", "T_C": T1})

        key_risks1 = [
            f"{k} ({c.verdict}): {c.summary[:150]}"
            for k, c in r1.checks.items()
            if c.verdict in ("warn", "unknown")
        ]
        rec1 = ex.execute("recommend_route", {
            "route_id": "R1",
            "key_risks": key_risks1,
            "justification": f"First-pass evaluation of highest-ranked candidate R1 ({'+'.join(r1.precursors)}).",
        })
        breakdown["first_pass_guard"] = time.perf_counter() - t0

        first_pass_success = rec1.get("status") in ("ok", "terminal") and state.terminal is not None
        deterministic_recovery_success = False
        llm_recovery_success = False
        recovery_mode = "none"

        # Step 3: Fast-First Exit if R1 is acceptable
        if first_pass_success:
            # Pass on first try!
            pass
        else:
            # R1 was hard-blocked or rejected
            if not allow_deterministic_recovery:
                # Configuration E stops here
                recovery_mode = "none"
            else:
                # Step 4: Deterministic Recovery (Configuration F & G)
                t0 = time.perf_counter()
                failing_rid = "R1"
                rec_obs = rec_mgr.recover(failing_route_id=failing_rid)
                breakdown["deterministic_recovery"] = time.perf_counter() - t0

                if rec_obs is not None and state.terminal is not None:
                    deterministic_recovery_success = True
                    recovery_mode = "deterministic"
                else:
                    # Deterministic recovery exhausted without compliant candidate
                    if not allow_llm_recovery or self.llm is None:
                        t0 = time.perf_counter()
                        rec_mgr.explain_blockers_and_abstain()
                        breakdown["abstention"] = time.perf_counter() - t0
                        recovery_mode = "failed"
                    else:
                        # Step 5: Optional Single Bounded LLM-Assisted Recovery Attempt (Configuration G)
                        t0 = time.perf_counter()
                        llm_res = self._attempt_llm_recovery(query, state, ex, rec_mgr)
                        t_llm = time.perf_counter() - t0
                        breakdown["llm_recovery"] = t_llm

                        prompt_tokens += llm_res.get("prompt_tokens", 0)
                        completion_tokens += llm_res.get("completion_tokens", 0)
                        llm_calls_count += llm_res.get("llm_calls", 0)

                        if llm_res.get("success"):
                            llm_recovery_success = True
                            recovery_mode = "llm_assisted"
                        else:
                            recovery_mode = "failed"

        tot_sec = time.perf_counter() - t_start

        # Assemble final output
        term = state.terminal or {}
        outcome = term.get("type", "guard_blocked" if not first_pass_success else "recommendation")
        if outcome == "guard_blocked" and not first_pass_success and not allow_deterministic_recovery:
            outcome = "guard_blocked"

        final_precs = term.get("precursors", []) if outcome == "recommendation" else (r1.precursors if outcome == "guard_blocked" else [])
        final_T = None
        final_h = None
        if outcome == "recommendation":
            prog = term.get("thermal_program", [])
            if prog:
                final_T = prog[-1].get("T_C")
                final_h = prog[-1].get("duration_h")
        elif outcome == "guard_blocked":
            final_T = T1
            final_h = h1

        justification = term.get("justification", term.get("reason", ""))

        # Independent audit and literature agreement
        audit_res: dict[str, Any] = {}
        lit_res: dict[str, Any] = {}
        if bq is not None and outcome in ("recommendation", "guard_blocked"):
            t0 = time.perf_counter()
            audit_res = audit_route(bq, final_precs, final_T or 900.0, final_h or 10.0, self.resources)
            lit_res = literature_agreement(bq, final_precs, final_T or 900.0)
            breakdown["independent_audit"] = time.perf_counter() - t0

        # Preserve uncertainties
        uncertainties = {}
        recommended_route = state.route(term.get("route_id")) if term.get("route_id") else None
        if recommended_route:
            uncertainties = {
                k: {"verdict": c.verdict, "summary": c.summary}
                for k, c in recommended_route.checks.items()
                if c.verdict in ("warn", "unknown")
            }
            for k, v in recommended_route.state.uncertainties.items():
                uncertainties[k] = v

        return HybridPlanResult(
            qid=qid,
            target=query.target,
            family=family,
            config=config_label,
            outcome=outcome,
            precursors=final_precs,
            T_C=final_T,
            duration_h=final_h,
            justification=justification,
            first_pass_success=first_pass_success,
            deterministic_recovery_success=deterministic_recovery_success,
            llm_recovery_success=llm_recovery_success,
            recovery_mode=recovery_mode,
            evaluated_candidates_count=state.candidate_evaluations_count,
            llm_calls_count=llm_calls_count,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_seconds=tot_sec,
            breakdown_seconds=breakdown,
            failing_constraints=rec1.get("failing_constraints", []),
            hard_blocked_routes=dict(state.hard_blocked_routes),
            audit=audit_res,
            literature=lit_res,
            uncertainties=uncertainties,
        )

    def _attempt_llm_recovery(
        self,
        query: UserQuery,
        state: PlannerState,
        ex: ToolExecutor,
        rec_mgr: CandidateRecoveryManager,
    ) -> dict[str, Any]:
        """Perform a single bounded LLM-assisted recovery attempt following deterministic exhaustion."""
        log.info("Executing bounded LLM-assisted recovery attempt for target %s", query.target)

        failing_summaries = []
        for rid, reasons in state.hard_blocked_routes.items():
            precs = state.routes[rid].precursors if rid in state.routes else []
            failing_summaries.append(f"- Candidate {rid} ({' + '.join(precs)}): {'; '.join(reasons)}")
        failing_context = "\n".join(failing_summaries[:5])

        prompt = (
            f"Target material: {query.target}\n"
            f"Permitted atmosphere: {query.atmosphere.kind} (pO2_bar={query.atmosphere.pO2_bar})\n"
            f"Containment: {query.containment.kind}\n"
            f"Sample mass: {query.sample_mass_g} g\n\n"
            f"The following precursor candidates were evaluated and rejected by physical constraints:\n"
            f"{failing_context}\n\n"
            f"As an expert inorganic solid-state chemist, propose an alternative combination of 2 to 5 solid "
            f"precursor reagents that can synthesize {query.target} with strict element conservation, without "
            f"requiring unsupplied reactive gases or suffering stoichiometric inventory loss. "
            f"If no sound solid-state route is possible under these constraints, decide to abstain.\n\n"
            f'Respond with ONLY one JSON object:\n'
            f'{{"decision": "recommend" or "abstain", "precursors": ["formula1", "formula2", ...], '
            f'"T_C": heating_temperature_C, "duration_h": dwell_hours, "justification": "short scientific reasoning"}}'
        )

        messages = [
            {
                "role": "system",
                "content": (
                    "You are an expert inorganic solid-state chemist. Propose an elementally balanced, "
                    "physically sound precursor route, or abstain if constraints make solid-state synthesis impossible."
                ),
            },
            {"role": "user", "content": prompt},
        ]

        try:
            g = self.llm.generate(messages, max_new_tokens=512)
            parsed = _extract_json_block(g.text)
        except Exception as e:
            log.error("LLM generation failed during recovery: %s", e)
            rec_mgr.explain_blockers_and_abstain()
            return {"success": False, "prompt_tokens": 0, "completion_tokens": 0, "llm_calls": 1}

        pt = getattr(g, "prompt_tokens", 0)
        ct = getattr(g, "completion_tokens", 0)

        if not parsed or parsed.get("decision") != "recommend":
            log.info("LLM elected to abstain or provided invalid output: %s", parsed)
            rec_mgr.explain_blockers_and_abstain()
            return {"success": False, "prompt_tokens": pt, "completion_tokens": ct, "llm_calls": 1}

        llm_precs = [str(p).strip() for p in parsed.get("precursors", [])]
        if not llm_precs or len(llm_precs) < 2:
            rec_mgr.explain_blockers_and_abstain()
            return {"success": False, "prompt_tokens": pt, "completion_tokens": ct, "llm_calls": 1}

        # Check deduplication against already hard-blocked candidates
        llm_key = canonical_precursor_key(llm_precs)
        existing_blocked_keys = {
            canonical_precursor_key(r.precursors)
            for r in state.routes.values()
            if r.route_id in state.hard_blocked_routes
        }
        if llm_key in existing_blocked_keys:
            log.info("LLM proposed precursor set %s was already evaluated and hard-blocked.", llm_precs)
            rec_mgr.explain_blockers_and_abstain()
            return {"success": False, "prompt_tokens": pt, "completion_tokens": ct, "llm_calls": 1}

        # Ingest route into executor
        route, why = ex._make_route(llm_precs, origin="llm_recovery")
        if route is None:
            log.info("LLM proposed precursors %s could not balance target %s: %s", llm_precs, query.target, why)
            rec_mgr.explain_blockers_and_abstain()
            return {"success": False, "prompt_tokens": pt, "completion_tokens": ct, "llm_calls": 1}

        # Prescreen against atmosphere and stoichiometry
        ok, prescreen_reason = prescreen_route(route, ex)
        if not ok:
            log.info("LLM proposed route %s rejected at prescreen: %s", route.route_id, prescreen_reason)
            state.hard_blocked_routes[route.route_id] = [prescreen_reason]
            rec_mgr.explain_blockers_and_abstain()
            return {"success": False, "prompt_tokens": pt, "completion_tokens": ct, "llm_calls": 1}

        # Execute full physical guard suite
        llm_T = parsed.get("T_C")
        llm_h = parsed.get("duration_h")

        # 1. Predict process conditions first
        ex.execute("predict_process_conditions", {"route_id": route.route_id})

        # If LLM proposed explicit temperature, update thermal step
        if llm_T is not None and isinstance(llm_T, (int, float)) and 300 <= llm_T <= 2000:
            if route.state.thermal_history:
                route.state.thermal_history[-1].T_C = float(llm_T)
        T = route.T_C or 900.0

        if llm_h is not None and isinstance(llm_h, (int, float)) and 0.5 <= llm_h <= 200:
            if route.state.thermal_history:
                route.state.thermal_history[-1].duration_h = float(llm_h)
        h = route.state.thermal_history[-1].duration_h if route.state.thermal_history else 10.0

        ex.execute("evaluate_thermodynamics", {"route_id": route.route_id, "temperatures_C": [T]})
        ex.execute("evaluate_volatility", {"route_id": route.route_id, "T_C": T, "duration_h": h})
        ex.execute("evaluate_redox", {"route_id": route.route_id, "T_C": T})

        key_risks = [
            f"{k} ({c.verdict}): {c.summary[:150]}"
            for k, c in route.checks.items()
            if c.verdict in ("warn", "unknown")
        ]
        rec_obs = ex.execute("recommend_route", {
            "route_id": route.route_id,
            "key_risks": key_risks,
            "justification": f"LLM-assisted recovery proposal {route.route_id} ({'+'.join(route.precursors)}) successfully validated by full physical guard.",
        })

        if rec_obs.get("status") in ("ok", "terminal") and state.terminal is not None:
            state.terminal["recovered_via_llm"] = True
            log.info("LLM proposed route %s passed all mandatory checks and was recommended!", route.route_id)
            return {"success": True, "prompt_tokens": pt, "completion_tokens": ct, "llm_calls": 1}
        else:
            rec_mgr.explain_blockers_and_abstain()
            return {"success": False, "prompt_tokens": pt, "completion_tokens": ct, "llm_calls": 1}
