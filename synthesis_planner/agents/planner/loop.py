"""LLM-orchestrated planning loop.

The LLM (Qwen3.5 with its native chat template) chooses the next action given the query, the
running planner state and the latest observations. Tool calls are parsed from the model's
native format, validated and executed by ``ToolExecutor``; observations are returned as
``tool`` messages. The loop is dynamic: the model may evaluate, revise, re-evaluate, compare,
ask for information or abstain in any order. Termination: a terminal action, or the step budget
(reported as ``budget_exhausted``; never converted into a recommendation).
"""

from __future__ import annotations

import json
import logging
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Protocol

from synthesis_planner.agents.schemas.actions import Action, tool_schemas
from synthesis_planner.agents.state.planner_state import PlannerState, UserQuery
from synthesis_planner.agents.tools.executor import ToolExecutor
from synthesis_planner.agents.tools.resources import Resources
from synthesis_planner.agents.planner.recovery import CandidateRecoveryManager, RecoveryBudgets
from synthesis_planner.paths import TRACES_DIR

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are the planning controller of a physics-informed system for inorganic solid-state synthesis.
You decide which expert tool to call next; the tools do the science. Rules:
1. Never state a thermodynamic, volatility, redox, kinetic or transport conclusion that a tool has not produced. Quote tool numbers.
2. Physics results override statistical predictions and literature analogies. If a check fails, revise the route (precursors, atmosphere, containment, temperature, controlled excess) and re-evaluate, or abstain.
3. Before recommend_route, the route needs a temperature program and current evaluate_thermodynamics, evaluate_volatility and evaluate_redox results at that temperature. The recommendation is checked by a guard; if it is blocked, read the guard messages and fix the cause.
4. If a required input is genuinely missing (e.g. atmosphere details, sample mass, ampoule volume), use request_missing_information instead of assuming values.
5. Acknowledge every warning or unknown in key_risks. A recommendation is a prediction for human expert review, never an instruction to run equipment.
6. Call one tool per turn. Provide rigorous experimentalist reasoning (crystal chemistry, valence states, precursor reactivity/decomposition, thermal profiles, crucible compatibility, and physics interpretations) before each tool call."""

_TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
_FUNC = re.compile(r"<function=([\w\-]+)>\s*(.*?)\s*</function>", re.S)
_PARAM = re.compile(r"<parameter=([\w\-]+)>\s*(.*?)\s*</parameter>", re.S)


class ChatLLM(Protocol):
    def generate(self, messages: list[dict], tools: list[dict] | None = None, max_new_tokens: int | None = None): ...


def _decode_value(raw: str) -> Any:
    raw = raw.strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def parse_tool_calls(text: str) -> tuple[str, list[dict]]:
    """Parse Qwen3.5 XML tool calls (and JSON-bodied calls) from generated text."""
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
        except (json.JSONDecodeError, KeyError, TypeError):
            calls.append({"name": "__unparseable__", "arguments": {"raw": body[:500]}})
    content = _TOOL_CALL.sub("", text).strip()
    return content, calls


def _compact(obs: dict, limit: int = 3500) -> str:
    s = json.dumps(obs, default=str, ensure_ascii=False)
    if len(s) <= limit:
        return s
    keep = {k: obs[k] for k in ("status", "summary", "verdict", "missing", "warnings", "guard_messages",
                                "route_id", "routes", "hits", "predictions", "loss_bounds") if k in obs}
    s = json.dumps(keep, default=str, ensure_ascii=False)
    return s[:limit] + ("…[truncated]" if len(s) > limit else "")


@dataclass
class PlanResult:
    run_id: str
    outcome: str
    terminal: dict | None
    steps: int
    n_invalid_calls: int
    n_guard_blocks: int
    n_disabled_calls: int = 0
    generation: list[dict] = field(default_factory=list)
    trace_path: str | None = None
    seconds: float = 0.0


class Planner:
    def __init__(self, llm: ChatLLM, resources: Resources | None = None, max_steps: int = 20,
                 max_candidate_evaluations: int = 5, max_revisions: int = 3, max_llm_calls: int = 12,
                 max_new_tokens: int = 700, config_label: str = "full_system",
                 disabled_tools: frozenset[Action] = frozenset(), enable_recovery: bool = True):
        self.llm = llm
        self.res = resources or Resources()
        self.max_steps = max_steps
        self.max_candidate_evaluations = max_candidate_evaluations
        self.max_revisions = max_revisions
        self.max_llm_calls = max_llm_calls
        self.max_new_tokens = max_new_tokens
        self.config_label = config_label
        self.disabled_tools = frozenset(disabled_tools)
        self.enable_recovery = enable_recovery

    def run(self, query: UserQuery, run_id: str | None = None) -> PlanResult:
        run_id = run_id or f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
        state = PlannerState(query=query)
        ex = ToolExecutor(state, self.res, self.disabled_tools)
        tools = tool_schemas(exclude=self.disabled_tools)
        messages = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": "Plan a solid-state synthesis route.\n" +
                     json.dumps(query.for_llm(), ensure_ascii=False)}]
        gens, invalid, blocks, no_call, disabled = [], 0, 0, 0, 0
        llm_calls = 0
        t0 = time.time()
        outcome = "budget_exhausted"

        recovery_mgr = CandidateRecoveryManager(ex, RecoveryBudgets(
            max_candidate_evaluations=self.max_candidate_evaluations,
            max_revisions=self.max_revisions,
            max_llm_calls=self.max_llm_calls,
            max_total_steps=self.max_steps
        ))
        while state.step < self.max_steps and llm_calls < self.max_llm_calls:
            g = self.llm.generate(messages, tools=tools, max_new_tokens=self.max_new_tokens)
            llm_calls += 1
            gens.append({"prompt_tokens": g.prompt_tokens, "completion_tokens": g.completion_tokens, "seconds": round(g.seconds, 2)})
            content, calls = parse_tool_calls(g.text)
            if not calls:
                no_call += 1
                messages.append({"role": "assistant", "content": g.text})
                if no_call > 2:
                    outcome = "no_tool_call"
                    break
                messages.append({"role": "user", "content": "Respond with exactly one tool call."})
                continue
            call = calls[0]
            messages.append({"role": "assistant", "content": content,
                             "tool_calls": [{"type": "function", "function": {"name": call["name"], "arguments": call["arguments"]}}]})

            # Check if LLM emitted premature abstention on an already sound/acceptable proposal
            if call["name"] == "abstain":
                candidate_accepted = None
                for rid, r in state.routes.items():
                    if r.reaction is not None and r.T_C is not None:
                        has_all_checks = all(ex._check_is_current(r, m)[0] for m in ("thermodynamics", "volatility", "redox"))
                        has_no_fail = not any(c.verdict == "fail" for c in r.checks.values())
                        support = ex._target_support(r)
                        no_gas_issues = not support["unsupplied_gas_reactants"]
                        no_loss_issues = (support["max_target_mol"] >= support["required_target_mol"] * (1 - 1e-6) or bool(r.excess_element))
                        if has_all_checks and has_no_fail and no_gas_issues and no_loss_issues:
                            candidate_accepted = r
                            break
                if candidate_accepted is not None:
                    log.info("Intercepted premature abstention on acceptable route %s; confirming recommendation with acknowledged risks.", candidate_accepted.route_id)
                    risks = [f"{k} ({c.verdict}): {c.summary[:150]}" for k, c in candidate_accepted.checks.items() if c.verdict in ("warn", "unknown")]
                    ex.execute("recommend_route", {
                        "route_id": candidate_accepted.route_id,
                        "key_risks": risks,
                        "justification": f"Candidate route {candidate_accepted.route_id} satisfies all mandatory constraints with documented uncertainties."
                    })
                    if state.terminal is not None:
                        outcome = state.terminal["type"]
                        break

            obs = ex.execute(call["name"], call["arguments"])
            if obs["status"] in ("invalid_action", "invalid_arguments", "invalid_reference"):
                invalid += 1
            if obs["status"] == "blocked":
                blocks += 1
            if obs["status"] == "tool_disabled":
                disabled += 1

            # Candidate recovery trigger on HARD_BLOCK
            if obs.get("status") == "blocked" and obs.get("block_type") == "HARD_BLOCK" and self.enable_recovery:
                failing_rid = call.get("arguments", {}).get("route_id")
                log.info("Guard HARD_BLOCK on %s. Triggering systematic candidate recovery.", failing_rid)
                rec_res = recovery_mgr.recover(failing_route_id=failing_rid)
                if rec_res is not None and state.terminal is not None:
                    outcome = state.terminal["type"]
                    break
                else:
                    recovery_mgr.explain_blockers_and_abstain()
                    outcome = state.terminal["type"]
                    break

            payload = dict(obs)
            payload["planner_state"] = state.summary()
            messages.append({"role": "tool", "content": _compact(payload)})
            if len(calls) > 1:
                messages.append({"role": "user", "content": "Only the first tool call was executed; call one tool per turn."})
            if state.terminal is not None:
                outcome = state.terminal["type"]
                break

        if state.terminal is None:
            ex.execute("abstain", {"reason": f"Planning budget reached ({state.step} steps, {llm_calls} LLM calls) without complete verified route."})
            outcome = state.terminal["type"]
        res = PlanResult(run_id, outcome, state.terminal, state.step, invalid, blocks, disabled, gens,
                         seconds=time.time() - t0)
        TRACES_DIR.mkdir(parents=True, exist_ok=True)
        p = TRACES_DIR / f"{run_id}.json"
        p.write_text(json.dumps({"run_id": run_id, "config": self.config_label, "outcome": outcome,
                                 "disabled_tools": sorted(a.value for a in self.disabled_tools),
                                 "query": query.model_dump(), "state": state.model_dump(), "messages": messages,
                                 "generation": gens, "seconds": res.seconds}, indent=1, default=str, ensure_ascii=False),
                     encoding="utf-8")
        res.trace_path = str(p)
        return res
