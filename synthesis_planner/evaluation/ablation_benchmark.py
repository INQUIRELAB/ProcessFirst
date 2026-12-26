"""Controlled 4-Arm Ablation Benchmark for the Autonomous Synthesis Planner.

Ablation Arms:
  Arm A — Fine-tuned LLM only (parametric knowledge; no tools)
  Arm B — LLM + precursor expert (ML precursor ranking; no physics feedback)
  Arm C — LLM + physics checks (thermo, volatility, redox, balance; no precursor expert)
  Arm D — Complete autonomous planner (precursor expert + physics tools + iterative loop)

Evaluator:
  Independent post-hoc physical audit and literature ground-truth comparison
  applied identically to raw proposed routes across all four arms.
"""

from __future__ import annotations

import ast
import json
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from synthesis_planner.agents.planner.loop import Planner, parse_tool_calls
from synthesis_planner.agents.schemas.actions import Action
from synthesis_planner.agents.state.physical_state import Atmosphere, Containment
from synthesis_planner.agents.state.planner_state import UserQuery, PlannerState
from synthesis_planner.agents.tools.executor import ToolExecutor, MANDATORY_CHECKS
from synthesis_planner.agents.tools.resources import Resources
from synthesis_planner.chem.formula import try_parse, parse_formula
from synthesis_planner.evaluation.e2e_benchmark import BenchQuery, audit_route, literature_agreement
from synthesis_planner.models.llm.backend import LLMConfig, TransformersLLM
from synthesis_planner.paths import REPORTS_DIR, TRACES_DIR

log = logging.getLogger("ablation_benchmark")
OUT_DIR = REPORTS_DIR / "benchmark"
FROZEN_SET_PATH = OUT_DIR / "ablation_frozen_eval_set_n30.json"

JSON_SYSTEM = (
    "You are an expert in inorganic solid-state synthesis. Propose a route for the requested target "
    "under the user's constraints, or abstain if you cannot propose a sound route."
)
JSON_INSTRUCTION = (
    'Respond with only one JSON object: {"decision": "recommend" or "abstain", '
    '"precursors": [chemical formulas], "T_C": maximum heating temperature in °C, '
    '"duration_h": dwell time in hours, "justification": short text}.'
)


def _parse_json(text: str) -> dict | None:
    for m in re.finditer(r"\{.*\}", text, re.S):
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict) and "decision" in obj:
                return obj
        except json.JSONDecodeError:
            continue
    return None


def load_frozen_queries() -> list[BenchQuery]:
    if not FROZEN_SET_PATH.exists():
        raise FileNotFoundError(f"Frozen eval set not found at {FROZEN_SET_PATH}")
    raw_data = json.loads(FROZEN_SET_PATH.read_text(encoding="utf-8"))
    queries = []
    for item in raw_data:
        target = item["target"]
        family = item["family"]
        doi = item["doi"]
        precs = item["truth_precursors"]
        truth_T = item["truth_T_C"]

        if family in ("sulfide", "selenide_telluride") or any(e in target for e in ["S", "Se", "Te"]):
            atm = Atmosphere(kind="vacuum", pO2_bar=1e-12)
            cont = Containment(kind="sealed_ampoule", ampoule_volume_cm3=10.0)
            mass = 1.0
        elif family == "oxide":
            atm = Atmosphere(kind="air")
            cont = Containment(kind="open_flow", flow_sccm=100.0)
            mass = 2.0
        else: # other: intermetallics, pnictides, alloys
            atm = Atmosphere(kind="inert")
            cont = Containment(kind="sealed_ampoule", ampoule_volume_cm3=10.0)
            mass = 1.0

        query = UserQuery(
            target=target,
            atmosphere=atm,
            containment=cont,
            sample_mass_g=mass,
            evaluation_exclude_dois=[doi] if doi else []
        )
        bq = BenchQuery(
            qid=item["qid"],
            target=target,
            family=family,
            query=query,
            truth_sets=[precs],
            truth_T_C=truth_T,
            novel_target=True,
            test_dois=[doi] if doi else []
        )
        queries.append(bq)
    return queries


# ----------------------------------------------------------------------------- Arm Runners

def run_arm_a(llm: TransformersLLM, bq: BenchQuery, res: Resources) -> dict:
    """Arm A: Fine-tuned LLM only (parametric knowledge, no tools)."""
    user_msg = (
        "Plan a solid-state synthesis route.\n"
        + json.dumps(bq.query.for_llm(), ensure_ascii=False)
        + "\n"
        + JSON_INSTRUCTION
    )
    t0 = time.time()
    gen = llm.generate([{"role": "system", "content": JSON_SYSTEM}, {"role": "user", "content": user_msg}],
                       max_new_tokens=400)
    elapsed = time.time() - t0
    ans = _parse_json(gen.text)

    row = {
        "arm": "Arm_A_LLM_only",
        "seconds": elapsed,
        "prompt_tokens": gen.prompt_tokens,
        "completion_tokens": gen.completion_tokens,
        "raw_text": gen.text[:1000],
    }

    if ans is None or ans.get("decision") not in ("recommend", "abstain"):
        return row | {"outcome": "unparseable", "precursors": [], "T_C": None, "duration_h": None, "justification": gen.text[:200]}

    if ans["decision"] == "abstain":
        return row | {"outcome": "abstain", "precursors": [], "T_C": None, "duration_h": None, "justification": ans.get("justification", "")}

    precs = [str(p) for p in ans.get("precursors", [])]
    T = float(ans["T_C"]) if isinstance(ans.get("T_C"), (int, float)) else None
    h = float(ans["duration_h"]) if isinstance(ans.get("duration_h"), (int, float)) else None

    audit = audit_route(bq, precs, T, h, res)
    lit = literature_agreement(bq, precs, T)

    return row | {
        "outcome": "recommendation",
        "precursors": precs,
        "T_C": T,
        "duration_h": h,
        "justification": ans.get("justification", ""),
        "audit": audit,
        "literature": lit,
    }


def run_arm_b(llm: TransformersLLM, bq: BenchQuery, res: Resources) -> dict:
    """Arm B: LLM + Precursor Expert (expert candidate ranking; no physics feedback)."""
    t0 = time.time()
    # 1. Query precursor expert
    pm = res.precursor_model
    pred = pm.predict(bq.target, k=6)
    cand_lines = []
    for i, c in enumerate(pred.candidates[:5], 1):
        cand_lines.append(f"Candidate {i}: {list(c.precursors)} (model preference score: {c.score:.2f})")
    cand_text = "\n".join(cand_lines) if cand_lines else "No candidates generated by precursor model."

    user_msg = (
        "Plan a solid-state synthesis route.\n"
        + json.dumps(bq.query.for_llm(), ensure_ascii=False)
        + "\n\nPrecursor Expert Suggestions:\n"
        + cand_text
        + "\n\nBased on these suggestions, choose the best precursor set (or propose a valid alternative) and determine the temperature and duration.\n"
        + JSON_INSTRUCTION
    )
    gen = llm.generate([{"role": "system", "content": JSON_SYSTEM}, {"role": "user", "content": user_msg}],
                       max_new_tokens=400)
    elapsed = time.time() - t0
    ans = _parse_json(gen.text)

    row = {
        "arm": "Arm_B_LLM_plus_precursor_expert",
        "seconds": elapsed,
        "prompt_tokens": gen.prompt_tokens,
        "completion_tokens": gen.completion_tokens,
        "raw_text": gen.text[:1000],
        "expert_candidates": [list(c.precursors) for c in pred.candidates[:5]],
    }

    if ans is None or ans.get("decision") not in ("recommend", "abstain"):
        return row | {"outcome": "unparseable", "precursors": [], "T_C": None, "duration_h": None, "justification": gen.text[:200]}

    if ans["decision"] == "abstain":
        return row | {"outcome": "abstain", "precursors": [], "T_C": None, "duration_h": None, "justification": ans.get("justification", "")}

    precs = [str(p) for p in ans.get("precursors", [])]
    T = float(ans["T_C"]) if isinstance(ans.get("T_C"), (int, float)) else None
    h = float(ans["duration_h"]) if isinstance(ans.get("duration_h"), (int, float)) else None

    audit = audit_route(bq, precs, T, h, res)
    lit = literature_agreement(bq, precs, T)

    return row | {
        "outcome": "recommendation",
        "precursors": precs,
        "T_C": T,
        "duration_h": h,
        "justification": ans.get("justification", ""),
        "audit": audit,
        "literature": lit,
    }


def run_arm_c(llm: TransformersLLM, bq: BenchQuery, res: Resources) -> dict:
    """Arm C: LLM + Physics Checks (reaction balance, thermo, volatility, redox; no precursor expert)."""
    t0 = time.time()
    # Step 1: Initial route proposal from LLM parametric knowledge
    user_msg1 = (
        "Plan a solid-state synthesis route.\n"
        + json.dumps(bq.query.for_llm(), ensure_ascii=False)
        + "\nPropose initial precursor set and temperature program.\n"
        + JSON_INSTRUCTION
    )
    gen1 = llm.generate([{"role": "system", "content": JSON_SYSTEM}, {"role": "user", "content": user_msg1}],
                        max_new_tokens=400)
    ans1 = _parse_json(gen1.text)
    tokens_prompt = gen1.prompt_tokens
    tokens_comp = gen1.completion_tokens

    if ans1 is None or ans1.get("decision") == "abstain":
        elapsed = time.time() - t0
        return {
            "arm": "Arm_C_LLM_plus_physics_checks",
            "seconds": elapsed,
            "prompt_tokens": tokens_prompt,
            "completion_tokens": tokens_comp,
            "outcome": "abstain" if ans1 else "unparseable",
            "precursors": [],
            "T_C": None,
            "duration_h": None,
            "justification": (ans1 or {}).get("justification", gen1.text[:200]),
        }

    init_precs = [str(p) for p in ans1.get("precursors", [])]
    init_T = float(ans1["T_C"]) if isinstance(ans1.get("T_C"), (int, float)) else 800.0
    init_h = float(ans1["duration_h"]) if isinstance(ans1.get("duration_h"), (int, float)) else 10.0

    # Step 2: Run physics checks on initial proposal
    st = PlannerState(query=bq.query)
    ex = ToolExecutor(st, res)
    route, balance_err = ex.create_route(init_precs, origin="llm_initial")
    physics_obs = {}

    if route is None:
        physics_obs["balance"] = f"Element balance failed: {balance_err}"
    else:
        physics_obs["balance"] = f"Balanced reaction: {route.reaction}"
        # Set thermal conditions
        ex.execute("revise_hypothesis", {"route_id": route.route_id, "reason": "set thermal program",
                                         "new_T_C": init_T, "new_duration_h": init_h})
        # Evaluate thermo
        t_res = ex.execute("evaluate_thermodynamics", {"route_id": route.route_id, "temperatures_C": [init_T]})
        physics_obs["thermodynamics"] = t_res.get("summary", t_res.get("status"))
        # Evaluate volatility
        v_res = ex.execute("evaluate_volatility", {"route_id": route.route_id, "T_C": init_T, "duration_h": init_h})
        physics_obs["volatility"] = v_res.get("summary", v_res.get("status"))
        # Evaluate redox
        r_res = ex.execute("evaluate_redox", {"route_id": route.route_id, "T_C": init_T})
        physics_obs["redox"] = r_res.get("summary", r_res.get("status"))

    # Step 3: Deliberate with physics feedback
    user_msg2 = (
        f"Initial proposal: precursors={init_precs}, T={init_T}°C, dwell={init_h}h.\n"
        f"Physics tool feedback observations:\n"
        + "\n".join(f"- {k}: {v}" for k, v in physics_obs.items())
        + "\n\nReview the physics feedback. If any check failed or indicated severe volatility/redox/balance problems, "
        "revise the precursors, temperature, or excess, or abstain. If sound, confirm the route.\n"
        + JSON_INSTRUCTION
    )
    gen2 = llm.generate([
        {"role": "system", "content": JSON_SYSTEM},
        {"role": "user", "content": user_msg1},
        {"role": "assistant", "content": gen1.text},
        {"role": "user", "content": user_msg2}
    ], max_new_tokens=400)
    elapsed = time.time() - t0

    tokens_prompt += gen2.prompt_tokens
    tokens_comp += gen2.completion_tokens
    ans2 = _parse_json(gen2.text)

    row = {
        "arm": "Arm_C_LLM_plus_physics_checks",
        "seconds": elapsed,
        "prompt_tokens": tokens_prompt,
        "completion_tokens": tokens_comp,
        "raw_text": gen2.text[:1000],
        "physics_feedback": physics_obs,
    }

    if ans2 is None or ans2.get("decision") not in ("recommend", "abstain"):
        # Fall back to initial if valid, else unparseable
        ans2 = ans1 if (route is not None) else {"decision": "abstain", "justification": "Failed to parse final route"}

    if ans2.get("decision") == "abstain":
        return row | {"outcome": "abstain", "precursors": [], "T_C": None, "duration_h": None, "justification": ans2.get("justification", "")}

    final_precs = [str(p) for p in ans2.get("precursors", init_precs)]
    final_T = float(ans2["T_C"]) if isinstance(ans2.get("T_C"), (int, float)) else init_T
    final_h = float(ans2["duration_h"]) if isinstance(ans2.get("duration_h"), (int, float)) else init_h

    audit = audit_route(bq, final_precs, final_T, final_h, res)
    lit = literature_agreement(bq, final_precs, final_T)

    return row | {
        "outcome": "recommendation",
        "precursors": final_precs,
        "T_C": final_T,
        "duration_h": final_h,
        "justification": ans2.get("justification", ""),
        "audit": audit,
        "literature": lit,
    }


def run_arm_d(llm: TransformersLLM, bq: BenchQuery, res: Resources) -> dict:
    """Arm D: Complete Autonomous Planner (precursor expert + physics tools + iterative loop)."""
    t0 = time.time()
    planner = Planner(llm, res, config_label="Arm_D_full_planner", max_steps=15)
    r = planner.run(bq.query, run_id=f"ablation-D-{bq.qid}")
    elapsed = time.time() - t0

    tokens_prompt = sum(g["prompt_tokens"] for g in r.generation)
    tokens_comp = sum(g["completion_tokens"] for g in r.generation)

    term = r.terminal or {}
    outcome = r.outcome
    precs = []
    T = None
    h = None
    justification = term.get("justification", term.get("reason", ""))

    if outcome == "recommendation":
        precs = term.get("precursors", [])
        prog = term.get("thermal_program", [])
        if prog:
            T = prog[-1].get("T_C")
            h = prog[-1].get("duration_h")

    audit = audit_route(bq, precs, T, h, res) if outcome == "recommendation" else {}
    lit = literature_agreement(bq, precs, T) if outcome == "recommendation" else {}

    return {
        "arm": "Arm_D_full_planner",
        "outcome": outcome,
        "steps": r.steps,
        "guard_blocks": r.n_guard_blocks,
        "seconds": elapsed,
        "prompt_tokens": tokens_prompt,
        "completion_tokens": tokens_comp,
        "precursors": precs,
        "T_C": T,
        "duration_h": h,
        "justification": justification,
        "audit": audit,
        "literature": lit,
        "trace": r.trace_path,
    }


# ----------------------------------------------------------------------------- Metrics & Summary

def bootstrap_ci(values: list[float], n_boot: int = 2000, seed: int = 42) -> list[float]:
    if not values:
        return [0.0, 0.0]
    arr = np.array(values, dtype=float)
    if len(arr) == 1:
        return [float(arr[0]), float(arr[0])]
    rng = np.random.default_rng(seed)
    boot_means = rng.choice(arr, size=(n_boot, len(arr)), replace=True).mean(axis=1)
    return [round(float(np.percentile(boot_means, 2.5)), 4), round(float(np.percentile(boot_means, 97.5)), 4)]


def compute_arm_metrics(rows: list[dict], n_total: int = 30) -> dict[str, Any]:
    recs = [r for r in rows if r.get("outcome") == "recommendation"]
    abstains = [r for r in rows if r.get("outcome") == "abstain"]

    n_recs = len(recs)
    n_abstains = len(abstains)
    rec_coverage = n_recs / n_total if n_total else 0.0
    abstain_rate = n_abstains / n_total if n_total else 0.0

    # Literature precursor metrics
    exact_recs_bool = [1.0 if r.get("literature", {}).get("precursor_exact") is True else 0.0 for r in recs]
    exact_all_bool = [1.0 if r.get("literature", {}).get("precursor_exact") is True else 0.0 for r in rows]
    recalls = [float(r["literature"]["precursor_recall"]) for r in recs if r.get("literature", {}).get("precursor_recall") is not None]

    exact_recs_rate = float(np.mean(exact_recs_bool)) if exact_recs_bool else 0.0
    exact_all_rate = float(np.mean(exact_all_bool)) if exact_all_bool else 0.0
    mean_recall = float(np.mean(recalls)) if recalls else 0.0

    # Temperature metrics
    t_errors = [float(r["literature"]["abs_T_error_C"]) for r in recs if r.get("literature", {}).get("abs_T_error_C") is not None]
    median_t_error = float(np.median(t_errors)) if t_errors else None
    mean_t_error = float(np.mean(t_errors)) if t_errors else None

    # Physics audit & constraint violations
    balance_failures = 0
    guard_blocked_count = 0
    physically_admissible_recs = 0
    thermo_unknown_count = 0
    volatility_unknown_count = 0
    redox_unknown_count = 0
    known_violations = []

    for r in recs:
        audit = r.get("audit") or {}
        if not audit:
            continue
        if audit.get("stage") == "balance" or not audit.get("admissible", False) and "balance" in str(audit.get("reason", "")):
            balance_failures += 1
            known_violations.append(f"{r.get('target')}: balance failure ({audit.get('reason')})")

        verdicts = audit.get("verdicts", {})
        if verdicts.get("thermodynamics") == "unknown":
            thermo_unknown_count += 1
        if verdicts.get("volatility") == "unknown":
            volatility_unknown_count += 1
        if verdicts.get("redox") == "unknown":
            redox_unknown_count += 1

        if audit.get("admissible") is True:
            physically_admissible_recs += 1
        else:
            guard_blocked_count += 1
            msgs = audit.get("guard_messages", [])
            for m in msgs:
                known_violations.append(f"{r.get('target')}: {m[:100]}")

    # Latency and token consumption
    latencies = [float(r.get("seconds", 0.0)) for r in rows]
    prompt_tokens = [int(r.get("prompt_tokens", 0)) for r in rows]
    comp_tokens = [int(r.get("completion_tokens", 0)) for r in rows]

    return {
        "n_total": n_total,
        "n_recommendations": n_recs,
        "n_abstentions": n_abstains,
        "recommendation_coverage": round(rec_coverage, 4),
        "recommendation_coverage_ci": bootstrap_ci([1.0 if r.get("outcome") == "recommendation" else 0.0 for r in rows]),
        "abstention_rate": round(abstain_rate, 4),
        "exact_precursor_match_recs": round(exact_recs_rate, 4),
        "exact_precursor_match_recs_count": f"{int(sum(exact_recs_bool))}/{n_recs}",
        "exact_precursor_match_recs_ci": bootstrap_ci(exact_recs_bool),
        "exact_precursor_match_all": round(exact_all_rate, 4),
        "exact_precursor_match_all_count": f"{int(sum(exact_all_bool))}/{n_total}",
        "exact_precursor_match_all_ci": bootstrap_ci(exact_all_bool),
        "mean_precursor_recall": round(mean_recall, 4),
        "mean_precursor_recall_ci": bootstrap_ci(recalls),
        "median_abs_T_error_C": round(median_t_error, 1) if median_t_error is not None else None,
        "mean_abs_T_error_C": round(mean_t_error, 1) if mean_t_error is not None else None,
        "balance_failures": balance_failures,
        "guard_blocked_count": guard_blocked_count,
        "physically_admissible_recs": physically_admissible_recs,
        "admissibility_rate_recs": round(physically_admissible_recs / n_recs, 4) if n_recs else 0.0,
        "thermo_unknown_count": thermo_unknown_count,
        "volatility_unknown_count": volatility_unknown_count,
        "redox_unknown_count": redox_unknown_count,
        "known_violations_count": len(known_violations),
        "known_violations_sample": known_violations[:10],
        "mean_seconds_per_target": round(float(np.mean(latencies)), 2),
        "total_seconds": round(float(np.sum(latencies)), 2),
        "mean_prompt_tokens": round(float(np.mean(prompt_tokens)), 1),
        "mean_completion_tokens": round(float(np.mean(comp_tokens)), 1),
        "total_tokens": int(np.sum(prompt_tokens) + np.sum(comp_tokens)),
    }


def run_all_ablation_arms(
    adapter_path: str = "checkpoints/llm/qwen35_9b_lora_expert",
    model_name: str = "Qwen/Qwen3.5-9B",
    out_dir: Path = OUT_DIR,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    queries = load_frozen_queries()
    n_queries = len(queries)
    log.info("Loaded %d frozen evaluation targets.", n_queries)

    res = Resources()
    log.info("Loading fine-tuned model %s with adapter %s...", model_name, adapter_path)
    cfg = LLMConfig(
        repo_id=model_name,
        adapter_path=adapter_path,
        max_new_tokens=768,
        temperature=0.0,
    )
    llm = TransformersLLM(cfg)

    arms = [
        ("Arm_A_LLM_only", run_arm_a),
        ("Arm_B_LLM_plus_precursor_expert", run_arm_b),
        ("Arm_C_LLM_plus_physics_checks", run_arm_c),
        ("Arm_D_full_planner", run_arm_d),
    ]

    all_arm_results: dict[str, list[dict]] = {}

    for arm_name, runner_fn in arms:
        out_file = out_dir / f"ablation_{arm_name}.jsonl"
        done_rows = {}
        if out_file.exists():
            for line in out_file.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    item = json.loads(line)
                    done_rows[item["qid"]] = item
            log.info("[%s] Resuming with %d already completed rows.", arm_name, len(done_rows))

        results_list = []
        with open(out_file, "a", encoding="utf-8") as fh:
            for i, bq in enumerate(queries, 1):
                if bq.qid in done_rows:
                    results_list.append(done_rows[bq.qid])
                    continue
                log.info("[%s] [%d/%d] Evaluating %s (%s)...", arm_name, i, n_queries, bq.target, bq.family)
                res_row = runner_fn(llm, bq, res)
                full_row = {
                    "qid": bq.qid,
                    "target": bq.target,
                    "family": bq.family,
                    "truth_precursors": bq.truth_sets[0] if bq.truth_sets else [],
                    "truth_T_C": bq.truth_T_C,
                } | res_row
                fh.write(json.dumps(full_row, default=str, ensure_ascii=False) + "\n")
                fh.flush()
                results_list.append(full_row)
                log.info(
                    "[%s] %s -> %s (Exact: %s, |dT|: %s)",
                    arm_name,
                    bq.target,
                    full_row.get("outcome"),
                    full_row.get("literature", {}).get("precursor_exact"),
                    full_row.get("literature", {}).get("abs_T_error_C"),
                )

        all_arm_results[arm_name] = results_list

    # Compute summary metrics and paired comparisons
    summary = {
        "benchmark_metadata": {
            "n_targets": n_queries,
            "target_set": str(FROZEN_SET_PATH),
            "model": model_name,
            "adapter": adapter_path,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "arm_metrics": {},
        "paired_per_target": [],
        "component_contributions": {},
    }

    for arm_name, rows in all_arm_results.items():
        summary["arm_metrics"][arm_name] = compute_arm_metrics(rows, n_total=n_queries)

    # Build per-target paired table
    for i, bq in enumerate(queries):
        qid = bq.qid
        row_A = all_arm_results["Arm_A_LLM_only"][i]
        row_B = all_arm_results["Arm_B_LLM_plus_precursor_expert"][i]
        row_C = all_arm_results["Arm_C_LLM_plus_physics_checks"][i]
        row_D = all_arm_results["Arm_D_full_planner"][i]

        summary["paired_per_target"].append({
            "qid": qid,
            "target": bq.target,
            "family": bq.family,
            "truth_precursors": bq.truth_sets[0] if bq.truth_sets else [],
            "truth_T_C": bq.truth_T_C,
            "Arm_A": {
                "outcome": row_A.get("outcome"),
                "precursors": row_A.get("precursors"),
                "T_C": row_A.get("T_C"),
                "exact": row_A.get("literature", {}).get("precursor_exact"),
                "recall": row_A.get("literature", {}).get("precursor_recall"),
                "abs_dT": row_A.get("literature", {}).get("abs_T_error_C"),
                "admissible": row_A.get("audit", {}).get("admissible"),
            },
            "Arm_B": {
                "outcome": row_B.get("outcome"),
                "precursors": row_B.get("precursors"),
                "T_C": row_B.get("T_C"),
                "exact": row_B.get("literature", {}).get("precursor_exact"),
                "recall": row_B.get("literature", {}).get("precursor_recall"),
                "abs_dT": row_B.get("literature", {}).get("abs_T_error_C"),
                "admissible": row_B.get("audit", {}).get("admissible"),
            },
            "Arm_C": {
                "outcome": row_C.get("outcome"),
                "precursors": row_C.get("precursors"),
                "T_C": row_C.get("T_C"),
                "exact": row_C.get("literature", {}).get("precursor_exact"),
                "recall": row_C.get("literature", {}).get("precursor_recall"),
                "abs_dT": row_C.get("literature", {}).get("abs_T_error_C"),
                "admissible": row_C.get("audit", {}).get("admissible"),
            },
            "Arm_D": {
                "outcome": row_D.get("outcome"),
                "precursors": row_D.get("precursors"),
                "T_C": row_D.get("T_C"),
                "exact": row_D.get("literature", {}).get("precursor_exact"),
                "recall": row_D.get("literature", {}).get("precursor_recall"),
                "abs_dT": row_D.get("literature", {}).get("abs_T_error_C"),
                "admissible": row_D.get("audit", {}).get("admissible"),
            },
        })

    # Scientific Delta Contributions
    mA = summary["arm_metrics"]["Arm_A_LLM_only"]
    mB = summary["arm_metrics"]["Arm_B_LLM_plus_precursor_expert"]
    mC = summary["arm_metrics"]["Arm_C_LLM_plus_physics_checks"]
    mD = summary["arm_metrics"]["Arm_D_full_planner"]

    summary["component_contributions"] = {
        "precursor_expert_contribution": {
            "exact_match_all_delta_B_minus_A": round(mB["exact_precursor_match_all"] - mA["exact_precursor_match_all"], 4),
            "exact_match_recs_delta_B_minus_A": round(mB["exact_precursor_match_recs"] - mA["exact_precursor_match_recs"], 4),
            "precursor_recall_delta_B_minus_A": round(mB["mean_precursor_recall"] - mA["mean_precursor_recall"], 4),
            "summary": "Effect of adding the ML precursor selection expert to the LLM.",
        },
        "physics_checks_contribution": {
            "admissibility_delta_C_minus_A": round(mC["admissibility_rate_recs"] - mA["admissibility_rate_recs"], 4),
            "abstention_rate_delta_C_minus_A": round(mC["abstention_rate"] - mA["abstention_rate"], 4),
            "balance_failures_prevented": mA["balance_failures"] - mC["balance_failures"],
            "summary": "Effect of physical evaluation and feedback on route safety and consistency.",
        },
        "deliberative_loop_contribution": {
            "exact_match_all_delta_D_minus_B": round(mD["exact_precursor_match_all"] - mB["exact_precursor_match_all"], 4),
            "admissibility_delta_D_minus_B": round(mD["admissibility_rate_recs"] - mB["admissibility_rate_recs"], 4),
            "summary": "Effect of full iterative planning combining precursor expert, physics tools, and revision.",
        },
    }

    summary_file = out_dir / "ablation_summary.json"
    summary_file.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    log.info("Ablation summary saved to %s", summary_file)
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run_all_ablation_arms()
