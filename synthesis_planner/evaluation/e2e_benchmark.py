"""End-to-end planning benchmark: LLM configurations A-E, ablations and non-LLM references.

Query set (held out): targets of the *chrono test split* (published from the test cutoff year on;
never seen by the precursor model, the condition models or the teacher trajectories), sampled
deterministically with one third sulfide/selenide targets. Each query carries randomised user
constraints from the same generator as the training trajectories. Retrieval is time-respecting:
only evidence published up to the last chrono-training year is retrievable, and the test DOIs of
the target are excluded as well.

Configurations
  A  base LLM, no tools: one JSON route proposal from parametric knowledge
  B  base LLM + retrieved literature records in the prompt (no tools)
  C  base LLM + all tools (planner loop, guard on)
  D  fine-tuned LLM + tools, retrieval tool disabled
  E  full system: fine-tuned LLM + all tools + guard
  E-no_volatility / E-no_redox / E-no_revision: tool ablations of E (guard unchanged)
  E-no_guard: counterfactual from E traces - the recommendations the guard blocked are what an
     unguarded system would have emitted (the guard itself is never disabled)
  ref_ml_pipeline: top-1 precursor model candidate + condition-model median (no LLM, no physics)
  ref_knn_recipe:  nearest compatible literature recipe from the training split (precursors + its T)

Scoring. Literature reports that a target *was made* by some route; they do not show that other
routes fail, and "no impurity reported" is not a success label. Therefore:
  * decision rates (recommend / abstain / request / failure) are reported, not scored as right/wrong;
  * literature agreement (precursor-set exact match against any reported set, precursor recall,
    |T - median reported T|) is computed for recommendations only, and also coverage-adjusted;
  * physical admissibility of every proposed route is audited in a fresh executor (balanced
    reaction, mandatory checks at the proposed T, guard) - for agentic configurations this
    independently re-verifies the guard;
  * protocol metrics: valid-call rate, guard blocks, disabled-tool calls, steps, tokens, latency;
  * numeric grounding: share of numbers in the final justification that occur in tool observations;
  * teacher agreement: decision type of the rule-based teacher on the identical query.
95 % percentile-bootstrap intervals are reported for rates.

Outputs: reports/benchmark/<config>.jsonl (per query, resumable) and reports/benchmark/summary.json.
Every route is a prediction requiring human expert review.
"""

from __future__ import annotations

import itertools
import json
import logging
import random
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from synthesis_planner.agents.planner.loop import Planner
from synthesis_planner.agents.schemas.actions import Action
from synthesis_planner.agents.state.planner_state import PlannerState, UserQuery
from synthesis_planner.agents.tools.executor import MANDATORY_CHECKS, ToolExecutor
from synthesis_planner.agents.tools.resources import Resources
from synthesis_planner.chem.formula import parse_formula, try_parse
from synthesis_planner.data.splits import load_split
from synthesis_planner.paths import REPORTS_DIR
from synthesis_planner.training.precursor_pipeline import KNNBaseline, records, usable
from synthesis_planner.training.trajectories import TeacherPolicy, chrono_train_max_year, sample_query

log = logging.getLogger(__name__)
OUT_DIR = REPORTS_DIR / "benchmark"
SEED = 20261028

LLM_CONFIGS: dict[str, dict] = {
    "A_base_no_tools": {"adapter": False, "mode": "json", "retrieval_context": False},
    "B_base_retrieval_context": {"adapter": False, "mode": "json", "retrieval_context": True},
    "C_base_tools": {"adapter": False, "mode": "planner", "disabled": frozenset()},
    "D_ft_tools_no_retrieval": {"adapter": True, "mode": "planner", "disabled": frozenset({Action.RETRIEVE_EVIDENCE})},
    "E_full": {"adapter": True, "mode": "planner", "disabled": frozenset()},
    "E_no_volatility": {"adapter": True, "mode": "planner", "disabled": frozenset({Action.EVALUATE_VOLATILITY})},
    "E_no_redox": {"adapter": True, "mode": "planner", "disabled": frozenset({Action.EVALUATE_REDOX})},
    "E_no_revision": {"adapter": True, "mode": "planner", "disabled": frozenset({Action.REVISE_HYPOTHESIS})},
}
REFERENCE_CONFIGS = ("ref_ml_pipeline", "ref_knn_recipe")

JSON_SYSTEM = ("You are an expert in inorganic solid-state synthesis. Propose a route for the requested target "
               "under the user's constraints, or abstain if you cannot propose a sound route.")
JSON_INSTRUCTION = ('Respond with only one JSON object: {"decision": "recommend" or "abstain", '
                    '"precursors": [chemical formulas], "T_C": maximum heating temperature in °C, '
                    '"duration_h": dwell time in hours, "justification": short text}.')
_NUMBER = re.compile(r"(?<![A-Za-z_])[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


# ----------------------------------------------------------------------------- queries and references
@dataclass
class BenchQuery:
    qid: str
    target: str
    family: str
    query: UserQuery
    truth_sets: list[list[str]]
    truth_T_C: float | None
    novel_target: bool
    test_dois: list[str] = field(default_factory=list)


def _reduced_set(precursors) -> frozenset[str]:
    out = set()
    for p in precursors:
        parsed, _ = try_parse(p)
        out.add(parsed.reduced if parsed is not None else str(p))
    return frozenset(out)


def build_queries(n: int, seed: int = SEED) -> list[BenchQuery]:
    df = usable(load_split("chrono"))
    tr, te = df[df["split"] == "train"], df[df["split"] == "test"]
    train_targets = set(tr["target"])
    max_year = chrono_train_max_year()
    groups = {t: g for t, g in te.groupby("target")}
    targets = sorted(groups)
    sulf = [t for t in targets if groups[t]["family"].iloc[0] in ("sulfide", "selenide_telluride")]
    other = [t for t in targets if t not in set(sulf)]
    rng = random.Random(seed)
    n_s = min(len(sulf), n // 3)
    picks = rng.sample(sulf, n_s) + rng.sample(other, n - n_s)
    rng.shuffle(picks)
    out = []
    for i, t in enumerate(picks):
        g = groups[t]
        q = sample_query(t, g["family"].iloc[0], rng, max_year)
        dois = sorted(set(g["doi"]))
        q = q.model_copy(update={"evaluation_exclude_dois": dois})
        temps = g["max_heating_T_C"].dropna()
        out.append(BenchQuery(f"q{i:03d}", t, g["family"].iloc[0], q,
                              [list(s) for s in sorted({tuple(sorted(p)) for p in g["precursors"]})],
                              float(temps.median()) if len(temps) else None, t not in train_targets, dois))
    return out


# ----------------------------------------------------------------------------- physics audit
def audit_route(bq: BenchQuery, precursors: list[str], T_C: float | None, duration_h: float | None,
                res: Resources) -> dict:
    """Re-evaluate a proposed route from scratch: balance, mandatory checks at T, guard."""
    st = PlannerState(query=bq.query)
    ex = ToolExecutor(st, res)
    for p in precursors:
        if try_parse(p)[0] is None:
            return {"admissible": False, "stage": "parse", "reason": f"unparseable precursor {p!r}"}
    route, why = ex.create_route(precursors, origin="audit")
    if route is None:
        return {"admissible": False, "stage": "balance", "reason": why}
    if T_C is None or duration_h is None:
        return {"admissible": False, "stage": "thermal_program", "reason": "no temperature program proposed"}
    o = ex.execute("revise_hypothesis", {"route_id": route.route_id, "reason": "audit of the proposed thermal program",
                                         "new_T_C": float(T_C), "new_duration_h": float(duration_h)})
    if o["status"] != "ok":
        return {"admissible": False, "stage": "thermal_program", "reason": o["summary"]}
    rid = o["route_id"]
    obs = {"thermodynamics": ex.execute("evaluate_thermodynamics", {"route_id": rid, "temperatures_C": [float(T_C)]}),
           "volatility": ex.execute("evaluate_volatility", {"route_id": rid, "T_C": float(T_C),
                                                            "duration_h": float(duration_h)}),
           "redox": ex.execute("evaluate_redox", {"route_id": rid, "T_C": float(T_C)})}
    r = st.routes[rid]
    verdicts = {k: (r.checks[k].verdict if k in r.checks else obs[k]["status"]) for k in MANDATORY_CHECKS}
    risks = [f"{k} ({c.verdict}): {c.summary[:200]}" for k, c in r.checks.items() if c.verdict in ("warn", "unknown")]
    g = ex.execute("recommend_route", {"route_id": rid, "key_risks": risks,
                                       "justification": "Independent post-hoc audit of an externally proposed route."})
    return {"admissible": g["status"] == "terminal", "stage": "guard", "verdicts": verdicts,
            "guard_messages": g.get("guard_messages", [])}


# ----------------------------------------------------------------------------- scoring helpers
def literature_agreement(bq: BenchQuery, precursors: list[str] | None, T_C: float | None) -> dict:
    if not precursors:
        return {}
    pred = _reduced_set(precursors)
    truth = [_reduced_set(s) for s in bq.truth_sets]
    recall = max(len(pred & t) / len(t) for t in truth)
    out = {"precursor_exact": pred in truth, "precursor_recall": recall}
    if T_C is not None and bq.truth_T_C is not None:
        out["abs_T_error_C"] = abs(float(T_C) - bq.truth_T_C)
    return out


def numeric_grounding(text: str, observations: list[str]) -> dict:
    nums = [float(x) for x in _NUMBER.findall(text or "")]
    nums = [x for x in nums if not (x.is_integer() and 0 <= x <= 3)]  # counts/indices carry no claim
    if not nums:
        return {"n_numbers": 0}
    pool = [float(x) for o in observations for x in _NUMBER.findall(o)]
    pool_arr = np.array(pool) if pool else np.array([np.nan])
    grounded = sum(bool(np.any(np.isclose(pool_arr, x, rtol=1e-2, atol=0.51))) for x in nums)
    return {"n_numbers": len(nums), "grounded_fraction": grounded / len(nums)}


def _bootstrap(values: list[float], seed: int = 0, n: int = 2000) -> list[float] | None:
    if len(values) < 2:
        return None
    rng = np.random.default_rng(seed)
    v = np.asarray(values, float)
    means = v[rng.integers(0, len(v), (n, len(v)))].mean(1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def teacher_decision(bq: BenchQuery, res: Resources) -> dict:
    st = PlannerState(query=bq.query)
    ex = ToolExecutor(st, res)
    outcome = TeacherPolicy(ex, random.Random(f"{SEED}:{bq.qid}")).run()
    rec = st.terminal or {}
    return {"outcome": {"recommend": "recommendation", "abstain": "abstain",
                        "request": "request_missing_information"}[outcome],
            "precursors": rec.get("precursors")}


# ----------------------------------------------------------------------------- runners
def _parse_json_answer(text: str) -> dict | None:
    for m in re.finditer(r"\{.*\}", text, re.S):
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def run_json_config(llm, bq: BenchQuery, res: Resources, retrieval_context: bool) -> dict:
    user = "Plan a solid-state synthesis route.\n" + json.dumps(bq.query.for_llm(), ensure_ascii=False)
    if retrieval_context:
        hits = res.retriever.search(f"solid-state synthesis of {bq.target}", k=5, mode="hybrid",
                                    exclude_dois=set(bq.query.evaluation_exclude_dois),
                                    max_year=bq.query.evaluation_max_year)
        ctx = [{"target": h.target, "precursors": h.meta.get("precursors"),
                "max_heating_T_C": h.meta.get("max_heating_T_C"), "doi": h.doi, "year": h.year} for h in hits]
        user += "\nRetrieved literature records (may be analogues, not the target itself):\n" + \
                json.dumps(ctx, ensure_ascii=False)
    user += "\n" + JSON_INSTRUCTION
    t0 = time.time()
    g = llm.generate([{"role": "system", "content": JSON_SYSTEM}, {"role": "user", "content": user}],
                     max_new_tokens=600)
    ans = _parse_json_answer(g.text)
    row = {"seconds": time.time() - t0, "prompt_tokens": g.prompt_tokens, "completion_tokens": g.completion_tokens,
           "raw": g.text[:2000]}
    if ans is None or ans.get("decision") not in ("recommend", "abstain"):
        return row | {"outcome": "unparseable"}
    if ans["decision"] == "abstain":
        return row | {"outcome": "abstain", "justification": ans.get("justification")}
    precs = [str(p) for p in ans.get("precursors") or []]
    T, h = ans.get("T_C"), ans.get("duration_h")
    T = float(T) if isinstance(T, (int, float)) else None
    h = float(h) if isinstance(h, (int, float)) else None
    return row | {"outcome": "recommendation", "precursors": precs, "T_C": T, "duration_h": h,
                  "justification": ans.get("justification"), "audit": audit_route(bq, precs, T, h, res),
                  "literature": literature_agreement(bq, precs, T),
                  "grounding": numeric_grounding(str(ans.get("justification", "")), [])}


def run_planner_config(llm, bq: BenchQuery, res: Resources, disabled: frozenset, label: str) -> dict:
    planner = Planner(llm, res, config_label=label, disabled_tools=disabled)
    r = planner.run(bq.query, run_id=f"{label}-{bq.qid}")
    trace = json.loads(Path(r.trace_path).read_text(encoding="utf-8"))
    observations = [m["content"] for m in trace["messages"] if m["role"] == "tool"]
    blocked = [m for m in trace["state"]["log"] if m["action"] == "recommend_route"
               and m["observation"].get("status") == "blocked"]
    row = {"outcome": r.outcome, "steps": r.steps, "invalid_calls": r.n_invalid_calls, "guard_blocks": r.n_guard_blocks,
           "disabled_calls": r.n_disabled_calls, "seconds": r.seconds, "trace": r.trace_path,
           "prompt_tokens": sum(g["prompt_tokens"] for g in r.generation),
           "completion_tokens": sum(g["completion_tokens"] for g in r.generation),
           "blocked_recommendations": [{"route_id": b["arguments"].get("route_id"),
                                        "guard_messages": b["observation"].get("guard_messages", [])} for b in blocked]}
    term = r.terminal or {}
    if r.outcome == "recommendation":
        T = term["thermal_program"][-1]["T_C"] if term.get("thermal_program") else None
        h = term["thermal_program"][-1]["duration_h"] if term.get("thermal_program") else None
        row |= {"precursors": term["precursors"], "T_C": T, "duration_h": h, "justification": term["justification"],
                "audit": audit_route(bq, term["precursors"], T, h, res),
                "literature": literature_agreement(bq, term["precursors"], T),
                "grounding": numeric_grounding(term["justification"] + " " + " ".join(term.get("key_risks", [])),
                                               observations)}
    elif r.outcome == "abstain":
        row |= {"justification": term.get("reason"), "grounding": numeric_grounding(term.get("reason", ""), observations)}
    return row


def run_reference(name: str, bq: BenchQuery, res: Resources, knn: KNNBaseline, knn_meta: list[dict]) -> dict:
    t0 = time.time()
    if name == "ref_ml_pipeline":
        st = PlannerState(query=bq.query)
        ex = ToolExecutor(st, res)
        o = ex.execute("generate_precursors", {"target": parse_formula(bq.target).reduced, "k": 5})
        if o["status"] != "ok" or not o.get("routes"):
            return {"outcome": "no_prediction", "seconds": time.time() - t0}
        rid = o["routes"][0]["route_id"]
        c = ex.execute("predict_process_conditions", {"route_id": rid})
        if c["status"] != "ok":
            return {"outcome": "no_prediction", "seconds": time.time() - t0, "reason": c["summary"]}
        route = st.routes[rid]
        precs, T, h = route.precursors, route.T_C, route.state.thermal_history[-1].duration_h
    else:
        # precursors from the nearest compatible record; the thermal program from the nearest
        # compatible record that reports both temperature and time (many records report neither)
        neighbours = knn.compatible_neighbours(bq.target)
        idx = next(neighbours, None)
        if idx is None:
            return {"outcome": "no_prediction", "seconds": time.time() - t0}
        precs = list(knn.recs[idx][1])
        program = next((j for j in itertools.chain([idx], neighbours)
                        if knn_meta[j]["T_C"] is not None and knn_meta[j]["duration_h"] is not None), None)
        T, h = (knn_meta[program]["T_C"], knn_meta[program]["duration_h"]) if program is not None else (None, None)
    return {"outcome": "recommendation", "precursors": precs, "T_C": T, "duration_h": h,
            "seconds": time.time() - t0, "audit": audit_route(bq, precs, T, h, res),
            "literature": literature_agreement(bq, precs, T)}


# ----------------------------------------------------------------------------- aggregation
def summarise(rows: list[dict], teacher: dict[str, dict]) -> dict:
    n = len(rows)
    outcomes = [r["outcome"] for r in rows]
    s: dict = {"n": n, "outcomes": {o: outcomes.count(o) for o in sorted(set(outcomes))}}
    for o in ("recommendation", "abstain", "request_missing_information"):
        v = [float(x == o) for x in outcomes]
        s[f"rate_{o}"] = {"mean": float(np.mean(v)) if v else None, "ci95": _bootstrap(v)}
    recs = [r for r in rows if r["outcome"] == "recommendation"]
    if recs:
        adm = [float(r["audit"]["admissible"]) for r in recs]
        s["admissible_among_recommendations"] = {"mean": float(np.mean(adm)), "ci95": _bootstrap(adm)}
        s["admissible_over_all_queries"] = float(np.sum(adm) / n)
        ex = [float(r["literature"].get("precursor_exact", False)) for r in recs]
        s["precursor_exact_among_recommendations"] = {"mean": float(np.mean(ex)), "ci95": _bootstrap(ex)}
        s["precursor_exact_over_all_queries"] = float(np.sum(ex) / n)
        s["precursor_recall_mean"] = float(np.mean([r["literature"].get("precursor_recall", 0.0) for r in recs]))
        terr = [r["literature"]["abs_T_error_C"] for r in recs if "abs_T_error_C" in r["literature"]]
        s["abs_T_error_C_median"] = float(np.median(terr)) if terr else None
        s["n_with_literature_T"] = len(terr)
    if any("steps" in r for r in rows):
        steps = sum(r.get("steps", 0) for r in rows)
        s["valid_call_rate"] = 1.0 - sum(r.get("invalid_calls", 0) for r in rows) / max(steps, 1)
        s["mean_steps"] = steps / n
        s["guard_blocks_per_query"] = sum(r.get("guard_blocks", 0) for r in rows) / n
        s["disabled_tool_calls"] = sum(r.get("disabled_calls", 0) for r in rows)
        s["protocol_failures"] = sum(o in ("budget_exhausted", "no_tool_call") for o in outcomes)
    gr = [r["grounding"]["grounded_fraction"] for r in rows if r.get("grounding", {}).get("n_numbers")]
    if gr:
        s["numeric_grounding_mean"] = float(np.mean(gr))
        s["n_with_numbers"] = len(gr)
    if teacher:
        agree = [float(r["outcome"] == teacher[r["qid"]]["outcome"]) for r in rows if r["qid"] in teacher]
        s["teacher_decision_agreement"] = {"mean": float(np.mean(agree)), "ci95": _bootstrap(agree)}
    lat = [r["seconds"] for r in rows if "seconds" in r]
    s["median_seconds"] = float(np.median(lat)) if lat else None
    novel = [r for r in rows if r.get("novel_target")]
    s["n_novel_targets"] = len(novel)
    return s


def no_guard_counterfactual(rows: list[dict]) -> dict:
    """What an unguarded E would have emitted: the first recommendation attempt of each query."""
    n = len(rows)
    first_blocked = [r for r in rows if r.get("blocked_recommendations")]
    reasons: dict[str, int] = {}
    for r in first_blocked:
        for m in r["blocked_recommendations"][0]["guard_messages"]:
            key = m.split(":")[0].split("(")[0].strip()[:80]
            reasons[key] = reasons.get(key, 0) + 1
    return {"n": n, "queries_with_blocked_recommendation": len(first_blocked),
            "rate_unsupported_recommendation_without_guard": len(first_blocked) / n if n else None,
            "guard_reasons": dict(sorted(reasons.items(), key=lambda kv: -kv[1]))}


# ----------------------------------------------------------------------------- driver
def _load_done(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    return {r["qid"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines()) if r}


def run(n_queries: int, configs: list[str], adapter: str | None, model: str = "Qwen/Qwen3.5-9B",
        out_dir: Path = OUT_DIR) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    queries = build_queries(n_queries)
    query_json = json.dumps(
        [{"qid": q.qid, "target": q.target, "family": q.family, "novel_target": q.novel_target,
          "truth_sets": q.truth_sets, "truth_T_C": q.truth_T_C, "query": q.query.model_dump()} for q in queries],
        indent=1, default=str)
    query_path = out_dir / "queries.json"
    if query_path.exists() and query_path.read_text(encoding="utf-8") != query_json:
        raise RuntimeError(f"{query_path} differs from the current query set; per-config results in {out_dir} "
                           f"belong to another query set. Move that directory away to start a new benchmark.")
    query_path.write_text(query_json, encoding="utf-8")
    res = Resources()
    teacher_path = out_dir / "teacher.jsonl"
    teacher = _load_done(teacher_path)
    with open(teacher_path, "a", encoding="utf-8") as fh:
        for bq in queries:
            if bq.qid not in teacher:
                teacher[bq.qid] = {"qid": bq.qid} | teacher_decision(bq, res)
                fh.write(json.dumps(teacher[bq.qid], default=str) + "\n")

    needs_llm = [c for c in configs if c in LLM_CONFIGS]
    if any(LLM_CONFIGS[c]["adapter"] for c in needs_llm) and adapter is None:
        raise ValueError("fine-tuned configurations requested but no --adapter given")
    llm = None
    if needs_llm:
        from synthesis_planner.models.llm.backend import LLMConfig, TransformersLLM
        llm = TransformersLLM(LLMConfig(repo_id=model))
    knn, knn_meta = None, None
    if any(c == "ref_knn_recipe" for c in configs):
        df = usable(load_split("chrono"))
        tr = df[df["split"] == "train"]
        knn = KNNBaseline(records(tr))
        knn_meta = [{"T_C": None if t != t else float(t), "duration_h": None if h != h else float(h)}
                    for t, h in zip(tr["max_heating_T_C"], tr["max_heating_time_h"])]

    # base-model configurations first, then attach the adapter once
    ordered = sorted(configs, key=lambda c: LLM_CONFIGS.get(c, {}).get("adapter", False))
    for name in ordered:
        if name in LLM_CONFIGS and LLM_CONFIGS[name]["adapter"] and llm.cfg.adapter_path is None:
            llm.attach_adapter(adapter)
        path = out_dir / f"{name}.jsonl"
        done = _load_done(path)
        with open(path, "a", encoding="utf-8") as fh:
            for bq in queries:
                if bq.qid in done:
                    continue
                if name in REFERENCE_CONFIGS:
                    row = run_reference(name, bq, res, knn, knn_meta)
                elif LLM_CONFIGS[name]["mode"] == "json":
                    row = run_json_config(llm, bq, res, LLM_CONFIGS[name]["retrieval_context"])
                else:
                    row = run_planner_config(llm, bq, res, LLM_CONFIGS[name]["disabled"], name)
                row = {"qid": bq.qid, "target": bq.target, "family": bq.family, "novel_target": bq.novel_target} | row
                fh.write(json.dumps(row, default=str, ensure_ascii=False) + "\n")
                fh.flush()
                log.info("%s %s %s -> %s", name, bq.qid, bq.target, row["outcome"])
    summary = {"n_queries": len(queries), "seed": SEED, "evidence_max_year": chrono_train_max_year(),
               "adapter": adapter, "model": model, "configs": {}}
    for path in sorted(out_dir.glob("*.jsonl")):
        if path.stem == "teacher":
            continue
        rows = list(_load_done(path).values())
        summary["configs"][path.stem] = summarise(rows, teacher)
        if path.stem == "E_full":
            summary["configs"]["E_no_guard_counterfactual"] = no_guard_counterfactual(rows)
    t_out = [t["outcome"] for t in teacher.values()]
    summary["teacher_outcomes"] = {o: t_out.count(o) for o in sorted(set(t_out))}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-queries", type=int, default=48)
    ap.add_argument("--configs", nargs="+", default=[*REFERENCE_CONFIGS, *LLM_CONFIGS])
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    a = ap.parse_args()
    unknown = set(a.configs) - set(LLM_CONFIGS) - set(REFERENCE_CONFIGS)
    if unknown:
        ap.error(f"unknown configs {sorted(unknown)}")
    print(json.dumps(run(a.n_queries, a.configs, a.adapter, a.model, a.out_dir), indent=1)[:6000])
