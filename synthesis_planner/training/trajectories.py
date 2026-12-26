"""Planner trajectory dataset for supervised fine-tuning.

Provenance label: SYNTHETIC_TEACHER_POLICY_WITH_REAL_TOOL_OBSERVATIONS.
* Queries are sampled from *training-split* targets only (chrono split) with randomised but
  explicit user constraints (atmosphere, containment, sample mass; some deliberately incomplete).
* A deterministic, rule-based teacher policy chooses actions; every observation is produced by
  the real ``ToolExecutor`` (real experts, real guard). No observation text is written by hand.
* Assistant turns contain a short templated rationale built only from numbers present in the
  preceding observations, followed by exactly one native tool call.

Output: data/processed/trajectories/{train,val}.jsonl, one trajectory (chat messages) per line,
plus a manifest with counts and decision statistics.
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
from collections import Counter

from synthesis_planner.agents.planner.loop import SYSTEM_PROMPT
from synthesis_planner.agents.state.physical_state import Atmosphere, Containment
from synthesis_planner.agents.state.planner_state import PlannerState, UserQuery
from synthesis_planner.agents.tools.executor import ToolExecutor
from synthesis_planner.agents.tools.resources import Resources
from synthesis_planner.data.splits import load_split
from synthesis_planner.paths import PROCESSED_DIR, SPLITS_DIR
from synthesis_planner.training.expert_reasoning import (
    explain_abstain,
    explain_comparison,
    explain_conditions_and_plan_thermodynamics,
    explain_precursors_and_plan_conditions,
    explain_recommendation,
    explain_request_missing,
    explain_revision,
    explain_target_and_plan_precursors,
    explain_thermodynamics_and_plan_volatility,
    explain_volatility_and_plan_redox,
)
from synthesis_planner.training.precursor_pipeline import usable

log = logging.getLogger(__name__)
PROVENANCE = "EXPERT_EXPERIMENTALIST_TEACHER_POLICY_WITH_MATERIALS_PROJECT"
OUT_DIR = PROCESSED_DIR / "trajectories"


def chrono_train_max_year() -> int:
    """Last publication year of the chrono training split; evidence after it must never reach the
    trajectories (it would leak validation/test-era recipes into the fine-tuned planner)."""
    rep = json.loads((SPLITS_DIR / "split_report.json").read_text(encoding="utf-8"))
    return int(rep["chrono"]["val_year_from"]) - 1


INCOMPLETE_FRACTION = 0.2


def sample_query(target: str, family: str, rng: random.Random, max_year: int | None = None) -> UserQuery:
    """Explicit, randomised user constraints. A fraction ``INCOMPLETE_FRACTION`` of queries omits
    exactly one input that the physics checks need (so the planner learns to request it); the rest
    are complete."""
    sulf = family in ("sulfide", "selenide_telluride")
    if sulf:
        atm = rng.choice([Atmosphere(kind="vacuum", pO2_bar=1e-12), Atmosphere(kind="inert", pO2_bar=1e-6),
                          Atmosphere(kind="sulfidizing_H2S", H2S_to_H2_ratio=rng.choice([0.05, 0.1, 1.0]))])
        cont = rng.choice([Containment(kind="sealed_ampoule", ampoule_volume_cm3=rng.choice([5.0, 10.0, 20.0])),
                           Containment(kind="open_flow", flow_sccm=rng.choice([50.0, 100.0]))])
    else:
        atm = rng.choice([Atmosphere(kind="air"), Atmosphere(kind="air"), Atmosphere(kind="oxygen"),
                          Atmosphere(kind="inert", pO2_bar=1e-5), Atmosphere(kind="reducing_H2", H2O_to_H2_ratio=0.01)])
        cont = rng.choice([Containment(kind="static_open", exposed_area_cm2=rng.choice([1.0, 2.0, 5.0])),
                           Containment(kind="open_flow", flow_sccm=100.0)])
    mass = rng.choice([0.5, 1.0, 2.0, 5.0])
    if rng.random() < INCOMPLETE_FRACTION:
        omittable = ["sample_mass_g"]
        if atm.kind in ("inert", "vacuum"):
            omittable.append("pO2_bar")
        if cont.kind == "static_open":
            omittable.append("exposed_area_cm2")
        if cont.kind == "sealed_ampoule":
            omittable.append("ampoule_volume_cm3")
        drop = rng.choice(omittable)
        if drop == "sample_mass_g":
            mass = None
        elif drop == "pO2_bar":
            atm = atm.model_copy(update={"pO2_bar": None})
        else:
            cont = cont.model_copy(update={drop: None})
    return UserQuery(target=target, atmosphere=atm, containment=cont, sample_mass_g=mass,
                     exposed_area_cm2=None, evaluation_max_year=max_year)


def _fmt_call(name: str, args: dict) -> dict:
    return {"type": "function", "function": {"name": name, "arguments": args}}


class TeacherPolicy:
    """Rule-based controller; decisions depend only on tool observations."""

    MAX_ROUTES = 3

    def __init__(self, ex: ToolExecutor, rng: random.Random):
        self.ex, self.rng = ex, rng
        self.messages: list[dict] = []
        self.issues: dict[str, str] = {}

    def act(self, name: str, args: dict, rationale: str) -> dict:
        self.messages.append({"role": "assistant", "content": rationale, "tool_calls": [_fmt_call(name, args)]})
        obs = self.ex.execute(name, args)
        payload = dict(obs)
        payload["planner_state"] = self.ex.state.summary()
        from synthesis_planner.agents.planner.loop import _compact
        self.messages.append({"role": "tool", "content": _compact(payload)})
        return obs

    def run(self) -> str:
        st = self.ex.state
        q = st.query
        o = self.act("generate_precursors", {"target": q.target, "k": 5},
                     explain_target_and_plan_precursors(q))
        if o["status"] != "ok" or not o.get("routes"):
            reason = f"No element-balanced precursor set is available for {q.target} from the precursor model ({o['summary']})."
            self.act("abstain", {"reason": reason}, explain_abstain(q.target, reason))
            return "abstain"
        routes = [r["route_id"] for r in o["routes"]][: self.MAX_ROUTES]
        if self.rng.random() < 0.5:
            self.act("retrieve_evidence", {"query": f"solid-state synthesis of {q.target}", "target": q.target, "k": 3},
                     f"Literature Precedent Search for {q.target}:\nQuerying synthesis recipe database for reported annealing schedules and phase-pure precursor combinations.")
        evaluated = []
        for rid in routes:
            outcome, final_rid = self._evaluate_route(rid)
            if outcome in ("request", "abstain"):
                return outcome
            evaluated.append((final_rid, outcome))
            if outcome == "ok":
                break
        good = [rid for rid, oc in evaluated if oc == "ok"]
        if len(evaluated) >= 2:
            self.act("compare_routes", {"route_ids": [rid for rid, _ in evaluated]},
                     explain_comparison([rid for rid, _ in evaluated], st.routes))
        if not good:
            reasons = "; ".join(f"{rid}: " + (self.issues.get(rid) or ", ".join(
                f"{k} {c.verdict}" for k, c in st.routes[rid].checks.items() if c.verdict == "fail"))
                for rid, _ in evaluated)
            reason = f"No evaluated route is admissible ({reasons})."
            self.act("abstain", {"reason": reason}, explain_abstain(q.target, reason))
            return "abstain"
        return self._recommend(good[0])

    def _evaluate_route(self, rid: str) -> tuple[str, str]:
        """Returns (outcome, id of the route that carries the final checks)."""
        st = self.ex.state
        q = st.query
        o = self.act("predict_process_conditions", {"route_id": rid},
                     explain_precursors_and_plan_conditions(rid, st.routes[rid], q))
        if o["status"] != "ok":
            self.issues[rid] = f"no thermal program ({o['summary']})"
            return "fail", rid
        route = st.routes[rid]
        T, h = route.T_C, route.state.thermal_history[-1].duration_h
        o = self.act("evaluate_thermodynamics", {"route_id": rid, "temperatures_C": [T]},
                     explain_conditions_and_plan_thermodynamics(rid, st.routes[rid], T))
        if o["status"] == "rejected":
            self.issues[rid] = f"thermodynamics refused ({o['summary']})"
            return "fail", rid
        if o.get("verdict") == "fail":
            return "fail", rid
        thermo_obs = o
        o = self.act("evaluate_volatility", {"route_id": rid, "T_C": T, "duration_h": h},
                     explain_thermodynamics_and_plan_volatility(rid, st.routes[rid], thermo_obs, T, h))
        if o["status"] == "missing_information":
            self.act("request_missing_information", {"missing": o["missing"],
                     "why": "Volatile-loss bounds cannot be computed without these inputs."},
                     explain_request_missing(o["missing"], "Volatile-loss bounds cannot be computed without containment/mass parameters"))
            return "request", rid
        vol = o
        o = self.act("evaluate_redox", {"route_id": rid, "T_C": T},
                     explain_volatility_and_plan_redox(rid, st.routes[rid], vol, T))
        if o["status"] == "missing_information":
            self.act("request_missing_information", {"missing": o["missing"],
                     "why": "The oxygen/sulfur potential of the atmosphere is needed for the redox check."},
                     explain_request_missing(o["missing"], "Chemical potential of the atmosphere is not determined for redox calculation"))
            return "request", rid
        if o.get("verdict") == "fail":
            reason = f"Redox check fails: {o['summary']}. The target is not stable under the specified atmosphere; a different atmosphere is required."
            self.act("abstain", {"reason": reason}, explain_abstain(q.target, reason))
            return "abstain", rid
        if vol.get("verdict") in ("warn", "fail"):
            revised = self._revise_for_volatility(rid, vol)
            if revised is None:
                return ("fail" if vol.get("verdict") == "fail" else "ok"), rid
            return revised
        return "ok", rid

    def _revise_for_volatility(self, rid: str, vol: dict) -> tuple[str, str] | None:
        st = self.ex.state
        losses = vol.get("loss_bounds", {})
        worst = max(losses.items(), key=lambda kv: kv[1].get("upper_bound_fraction") or 0, default=None)
        if worst is None:
            return None
        el, l = worst
        frac = l.get("upper_bound_fraction") or 0
        route = st.routes[rid]
        T = route.T_C
        if frac < 0.1:
            args = {"route_id": rid, "reason": f"compensate bounded {el} loss (≤ {frac:.1%})",
                    "excess_element": {el: round(max(frac, 0.01), 3)}}
        else:
            newT = T - 100
            args = {"route_id": rid, "reason": f"{el} loss bound {frac:.0%} at {T:.0f} °C; lower the temperature",
                    "new_T_C": newT, "new_duration_h": route.state.thermal_history[-1].duration_h}
        text = explain_revision(rid, route, args["reason"], args)
        o = self.act("revise_hypothesis", args, text)
        if o["status"] != "ok":
            return None
        nid = o["route_id"]
        nT = st.routes[nid].T_C
        h = st.routes[nid].state.thermal_history[-1].duration_h
        o1 = self.act("evaluate_thermodynamics", {"route_id": nid, "temperatures_C": [nT]},
                      f"Re-evaluating thermodynamics for revised route {nid} at {nT:.0f} °C.")
        o2 = self.act("evaluate_volatility", {"route_id": nid, "T_C": nT, "duration_h": h},
                      f"Re-bounding volatile losses for revised route {nid} at {nT:.0f} °C over {h:.1f} h.")
        o3 = self.act("evaluate_redox", {"route_id": nid, "T_C": nT},
                      f"Re-checking redox stability for revised route {nid} at {nT:.0f} °C.")
        if "fail" in (o1.get("verdict"), o2.get("verdict"), o3.get("verdict")):
            return "fail", nid
        return "ok", nid

    def _recommend(self, rid: str) -> str:
        st = self.ex.state
        route = st.routes[rid]
        risks = []
        for k, c in route.checks.items():
            if c.verdict in ("warn", "unknown"):
                risks.append(f"{k} ({c.verdict}): {c.summary[:150]}")
        mandatory = {k: route.checks[k].verdict for k in ("thermodynamics", "volatility", "redox")}
        undetermined = [k for k, v in mandatory.items() if v == "unknown"]
        just = (f"{rid} ({' + '.join(route.precursors)}) at {route.T_C:.0f} °C has no failing mandatory check "
                f"({', '.join(f'{k} {v}' for k, v in mandatory.items())})."
                + (f" Not determinable from available data: {', '.join(undetermined)}; human review required."
                   if undetermined else ""))
        rec_reasoning = explain_recommendation(rid, route, st.query, risks)
        o = self.act("recommend_route", {"route_id": rid, "justification": just, "key_risks": risks},
                     rec_reasoning)
        if o["status"] == "terminal":
            return "recommend"
        self.act("abstain", {"reason": "Recommendation blocked by the guard: " + "; ".join(o.get("guard_messages", []))[:400]},
                 "The guard blocked the recommendation.")
        return "abstain"


def build(n_train: int = 400, n_val: int = 40, seed: int = 20261027) -> dict:
    rng = random.Random(seed)
    df = usable(load_split("chrono"))
    tr = df[df["split"] == "train"].drop_duplicates("target")
    sulf = tr[tr["family"].isin(["sulfide", "selenide_telluride"])]
    other = tr[~tr.index.isin(sulf.index)]
    n_total = n_train + n_val
    n_s = min(len(sulf), n_total // 3)
    picks = list(sulf.sample(n_s, random_state=seed).itertuples()) + list(
        other.sample(n_total - n_s, random_state=seed).itertuples())
    rng.shuffle(picks)
    res = Resources()
    max_year = chrono_train_max_year()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stats = Counter()
    files = {"train": open(OUT_DIR / "train.jsonl", "w", encoding="utf-8"),
             "val": open(OUT_DIR / "val.jsonl", "w", encoding="utf-8")}
    try:
        for i, r in enumerate(picks):
            split = "val" if i < n_val else "train"
            q = sample_query(r.target, r.family, rng, max_year)
            st = PlannerState(query=q)
            ex = ToolExecutor(st, res)
            pol = TeacherPolicy(ex, rng)
            try:
                outcome = pol.run()
            except Exception as exc:  # recorded, trajectory dropped, never silently patched
                log.exception("teacher failed on %s", r.target)
                stats["teacher_error"] += 1
                continue
            msgs = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": "Plan a solid-state synthesis route.\n" +
                     json.dumps(q.for_llm(), ensure_ascii=False)}]
            msgs += pol.messages
            rec = {"id": hashlib.sha1(f"{seed}:{i}:{r.target}".encode()).hexdigest()[:12], "provenance": PROVENANCE,
                   "target": r.target, "family": r.family, "outcome": outcome, "n_tool_calls": st.step, "messages": msgs}
            files[split].write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
            stats[f"{split}:{outcome}"] += 1
            stats[f"{split}:n"] += 1
            if (i + 1) % 20 == 0:
                log.info("%d/%d trajectories %s", i + 1, len(picks), dict(stats))
    finally:
        for f in files.values():
            f.close()
    manifest = {"provenance": PROVENANCE, "seed": seed, "source_split": "chrono/train",
                "evidence_max_year": max_year, "stats": dict(stats)}
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=400)
    ap.add_argument("--n-val", type=int, default=40)
    a = ap.parse_args()
    print(json.dumps(build(a.n_train, a.n_val), indent=2))
