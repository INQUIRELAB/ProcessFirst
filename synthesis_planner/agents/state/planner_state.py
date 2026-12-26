"""Planner state: user query, candidate routes (each with its own PhysicalState), check results,
retrieved evidence and the action log. Serialisable to JSON for traces.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from synthesis_planner.agents.state.physical_state import Atmosphere, Containment, PhysicalState, ThermalStep


class UserQuery(BaseModel):
    target: str
    atmosphere: Atmosphere | None = None
    containment: Containment | None = None
    source_atmosphere: Atmosphere | None = None
    atmosphere_provenance: str | None = None
    max_T_C: float | None = None
    available_precursors: list[str] | None = None
    excluded_precursors: list[str] = Field(default_factory=list)
    sample_mass_g: float | None = Field(None, gt=0)
    exposed_area_cm2: float | None = Field(None, gt=0)
    notes: str = ""
    evaluation_exclude_dois: list[str] = Field(default_factory=list,
                                               description="DOIs hidden from retrieval (leakage control in benchmarks)")
    evaluation_max_year: int | None = Field(None, description="only evidence published up to this year is "
                                                              "retrievable (time-respecting benchmarks)")

    def for_llm(self, exclude: set[str] = frozenset()) -> dict:
        """The query as shown to the LLM: evaluation-only controls are never revealed."""
        return self.model_dump(exclude=set(EVALUATION_FIELDS) | set(exclude), exclude_none=True)


EVALUATION_FIELDS = frozenset({"evaluation_exclude_dois", "evaluation_max_year"})


class CheckRecord(BaseModel):
    expert: str
    status: str                 # ok | missing_data | not_applicable | failed | blocked ...
    verdict: Literal["pass", "warn", "fail", "unknown"]
    summary: str
    step: int
    details: dict[str, Any] = Field(default_factory=dict)


class Route(BaseModel):
    route_id: str
    precursors: list[str]
    reaction: dict[str, dict[str, float]] | None = None   # {"reactants": {...}, "products": {...}}
    state: PhysicalState
    parent_id: str | None = None
    revision_reason: str | None = None
    excess_element: dict[str, float] = Field(default_factory=dict)
    origin: str = "precursor_model"
    model_score: float | None = None
    checks: dict[str, CheckRecord] = Field(default_factory=dict)

    @property
    def T_C(self) -> float | None:
        return self.state.thermal_history[-1].T_C if self.state.thermal_history else None


class EvidenceItem(BaseModel):
    doi: str
    doc_id: str
    target: str | None
    year: float | None
    snippet: str
    score: float
    meta: dict[str, Any] = Field(default_factory=dict)


class ActionLog(BaseModel):
    step: int
    action: str
    arguments: dict[str, Any]
    valid: bool
    observation: dict[str, Any]
    guard_messages: list[str] = Field(default_factory=list)


class PlannerState(BaseModel):
    query: UserQuery
    routes: dict[str, Route] = Field(default_factory=dict)
    evidence: list[EvidenceItem] = Field(default_factory=list)
    log: list[ActionLog] = Field(default_factory=list)
    step: int = 0
    terminal: dict[str, Any] | None = None
    next_route_index: int = 1
    hard_blocked_routes: dict[str, list[str]] = Field(default_factory=dict)
    recovered_routes: list[str] = Field(default_factory=list)
    recovery_history: list[dict[str, Any]] = Field(default_factory=list)
    candidate_evaluations_count: int = 0
    revisions_count: int = 0

    def new_route_id(self) -> str:
        rid = f"R{self.next_route_index}"
        self.next_route_index += 1
        return rid

    def new_physical_state(self, precursors_mol: dict[str, float], T_C: float | None, duration_h: float | None) -> PhysicalState:
        from synthesis_planner.agents.state.physical_state import PhaseAmount
        st = PhysicalState(target=self.query.target,
                           precursors=[PhaseAmount(formula=f, moles=n) for f, n in precursors_mol.items()],
                           atmosphere=self.query.atmosphere, containment=self.query.containment)
        if T_C is not None and duration_h is not None:
            st.thermal_history = [ThermalStep(T_C=T_C, duration_h=duration_h)]
        st.initialise_inventory()
        return st

    def route(self, route_id: str) -> Route:
        if route_id not in self.routes:
            raise KeyError(f"unknown route_id {route_id!r}; known: {sorted(self.routes)}")
        return self.routes[route_id]

    def summary(self) -> dict:
        """Compact state view given to the LLM after every observation."""
        return {
            "target": self.query.target,
            "user_constraints": self.query.for_llm(exclude={"target", "notes"}),
            "routes": {rid: {"precursors": r.precursors, "T_C": r.T_C,
                             "duration_h": r.state.thermal_history[-1].duration_h if r.state.thermal_history else None,
                             "atmosphere": r.state.atmosphere.kind if r.state.atmosphere else None,
                             "containment": r.state.containment.kind if r.state.containment else None,
                             "excess": r.excess_element or None, "parent": r.parent_id,
                             "checks": {k: f"{c.verdict}: {c.summary[:160]}" for k, c in r.checks.items()}}
                       for rid, r in self.routes.items()},
            "n_evidence": len(self.evidence),
            "step": self.step,
        }
