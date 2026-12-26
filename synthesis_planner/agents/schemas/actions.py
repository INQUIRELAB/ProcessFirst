"""Typed planner actions.

Each action the LLM can emit has a Pydantic input model. Tool calls are parsed from the model's
native tool-call format, validated against these models, and rejected (with the validation error
returned to the model as an observation) if invalid. Temperatures are accepted in °C at this
boundary and converted to K inside the experts.
"""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from synthesis_planner.chem.formula import FormulaError, parse_formula


class Action(str, Enum):
    GENERATE_PRECURSORS = "generate_precursors"
    RETRIEVE_EVIDENCE = "retrieve_evidence"
    RESOLVE_EXPERIMENTAL_EVIDENCE = "resolve_experimental_evidence"
    RETRIEVE_MECHANISTIC_ANALOGS = "retrieve_mechanistic_analogs"
    EVALUATE_MECHANISM_TRANSFER = "evaluate_mechanism_transfer"
    EVALUATE_THERMODYNAMICS = "evaluate_thermodynamics"
    EVALUATE_VOLATILITY = "evaluate_volatility"
    EVALUATE_REDOX = "evaluate_redox"
    EVALUATE_KINETICS = "evaluate_kinetics"
    EVALUATE_TRANSPORT = "evaluate_transport"
    PREDICT_PROCESS_CONDITIONS = "predict_process_conditions"
    PREDICT_STAGE_AWARE_SCHEDULE = "predict_stage_aware_schedule"
    EVALUATE_COMPETING_PHASES = "evaluate_competing_phases"
    REVISE_HYPOTHESIS = "revise_hypothesis"
    COMPARE_ROUTES = "compare_routes"
    REQUEST_MISSING_INFORMATION = "request_missing_information"
    RECOMMEND_ROUTE = "recommend_route"
    ABSTAIN = "abstain"


TERMINAL_ACTIONS = {Action.RECOMMEND_ROUTE, Action.ABSTAIN, Action.REQUEST_MISSING_INFORMATION}


def _formula(v: str) -> str:
    try:
        return parse_formula(v).reduced
    except FormulaError as e:
        raise ValueError(f"invalid chemical formula {v!r}: {e}") from e


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RouteRef(_Base):
    route_id: str = Field(description="Identifier of a candidate route in the planner state, e.g. 'R1'.")


class GeneratePrecursorsInput(_Base):
    target: str = Field(description="Target composition, e.g. 'Cu2ZnSnS4'.")
    k: int = Field(10, ge=1, le=25, description="Number of candidate precursor sets.")
    exclude_precursors: list[str] = Field(default_factory=list, description="Precursors to exclude.")

    @field_validator("target")
    @classmethod
    def _target(cls, v: str) -> str:
        return _formula(v)

    @field_validator("exclude_precursors")
    @classmethod
    def _excl(cls, v: list[str]) -> list[str]:
        return [_formula(x) for x in v]


class RetrieveEvidenceInput(_Base):
    query: str = Field(min_length=3, description="Free-text literature query.")
    target: str | None = Field(None, description="Target formula used for leakage exclusion and chemistry filtering.")
    k: int = Field(5, ge=1, le=20)


class ResolveExperimentalEvidenceInput(_Base):
    doi: str | None = Field(None, description="DOI of candidate publication to verify.")
    target: str = Field(description="Target formula, e.g. 'CuInS2', 'NaNbO3', 'Cu2ZnSnS4'.")
    product_form: str | None = Field(None, description="Requested product form: 'powder', 'dense_pellet', 'thin_film'.")
    proposed_precursors: list[str] = Field(default_factory=list, description="Precursors proposed for the reaction.")
    proposed_method: str | None = Field(None, description="Proposed synthesis method family.")
    proposed_T_C: float | None = Field(None, description="Proposed reaction temperature in °C.")


class RetrieveMechanisticAnalogsInput(_Base):
    target: str = Field(description="Target formula to find mechanistic analogs for, e.g. 'Sr2FeMoO6', 'CuGaS2', 'K0.5Na0.5NbO3'.")
    product_form: str | None = Field(None, description="Requested product form: 'powder', 'dense_pellet', 'thin_film'.")
    top_k: int = Field(3, ge=1, le=10, description="Number of analog mechanisms to retrieve.")
    exclude_exact_target: bool = Field(True, description="Strict leakage prevention: if True, exclude mechanisms where source matches target.")


class EvaluateMechanismTransferInput(_Base):
    target: str = Field(description="Target formula to evaluate transfer for.")
    mechanism_id: str = Field(description="Identifier of the mechanism record to transfer, e.g. 'MECH-BaTiO3-SS-01'.")
    product_form: str | None = Field(None, description="Intended product form: 'powder', 'dense_pellet', 'thin_film'.")


class EvaluateThermodynamicsInput(_Base):
    route_id: str
    temperatures_C: list[float] = Field(min_length=1, max_length=20, description="Temperatures in °C.")
    gas_byproducts_allowed: list[str] = Field(default_factory=lambda: ["O2", "CO2", "H2O", "SO2", "N2", "NH3", "H2S", "S2"])


class EvaluateVolatilityInput(_Base):
    route_id: str
    T_C: float = Field(gt=-273.15, lt=3000)
    duration_h: float = Field(gt=0)
    species_of_concern: list[str] = Field(default_factory=list,
                                          description="Elements to evaluate; empty = all elements of target and precursors.")


class EvaluateRedoxInput(_Base):
    route_id: str
    T_C: float = Field(gt=-273.15, lt=3000)
    cation: str | None = Field(None, description="Element whose oxidation state is to be checked; default: all target cations.")


class EvaluateKineticsInput(_Base):
    route_id: str
    model: Literal["D1", "D3", "D4"] = Field(description="Diffusion-controlled solid-state model.")
    particle_radius_um: float | None = Field(None, gt=0)
    D0_m2_s: float | None = Field(None, gt=0, description="Arrhenius pre-factor (must come from evidence or user).")
    Ea_kJ_mol: float | None = Field(None, gt=0)
    parameter_source: str | None = Field(None, description="DOI or 'user' for the kinetic parameters.")


class EvaluateTransportInput(_Base):
    route_id: str
    Da: float | None = Field(None, gt=0, description="Damköhler number k L^2 / D, if known.")
    D_m2_s: float | None = Field(None, gt=0)
    k_per_s: float | None = Field(None, gt=0)
    length_um: float | None = Field(None, gt=0)
    duration_h: float | None = Field(None, gt=0)
    solver: Literal["pinn", "fipy", "mol", "auto"] = "auto"


class PredictProcessConditionsInput(_Base):
    route_id: str


class PredictStageAwareScheduleInput(_Base):
    route_id: str
    objective: Literal["pellet_sintering", "powder_synthesis"] = "pellet_sintering"


class EvaluateCompetingPhasesInput(_Base):
    route_id: str
    T_C: float = Field(gt=-273.15, lt=3000)
    gas_moles_per_mol_target: float | None = Field(
        None, ge=0, description="Moles of atmosphere gas in the closed control volume per mole target (explicit; no default).")


class ReviseHypothesisInput(_Base):
    route_id: str
    reason: str = Field(min_length=5)
    new_precursors: list[str] | None = None
    new_atmosphere: Literal["air", "oxygen", "inert", "vacuum", "reducing_H2", "sulfidizing_H2S", "sulfur_vapour"] | None = None
    new_containment: Literal["open_flow", "static_open", "sealed_ampoule", "vacuum_open"] | None = None
    new_T_C: float | None = Field(None, gt=-273.15, lt=3000)
    new_duration_h: float | None = Field(None, gt=0)
    excess_element: dict[str, float] | None = Field(None, description="Element -> excess mole fraction, e.g. {'S': 0.05}.")

    @field_validator("new_precursors")
    @classmethod
    def _np(cls, v):
        return None if v is None else [_formula(x) for x in v]


class CompareRoutesInput(_Base):
    route_ids: list[str] = Field(min_length=2)


class RequestMissingInformationInput(_Base):
    missing: list[str] = Field(min_length=1, description="Concrete items needed (e.g. 'MP_API_KEY', 'ampoule volume').")
    why: str


class RecommendRouteInput(_Base):
    route_id: str
    justification: str = Field(min_length=20)
    key_risks: list[str] = Field(default_factory=list)


class AbstainInput(_Base):
    reason: str = Field(min_length=10)


INPUT_MODELS: dict[Action, type[BaseModel]] = {
    Action.GENERATE_PRECURSORS: GeneratePrecursorsInput,
    Action.RETRIEVE_EVIDENCE: RetrieveEvidenceInput,
    Action.RESOLVE_EXPERIMENTAL_EVIDENCE: ResolveExperimentalEvidenceInput,
    Action.RETRIEVE_MECHANISTIC_ANALOGS: RetrieveMechanisticAnalogsInput,
    Action.EVALUATE_MECHANISM_TRANSFER: EvaluateMechanismTransferInput,
    Action.EVALUATE_THERMODYNAMICS: EvaluateThermodynamicsInput,
    Action.EVALUATE_VOLATILITY: EvaluateVolatilityInput,
    Action.EVALUATE_REDOX: EvaluateRedoxInput,
    Action.EVALUATE_KINETICS: EvaluateKineticsInput,
    Action.EVALUATE_TRANSPORT: EvaluateTransportInput,
    Action.PREDICT_PROCESS_CONDITIONS: PredictProcessConditionsInput,
    Action.PREDICT_STAGE_AWARE_SCHEDULE: PredictStageAwareScheduleInput,
    Action.EVALUATE_COMPETING_PHASES: EvaluateCompetingPhasesInput,
    Action.REVISE_HYPOTHESIS: ReviseHypothesisInput,
    Action.COMPARE_ROUTES: CompareRoutesInput,
    Action.REQUEST_MISSING_INFORMATION: RequestMissingInformationInput,
    Action.RECOMMEND_ROUTE: RecommendRouteInput,
    Action.ABSTAIN: AbstainInput,
}

DESCRIPTIONS: dict[Action, str] = {
    Action.GENERATE_PRECURSORS: "Propose ranked precursor sets for a target with a trained precursor model; creates candidate routes.",
    Action.RETRIEVE_EVIDENCE: "Hybrid BM25+dense search over text-mined synthesis records; returns DOIs and snippets.",
    Action.RESOLVE_EXPERIMENTAL_EVIDENCE: "Resolve paper metadata, verify actual methods text, and perform claim-to-source matching (exact vs related vs model-adapted).",
    Action.RETRIEVE_MECHANISTIC_ANALOGS: "Find experimental reaction mechanisms from structurally or chemically related analog materials with strict leakage prevention.",
    Action.EVALUATE_MECHANISM_TRANSFER: "Evaluate physical transferability (redox, volatility, Tammann scaling, intermediates) of an analog mechanism to a target material.",
    Action.EVALUATE_THERMODYNAMICS: "Reaction Gibbs energy vs temperature from NIST-JANAF for a route's balanced reaction.",
    Action.EVALUATE_VOLATILITY: "Equilibrium vapour pressures of route species and bounded mass-loss estimates for the containment.",
    Action.EVALUATE_REDOX: "Oxygen/sulfur chemical potential set by the atmosphere and the stable phase of each cation.",
    Action.EVALUATE_KINETICS: "Diffusion-controlled conversion vs time from user/evidence kinetic parameters (no defaults).",
    Action.EVALUATE_TRANSPORT: "Reaction-diffusion penetration in a pellet/layer (validated PINN surrogate or FV/MOL solvers).",
    Action.PREDICT_PROCESS_CONDITIONS: "Predict heating temperature/time quantiles and atmosphere from a learned model.",
    Action.PREDICT_STAGE_AWARE_SCHEDULE: "Predict stage-aware thermal schedule (calcination, sintering, reaction, annealing) with calibrated intervals and physical checks.",
    Action.EVALUATE_COMPETING_PHASES: "Closed-system Gibbs minimisation at T to find equilibrium phases for the route's inventory.",
    Action.REVISE_HYPOTHESIS: "Create a revised route (precursors/atmosphere/containment/T/excess) in response to a finding.",
    Action.COMPARE_ROUTES: "Side-by-side comparison of evaluated routes, including the calibrated impurity-report risk.",
    Action.REQUEST_MISSING_INFORMATION: "Stop and ask the user for specific missing inputs required for a sound assessment.",
    Action.RECOMMEND_ROUTE: "Final recommendation (blocked unless mandatory checks pass). Output is a prediction requiring human review.",
    Action.ABSTAIN: "Decline to recommend because evidence or physics support is insufficient.",
}


def tool_schemas(exclude: frozenset[Action] = frozenset()) -> list[dict]:
    """OpenAI/Qwen-style function schemas for the chat template."""
    out = []
    for a, m in INPUT_MODELS.items():
        if a in exclude:
            continue
        s = m.model_json_schema()
        s.pop("title", None)
        out.append({"type": "function", "function": {"name": a.value, "description": DESCRIPTIONS[a], "parameters": s}})
    return out
