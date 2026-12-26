"""Stage-selection engine for synthesis thermal schedule construction.

Infers the required thermal stages from target composition, precursors, synthesis
objective (e.g. ceramic powder vs densified pellet), and chemical constraints.

Strictly separates:
1. Literature Reporting Status: What experimental publications explicitly document vs omit.
2. Process Stage Necessity: What the chemical thermodynamics, kinetics, and processing objective demand.
3. Uncertainty & Evidence Tiers: Supported stages vs conditional/optional vs unknown necessity.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Literal

import numpy as np
import xgboost as xgb

from synthesis_planner.chem.formula import parse_formula
from synthesis_planner.models.conditions.features import precursor_class, reaction_features
from synthesis_planner.paths import CHECKPOINT_DIR

CANONICAL_STAGE_ORDER = ("preheating_drying", "calcination", "synthesis_reaction", "sintering", "annealing")

DECOMPOSABLE_SALT_CLASSES = frozenset({
    "carbonate", "oxalate", "organic_salt", "nitrate", "hydroxide", "ammonium"
})


class StageNecessity(str, Enum):
    SUPPORTED = "SUPPORTED"                       # Firm chemical or objective requirement
    CONDITIONAL = "CONDITIONAL"                   # Chemically advisable (e.g. outgassing), but single-step ramp alternative exists
    UNKNOWN = "UNKNOWN"                           # Insufficient evidence to confirm necessity
    NOT_APPLICABLE = "NOT_APPLICABLE"             # Excluded by objective (e.g. powder skips sintering) or containment
    USER_REQUESTED = "USER_REQUESTED"             # Explicitly demanded by user constraint


class LiteratureReportStatus(str, Enum):
    EXPLICITLY_DOCUMENTED = "EXPLICITLY_DOCUMENTED"  # Direct experimental report in literature
    EXPLICITLY_ABSENT = "EXPLICITLY_ABSENT"          # Ruled out by text or objective
    UNREPORTED = "UNREPORTED"                        # Literature does not mention stage (not proof of absence)
    NOT_APPLICABLE = "NOT_APPLICABLE"                # Incompatible with route chemistry


@dataclass
class StageDecision:
    stage: str
    necessity: StageNecessity
    literature_report_probability: float
    justification: str
    evidence_source: str
    uncertainty: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["necessity"] = self.necessity.value
        return d


@dataclass
class StageSelectionResult:
    target: str
    precursors: tuple[str, ...]
    objective: str
    primary_stages: list[str]                     # Supported and User-Requested stages
    conditional_stages: list[str]                 # Advisable but optional stages (e.g. calcination)
    unknown_stages: list[str]                     # Stages with unknown necessity (e.g. unverified annealing)
    excluded_stages: list[str]                    # Not applicable stages
    stage_decisions: dict[str, StageDecision]
    uncertainty_flags: list[str] = field(default_factory=list)
    structural_order_valid: bool = True

    @property
    def stages(self) -> list[str]:
        """Default executable stage sequence (primary + conditional)."""
        combined = set(self.primary_stages) | set(self.conditional_stages)
        return [st for st in CANONICAL_STAGE_ORDER if st in combined]

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "precursors": list(self.precursors),
            "objective": self.objective,
            "primary_stages": self.primary_stages,
            "conditional_stages": self.conditional_stages,
            "unknown_stages": self.unknown_stages,
            "excluded_stages": self.excluded_stages,
            "stages": self.stages,
            "stage_decisions": {k: v.to_dict() for k, v in self.stage_decisions.items()},
            "uncertainty_flags": self.uncertainty_flags,
            "structural_order_valid": self.structural_order_valid,
        }


class StageSelector:
    """Infers required thermal processing stages from target, precursors, and synthesis objective."""

    def __init__(self, checkpoint_dir: Path | None = None):
        if checkpoint_dir is None:
            checkpoint_dir = CHECKPOINT_DIR / "conditions" / "stage_selector_chrono_A"
        self.checkpoint_dir = Path(checkpoint_dir)
        
        self.models: dict[str, xgb.XGBClassifier] = {}
        self.thresholds: dict[str, float] = {
            "calcination": 0.32,
            "synthesis_reaction": 0.21,
            "sintering": 0.25,
            "annealing": 0.15,
        }
        
        if self.checkpoint_dir.exists():
            meta_p = self.checkpoint_dir / "selector_meta.json"
            if meta_p.exists():
                meta = json.loads(meta_p.read_text(encoding="utf-8"))
                self.thresholds.update(meta.get("optimal_thresholds", {}))
                
            for st in ("calcination", "synthesis_reaction", "sintering", "annealing"):
                p = self.checkpoint_dir / f"xgb_select_{st}.json"
                if p.exists():
                    clf = xgb.XGBClassifier()
                    clf.load_model(p)
                    clf.set_params(device="cuda")
                    self.models[st] = clf

    def predict_probabilities(self, target: str, precursors: tuple[str, ...]) -> dict[str, float]:
        """Compute learned empirical probabilities for literature reporting from reaction features."""
        probs = {}
        if not self.models:
            return {st: 0.5 for st in CANONICAL_STAGE_ORDER}
        feats = reaction_features(target, precursors)[np.newaxis, :]
        for st, clf in self.models.items():
            probs[st] = float(clf.predict_proba(feats)[0, 1])
        return probs

    def select_stages(
        self,
        target: str,
        precursors: tuple[str, ...],
        objective: str = "pellet_sintering",
        constraints: dict[str, Any] | None = None,
        explicit_stages: list[str] | None = None,
    ) -> StageSelectionResult:
        """Deduce complete stage sequence, stage reasons, and uncertainty flags.
        
        Objectives:
        - 'pellet_sintering': Dense polycrystalline ceramic solid; requires sintering.
        - 'powder_synthesis': Unagglomerated powder; sintering is NOT APPLICABLE.
        - 'sealed_ampoule_synthesis': Chalcogenides/halides in quartz tube; open calcination is NOT APPLICABLE.
        """
        constraints = constraints or {}
        prec_classes = {p: precursor_class(p) for p in precursors}
        has_outgassing = any(c in DECOMPOSABLE_SALT_CLASSES for c in prec_classes.values())
        
        try:
            target_comp = parse_formula(target).composition.get_el_amt_dict()
            target_els = set(target_comp.keys())
        except Exception:
            target_els = set()

        probs = self.predict_probabilities(target, precursors)
        decisions: dict[str, StageDecision] = {}
        uncertainty: list[str] = []

        is_chalcogenide_or_halide = bool(
            (target_els & {"S", "Se", "Te", "F", "Cl", "Br", "I"}) and not has_outgassing
        ) or all(c in {"elemental", "sulfide", "selenide_telluride", "halide"} for c in prec_classes.values())

        # If user explicitly specified stages, honor them directly
        explicit_set = set(explicit_stages) if explicit_stages else None

        # ---------------------------------------------------------
        # 1. Calcination Decision
        # ---------------------------------------------------------
        if explicit_set and "calcination" in explicit_set:
            decisions["calcination"] = StageDecision(
                stage="calcination",
                necessity=StageNecessity.USER_REQUESTED,
                literature_report_probability=probs.get("calcination", 0.5),
                justification="Explicitly requested by user query.",
                evidence_source="user_constraint",
            )
        elif is_chalcogenide_or_halide:
            decisions["calcination"] = StageDecision(
                stage="calcination",
                necessity=StageNecessity.NOT_APPLICABLE,
                literature_report_probability=probs.get("calcination", 0.0),
                justification="Not applicable: Chalcogenides/halides in sealed tubes do not use open-air calcination.",
                evidence_source="containment_physics",
            )
        elif has_outgassing:
            outgas_precs = [p for p, c in prec_classes.items() if c in DECOMPOSABLE_SALT_CLASSES]
            decisions["calcination"] = StageDecision(
                stage="calcination",
                necessity=StageNecessity.CONDITIONAL,
                literature_report_probability=probs.get("calcination", 0.45),
                justification=(
                    f"Conditional: Precursors contain decomposable salts ({', '.join(outgas_precs)}). "
                    "Pre-calcination is recommended before pellet compaction to release CO2/H2O, "
                    "though slow-ramp reactive sintering is also widely practiced."
                ),
                evidence_source="precursor_chemistry",
                uncertainty="literature_commonly_omits_reporting_calcination_or_uses_single_step_ramp",
            )
        else:
            p_calc = probs.get("calcination", 0.0)
            if p_calc >= 0.60:
                decisions["calcination"] = StageDecision(
                    stage="calcination",
                    necessity=StageNecessity.CONDITIONAL,
                    literature_report_probability=p_calc,
                    justification="Conditional: High literature frequency for oxide pre-reaction despite pure oxide precursors.",
                    evidence_source="literature_model",
                )
            else:
                decisions["calcination"] = StageDecision(
                    stage="calcination",
                    necessity=StageNecessity.NOT_APPLICABLE,
                    literature_report_probability=p_calc,
                    justification="Not applicable: No decomposable salt precursors; direct reaction heating is appropriate.",
                    evidence_source="precursor_chemistry",
                )

        # ---------------------------------------------------------
        # 2. Sintering Decision
        # ---------------------------------------------------------
        if explicit_set and "sintering" in explicit_set:
            decisions["sintering"] = StageDecision(
                stage="sintering",
                necessity=StageNecessity.USER_REQUESTED,
                literature_report_probability=probs.get("sintering", 0.5),
                justification="Explicitly requested by user query.",
                evidence_source="user_constraint",
            )
        elif objective == "powder_synthesis":
            decisions["sintering"] = StageDecision(
                stage="sintering",
                necessity=StageNecessity.NOT_APPLICABLE,
                literature_report_probability=probs.get("sintering", 0.3),
                justification="Not applicable: Objective is loose ceramic powder; pellet densification sintering omitted to prevent grain coarsening.",
                evidence_source="user_objective",
            )
        elif is_chalcogenide_or_halide:
            decisions["sintering"] = StageDecision(
                stage="sintering",
                necessity=StageNecessity.NOT_APPLICABLE,
                literature_report_probability=probs.get("sintering", 0.1),
                justification="Not applicable: Chalcogenides/halides in sealed ampoules undergo direct synthesis without open sintering.",
                evidence_source="containment_physics",
            )
        elif objective == "pellet_sintering":
            decisions["sintering"] = StageDecision(
                stage="sintering",
                necessity=StageNecessity.SUPPORTED,
                literature_report_probability=probs.get("sintering", 0.7),
                justification="Supported: Ceramic pellet densification and single-phase grain growth require high-temperature sintering.",
                evidence_source="process_physics",
            )
        else:
            decisions["sintering"] = StageDecision(
                stage="sintering",
                necessity=StageNecessity.CONDITIONAL,
                literature_report_probability=probs.get("sintering", 0.3),
                justification="Conditional: High-temperature firing dependent on target compaction requirement.",
                evidence_source="literature_model",
            )

        # ---------------------------------------------------------
        # 3. Synthesis Reaction Decision
        # ---------------------------------------------------------
        if explicit_set and "synthesis_reaction" in explicit_set:
            decisions["synthesis_reaction"] = StageDecision(
                stage="synthesis_reaction",
                necessity=StageNecessity.USER_REQUESTED,
                literature_report_probability=probs.get("synthesis_reaction", 0.5),
                justification="Explicitly requested by user query.",
                evidence_source="user_constraint",
            )
        elif is_chalcogenide_or_halide:
            decisions["synthesis_reaction"] = StageDecision(
                stage="synthesis_reaction",
                necessity=StageNecessity.SUPPORTED,
                literature_report_probability=probs.get("synthesis_reaction", 0.8),
                justification="Supported: Primary solid-state diffusion and phase formation in sealed ampoule / inert containment.",
                evidence_source="reaction_physics",
            )
        elif objective == "powder_synthesis" and decisions["calcination"].necessity == StageNecessity.NOT_APPLICABLE:
            decisions["synthesis_reaction"] = StageDecision(
                stage="synthesis_reaction",
                necessity=StageNecessity.SUPPORTED,
                literature_report_probability=probs.get("synthesis_reaction", 0.6),
                justification="Supported: Primary powder reaction step (sintering omitted for powder objective).",
                evidence_source="user_objective",
            )
        else:
            decisions["synthesis_reaction"] = StageDecision(
                stage="synthesis_reaction",
                necessity=StageNecessity.NOT_APPLICABLE,
                literature_report_probability=probs.get("synthesis_reaction", 0.2),
                justification="Not applicable: Ceramic oxide sintering serves as the primary consolidation and reaction heating step.",
                evidence_source="process_physics",
            )

        # ---------------------------------------------------------
        # 4. Annealing Decision
        # ---------------------------------------------------------
        is_cuprate_superconductor = bool(
            {"Cu", "O"} <= target_els and (
                {"Y", "Ba"} <= target_els or {"Bi", "Sr", "Ca"} <= target_els or {"Tl", "Ba", "Ca"} <= target_els
            )
        )
        if explicit_set and "annealing" in explicit_set:
            decisions["annealing"] = StageDecision(
                stage="annealing",
                necessity=StageNecessity.USER_REQUESTED,
                literature_report_probability=probs.get("annealing", 0.5),
                justification="Explicitly requested by user query.",
                evidence_source="user_constraint",
            )
        elif is_cuprate_superconductor:
            decisions["annealing"] = StageDecision(
                stage="annealing",
                necessity=StageNecessity.SUPPORTED,
                literature_report_probability=probs.get("annealing", 0.85),
                justification="Supported: Post-synthesis oxygen annealing in flowing O2 (~450–600 °C) is required for superconductivity.",
                evidence_source="domain_physics",
            )
        elif constraints.get("require_oxygen_annealing"):
            decisions["annealing"] = StageDecision(
                stage="annealing",
                necessity=StageNecessity.SUPPORTED,
                literature_report_probability=probs.get("annealing", 0.6),
                justification="Supported: Explicit constraint requires oxygen stoichiometry equilibration.",
                evidence_source="user_constraint",
            )
        else:
            decisions["annealing"] = StageDecision(
                stage="annealing",
                necessity=StageNecessity.UNKNOWN,
                literature_report_probability=probs.get("annealing", 0.05),
                justification="Unknown: Target defect tolerance and valence tuning are composition-specific; unverified without literature evidence.",
                evidence_source="insufficient_evidence",
                uncertainty="annealing_necessity_unknown_for_this_target",
            )

        # ---------------------------------------------------------
        # Group Stages by Category
        # ---------------------------------------------------------
        primary_stages = [st for st in CANONICAL_STAGE_ORDER if st in decisions and decisions[st].necessity in (StageNecessity.SUPPORTED, StageNecessity.USER_REQUESTED)]
        conditional_stages = [st for st in CANONICAL_STAGE_ORDER if st in decisions and decisions[st].necessity == StageNecessity.CONDITIONAL]
        unknown_stages = [st for st in CANONICAL_STAGE_ORDER if st in decisions and decisions[st].necessity == StageNecessity.UNKNOWN]
        excluded_stages = [st for st in CANONICAL_STAGE_ORDER if st in decisions and decisions[st].necessity == StageNecessity.NOT_APPLICABLE]

        # Verify Structural Stage Order of the executable sequence
        if explicit_stages:
            eval_order = explicit_stages
        else:
            combined = set(primary_stages) | set(conditional_stages)
            eval_order = [st for st in CANONICAL_STAGE_ORDER if st in combined]
        canonical_indices = [CANONICAL_STAGE_ORDER.index(st) for st in eval_order if st in CANONICAL_STAGE_ORDER]
        order_valid = canonical_indices == sorted(canonical_indices)

        for d in decisions.values():
            if d.uncertainty:
                uncertainty.append(d.uncertainty)

        return StageSelectionResult(
            target=target,
            precursors=precursors,
            objective=objective,
            primary_stages=primary_stages,
            conditional_stages=conditional_stages,
            unknown_stages=unknown_stages,
            excluded_stages=excluded_stages,
            stage_decisions=decisions,
            uncertainty_flags=uncertainty,
            structural_order_valid=order_valid,
        )
