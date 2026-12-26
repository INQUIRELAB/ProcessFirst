"""Reaction-level condition attribution procedure.

Associates experimental operations with distinct thermal processing stages,
distinguishing synthesis, calcination, sintering, annealing, melting, crystal growth,
flux decanting, and characterization/testing temperatures.

Preserves multi-stage thermal sequences and records source provenance for every assigned stage.
Explicitly uses UNKNOWN when reaction-specific thermal conditions cannot be established.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any

from synthesis_planner.data.provenance_schema import AttributedThermalStage, ThermalStage

log = logging.getLogger(__name__)

# Temperature unit conversion to Celsius
TEMP_CONVERSIONS: dict[str, Any] = {
    "°C": lambda v: float(v),
    "degC": lambda v: float(v),
    "C": lambda v: float(v),
    "K": lambda v: float(v) - 273.15,
    "degK": lambda v: float(v) - 273.15,
    "°F": lambda v: (float(v) - 32.0) * 5.0 / 9.0,
}

# Time unit conversion to hours
TIME_CONVERSIONS: dict[str, float] = {
    "h": 1.0, "hr": 1.0, "hrs": 1.0, "hour": 1.0, "hours": 1.0,
    "min": 1.0 / 60.0, "mins": 1.0 / 60.0, "minute": 1.0 / 60.0, "minutes": 1.0 / 60.0,
    "s": 1.0 / 3600.0, "sec": 1.0 / 3600.0, "second": 1.0 / 3600.0, "seconds": 1.0 / 3600.0,
    "d": 24.0, "day": 24.0, "days": 24.0,
}

# Keywords indicating characterization, physical testing, or non-synthesis operations
CHARACTERIZATION_KEYWORDS = frozenset({
    "tensile", "dielectric", "characterization", "hardness", "testing",
    "measurement", "friction", "p × e", "p-e", "xanes", "xrd", "optical",
    "bandgap", "conductivity", "magnetocaloric", "corrosion", "wear",
    "deformation", "mechanical", "strain", "test", "cyclic",
})

MELTING_KEYWORDS = frozenset({
    "melted", "melting", "arc", "induction", "arc-melted", "crucible", "ingot", "cast", "casting",
})

CRYSTAL_GROWTH_KEYWORDS = frozenset({
    "grown", "growth", "cvt", "transport", "bridgman", "czochralski", "vapor",
})

FLUX_KEYWORDS = frozenset({
    "decanted", "decanting", "centrifuged", "flux",
})

CALCINATION_KEYWORDS = frozenset({
    "calcined", "calcining", "calcination", "precalcined", "pre-calcined", "decarbonated",
})

SINTERING_KEYWORDS = frozenset({
    "sintered", "sintering", "densified", "densification", "sps", "spark plasma", "hot pressed",
})

ANNEALING_KEYWORDS = frozenset({
    "annealed", "annealing", "homogenized", "homogenization", "aged", "aging",
})


def classify_operation_stage(act_type: str, act_token: str, subject: str) -> ThermalStage:
    """Classify an operation into a specific thermal processing stage."""
    act_type_lower = act_type.lower()
    tok_lower = act_token.lower()
    subj_lower = subject.lower()
    combined_text = f"{tok_lower} {subj_lower}"

    # 1. Check for characterization / testing operations (never a synthesis stage)
    if any(kw in combined_text for kw in CHARACTERIZATION_KEYWORDS):
        return ThermalStage.CHARACTERIZATION_TESTING

    # 2. Check for flux decanting / removal
    if any(kw in combined_text for kw in FLUX_KEYWORDS) and ("decant" in combined_text or "centrifug" in combined_text):
        return ThermalStage.FLUX_DECANTING

    # 3. Check for melting operations (arc, induction, melt casting)
    if any(kw in combined_text for kw in MELTING_KEYWORDS) and ("melt" in combined_text or "cast" in combined_text):
        return ThermalStage.MELTING

    # 4. Check for vapor transport or single-crystal growth
    if any(kw in combined_text for kw in CRYSTAL_GROWTH_KEYWORDS) and ("grow" in combined_text or "transport" in combined_text):
        return ThermalStage.CRYSTAL_GROWTH

    # 5. Check for calcination
    if any(kw in combined_text for kw in CALCINATION_KEYWORDS):
        return ThermalStage.CALCINATION

    # 6. Check for sintering
    if any(kw in combined_text for kw in SINTERING_KEYWORDS):
        return ThermalStage.SINTERING

    # 7. Check for post-solidification annealing / homogenization
    if any(kw in combined_text for kw in ANNEALING_KEYWORDS):
        return ThermalStage.ANNEALING

    # 8. Check for preheating / drying
    if "preheat" in combined_text or "dri" in combined_text or "dry" in combined_text:
        return ThermalStage.PREHEATING_DRYING

    # 9. General heating / solid-state reaction
    if act_type_lower == "heating" or any(w in tok_lower for w in ["heat", "treated", "reacted", "maintained", "held"]):
        return ThermalStage.SYNTHESIS_REACTION

    return ThermalStage.UNKNOWN


@dataclass
class ConditionAttributionResult:
    """Structured result of reaction-level condition attribution."""
    thermal_stages: list[AttributedThermalStage] = field(default_factory=list)
    primary_synthesis_T_C: float | None = None
    primary_stage_name: str | None = None
    synthesis_stages_count: int = 0
    characterization_stages_count: int = 0
    conditions_scope: str = "unknown"  # "reaction" | "paper" | "unknown"
    confidence: str = "UNKNOWN"        # "REACTION_SPECIFIC" | "AMBIGUOUS_PAPER_LEVEL" | "UNKNOWN"
    attribution_notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "thermal_stages": [s.to_dict() for s in self.thermal_stages],
            "primary_synthesis_T_C": self.primary_synthesis_T_C,
            "primary_stage_name": self.primary_stage_name,
            "synthesis_stages_count": self.synthesis_stages_count,
            "characterization_stages_count": self.characterization_stages_count,
            "conditions_scope": self.conditions_scope,
            "confidence": self.confidence,
            "attribution_notes": self.attribution_notes,
        }


def parse_temperature_values(temp_entries: list[dict[str, Any]]) -> tuple[float | None, tuple[float, float] | None]:
    """Parse temperature values and convert to Celsius."""
    if not temp_entries:
        return None, None

    all_c_temps: list[float] = []
    for entry in temp_entries:
        unit = str(entry.get("units", "°C")).strip()
        conv = TEMP_CONVERSIONS.get(unit)
        if conv is None:
            # Fallback for common variants
            if "k" in unit.lower():
                conv = lambda v: float(v) - 273.15
            elif "c" in unit.lower():
                conv = lambda v: float(v)
            else:
                continue

        raw_vals = entry.get("values") or []
        if not raw_vals:
            if entry.get("max") is not None:
                raw_vals = [entry["max"]]
            elif entry.get("min") is not None:
                raw_vals = [entry["min"]]

        for v in raw_vals:
            try:
                num = float(v)
                if not math.isnan(num):
                    all_c_temps.append(conv(num))
            except (ValueError, TypeError):
                continue

    if not all_c_temps:
        return None, None

    min_t = min(all_c_temps)
    max_t = max(all_c_temps)
    if min_t == max_t:
        return round(max_t, 2), None
    return round(max_t, 2), (round(min_t, 2), round(max_t, 2))


def parse_time_values(time_entries: list[dict[str, Any]]) -> float | None:
    """Parse time values and convert to hours."""
    if not time_entries:
        return None

    all_hours: list[float] = []
    for entry in time_entries:
        unit = str(entry.get("units", "h")).strip().lower()
        conv = TIME_CONVERSIONS.get(unit, 1.0)
        raw_vals = entry.get("values") or []
        if not raw_vals:
            if entry.get("max") is not None:
                raw_vals = [entry["max"]]
        for v in raw_vals:
            try:
                num = float(v)
                if not math.isnan(num):
                    all_hours.append(num * conv)
            except (ValueError, TypeError):
                continue

    return round(max(all_hours), 2) if all_hours else None


def attribute_conditions_from_raw(
    raw_conditions: list[dict[str, Any]],
    target_formula: str,
    target_reaction_str: str | None = None,
    source_name: str = "B",
) -> ConditionAttributionResult:
    """Attribute conditions across operations with reaction-level linking."""
    res = ConditionAttributionResult()
    if not raw_conditions:
        res.attribution_notes.append("No raw operations found in source record.")
        res.conditions_scope = "unknown"
        res.confidence = "UNKNOWN"
        return res

    attributed_stages: list[AttributedThermalStage] = []

    for idx, c in enumerate(raw_conditions):
        act_type = str(c.get("act_type", ""))
        act_token = str(c.get("act_token", ""))
        subject = str(c.get("subject", "")).strip()

        temp_c, temp_range = parse_temperature_values(c.get("temp_values", []))
        time_h = parse_time_values(c.get("time_values", []))

        stage_type = classify_operation_stage(act_type, act_token, subject)

        # Determine if stage is synthesis-eligible
        is_synth = stage_type in (
            ThermalStage.CALCINATION,
            ThermalStage.SINTERING,
            ThermalStage.SYNTHESIS_REACTION,
        )

        stage = AttributedThermalStage(
            stage_type=stage_type,
            temperature_C=temp_c,
            temperature_range=temp_range,
            time_h=time_h,
            act_token=act_token,
            subject=subject,
            provenance_path=f"{source_name}:conditions_forDOI[{idx}]",
            is_synthesis_eligible=is_synth,
        )
        attributed_stages.append(stage)

    res.thermal_stages = attributed_stages

    # Count categories
    synth_stages = [s for s in attributed_stages if s.is_synthesis_eligible and s.temperature_C is not None]
    char_stages = [s for s in attributed_stages if s.stage_type == ThermalStage.CHARACTERIZATION_TESTING]
    res.synthesis_stages_count = len(synth_stages)
    res.characterization_stages_count = len(char_stages)

    # Reaction-specific linkage assessment
    # If source record has an explicit target reaction balancing to target
    has_reaction_link = bool(target_reaction_str and len(target_reaction_str.strip()) > 0)

    # Check for multiple thermal stages within genuine synthesis
    calcinations = [s for s in synth_stages if s.stage_type == ThermalStage.CALCINATION]
    sinterings = [s for s in synth_stages if s.stage_type == ThermalStage.SINTERING]
    reactions = [s for s in synth_stages if s.stage_type == ThermalStage.SYNTHESIS_REACTION]

    if not synth_stages:
        # No eligible synthesis temperatures found (e.g. all testing or arc melting)
        res.primary_synthesis_T_C = None
        res.primary_stage_name = None
        res.conditions_scope = "paper" if attributed_stages else "unknown"
        res.confidence = "UNKNOWN"
        res.attribution_notes.append("No valid synthesis heating stage with temperature recorded.")
        return res

    # Assign primary synthesis temperature:
    # Prefer sintering if present, else final reaction/calcination
    primary_stage: AttributedThermalStage
    if sinterings:
        primary_stage = max(sinterings, key=lambda s: s.temperature_C or 0.0)
    elif calcinations:
        primary_stage = max(calcinations, key=lambda s: s.temperature_C or 0.0)
    else:
        primary_stage = max(reactions, key=lambda s: s.temperature_C or 0.0)

    res.primary_synthesis_T_C = primary_stage.temperature_C
    res.primary_stage_name = primary_stage.stage_type.value

    if has_reaction_link and len(synth_stages) <= 3:
        res.conditions_scope = "reaction"
        res.confidence = "REACTION_SPECIFIC"
        res.attribution_notes.append(
            f"Reaction-level linkage confirmed via reaction '{target_reaction_str}'; "
            f"attributed primary {primary_stage.stage_type.value} at {primary_stage.temperature_C} °C."
        )
    else:
        res.conditions_scope = "paper"
        res.confidence = "AMBIGUOUS_PAPER_LEVEL"
        res.attribution_notes.append(
            f"Conditions pooled across publication without reaction-specific isolation "
            f"({len(synth_stages)} candidate synthesis operations detected)."
        )

    return res

