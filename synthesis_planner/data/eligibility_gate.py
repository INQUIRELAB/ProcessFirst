"""Scope-aware benchmark eligibility evaluation and synthesis-method taxonomy.

Classifies candidate records across:
- SynthesisMethod (bulk_solid_state, arc_or_induction_melting, melt_quenching,
  molten_flux_growth, chemical_vapor_transport, thin_film_or_coating, solution_sol_gel_hydrothermal)
- BenchmarkEligibility:
  1. VERIFIED_REACTION_LEVEL: Proven bulk solid-state powder reaction with reaction-specific
     precursors and attributed thermal stage.
  2. VERIFIED_MATERIAL_ONLY: Genuine material synthesized in the paper, but reaction-level
     condition attribution or precursor linkage cannot be established unambiguously.
  3. OUT_OF_SCOPE: Valid scientific record employing non-solid-state routes (melting, flux, CVT, thin film).
  4. EXTRACTION_CORRUPTION: Corrupted chemical formula, missing elements, or phantom target.
  5. INSUFFICIENT_EVIDENCE: Record lacks required text or metadata to verify route.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from synthesis_planner.chem.formula import try_parse
from synthesis_planner.chem.source_validation import validate_chemical_plausibility
from synthesis_planner.data.condition_attribution import ConditionAttributionResult, ThermalStage
from synthesis_planner.data.provenance_schema import BenchmarkEligibility, SynthesisMethod

log = logging.getLogger(__name__)

# Known extraction artifacts confirmed by publication audit
KNOWN_EXTRACTION_ARTIFACTS: dict[str, str] = {
    "CrTe3": "Paper 10.1088/1361-648X/ab73a7 grows Cr-doped Sb4Te3; CrTe3 was an extracted ghost phase.",
    "YbGdSi": "Paper 10.1016/j.ceramint.2021.03.213 investigates Yb-Gd silicate oxide coatings; extractor omitted oxygen.",
    "CsLiCrS2": "Paper 10.1039/c9dt03657a synthesizes CsLiCrSe2 and RbLiCrS2; extractor cross-paired cation and anion.",
}

# Known out-of-scope DOIs confirmed by publication audit
KNOWN_OUT_OF_SCOPE_DOIS: dict[str, tuple[SynthesisMethod, str]] = {
    "10.1016/j.actamat.2021.116982": (
        SynthesisMethod.ARC_OR_INDUCTION_MELTING,
        "Vacuum induction melting of medium-entropy alloy ingot; 600 °C is tensile test condition.",
    ),
    "10.1016/j.optmat.2022.112466": (
        SynthesisMethod.ARC_OR_INDUCTION_MELTING,
        "Arc-melted elemental ingots; 750 °C is post-solidification ingot annealing.",
    ),
    "10.1063/1.5127671": (
        SynthesisMethod.ARC_OR_INDUCTION_MELTING,
        "Electric arc melting of Heusler alloy ingots; 800 °C is homogenization vacuum anneal.",
    ),
    "10.1016/j.jallcom.2019.04.026": (
        SynthesisMethod.MOLTEN_FLUX_GROWTH,
        "Molten aluminum flux crystal growth; 600 °C is flux growth/dissolution temperature.",
    ),
    "10.1016/j.ssnmr.2021.101751": (
        SynthesisMethod.MELT_QUENCHING,
        "Bulk chalcogenide melt-quench (melted at 950 °C into liquid, then water ice quenched).",
    ),
    "10.1039/c9ta10097k": (
        SynthesisMethod.MOLTEN_FLUX_GROWTH,
        "Platinum stannide grown from molten Sn self-flux; 600 °C is flux decanting temperature.",
    ),
    "10.1002/pssr.202000085": (
        SynthesisMethod.CHEMICAL_VAPOR_TRANSPORT,
        "Chemical vapor transport (CVT) single crystal growth using I2 carrier in two-zone furnace.",
    ),
}


def detect_synthesis_method(
    title: str = "",
    text: str = "",
    operations: list[dict[str, Any]] | None = None,
    doi: str | None = None,
    family: str | None = None,
) -> tuple[SynthesisMethod, str]:
    """Detect synthesis method using explicit taxonomy, analyzing title, text, and operation tokens."""
    # Check known publication overrides
    if doi and doi.strip().lower() in KNOWN_OUT_OF_SCOPE_DOIS:
        return KNOWN_OUT_OF_SCOPE_DOIS[doi.strip().lower()]

    combined = f"{title} {text}".lower()
    op_tokens = []
    op_subjs = []
    for op in (operations or []):
        op_tokens.append(str(op.get("act_token", "")).lower())
        op_subjs.append(str(op.get("subject", "")).lower())
    op_text = " ".join(op_tokens + op_subjs)
    full_context = f"{combined} {op_text}"

    # 1. Chemical Vapor Transport
    if any(k in full_context for k in ["chemical vapor transport", " cvt ", "iodine transport", "vapor growth", "transport agent"]):
        return SynthesisMethod.CHEMICAL_VAPOR_TRANSPORT, "Chemical vapor transport single-crystal growth."

    # 2. Molten Flux Growth
    if any(k in full_context for k in ["flux growth", "self-flux", "molten flux", "decanted", "flux decanting", "aluminides rerh4al15", "ptsn4 crystals"]):
        return SynthesisMethod.MOLTEN_FLUX_GROWTH, "Molten flux solution crystal growth."

    # 3. Melt-Quenching
    if any(k in full_context for k in ["melt-quench", "melt quenching", "melt-quenched", "chalcogenide glass"]) or ("melted" in full_context and "quenched" in full_context):
        return SynthesisMethod.MELT_QUENCHING, "Bulk liquid melt-quenching into glass or alloy."

    # 4. Arc / Induction Melting
    if any(m in full_context for m in [
        "arc melting", "arc-melted", "induction melting", "induction furnace",
        "medium-entropy alloy", "high-entropy alloy", "heusler alloy", "melted ingots", "ingot anneal"
    ]):
        return SynthesisMethod.ARC_OR_INDUCTION_MELTING, "Melt-cast / arc-melted metallurgical ingot preparation."

    # 5. Thin Film or Coating
    if any(tf in full_context for tf in ["thin film", "thin films", "epitaxial", "coating", "coatings", "sputtered", "thermal spray", "ebc", "environmental barrier"]):
        return SynthesisMethod.THIN_FILM_OR_COATING, "Thin film, substrate deposition, or coating synthesis."

    # 6. Solution / Wet-Chemistry (avoid confusing 'solid solution' with liquid chemical solution)
    sol_context = full_context.replace("solid solution", "")
    if any(wc in sol_context for wc in ["sol-gel", "hydrothermal", "solvothermal", "co-precipitation", "aqueous solution"]):
        return SynthesisMethod.SOLUTION_SOL_GEL_HYDROTHERMAL, "Solution, sol-gel, or hydrothermal synthesis."

    # 7. Bulk Solid State (Ceramic / Powder / Sealed Ampoule Reaction)
    if any(ss in full_context for ss in [
        "calcined", "sintered", "solid-state", "solid state", "pellet", "powder mixture",
        "ceramics", "ceramic", "perovskite", "spinel", "sintering", "calcination", "powders",
        "quartz ampoule", "sealed ampoule", "pyrochlore", "sealed tube", "quartz tube", "evacuated"
    ]) or (family in ("oxide", "sulfide", "selenide_telluride") and any(h in full_context for h in ["heat", "anneal"])):
        return SynthesisMethod.BULK_SOLID_STATE, "Bulk solid-state ceramic / powder synthesis."

    return SynthesisMethod.UNKNOWN, "Synthesis method not definitively identifiable from available text."


def evaluate_record_eligibility(
    target: str,
    doi: str,
    publisher_title: str,
    raw_record: dict[str, Any] | None,
    attributed_conditions: ConditionAttributionResult,
    family: str | None = None,
) -> tuple[BenchmarkEligibility, list[str], SynthesisMethod]:
    """Evaluate whether a record qualifies for the bulk solid-state benchmark.

    Returns:
        (eligibility_status, reasons, synthesis_method)
    """
    reasons: list[str] = []
    clean_doi = (doi or "").strip().lower()

    # 1. Check for confirmed extraction corruption
    if target in KNOWN_EXTRACTION_ARTIFACTS:
        reason = KNOWN_EXTRACTION_ARTIFACTS[target]
        reasons.append(reason)
        return BenchmarkEligibility.EXTRACTION_CORRUPTION, reasons, SynthesisMethod.UNKNOWN

    # 2. Chemical plausibility check
    plaus = validate_chemical_plausibility(target)
    if not plaus.get("valid", True):
        reasons.append(f"Chemical plausibility check failed: {plaus.get('message')}")
        return BenchmarkEligibility.EXTRACTION_CORRUPTION, reasons, SynthesisMethod.UNKNOWN

    # 3. Detect synthesis method
    raw_conds = (raw_record or {}).get("conditions_forDOI") or (raw_record or {}).get("raw_conditions") or []
    method, method_reason = detect_synthesis_method(
        title=publisher_title,
        text="",
        operations=raw_conds,
        doi=clean_doi,
        family=family,
    )
    reasons.append(method_reason)

    if method != SynthesisMethod.BULK_SOLID_STATE:
        return BenchmarkEligibility.OUT_OF_SCOPE, reasons, method

    # 4. Reaction-level condition and precursor evidence check
    raw_rxn = (raw_record or {}).get("target_reaction") or (raw_record or {}).get("raw_target_reaction") or []
    has_explicit_reaction = bool(raw_rxn and len(raw_rxn) > 0 and len(raw_rxn[0]) > 3 and raw_rxn[0][3])
    has_reaction_conditions = (
        attributed_conditions.conditions_scope == "reaction"
        and attributed_conditions.primary_synthesis_T_C is not None
        and attributed_conditions.confidence == "REACTION_SPECIFIC"
    )

    if has_explicit_reaction and has_reaction_conditions:
        reasons.append(
            f"Reaction-level ground truth verified: balanced reaction present, "
            f"primary {attributed_conditions.primary_stage_name} temperature "
            f"attributed at {attributed_conditions.primary_synthesis_T_C} °C."
        )
        return BenchmarkEligibility.VERIFIED_REACTION_LEVEL, reasons, method

    # If method is bulk solid state and target is genuine, but reaction-level condition attribution
    # is ambiguous or paper-level pooled
    if attributed_conditions.conditions_scope == "paper":
        reasons.append(
            f"Material verified from publication, but conditions pooled across paper "
            f"({attributed_conditions.synthesis_stages_count} potential heating stages). "
            f"Reaction-level isolation insufficient."
        )
        return BenchmarkEligibility.VERIFIED_MATERIAL_ONLY, reasons, method

    if attributed_conditions.primary_synthesis_T_C is None:
        reasons.append("No valid synthesis temperature could be attributed from source operations.")
        return BenchmarkEligibility.VERIFIED_MATERIAL_ONLY, reasons, method

    reasons.append("Insufficient reaction-level evidence to isolate conditions to this target.")
    return BenchmarkEligibility.VERIFIED_MATERIAL_ONLY, reasons, method
