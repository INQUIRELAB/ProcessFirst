"""Final synthesis-plan chemistry invariant and consistency verifier.

Guarantees that every final synthesis proposal satisfies:
1. Complete elemental inventory: Every target element has at least one source among precursors
   or permitted environmental reactants.
2. Syntactic validity: All precursor formulas can be correctly parsed.
3. Elemental mass conservation: The balanced reaction strictly conserves all elements.
4. Atmospheric boundary compliance: Required environmental reactants (e.g. O2) are physically
   supplied under the specified atmosphere/containment.
5. Guard-route correspondence: The final precursor set matches the guard-approved route without
   silent omission or substitution during reporting or serialization.

A hard invariant violation takes precedence over all warnings and uncertainties, strictly
blocking actionable recommendation and setting decision status to PHYSICAL_CONFLICT.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from synthesis_planner.chem.formula import (
    FormulaError,
    balance_with_optional,
    chemical_family,
    parse_formula,
)


@dataclass
class PlanInvariantResult:
    valid: bool
    status: str  # "PASS" or "VIOLATION"
    missing_elements: list[str] = field(default_factory=list)
    unparseable_precursors: list[str] = field(default_factory=list)
    balanced_reaction_str: str | None = None
    unsupplied_environmental_reactants: list[str] = field(default_factory=list)
    route_correspondence_errors: list[str] = field(default_factory=list)
    violation_details: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def verify_final_plan_chemistry(
    target: str,
    precursors: list[str] | tuple[str, ...],
    atmosphere: str | None = None,
    containment: str | None = None,
    approved_precursors: list[str] | tuple[str, ...] | None = None,
) -> PlanInvariantResult:
    """Independently verify elemental inventory, reaction balance, and route fidelity.

    Args:
        target: Target composition formula string.
        precursors: Proposed precursor set for the final synthesis schedule.
        atmosphere: Synthesis atmosphere (e.g. 'air', 'vacuum', 'argon_inert', 'flowing_O2').
        containment: Containment vessel (e.g. 'open_flow', 'sealed_ampoule').
        approved_precursors: Optional precursor set previously approved by the physical guard.

    Returns:
        PlanInvariantResult with boolean validity and explicit violation diagnostics.
    """
    violation_details: list[str] = []
    missing_elements: list[str] = []
    unparseable_precursors: list[str] = []
    unsupplied_environmental_reactants: list[str] = []
    route_correspondence_errors: list[str] = []

    # 1. Parse target composition
    try:
        target_parsed = parse_formula(target)
        target_elements = set(target_parsed.elements)
    except Exception as e:
        return PlanInvariantResult(
            valid=False,
            status="VIOLATION",
            violation_details=[f"Target formula '{target}' cannot be parsed: {e}"],
        )

    # 2. Parse all precursors and collect available elements
    available_elements: set[str] = set()
    for p in precursors:
        try:
            p_parsed = parse_formula(p)
            available_elements.update(p_parsed.elements)
        except (FormulaError, Exception):
            unparseable_precursors.append(p)

    if unparseable_precursors:
        violation_details.append(
            f"Precursor formula(s) cannot be parsed: {unparseable_precursors}"
        )

    # 3. Determine permitted environmental reactants
    atm_clean = (atmosphere or "air").strip().lower()
    cont_clean = (containment or "").strip().lower()
    is_sealed = "sealed" in cont_clean or "sealed" in atm_clean

    permitted_env_elements: set[str] = set()
    if not is_sealed:
        if any(ox in atm_clean for ox in ("air", "o2", "oxygen")):
            permitted_env_elements.add("O")

    # 4. Check elemental inventory
    for el in target_elements:
        if el not in available_elements and el not in permitted_env_elements:
            missing_elements.append(el)

    if missing_elements:
        violation_details.append(
            f"Elemental inventory violation: Target element(s) {sorted(missing_elements)} "
            f"have no source in precursor set {list(precursors)}."
        )

    # 5. Check reaction balance and mass conservation
    balanced_rxn_str = None
    if not unparseable_precursors and not missing_elements:
        try:
            balanced = balance_with_optional(
                list(precursors),
                target,
                atmosphere_kind=atm_clean,
                containment_kind=cont_clean,
            )
            if balanced is None:
                violation_details.append(
                    f"Reaction balance failure: Precursors {list(precursors)} cannot be elementally "
                    f"balanced to form target '{target}' under atmosphere '{atmosphere}'."
                )
            else:
                balanced_rxn_str = str(balanced)
                # Verify that environmental reactants in the balanced equation are actually supplied
                for r_name in balanced.reactants:
                    if r_name in ("O2", "O") and "O" not in permitted_env_elements:
                        unsupplied_environmental_reactants.append(r_name)
                        violation_details.append(
                            f"Environmental reactant '{r_name}' is required by the balanced reaction "
                            f"but is not supplied by atmosphere '{atmosphere}' / containment '{containment}'."
                        )
        except Exception as e:
            violation_details.append(f"Reaction balancing exception for {target}: {e}")

    # 6. Check correspondence with guard-approved route
    if approved_precursors is not None:
        if set(precursors) != set(approved_precursors):
            err = (
                f"Route correspondence mismatch: Final displayed precursor set {list(precursors)} "
                f"differs from guard-approved precursor set {list(approved_precursors)}."
            )
            route_correspondence_errors.append(err)
            violation_details.append(err)

    is_valid = len(violation_details) == 0
    return PlanInvariantResult(
        valid=is_valid,
        status="PASS" if is_valid else "VIOLATION",
        missing_elements=sorted(missing_elements),
        unparseable_precursors=unparseable_precursors,
        balanced_reaction_str=balanced_rxn_str,
        unsupplied_environmental_reactants=unsupplied_environmental_reactants,
        route_correspondence_errors=route_correspondence_errors,
        violation_details=violation_details,
    )

