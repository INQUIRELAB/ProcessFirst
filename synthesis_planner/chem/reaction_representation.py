"""Scientifically Rigorous Chemical Reaction Representation and Stoichiometric Validation.

Enforces clear physical separation between:
A. Atom-balanced overall chemical reactions (is_atom_balanced=True, strict elemental conservation).
B. Proposed reaction-network steps (elementary or intermediate transformations).
C. Experimental processing descriptions with incomplete byproduct chemistry
   (is_atom_balanced=False, e.g., sol-gel / solution routes using acetates, chlorides,
   thiourea where gaseous/liquid off-gases are not fabricated).
"""

from __future__ import annotations

import logging
import re
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from synthesis_planner.chem.formula import FormulaError, parse_formula, try_parse

log = logging.getLogger(__name__)


class ReactionClass(str, Enum):
    """Categorization of chemical process representation."""
    ATOM_BALANCED_REACTION = "ATOM_BALANCED_REACTION"
    REACTION_NETWORK_STEP = "REACTION_NETWORK_STEP"
    PROCESSING_DESCRIPTION_UNRESOLVED_STOICHIOMETRY = "PROCESSING_DESCRIPTION_UNRESOLVED_STOICHIOMETRY"


class ValidatedReactionRepresentation:
    """Rigorous chemical reaction or processing specification."""

    def __init__(
        self,
        display_string: str,
        reaction_class: ReactionClass,
        is_atom_balanced: bool,
        reactants: Dict[str, float],
        products: Dict[str, float],
        elemental_conservation: Dict[str, Dict[str, float]],
        unresolved_elements: Optional[List[str]] = None,
        notes: str = "",
    ):
        self.display_string = display_string
        self.reaction_class = reaction_class
        self.is_atom_balanced = is_atom_balanced
        self.reactants = reactants
        self.products = products
        self.elemental_conservation = elemental_conservation
        self.unresolved_elements = unresolved_elements or []
        self.notes = notes

    def to_dict(self) -> Dict[str, Any]:
        return {
            "display_string": self.display_string,
            "reaction_class": self.reaction_class.value,
            "is_atom_balanced": self.is_atom_balanced,
            "reactants": self.reactants,
            "products": self.products,
            "elemental_conservation": self.elemental_conservation,
            "unresolved_elements": self.unresolved_elements,
            "notes": self.notes,
        }

    def __repr__(self) -> str:
        tag = "[BALANCED]" if self.is_atom_balanced else "[UNRESOLVED_STOICHIOMETRY]"
        return f"<ValidatedReaction {tag} {self.display_string}>"


def parse_equation_sides(eq_str: str) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Parse a chemical reaction string '2 A + 3 B -> 1 C + 4 D' into reactant and product coefficients."""
    # Split by ->, ==, or =
    sep = "->" if "->" in eq_str else ("==" if "==" in eq_str else "=")
    if sep not in eq_str:
        raise ValueError(f"No valid reaction separator ('->', '==', '=') found in {eq_str!r}")

    lhs_str, rhs_str = eq_str.split(sep, 1)

    def _parse_side(side_str: str) -> Dict[str, float]:
        species_dict: Dict[str, float] = {}
        tokens = [t.strip() for t in side_str.split("+") if t.strip()]
        for tok in tokens:
            m = re.match(r"^([\d\.]+)\s*(.+)$", tok)
            if m:
                coeff = float(m.group(1))
                spec = m.group(2).strip()
            else:
                coeff = 1.0
                spec = tok.strip()
            # Remove phase suffixes like (s), (cr), (g), (film) for formula parsing
            clean_spec = re.sub(r"\((?:cr|s|g|l|film|aq|solid)\)", "", spec).strip()
            species_dict[clean_spec] = species_dict.get(clean_spec, 0.0) + coeff
        return species_dict

    return _parse_side(lhs_str), _parse_side(rhs_str)


def validate_reaction_stoichiometry(
    equation_string: str,
    target_formula: Optional[str] = None,
    allow_unresolved_byproducts: bool = True,
    tol: float = 1e-4,
) -> ValidatedReactionRepresentation:
    """Validate atom conservation and classify reaction into balanced equation vs processing description."""
    try:
        reactants, products = parse_equation_sides(equation_string)
    except Exception as e:
        # If unparseable as an equation, treat as raw processing description
        return ValidatedReactionRepresentation(
            display_string=f"Processing Description: {equation_string} [unresolved stoichiometry]",
            reaction_class=ReactionClass.PROCESSING_DESCRIPTION_UNRESOLVED_STOICHIOMETRY,
            is_atom_balanced=False,
            reactants={},
            products={},
            elemental_conservation={},
            unresolved_elements=[],
            notes=f"Could not parse reaction syntax ({e}).",
        )

    # Compute elemental counts on LHS and RHS
    lhs_elements: Dict[str, float] = {}
    rhs_elements: Dict[str, float] = {}
    parse_errors: List[str] = []

    for spec, coeff in reactants.items():
        try:
            p = parse_formula(spec)
            for el, count in p.composition.items():
                el_str = str(el)
                lhs_elements[el_str] = lhs_elements.get(el_str, 0.0) + coeff * count
        except FormulaError as e:
            parse_errors.append(f"Reactant {spec}: {e}")

    for spec, coeff in products.items():
        try:
            p = parse_formula(spec)
            for el, count in p.composition.items():
                el_str = str(el)
                rhs_elements[el_str] = rhs_elements.get(el_str, 0.0) + coeff * count
        except FormulaError as e:
            parse_errors.append(f"Product {spec}: {e}")

    # Determine conservation across all participating elements
    all_elements = set(lhs_elements.keys()).union(rhs_elements.keys())
    conservation: Dict[str, Dict[str, float]] = {}
    unresolved: List[str] = []

    for el in sorted(all_elements):
        el_str = str(el)
        lhs_count = lhs_elements.get(el_str, 0.0)
        rhs_count = rhs_elements.get(el_str, 0.0)
        diff = round(lhs_count - rhs_count, 6)
        conservation[el_str] = {"lhs": lhs_count, "rhs": rhs_count, "diff": diff}
        if abs(diff) > tol:
            unresolved.append(el_str)

    is_balanced = (len(unresolved) == 0 and len(parse_errors) == 0)

    if is_balanced:
        # Reconstruct standard balanced display string
        r_parts = [f"{c:g} {s}" if c != 1.0 else s for s, c in reactants.items()]
        p_parts = [f"{c:g} {s}" if c != 1.0 else s for s, c in products.items()]
        bal_str = f"{' + '.join(r_parts)} -> {' + '.join(p_parts)}"
        return ValidatedReactionRepresentation(
            display_string=bal_str,
            reaction_class=ReactionClass.ATOM_BALANCED_REACTION,
            is_atom_balanced=True,
            reactants=reactants,
            products=products,
            elemental_conservation=conservation,
            unresolved_elements=[],
            notes="Elemental conservation strictly verified for all species.",
        )
    else:
        # Chemical processing description with incomplete byproduct chemistry
        # Check if metal stoichiometry matches target
        target_metal_balanced = True
        if target_formula:
            try:
                t_p = parse_formula(target_formula)
                metals = [str(el) for el in t_p.elements if str(el) not in ("C", "H", "N", "O", "S", "Cl", "F", "Br")]
                for m in metals:
                    if abs(lhs_elements.get(m, 0.0) - rhs_elements.get(m, 0.0)) > tol:
                        target_metal_balanced = False
            except Exception:
                pass

        r_parts = [f"{c:g} {s}" if c != 1.0 else s for s, c in reactants.items()]
        p_parts = [f"{c:g} {s}" if c != 1.0 else s for s, c in products.items()]
        proc_str = (
            f"Processing Description: {' + '.join(r_parts)} -> {' + '.join(p_parts)} "
            f"(byproduct chemistry of {', '.join(unresolved)} is unresolved)"
        )
        notes = (
            f"Reaction is not atom-balanced across elements: {unresolved}. "
            f"Target metal balance is {'satisfied' if target_metal_balanced else 'imbalanced'}. "
            "Reported as processing description to prevent fabricating unverified volatile byproducts."
        )

        return ValidatedReactionRepresentation(
            display_string=proc_str,
            reaction_class=ReactionClass.PROCESSING_DESCRIPTION_UNRESOLVED_STOICHIOMETRY,
            is_atom_balanced=False,
            reactants=reactants,
            products=products,
            elemental_conservation=conservation,
            unresolved_elements=unresolved,
            notes=notes,
        )


def construct_solution_processing_description(
    target: str,
    precursors: List[str],
    method_name: str = "sol-gel spin coating",
    anneal_T_C: Optional[float] = None,
) -> ValidatedReactionRepresentation:
    """Build a scientifically honest solution processing description for complex precursor inks.

    Ensures correct cation ratio (e.g. 2 Cu, 1 Zn, 1 Sn, 4 S for Cu2ZnSnS4) without
    fabricating unverified gas/liquid byproducts.
    """
    clean_target = target.replace("(cr)", "").replace("(s)", "").strip()
    p_target, _ = try_parse(clean_target)

    # Estimate required precursor stoichiometry to match target cations
    reactants_coeffs: Dict[str, float] = {}
    if p_target:
        comp = p_target.composition
        for prec in precursors:
            clean_prec = prec.replace("(cr)", "").replace("(s)", "").strip()
            p_prec, _ = try_parse(clean_prec)
            if not p_prec:
                reactants_coeffs[clean_prec] = 1.0
                continue

            # Find matching primary element
            primary_el = None
            for el in p_prec.elements:
                if el in comp and el not in ("C", "H", "O", "N", "Cl"):
                    primary_el = el
                    break

            if primary_el:
                target_count = comp[primary_el]
                prec_count = p_prec.composition.get(primary_el, 1.0)
                reactants_coeffs[clean_prec] = round(target_count / prec_count, 4)
            else:
                # E.g. Thiourea SC(NH2)2 supplying S
                if "S" in comp and "S" in p_prec.elements:
                    target_s = comp["S"]
                    prec_s = p_prec.composition.get("S", 1.0)
                    reactants_coeffs[clean_prec] = round(target_s / prec_s, 4)
                else:
                    reactants_coeffs[clean_prec] = 1.0
    else:
        reactants_coeffs = {p: 1.0 for p in precursors}

    r_tokens = [f"{c:g} {s}" if c != 1.0 else s for s, c in reactants_coeffs.items()]
    t_str = f" at {anneal_T_C:.0f} °C" if anneal_T_C else ""
    disp = (
        f"Processing Description: Deposition of precursor ink ({' + '.join(r_tokens)}) "
        f"followed by thermal anneal{t_str} -> {clean_target}(film) [volatile byproducts unresolved]"
    )

    dummy_eq = f"{' + '.join(r_tokens)} -> 1 {clean_target}"
    return validate_reaction_stoichiometry(dummy_eq, target_formula=clean_target)
