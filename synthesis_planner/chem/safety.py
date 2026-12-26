"""Chemical safety envelopes and laboratory hazard screening.

Filters out physically dangerous, pyrophoric, or toxic reaction proposals:
1. Pyrophoric metals: Pure metallic rare-earths (Er, La, Nd, etc.) and alkali metals (Li, Na, K)
   in high-temperature oxidizing/air environments for oxide syntheses.
2. Hazardous / explosive reagent combinations.
3. Uncontained toxic vapor generation without adequate scrubbing.
"""

from __future__ import annotations

import logging
import re
from typing import Final

from synthesis_planner.chem.formula import parse_formula, try_parse

log = logging.getLogger(__name__)

# Highly reactive / pyrophoric pure elemental metals in air at elevated temperatures
PYROPHORIC_REACTIVE_ELEMENTS: Final[frozenset[str]] = frozenset({
    # Lanthanides / Actinides (fine metal powders oxidize violently or ignite in air)
    "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu",
    "Sc", "Y", "Th", "U",
    # Alkali metals
    "Li", "Na", "K", "Rb", "Cs"
})


def check_precursor_safety(
    precursors: list[str],
    target: str,
    atmosphere_kind: str = "air",
    T_C: float = 800.0,
) -> tuple[bool, str]:
    """Check precursor combination against laboratory safety and pyrophoric hazard envelopes.

    Returns:
        (is_safe, failure_reason)
    """
    is_oxidizing = atmosphere_kind.lower() in ("air", "o2", "oxygen")
    target_parsed, _ = try_parse(target)
    is_oxide_synthesis = target_parsed is not None and "O" in target_parsed.elements

    for p in precursors:
        clean = re.sub(r"\((cr|L|a|b|c|d|s|g|cond)\)$", "", p).strip()

        # Check for pure pyrophoric elemental metal powder in oxidizing furnace
        if clean in PYROPHORIC_REACTIVE_ELEMENTS:
            if is_oxide_synthesis or (is_oxidizing and T_C >= 200.0):
                return False, (
                    f"Laboratory Safety Hazard: Proposed pure metallic '{clean}' powder is pyrophoric and "
                    f"combusts violently in {atmosphere_kind} at {T_C:.0f} °C. Ceramic oxide syntheses must "
                    f"use stable precursor oxides (e.g. {clean}2O3) or decomposing salts, not pure reactive metal powder."
                )

        # Check for explosive azides
        if clean.endswith("N3") or clean in ("NaN3", "KN3", "Pb(N3)2"):
            if T_C >= 250.0:
                return False, (
                    f"Laboratory Safety Hazard: Azide reagent '{clean}' presents severe detonation risk "
                    f"upon thermal shock above 250 °C."
                )

        # Check for unscrubbed cyanide reagents
        if "CN" in clean and clean not in ("HCN",) and any(e in clean for e in ("NaCN", "KCN", "CuCN")):
            return False, (
                f"Laboratory Safety Hazard: Highly toxic cyanide precursor '{clean}' poses lethal toxicity "
                f"and volatile cyanogen release in high-temperature furnace operations."
            )

    return True, "safety_envelope_passed"
