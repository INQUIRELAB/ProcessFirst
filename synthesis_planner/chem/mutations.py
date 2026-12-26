"""Chemical mutation operators for solid-state synthesis route recovery.

Provides domain-grounded chemical adjustments when initial route proposals fail:
1. Counterion Exchange:
   - Replaces pyrophoric/reactive pure elemental metals (Er, La, Fe, Li, etc.) with
     stable oxides or carbonates in ceramic syntheses.
   - Replaces refractory, poorly-sintering binary oxides (CaO, SrO, BaO, MgO, Li2O)
     with in-situ decomposing carbonates (CaCO3, SrCO3, BaCO3, MgCO3, Li2CO3) that release
     CO2 and form reactive, high-surface-area nascent oxides.
2. Eutectic Salt Flux Selection:
   - Identifies kinetic diffusion bottlenecks (T_m > 1800 °C or T_dwell < 0.5 T_m).
   - Recommends low-melting, water-washable eutectic molten salt flux systems
     (LiCl-KCl at 352 °C, NaCl-KCl at 658 °C, Na2SO4-K2SO4 at 823 °C) to accelerate
     cation diffusion by 2-4 orders of magnitude via dissolution-precipitation.
3. Atmosphere Redox Matching:
   - Aligns furnace gas environment with target transition-metal valence requirements.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Final

from synthesis_planner.chem.formula import parse_formula, try_parse
from synthesis_planner.chem.safety import PYROPHORIC_REACTIVE_ELEMENTS
from synthesis_planner.physics.kinetics.melting_points import get_refractory_bottleneck

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class FluxRecommendation:
    flux_system: str
    eutectic_T_C: float
    operating_range_C: tuple[float, float]
    removal_solvent: str
    rationale: str
    refractory_bottleneck: str
    bottleneck_T_m_C: float


@dataclass(frozen=True)
class AtmosphereRecommendation:
    suggested_atmosphere: str
    redox_demand: str
    rationale: str


@dataclass(frozen=True)
class PrecursorMutation:
    original: str
    replacement: str
    exchange_type: str
    rationale: str


# Mapping from pure elemental metals to standard ceramic precursor oxides/carbonates
ELEMENT_TO_STANDARD_PRECURSOR: Final[dict[str, str]] = {
    # Lanthanides
    "La": "La2O3", "Ce": "CeO2", "Pr": "Pr6O11", "Nd": "Nd2O3", "Sm": "Sm2O3",
    "Eu": "Eu2O3", "Gd": "Gd2O3", "Tb": "Tb4O7", "Dy": "Dy2O3", "Ho": "Ho2O3",
    "Er": "Er2O3", "Tm": "Tm2O3", "Yb": "Yb2O3", "Lu": "Lu2O3", "Sc": "Sc2O3",
    "Y": "Y2O3",
    # Alkali metals
    "Li": "Li2CO3", "Na": "Na2CO3", "K": "K2CO3", "Rb": "Rb2CO3", "Cs": "Cs2CO3",
    # Alkaline earth metals
    "Mg": "MgCO3", "Ca": "CaCO3", "Sr": "SrCO3", "Ba": "BaCO3",
    # Transition metals & Post-transition
    "Ti": "TiO2", "V": "V2O5", "Cr": "Cr2O3", "Mn": "MnCO3", "Fe": "Fe2O3",
    "Co": "Co3O4", "Ni": "NiO", "Cu": "CuO", "Zn": "ZnO", "Al": "Al2O3",
    "Ga": "Ga2O3", "In": "In2O3", "Sn": "SnO2", "Zr": "ZrO2", "Nb": "Nb2O5",
    "Ta": "Ta2O5", "Mo": "MoO3", "W": "WO3", "Bi": "Bi2O3",
}

# Refractory or unreactive oxides to reactive carbonates or nitrates
REFRACTORY_OXIDE_TO_DECOMPOSING_SALT: Final[dict[str, tuple[str, ...]]] = {
    "CaO": ("CaCO3", "Ca(NO3)2"),
    "SrO": ("SrCO3", "Sr(NO3)2"),
    "BaO": ("BaCO3", "Ba(NO3)2"),
    "MgO": ("MgCO3", "Mg(NO3)2"),
    "Li2O": ("Li2CO3",),
    "Na2O": ("Na2CO3",),
    "K2O": ("K2CO3",),
    "MnO": ("MnCO3", "MnO2"),
    "CoO": ("Co3O4", "CoCO3"),
}


def clean_formula(formula: str) -> str:
    """Strip phase suffixes like (cr), (s), (g)."""
    return re.sub(r"\((cr|L|a|b|c|d|s|g|cond)\)$", "", formula).strip()


def mutate_precursors(
    precursors: list[str],
    target: str,
    max_candidates: int = 5,
) -> list[tuple[list[str], list[PrecursorMutation]]]:
    """Generate chemically plausible alternative precursor sets using counterion exchange.

    1. Swaps any metallic/pyrophoric element for its stable oxide or carbonate.
    2. Swaps refractory alkali/alkaline earth oxides (CaO, SrO, BaO, MgO, Li2O)
       for decomposing carbonates (CaCO3, SrCO3, BaCO3, etc.).

    Returns:
        List of (mutated_precursor_list, list_of_applied_mutations)
    """
    clean_target = clean_formula(target)
    p_target, _ = try_parse(clean_target)
    is_oxide = p_target is not None and "O" in p_target.elements

    mutations_possible: list[list[PrecursorMutation]] = []

    for p in precursors:
        cp = clean_formula(p)
        p_opts: list[PrecursorMutation] = []

        # Case 1: Pure element in oxide synthesis
        if is_oxide and cp in ELEMENT_TO_STANDARD_PRECURSOR:
            rep = ELEMENT_TO_STANDARD_PRECURSOR[cp]
            p_opts.append(PrecursorMutation(
                original=p,
                replacement=rep,
                exchange_type="metal_to_compound",
                rationale=(
                    f"Replaces pyrophoric/reactive pure elemental '{cp}' metal powder with "
                    f"stable ceramic precursor '{rep}'."
                ),
            ))

        # Case 2: Refractory oxide to reactive decomposing carbonate/nitrate
        if is_oxide and cp in REFRACTORY_OXIDE_TO_DECOMPOSING_SALT:
            for rep in REFRACTORY_OXIDE_TO_DECOMPOSING_SALT[cp]:
                p_opts.append(PrecursorMutation(
                    original=p,
                    replacement=rep,
                    exchange_type="refractory_oxide_to_salt",
                    rationale=(
                        f"Replaces refractory '{cp}' with decomposing salt '{rep}'. Releases gas in situ "
                        f"to generate nanoscale nascent oxide particles with enhanced diffusion kinetics."
                    ),
                ))

        if p_opts:
            mutations_possible.append(p_opts)

    if not mutations_possible:
        return []

    # Generate combination candidates
    results: list[tuple[list[str], list[PrecursorMutation]]] = []
    seen: set[tuple[str, ...]] = {tuple(sorted(precursors))}

    # First priority: substitute all mandatory metal -> oxide/salt fixes
    cand_all = list(precursors)
    applied_all: list[PrecursorMutation] = []
    for opts in mutations_possible:
        opt = opts[0]
        cand_all = [opt.replacement if clean_formula(x) == clean_formula(opt.original) else x for x in cand_all]
        applied_all.append(opt)

    cand_tuple = tuple(sorted(cand_all))
    if cand_tuple not in seen:
        seen.add(cand_tuple)
        results.append((cand_all, applied_all))

    # Second priority: individual mutations
    for opts in mutations_possible:
        for opt in opts:
            cand_single = [opt.replacement if clean_formula(x) == clean_formula(opt.original) else x for x in precursors]
            c_tup = tuple(sorted(cand_single))
            if c_tup not in seen:
                seen.add(c_tup)
                results.append((cand_single, [opt]))
                if len(results) >= max_candidates:
                    return results

    return results


def recommend_eutectic_flux(
    precursors: list[str],
    dwell_T_C: float = 800.0,
    kinetic_verdict: str | None = None,
) -> FluxRecommendation | None:
    """Recommend an appropriate water-washable eutectic molten salt flux if solid-state kinetics is bottlenecked.

    Molten salt flux synthesis provides a liquid-phase dissolution-precipitation mechanism,
    lowering diffusion activation barriers and speeding crystallization by 10^2 - 10^4x.
    """
    bottleneck_info = get_refractory_bottleneck(precursors)
    if bottleneck_info is None:
        return None
    bottleneck, t_m = bottleneck_info

    # Tammann threshold for solid-state diffusion
    t_tammann = 0.5 * t_m - 273.15

    # Check if kinetics is severely sluggish or temperature is below Tammann boundary
    is_sluggish = (kinetic_verdict in ("warn", "fail", "review_required")) or (dwell_T_C < t_tammann) or (t_m >= 2200.0)

    if not is_sluggish:
        return None

    if dwell_T_C <= 650.0:
        return FluxRecommendation(
            flux_system="LiCl-KCl eutectic (59:41 mol%)",
            eutectic_T_C=352.0,
            operating_range_C=(400.0, 750.0),
            removal_solvent="Deionized water wash (flux is highly water-soluble)",
            rationale=(
                f"Refractory bottleneck '{bottleneck}' has Tm = {t_m - 273.15:.0f} °C (Tammann = {t_tammann:.0f} °C). "
                f"LiCl-KCl eutectic forms a liquid phase at 352 °C, dissolving precursors and enabling fast "
                f"liquid-phase mass transport at target temperature {dwell_T_C:.0f} °C."
            ),
            refractory_bottleneck=bottleneck,
            bottleneck_T_m_C=t_m - 273.15,
        )
    elif dwell_T_C <= 1050.0:
        return FluxRecommendation(
            flux_system="NaCl-KCl eutectic (50:50 mol%)",
            eutectic_T_C=658.0,
            operating_range_C=(700.0, 1050.0),
            removal_solvent="Hot deionized water wash (leaves pure insoluble oxide product)",
            rationale=(
                f"Refractory bottleneck '{bottleneck}' has Tm = {t_m - 273.15:.0f} °C (Tammann = {t_tammann:.0f} °C). "
                f"NaCl-KCl eutectic melts at 658 °C, providing an inexpensive, non-toxic molten salt medium "
                f"that accelerates crystal growth by orders of magnitude at {dwell_T_C:.0f} °C."
            ),
            refractory_bottleneck=bottleneck,
            bottleneck_T_m_C=t_m - 273.15,
        )
    else:
        return FluxRecommendation(
            flux_system="Na2SO4-K2SO4 eutectic (80:20 mol%)",
            eutectic_T_C=823.0,
            operating_range_C=(850.0, 1200.0),
            removal_solvent="Warm aqueous wash",
            rationale=(
                f"High-temperature refractory synthesis bottlenecked by '{bottleneck}' (Tm = {t_m - 273.15:.0f} °C). "
                f"Na2SO4-K2SO4 eutectic liquidus at 823 °C provides rapid convective flux transport."
            ),
            refractory_bottleneck=bottleneck,
            bottleneck_T_m_C=t_m - 273.15,
        )


def recommend_atmosphere_redox(
    target: str,
    precursors: list[str],
    current_atmosphere: str = "air",
) -> AtmosphereRecommendation:
    """Recommend an atmosphere redox envelope based on multivalent transition metal cations."""
    target_clean = clean_formula(target)
    p_target, _ = try_parse(target_clean)

    if not p_target or "O" not in p_target.elements:
        return AtmosphereRecommendation(
            suggested_atmosphere=current_atmosphere,
            redox_demand="neutral",
            rationale="Non-oxide system; maintain inert or requested atmosphere.",
        )

    # Heuristic for multivalent transition metals prone to over-oxidation or under-oxidation
    # E.g. Ti3+ requires inert/reducing; Fe2+ requires inert/reducing; Mn4+ requires air/O2
    p_els = set(p_target.elements)

    reducing_needed = False
    oxidizing_needed = False
    notes = []

    # Check for low-valence transition metals in presence of oxygen
    # E.g. Fe(II) in oxides like FeO, FeTiO3, BaFe12O19, Fe3O4
    if "Fe" in p_els:
        fe_amt = p_target.composition.get("Fe", 0.0)
        o_amt = p_target.composition.get("O", 0.0)
        # If Fe is rich relative to O (like Fe3O4: Fe/O = 0.75 vs Fe2O3: Fe/O = 0.667)
        if fe_amt > 0 and (o_amt / fe_amt) < 1.4:
            reducing_needed = True
            notes.append("Target contains reduced Fe(II)/mixed-valence iron requiring controlled inert or reducing atmosphere (Ar or 5% H2/Ar) to prevent oxidation to Fe2O3.")

    if "Ti" in p_els and "Ti2O3" in target_clean:
        reducing_needed = True
        notes.append("Target contains Ti(III); requires reducing (H2/Ar) or high vacuum to avoid oxidation to TiO2.")

    if reducing_needed:
        return AtmosphereRecommendation(
            suggested_atmosphere="inert (Ar) or reducing (5% H2 / Ar)",
            redox_demand="reducing",
            rationale="; ".join(notes),
        )

    return AtmosphereRecommendation(
        suggested_atmosphere="air",
        redox_demand="oxidizing",
        rationale="Standard solid-state oxide synthesis in air maintains stability of fully oxidized metal cations.",
    )

