"""Curated database of experimental melting temperatures (Tm) for solid-state precursors.

Authoritative sources:
- Pure elements: NIST / IUPAC / CRC Handbook of Chemistry & Physics via Pymatgen.
- Binary oxides, halides, carbonates, and salts: CRC Handbook of Chemistry and Physics,
  NIST Chemistry WebBook, and Kingery's Introduction to Ceramics.

Used to evaluate:
1. Tammann temperature (T_Tammann ≈ 0.5 · Tm): onset of bulk solid-state cation diffusion.
2. Hüttig temperature (T_Hüttig ≈ 0.3 · Tm): onset of surface mobility and sintering.
3. Universal Sherby-Simnad / Brown-Ashby diffusion barrier scaling: Ea ≈ 18 · R · Tm.
"""

from __future__ import annotations

import logging
import re
from typing import Final

from pymatgen.core import Composition, Element

from synthesis_planner.chem.formula import parse_formula, try_parse

log = logging.getLogger(__name__)

# Standard experimental melting points in Kelvin (CRC Handbook & NIST WebBook)
# For compounds that decompose before melting under 1 bar, the incongruent melting /
# solid-state decomposition temperature is recorded as the upper stability bound.
EXPERIMENTAL_COMPOUND_TM_K: Final[dict[str, float]] = {
    # Refractory oxides
    "ZrO2": 2988.0,
    "MgO": 3125.0,
    "CaO": 2886.0,
    "SrO": 2804.0,
    "BaO": 2196.0,
    "Al2O3": 2345.0,
    "TiO2": 2116.0,
    "SiO2": 1986.0,
    "Cr2O3": 2708.0,
    "Fe2O3": 1838.0,
    "Fe3O4": 1870.0,
    "FeO": 1650.0,
    "MnO": 2115.0,
    "Mn2O3": 1353.0,
    "Mn3O4": 1837.0,
    "Co3O4": 1173.0,
    "CoO": 2206.0,
    "NiO": 2228.0,
    "CuO": 1599.0,
    "Cu2O": 1505.0,
    "ZnO": 2248.0,
    "SnO2": 1903.0,
    "SnO": 1353.0,
    "CeO2": 2673.0,
    "La2O3": 2588.0,
    "Y2O3": 2698.0,
    "Nd2O3": 2545.0,
    "Sm2O3": 2608.0,
    "Eu2O3": 2564.0,
    "Gd2O3": 2693.0,
    "Tb2O3": 2663.0,
    "Dy2O3": 2681.0,
    "Ho2O3": 2688.0,
    "Er2O3": 2686.0,
    "Tm2O3": 2615.0,
    "Yb2O3": 2698.0,
    "Lu2O3": 2763.0,
    "Sc2O3": 2758.0,
    "V2O5": 963.0,
    "V2O3": 2240.0,
    "BaTiO3": 1898.0,
    "SrTiO3": 2353.0,
    "MgAl2O4": 2408.0,
    "LiFePO4": 1223.0,
    "Ti5Si3": 2403.0,
    "SnS2": 1138.0,
    "Bi2Se3": 979.0,
    "VO2": 2240.0,
    "Nb2O5": 1785.0,
    "Ta2O5": 2145.0,
    "MoO3": 1074.0,
    "MoO2": 2873.0,
    "WO3": 1746.0,
    "WO2": 1973.0,
    "Bi2O3": 1098.0,
    "PbO": 1161.0,
    "GeO2": 1388.0,
    "Ga2O3": 2013.0,
    "In2O3": 2183.0,
    "HfO2": 3031.0,
    "ThO2": 3663.0,
    "UO2": 3138.0,
    "Li2O": 1711.0,
    "Na2O": 1405.0,
    "K2O": 1013.0,
    "Rb2O": 773.0,
    "Cs2O": 763.0,

    # Carbonates (thermal decomposition / melting points)
    "CaCO3": 1163.0,
    "BaCO3": 1633.0,
    "SrCO3": 1770.0,
    "Na2CO3": 1124.0,
    "K2CO3": 1164.0,
    "Li2CO3": 996.0,
    "MgCO3": 623.0,
    "MnCO3": 723.0,
    "FeCO3": 773.0,

    # Halides & Flux Salts
    "NaCl": 1074.0,
    "KCl": 1043.0,
    "LiCl": 878.0,
    "CsCl": 918.0,
    "BaCl2": 1235.0,
    "CaCl2": 1045.0,
    "SrCl2": 1146.0,
    "MgCl2": 987.0,
    "AlCl3": 463.0,
    "NaF": 1269.0,
    "KF": 1131.0,
    "LiF": 1118.0,
    "CaF2": 1691.0,
    "BaF2": 1641.0,
    "SrF2": 1750.0,
    "MgF2": 1536.0,

    # Sulfates, Phosphates, Borates
    "BaSO4": 1853.0,
    "CaSO4": 1733.0,
    "SrSO4": 1879.0,
    "MgSO4": 1397.0,
    "Na2SO4": 1157.0,
    "K2SO4": 1342.0,
    "Li2SO4": 1132.0,
    "H3BO3": 444.0,
    "B2O3": 723.0,
    "NH4H2PO4": 463.0,
}


def get_precursor_melting_point_K(formula: str) -> float | None:
    """Return experimental melting / decomposition point in Kelvin for a precursor."""
    # 1. Clean formula string
    clean = re.sub(r"\((cr|L|a|b|c|d|s|g|cond)\)$", "", formula).strip()

    # 2. Check compound dictionary (direct or canonical reduced)
    if clean in EXPERIMENTAL_COMPOUND_TM_K:
        return EXPERIMENTAL_COMPOUND_TM_K[clean]

    try:
        comp = Composition(clean)
        red_fmla = comp.reduced_formula
        if red_fmla in EXPERIMENTAL_COMPOUND_TM_K:
            return EXPERIMENTAL_COMPOUND_TM_K[red_fmla]
    except Exception:
        pass

    # 3. Check elemental substance via pymatgen Element
    try:
        el = Element(clean)
        if el.melting_point is not None:
            return float(el.melting_point)
    except Exception:
        pass

    return None


def get_refractory_bottleneck(precursors: list[str]) -> tuple[str, float] | None:
    """Identify the precursor with the highest melting point (the kinetic bottleneck).

    Returns:
        (formula, melting_point_K) or None if no precursor melting points are known.
    """
    best_p = None
    max_tm = -1.0

    for p in precursors:
        tm = get_precursor_melting_point_K(p)
        if tm is not None and tm > max_tm:
            max_tm = tm
            best_p = p

    if best_p is not None:
        return best_p, max_tm
    return None

