"""Composition featurisation shared by the learned experts (no learned components, no network access).

Features for a formula:
* element fraction vector over Z = 1..103 (atomic fractions);
* fraction-weighted mean / std / min / max of tabulated elemental properties from pymatgen:
  Pauling electronegativity, atomic radius, Mendeleev number, group, row, atomic mass;
* number of elements, chemical-family one-hot.
Missing elemental properties (e.g. noble-gas electronegativity) are NaN-masked, never zero-filled.
"""

from __future__ import annotations

import warnings
from functools import lru_cache

import numpy as np
from pymatgen.core import Element

from synthesis_planner.chem.formula import chemical_family, parse_formula

warnings.filterwarnings("ignore", message="No Pauling electronegativity")
MAX_Z = 103  # through Lr; the datasets contain transuranic targets (e.g. Am compounds)
FAMILIES = ("sulfide", "oxysulfide_or_sulfate", "oxide", "selenide_telluride", "halide", "nitride", "other")
PROPS = ("X", "atomic_radius", "mendeleev_no", "group", "row", "atomic_mass")
SYMBOLS = [Element.from_Z(z).symbol for z in range(1, MAX_Z + 1)]
SYMBOL_INDEX = {s: i for i, s in enumerate(SYMBOLS)}


@lru_cache(maxsize=None)
def _prop(symbol: str, prop: str) -> float:
    try:
        v = getattr(Element(symbol), prop)
        v = float(v) if v is not None else np.nan
    except Exception:
        v = np.nan
    return v


def n_features() -> int:
    return MAX_Z + 4 * len(PROPS) + 1 + len(FAMILIES)


@lru_cache(maxsize=200000)
def composition_features(formula: str) -> np.ndarray:
    comp = parse_formula(formula).composition.fractional_composition.get_el_amt_dict()
    frac = np.zeros(MAX_Z, dtype=np.float32)
    for el, f in comp.items():
        if el not in SYMBOL_INDEX:
            raise ValueError(f"element {el} outside Z<={MAX_Z}")
        frac[SYMBOL_INDEX[el]] = f
    stats = []
    els = list(comp)
    w = np.array([comp[e] for e in els])
    for p in PROPS:
        vals = np.array([_prop(e, p) for e in els])
        m = np.isfinite(vals)
        if m.any():
            ww = w[m] / w[m].sum()
            mean = float(ww @ vals[m])
            std = float(np.sqrt(ww @ (vals[m] - mean) ** 2))
            stats += [mean, std, float(vals[m].min()), float(vals[m].max())]
        else:
            stats += [np.nan] * 4
    fam = np.zeros(len(FAMILIES), dtype=np.float32)
    fam[FAMILIES.index(chemical_family(set(els)))] = 1
    return np.concatenate([frac, np.array(stats, dtype=np.float32), [len(els)], fam]).astype(np.float32)


def feature_names() -> list[str]:
    names = [f"frac_{s}" for s in SYMBOLS]
    for p in PROPS:
        names += [f"{p}_{s}" for s in ("mean", "std", "min", "max")]
    return names + ["n_elements"] + [f"family_{f}" for f in FAMILIES]
