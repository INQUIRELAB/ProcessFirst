"""Reaction featurisation for condition prediction: target composition + precursor chemistry.

Missing values are left as NaN (XGBoost routes them natively; neural models receive an explicit
missingness indicator). Nothing is zero-imputed.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from synthesis_planner.chem.formula import parse_formula
from synthesis_planner.models.features import MAX_Z, PROPS, composition_features, feature_names

HALOGENS = {"F", "Cl", "Br", "I"}
PRECURSOR_CLASSES = ("elemental", "oxide", "carbonate", "oxalate", "organic_salt", "nitrate", "hydroxide",
                     "sulfate", "phosphate", "sulfide", "selenide_telluride", "halide", "ammonium", "other")


@lru_cache(maxsize=100000)
def precursor_class(formula: str) -> str:
    comp = parse_formula(formula).composition.get_el_amt_dict()
    els = set(comp)
    if len(els) == 1:
        return "elemental"
    anions = els & {"O", "C", "H", "N", "S", "P", "Se", "Te"} | (els & HALOGENS)
    if els & HALOGENS:
        return "halide"
    if {"C", "H", "O"} <= els:
        return "organic_salt"
    if {"C", "O"} <= els:
        r = comp["O"] / comp["C"]
        return "carbonate" if abs(r - 3) < 0.3 else "oxalate" if abs(r - 2) < 0.3 else "other"
    if {"N", "O"} <= els and "C" not in els:
        return "nitrate" if comp["O"] / comp["N"] >= 2.5 else "other"
    if {"N", "H"} <= els:
        return "ammonium"
    if {"S", "O"} <= els:
        return "sulfate"
    if {"P", "O"} <= els:
        return "phosphate"
    if {"H", "O"} <= els:
        return "hydroxide"
    if "S" in els and "O" not in els:
        return "sulfide"
    if els & {"Se", "Te"}:
        return "selenide_telluride"
    if anions == {"O"}:
        return "oxide"
    return "other"


_PROP_SLICE = slice(MAX_Z, MAX_Z + 4 * len(PROPS))


def reaction_features(target: str, precursors: tuple[str, ...]) -> np.ndarray:
    t = composition_features(target)
    cls = np.zeros(len(PRECURSOR_CLASSES), dtype=np.float32)
    pfeats = []
    for p in precursors:
        cls[PRECURSOR_CLASSES.index(precursor_class(p))] += 1
        pfeats.append(composition_features(p)[_PROP_SLICE])
    n = max(len(precursors), 1)
    pmean = np.nanmean(np.stack(pfeats), axis=0) if pfeats else np.full(4 * len(PROPS), np.nan, dtype=np.float32)
    return np.concatenate([t, cls / n, pmean, [len(precursors)]]).astype(np.float32)


def reaction_feature_names() -> list[str]:
    tn = feature_names()
    return (tn + [f"prec_frac_{c}" for c in PRECURSOR_CLASSES]
            + [f"prec_mean_{n}" for n in tn[_PROP_SLICE]] + ["n_precursors"])
