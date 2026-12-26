"""NIST-JANAF thermochemical tables: parsing, provenance and temperature interpolation.

Units in the source tables
--------------------------
T [K]; Cp, S, -[G-H(Tr)]/T [J K^-1 mol^-1]; H-H(Tr), ΔfH°, ΔfG° [kJ mol^-1]; Tr = 298.15 K;
standard-state pressure p° = 0.1 MPa (1 bar). Values returned by this module are SI:
J mol^-1 and J K^-1 mol^-1.

Interpolation
-------------
ΔfG°(T) is linearly interpolated between tabulated temperatures (typically 100 K apart).
Because d(ΔfG°)/dT = -ΔfS° varies slowly, the interpolation error is bounded by
|Δ(ΔfCp)|·ΔT²/(8T); this is quantified in the validation report. Values are never
extrapolated outside the tabulated range; requests outside raise ``OutOfRangeError``.
"""

from __future__ import annotations

import json
import math
import re
import warnings
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from synthesis_planner.chem.formula import FormulaError, parse_formula
from synthesis_planner.paths import RAW_DIR

JANAF_DIR = RAW_DIR / "E_nist_janaf"
P_STANDARD_BAR = 1.0
R = 8.314462618  # J mol^-1 K^-1 (CODATA 2018 exact)

CONDENSED_STATES = ("cr", "l", "cr,l", "ref", "cr,l,g")
# Elements whose JANAF reference state is the ideal gas over the whole tabulated range.
GAS_REFERENCE_ELEMENTS = frozenset({"H2", "N2", "O2", "F2", "Cl2", "He", "Ne", "Ar", "Kr", "Xe", "Rn"})
# pymatgen emits a cosmetic warning when noble-gas compositions are built; it does not affect masses.
warnings.filterwarnings("ignore", message="No Pauling electronegativity")


# Tables excluded because, combined with other JANAF tables, they contradict a well-established
# experimental phase equilibrium. Each entry is reproduced by evaluation/thermo_validation.py.
EXTERNAL_EXCLUSIONS = {
    "Fe-002": ("Fe0.877S(cr) with FeS2(cr) puts pyrite decomposition (pS2 = 1 bar) at 911 K, versus the "
               "the experimentally established upper stability limit of pyrite at 743 °C = 1016 K "
               "(Kullerud & Yoder 1959, Econ. Geol. 54, 533); "
               "FeS(cr,l) with FeS2(cr) gives 1022 K."),
}


class MissingThermoData(LookupError):
    """Required species/phase not present in the thermochemical source."""


class OutOfRangeError(ValueError):
    """Requested temperature outside the tabulated range for the species."""


@dataclass
class JanafTable:
    table_id: str
    formula: str          # Hill-like formula from catalog
    reduced: str | None   # pymatgen reduced formula
    name: str
    state: str            # cr, l, g, ref, cr,l, ...
    cas: str
    T: np.ndarray
    dfH: np.ndarray       # J/mol
    dfG: np.ndarray       # J/mol
    S: np.ndarray         # J/mol/K
    H_minus_H298: np.ndarray  # J/mol
    composition: dict[str, float] = field(default_factory=dict)
    sha256: str | None = None

    @property
    def is_gas(self) -> bool:
        return self.state == "g" or (self.state == "ref" and self.reduced in GAS_REFERENCE_ELEMENTS)

    @property
    def is_condensed(self) -> bool:
        return not self.is_gas

    @property
    def is_mixed_phase_reference(self) -> bool:
        """Element reference tables spanning several phases (e.g. S: cr → l → S2(g) at 882 K)."""
        return self.state == "ref" and not self.is_gas

    @property
    def T_range(self) -> tuple[float, float]:
        return float(self.T.min()), float(self.T.max())

    def _interp(self, arr: np.ndarray, T: float) -> float:
        mask = np.isfinite(arr)
        Ts, ys = self.T[mask], arr[mask]
        if Ts.size == 0:
            raise MissingThermoData(f"{self.table_id} has no finite values for requested property")
        if T < Ts.min() - 1e-9 or T > Ts.max() + 1e-9:
            raise OutOfRangeError(f"{self.formula}({self.state}) [{self.table_id}] tabulated for "
                                  f"{Ts.min():.0f}-{Ts.max():.0f} K; requested {T:.1f} K")
        return float(np.interp(T, Ts, ys))

    def dfG_at(self, T: float) -> float:
        return self._interp(self.dfG, T)

    def dfH_at(self, T: float) -> float:
        return self._interp(self.dfH, T)

    def S_at(self, T: float) -> float:
        return self._interp(self.S, T)

    def provenance(self) -> dict:
        return {"source": "NIST-JANAF (SRD 13, doi:10.18434/T42S31)", "table_id": self.table_id,
                "url": f"https://janaf.nist.gov/tables/{self.table_id}.html", "formula": self.formula,
                "state": self.state, "T_range_K": self.T_range, "sha256": self.sha256,
                "reference_state": "elements in JANAF reference states; p° = 1 bar"}


_NUM = re.compile(r"^-?\d+(\.\d*)?([eE][-+]?\d+)?$")


def _f(tok: str) -> float:
    tok = tok.strip()
    if _NUM.match(tok):
        return float(tok)
    return float("nan")


def parse_table(path: Path, meta: dict) -> JanafTable:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    T, Cp, S, gef, dH, fH, fG = ([] for _ in range(7))
    for line in lines[2:]:
        parts = line.split("\t")
        if len(parts) < 8:
            continue  # transition annotation rows have text in trailing columns
        t = _f(parts[0])
        if not math.isfinite(t):
            continue
        row = [_f(p) for p in parts[:8]]
        if not math.isfinite(row[6]) and not math.isfinite(row[5]):
            continue
        T.append(t); S.append(row[2]); dH.append(row[4]); fH.append(row[5]); fG.append(row[6])
    order = np.argsort(T, kind="stable")
    T = np.asarray(T)[order]
    # Duplicate temperatures (phase-transition rows) - keep the last (higher-T phase) value.
    _, idx = np.unique(T[::-1], return_index=True)
    keep = np.sort(len(T) - 1 - idx)
    arr = lambda x, scale=1.0: (np.asarray(x, dtype=float)[order][keep] * scale)
    try:
        p = parse_formula(meta["formula"].replace("+", "").replace("-", ""))
        comp, reduced = p.composition.get_el_amt_dict(), p.reduced
    except FormulaError:
        comp, reduced = {}, None
    if meta["formula"].endswith(("+", "-")):
        reduced = None  # ions are not used as neutral species
    return JanafTable(
        table_id=meta["table"], formula=meta["formula"], reduced=reduced, name=meta.get("name", ""),
        state=meta.get("state", ""), cas=meta.get("cas", ""), T=T[keep],
        dfH=arr(fH, 1000.0), dfG=arr(fG, 1000.0), S=arr(S), H_minus_H298=arr(dH, 1000.0),
        composition=comp, sha256=meta.get("sha256"))


class JanafDatabase:
    def __init__(self, root: Path = JANAF_DIR):
        cat_path = root / "catalog.json"
        if not cat_path.exists():
            raise MissingThermoData(f"JANAF catalog not found at {cat_path}; run dataset acquisition.")
        self.catalog = json.loads(cat_path.read_text(encoding="utf-8"))
        self.tables: dict[str, JanafTable] = {}
        self.by_formula: dict[tuple[str, str], list[JanafTable]] = {}
        for meta in self.catalog:
            p = root / "tables" / f"{meta['table']}.txt"
            if not p.exists():
                continue
            t = parse_table(p, meta)
            if t.reduced is None or t.T.size == 0:
                continue
            self.tables[t.table_id] = t
        self.quarantined = self._self_consistency_quarantine()
        for tid, why in EXTERNAL_EXCLUSIONS.items():
            if tid in self.tables:
                self.quarantined[tid] = {"formula": self.tables[tid].formula, "state": self.tables[tid].state,
                                         "reason": why}
        for tid in self.quarantined:
            self.tables.pop(tid, None)
        for t in self.tables.values():
            self.by_formula.setdefault((t.reduced, t.state), []).append(t)

    # Tabulated values carry ≤0.0005 kJ (H, G) and ≤0.0005 J/K (S) rounding, i.e. ≤ ~0.05 kJ/mol
    # combined at 1000 K. A table whose ΔfG disagrees with ΔfH − TΔfS by more than 20× that is
    # internally inconsistent with its catalog formula/reference elements and is not used.
    CONSISTENCY_TOL_KJ = 1.0

    def _self_consistency_quarantine(self, temps=(298.15, 1000.0)) -> dict[str, dict]:
        refs = {}
        for t in self.tables.values():
            if t.state == "ref" and len(t.composition) == 1:
                el, n = next(iter(t.composition.items()))
                refs[el] = (t, n)
        bad: dict[str, dict] = {}
        for t in self.tables.values():
            if t.state == "ref" or not set(t.composition) <= set(refs):
                continue
            for T in temps:
                try:
                    dS = t.S_at(T) - sum(a * refs[e][0].S_at(T) / refs[e][1] for e, a in t.composition.items())
                    dev = abs(t.dfH_at(T) - T * dS - t.dfG_at(T)) / 1000.0
                except (OutOfRangeError, MissingThermoData):
                    continue
                if math.isfinite(dev) and dev > self.CONSISTENCY_TOL_KJ:
                    bad[t.table_id] = {"formula": t.formula, "state": t.state, "T": T, "dev_kJ": dev}
                    break
        return bad

    # -------------------------------------------------------------- lookups
    def get(self, formula: str, phase: str = "condensed", T: float | None = None) -> JanafTable:
        """Return the table for ``formula`` in ``phase`` ('gas' | 'condensed' | explicit JANAF state).

        For 'condensed', combined equilibrium tables ('cr,l', 'ref') are preferred, then 'cr', then 'l'.
        If ``T`` is given, the first candidate whose range covers T is returned.
        """
        red = parse_formula(formula).reduced
        if phase == "gas":
            states = ("g", "ref")
        elif phase == "condensed":
            states = ("cr,l", "cr", "l", "ref")
        else:
            states = (phase,)
        candidates = [t for s in states for t in self.by_formula.get((red, s), [])]
        if phase == "gas":
            candidates = [t for t in candidates if t.is_gas]
        elif phase == "condensed":
            explicit = [t for t in candidates if t.state != "ref"]
            candidates = explicit or [t for t in candidates if t.is_condensed]
        if not candidates:
            raise MissingThermoData(f"No JANAF table for {formula} ({phase})")
        if T is None:
            return candidates[0]
        covering = [t for t in candidates if t.T_range[0] <= T <= t.T_range[1]]
        if not covering:
            ranges = ", ".join(f"{t.state}:{t.T_range[0]:.0f}-{t.T_range[1]:.0f}K" for t in candidates)
            raise OutOfRangeError(f"{formula} ({phase}) not tabulated at {T:.1f} K (available {ranges})")
        # At fixed T and p the stable form of a given formula is the one with the lowest G.
        return min(covering, key=lambda t: t.dfG_at(T))

    def has(self, formula: str, phase: str = "condensed") -> bool:
        try:
            self.get(formula, phase)
            return True
        except (MissingThermoData, FormulaError):
            return False

    def species_in_system(self, elements: set[str], phase: str = "gas") -> list[JanafTable]:
        """All neutral species whose elements are a subset of ``elements``."""
        out = []
        for t in self.tables.values():
            if not t.composition or not set(t.composition) <= elements or t.is_mixed_phase_reference:
                continue
            if phase == "gas" and t.is_gas:
                out.append(t)
            elif phase == "condensed" and t.is_condensed:
                out.append(t)
        return out


@lru_cache(maxsize=1)
def default_db() -> JanafDatabase:
    return JanafDatabase()
