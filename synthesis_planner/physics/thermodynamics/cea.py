"""NASA Glenn Chemical Equilibrium with Applications (CEA) thermodynamic database.

Evaluates finite-temperature thermodynamic functions using the 9-coefficient
McBride polynomial formulation (NASA TP-2002-211556):
    Cp°(T)/R = a1 T⁻² + a2 T⁻¹ + a3 + a4 T + a5 T² + a6 T³ + a7 T⁴
    H°(T)/(RT) = -a1 T⁻² + a2 T⁻¹ ln T + a3 + a4 T / 2 + a5 T² / 3 + a6 T³ / 4 + a7 T⁴ / 5 + b1 / T
    S°(T)/R    = -a1 T⁻² / 2 - a2 T⁻¹ + a3 ln T + a4 T + a5 T² / 2 + a6 T³ / 3 + a7 T⁴ / 4 + b2
    G°(T)      = H°(T) - T S°(T)

All quantities are standard molar properties at p° = 1 bar.
"""

from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from synthesis_planner.chem.formula import parse_formula, try_parse
from synthesis_planner.paths import PROCESSED_DIR

log = logging.getLogger(__name__)

R = 8.314462618  # J / (mol K)


@dataclass(frozen=True)
class CeaInterval:
    T_min_K: float
    T_max_K: float
    a1: float
    a2: float
    a3: float
    a4: float
    a5: float
    a6: float
    a7: float
    b1: float
    b2: float

    def covers(self, T_K: float, tol: float = 1e-2) -> bool:
        return (self.T_min_K - tol) <= T_K <= (self.T_max_K + tol)

    def eval_Cp_J_mol_K(self, T_K: float) -> float:
        T = T_K
        cp_R = (self.a1 * T**-2 + self.a2 * T**-1 + self.a3 +
                self.a4 * T + self.a5 * T**2 + self.a6 * T**3 + self.a7 * T**4)
        return cp_R * R

    def eval_H_kJ_mol(self, T_K: float) -> float:
        T = T_K
        h_RT = (-self.a1 * T**-2 + self.a2 * T**-1 * math.log(T) + self.a3 +
                self.a4 * T / 2.0 + self.a5 * (T**2) / 3.0 +
                self.a6 * (T**3) / 4.0 + self.a7 * (T**4) / 5.0 + self.b1 / T)
        return (h_RT * R * T) / 1000.0

    def eval_S_J_mol_K(self, T_K: float) -> float:
        T = T_K
        s_R = (-self.a1 * (T**-2) / 2.0 - self.a2 * T**-1 + self.a3 * math.log(T) +
               self.a4 * T + self.a5 * (T**2) / 2.0 +
               self.a6 * (T**3) / 3.0 + self.a7 * (T**4) / 4.0 + self.b2)
        return s_R * R

    def eval_G_kJ_mol(self, T_K: float) -> float:
        H_kJ = self.eval_H_kJ_mol(T_K)
        S_J = self.eval_S_J_mol_K(T_K)
        return H_kJ - (T_K * S_J) / 1000.0


@dataclass
class CeaSpecies:
    species_id: str
    species_name: str
    clean_formula: str
    phase: str  # "gas" | "condensed"
    comments: str
    molecular_weight_g_mol: float | None
    delta_f_H_298_kJ_mol: float | None
    T_min_K: float
    T_max_K: float
    intervals: list[CeaInterval] = field(default_factory=list)

    def covers(self, T_K: float, tol: float = 1e-2) -> bool:
        return any(inv.covers(T_K, tol=tol) for inv in self.intervals)

    def at_T(self, T_K: float) -> dict[str, float] | None:
        for inv in self.intervals:
            if inv.covers(T_K):
                return {
                    "T_K": T_K,
                    "Cp_J_mol_K": inv.eval_Cp_J_mol_K(T_K),
                    "H_kJ_mol": inv.eval_H_kJ_mol(T_K),
                    "S_J_mol_K": inv.eval_S_J_mol_K(T_K),
                    "G_kJ_mol": inv.eval_G_kJ_mol(T_K),
                }
        return None


class CeaDatabase:
    """Fast, memory-cached NASA CEA thermodynamic database."""

    def __init__(self, parquet_path: Path | None = None):
        path = parquet_path or (PROCESSED_DIR / "physics_reference" / "nasa_cea_species.parquet")
        self.path = Path(path)
        self.species_by_id: dict[str, CeaSpecies] = {}
        self.by_name: dict[str, list[CeaSpecies]] = {}
        self.by_clean_phase: dict[tuple[str, str], list[CeaSpecies]] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            log.warning("NASA CEA parquet file not found at %s", self.path)
            return

        df = pd.read_parquet(self.path)
        for _, row in df.iterrows():
            intervals = []
            inv_raw = json.loads(row.get("intervals_json", "[]"))
            for inv in inv_raw:
                t_min = inv.get("T_min_K")
                t_max = inv.get("T_max_K")
                if t_min is None or t_max is None:
                    continue
                c1 = [float(x) if x else 0.0 for x in inv.get("coeffs_a1_a5", [])]
                while len(c1) < 5:
                    c1.append(0.0)
                c2 = [float(x) if x else 0.0 for x in inv.get("coeffs_a6_a7_b1_b2", [])]
                while len(c2) < 5:
                    c2.append(0.0)

                intervals.append(CeaInterval(
                    T_min_K=t_min,
                    T_max_K=t_max,
                    a1=c1[0], a2=c1[1], a3=c1[2], a4=c1[3], a5=c1[4],
                    a6=c2[0], a7=c2[1], b1=c2[3], b2=c2[4]
                ))

            sp = CeaSpecies(
                species_id=str(row["species_id"]),
                species_name=str(row["species_name"]),
                clean_formula=str(row["clean_formula"]),
                phase=str(row["phase"]),
                comments=str(row.get("comments", "")),
                molecular_weight_g_mol=row.get("molecular_weight_g_mol"),
                delta_f_H_298_kJ_mol=row.get("delta_f_H_298_kJ_mol"),
                T_min_K=row.get("T_min_K", 298.15) or 298.15,
                T_max_K=row.get("T_max_K", 6000.0) or 6000.0,
                intervals=intervals,
            )

            self.species_by_id[sp.species_id] = sp
            
            # Index by uppercase raw name
            name_key = sp.species_name.upper()
            self.by_name.setdefault(name_key, []).append(sp)

            # Index by clean formula (uppercase) and phase
            clean_key = (sp.clean_formula.upper(), sp.phase)
            self.by_clean_phase.setdefault(clean_key, []).append(sp)

        log.info("Loaded %d NASA CEA species from %s", len(self.species_by_id), self.path)

    def has(self, formula: str, phase: str = "condensed") -> bool:
        return self.get(formula, phase=phase) is not None

    def get(self, formula: str, phase: str = "condensed", T_K: float | None = None) -> CeaSpecies | None:
        """Find best matching CEA species for formula and phase."""
        fu = formula.upper()
        # Clean phase suffix if caller passed e.g. "CaCO3(cr)"
        clean_fu = re.sub(r"\((CR|L|A|B|C|D|S|G|COND)\)$", "", fu).strip()

        # 1. Direct match on (clean_formula, phase)
        candidates = list(self.by_clean_phase.get((clean_fu, phase), []))
        
        # 2. Try phase-specific suffix matches if direct match missing
        if not candidates:
            if phase == "condensed":
                for suff in ("(CR)", "(A)", "(B)", "(L)", "(S)"):
                    c = self.by_name.get(clean_fu + suff, [])
                    if c:
                        candidates = list(c)
                        break
            elif phase == "gas":
                for suff in ("", "(G)"):
                    c = self.by_name.get(clean_fu + suff, [])
                    if c:
                        candidates = list(c)
                        break

        # Filter strictly by requested phase to prohibit silent phase substitution
        candidates = [c for c in candidates if c.phase == phase]

        if not candidates:
            return None

        # Filter by temperature coverage if T_K specified
        if T_K is not None:
            covering = [c for c in candidates if c.covers(T_K)]
            if covering:
                return covering[0]

        # Prefer (cr) over (L) for condensed at lower/medium temperatures
        for c in candidates:
            if "(CR)" in c.species_name.upper() or "(A)" in c.species_name.upper():
                return c
        return candidates[0]

    def evaluate(self, formula: str, T_K: float, phase: str = "condensed") -> dict[str, float] | None:
        sp = self.get(formula, phase=phase, T_K=T_K)
        if sp is None:
            return None
        return sp.at_T(T_K)


_DEFAULT_CEA_DB: CeaDatabase | None = None


def default_cea_db() -> CeaDatabase:
    global _DEFAULT_CEA_DB
    if _DEFAULT_CEA_DB is None:
        _DEFAULT_CEA_DB = CeaDatabase()
    return _DEFAULT_CEA_DB

