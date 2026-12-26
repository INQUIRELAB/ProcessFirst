"""Literature Precedent Retriever for Evidence-Grounded Route Recovery.

Indexes 79,000+ experimentally verified solid-state synthesis recipes from
Kononova et al. (Scientific Data 2019) and Lee et al. (2025).

When a proposed route is hard-blocked or kinetically barred by physical constraints,
this module retrieves peer-reviewed precedents:
1. Exact target synthesis recipes with documented precursor sets and thermal schedules.
2. Chemically analogous precedents within the same chemical system or family.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from synthesis_planner.chem.formula import parse_formula, try_parse
from synthesis_planner.paths import PROCESSED_DIR

log = logging.getLogger(__name__)


@dataclass
class PrecedentRecipe:
    target: str
    precursors: list[str]
    max_heating_T_C: float | None
    max_heating_time_h: float | None
    atmosphere: str | None
    doi: str | None
    source_dataset: str
    match_type: str  # "exact" | "analogue"

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "precursors": self.precursors,
            "max_heating_T_C": self.max_heating_T_C,
            "max_heating_time_h": self.max_heating_time_h,
            "atmosphere": self.atmosphere,
            "doi": self.doi,
            "source_dataset": self.source_dataset,
            "match_type": self.match_type,
        }


class LiteraturePrecedentRetriever:
    """Fast in-memory literature precedent search over verified experimental synthesis records."""

    def __init__(self, records_path: Path | None = None):
        path = records_path or (PROCESSED_DIR / "records.parquet")
        self.path = Path(path)
        self.exact_target_map: dict[str, list[dict[str, Any]]] = {}
        self.chemsys_map: dict[frozenset[str], list[dict[str, Any]]] = {}
        self.total_records = 0
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            log.warning("Literature records parquet not found at %s", self.path)
            return

        df = pd.read_parquet(self.path)
        valid = df[df["target"].notna() & (df["precursors"].apply(len) > 0)]
        self.total_records = len(valid)

        for _, r in valid.iterrows():
            target_str = str(r["target"]).strip()
            precs = [str(p).strip() for p in r["precursors"] if str(p).strip()]
            if not precs:
                continue

            # Clean heating parameters
            t_max = float(r["max_heating_T_C"]) if pd.notna(r["max_heating_T_C"]) else None
            time_h = float(r["max_heating_time_h"]) if pd.notna(r["max_heating_time_h"]) else None
            atm = str(r["atmosphere_at_max_T"]).strip() if pd.notna(r["atmosphere_at_max_T"]) else None
            doi = str(r["doi"]).strip() if pd.notna(r["doi"]) else None
            source = str(r["source"]).strip()

            rec_dict = {
                "target": target_str,
                "precursors": precs,
                "max_heating_T_C": t_max,
                "max_heating_time_h": time_h,
                "atmosphere": atm,
                "doi": doi,
                "source": source,
            }

            # Index by raw target string and reduced formula
            self.exact_target_map.setdefault(target_str, []).append(rec_dict)
            try:
                p_t, _ = try_parse(target_str)
                if p_t:
                    red = p_t.reduced
                    if red != target_str:
                        self.exact_target_map.setdefault(red, []).append(rec_dict)
                    els = frozenset(p_t.elements)
                    self.chemsys_map.setdefault(els, []).append(rec_dict)
            except Exception:
                pass

        log.info(
            "LiteraturePrecedentRetriever loaded %d recipes across %d unique targets.",
            self.total_records,
            len(self.exact_target_map),
        )

    def retrieve_precedents(
        self,
        target: str,
        limit: int = 5,
        exclude_exact_target: bool = False,
        excluded_dois: set[str] | list[str] | None = None,
    ) -> list[PrecedentRecipe]:
        """Retrieve verified literature synthesis precedents for target or close analogues."""
        clean_t = target.strip()
        results: list[PrecedentRecipe] = []
        seen_keys: set[tuple[str, ...]] = set()
        excl_dois_set = {str(d).strip().lower() for d in (excluded_dois or []) if d}

        parsed_target, _ = try_parse(clean_t)
        target_red = parsed_target.reduced if parsed_target else clean_t

        def _is_excluded(m: dict[str, Any]) -> bool:
            m_doi = str(m.get("doi") or "").strip().lower()
            if m_doi and m_doi in excl_dois_set:
                return True
            if exclude_exact_target:
                m_t = str(m.get("target") or "").strip()
                if m_t == clean_t or m_t == target_red:
                    return True
                try:
                    mp, _ = try_parse(m_t)
                    if mp and mp.reduced == target_red:
                        return True
                except Exception:
                    pass
            return False

        def _sanitize_T(val: float | None) -> float | None:
            if val is not None and (val < 25.0 or val > 2500.0):
                return None
            return val

        # 1. Exact Target Lookup (disabled when exclude_exact_target is True)
        if not exclude_exact_target:
            exact_matches = self.exact_target_map.get(clean_t, [])
            if not exact_matches and parsed_target:
                exact_matches = self.exact_target_map.get(parsed_target.reduced, [])

            for m in exact_matches:
                if _is_excluded(m):
                    continue
                precs = sorted(m["precursors"])
                key = tuple(precs)
                if key not in seen_keys:
                    seen_keys.add(key)
                    results.append(PrecedentRecipe(
                        target=m["target"],
                        precursors=m["precursors"],
                        max_heating_T_C=_sanitize_T(m["max_heating_T_C"]),
                        max_heating_time_h=m["max_heating_time_h"],
                        atmosphere=m["atmosphere"],
                        doi=m["doi"],
                        source_dataset=m["source"],
                        match_type="exact",
                    ))
                    if len(results) >= limit:
                        return results

        # 2. Chemical System / Analogue Search
        if parsed_target:
            target_els = frozenset(parsed_target.elements)
            analogue_candidates: list[tuple[int, dict[str, Any]]] = []

            for sys_els, rec_list in self.chemsys_map.items():
                overlap = len(target_els.intersection(sys_els))
                # Prioritize same anions (e.g. oxygen) plus cation overlap
                if overlap >= 2 and (target_els.issubset(sys_els) or sys_els.issubset(target_els) or overlap >= len(target_els) - 1):
                    for rec in rec_list[:5]:
                        if not _is_excluded(rec):
                            analogue_candidates.append((overlap, rec))

            # Sort by elemental overlap descending
            analogue_candidates.sort(key=lambda x: x[0], reverse=True)

            for _, m in analogue_candidates:
                precs = sorted(m["precursors"])
                key = tuple(precs)
                if key not in seen_keys:
                    seen_keys.add(key)
                    results.append(PrecedentRecipe(
                        target=m["target"],
                        precursors=m["precursors"],
                        max_heating_T_C=_sanitize_T(m["max_heating_T_C"]),
                        max_heating_time_h=m["max_heating_time_h"],
                        atmosphere=m["atmosphere"],
                        doi=m["doi"],
                        source_dataset=m["source"],
                        match_type="analogue",
                    ))
                    if len(results) >= limit:
                        break

        return results


_DEFAULT_RETRIEVER: LiteraturePrecedentRetriever | None = None


def default_precedent_retriever() -> LiteraturePrecedentRetriever:
    global _DEFAULT_RETRIEVER
    if _DEFAULT_RETRIEVER is None:
        _DEFAULT_RETRIEVER = LiteraturePrecedentRetriever()
    return _DEFAULT_RETRIEVER
