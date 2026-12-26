"""Materials Project client and caching layer for solid-state synthesis thermodynamics.

Provides 0 K DFT ground-state thermochemical properties:
- Formation energy per atom (ΔHf)
- Energy above hull (Ehull)
- Crystal system and space group
- Competing phases and decomposition products
- 0 K DFT reaction enthalpy (ΔrH) proxy

All queries are cached in SQLite (data/interim/mp_cache/mp_cache.sqlite) for instant,
offline-reproducible access.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from pymatgen.core import Composition

from synthesis_planner.paths import INTERIM_DIR, RAW_DIR

log = logging.getLogger(__name__)

EV_PER_ATOM_TO_KJ_PER_MOL = 96.485307

# Standard formation enthalpies (kJ/mol) for common gas byproducts/reactants
COMMON_GAS_HF_KJ_MOL: dict[str, float] = {
    "O2": 0.0,
    "N2": 0.0,
    "H2": 0.0,
    "Cl2": 0.0,
    "CO2": -393.51,
    "CO": -110.53,
    "H2O": -241.83,
    "SO2": -296.84,
    "H2S": -20.60,
    "NH3": -45.90,
}


class MPClient:
    """Thread-safe Materials Project client with SQLite persistent caching."""

    def __init__(self, api_key: str | None = None, cache_dir: Path | None = None):
        self.api_key = api_key or os.environ.get("MP_API_KEY")
        self.cache_dir = cache_dir or (INTERIM_DIR / "mp_cache")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.cache_dir / "mp_cache.sqlite"
        self._materials_mem: dict[str, dict[str, Any] | None] = {}
        self._chemsys_mem: dict[str, list[dict[str, Any]]] = {}
        self._init_db()
        self._seed_from_raw_if_empty()
        self._preload_mem_cache()

    def _get_connection(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path, timeout=30.0)

    @contextmanager
    def _open_conn(self) -> Iterator[sqlite3.Connection]:
        conn = self._get_connection()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _preload_mem_cache(self) -> None:
        with self._open_conn() as conn:
            for fmla, raw_json in conn.execute("SELECT formula, data_json FROM materials"):
                try:
                    data = json.loads(raw_json)
                    self._materials_mem[str(fmla)] = None if data.get("_not_found") else data
                except Exception:
                    continue
            for cs, raw_json in conn.execute("SELECT chemsys, data_json FROM chemsys"):
                try:
                    self._chemsys_mem[str(cs)] = json.loads(raw_json)
                except Exception:
                    continue

    def _init_db(self) -> None:
        with self._open_conn() as conn:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS materials (
                    formula TEXT PRIMARY KEY,
                    data_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS chemsys (
                    chemsys TEXT PRIMARY KEY,
                    data_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
            """)

    def _seed_from_raw_if_empty(self) -> None:
        raw_file = RAW_DIR / "materials_project" / "materials_summary.json"
        if not raw_file.exists():
            return
        with self._open_conn() as conn:
            cur = conn.execute("SELECT COUNT(*) FROM materials")
            if cur.fetchone()[0] > 0:
                return
            log.info("Seeding MP SQLite cache from raw materials_summary.json...")
            try:
                with open(raw_file, encoding="utf-8") as f:
                    raw_data = json.load(f)
                for doc in raw_data:
                    fmla = doc.get("formula_pretty")
                    if not fmla:
                        continue
                    ehull = doc.get("energy_above_hull", 999.0)
                    existing = conn.execute("SELECT data_json FROM materials WHERE formula = ?", (fmla,)).fetchone()
                    if existing:
                        old = json.loads(existing[0])
                        if old.get("energy_above_hull_eV_atom", 999.0) <= ehull:
                            continue
                    entry = {
                        "material_id": doc["material_id"],
                        "formula_pretty": doc["formula_pretty"],
                        "energy_above_hull_eV_atom": doc.get("energy_above_hull"),
                        "formation_energy_per_atom_eV": doc.get("formation_energy_per_atom"),
                        "is_stable": doc.get("is_stable", False),
                        "density": doc.get("density"),
                        "volume": doc.get("volume"),
                        "crystal_system": doc.get("crystal_system"),
                        "spacegroup_symbol": doc.get("spacegroup_symbol"),
                        "elements": doc.get("elements", []),
                        "provenance": "Materials Project (raw pre-seed)",
                    }
                    conn.execute(
                        "INSERT OR REPLACE INTO materials VALUES (?, ?, datetime('now'))",
                        (fmla, json.dumps(entry)),
                    )
            except Exception as e:
                log.warning("Could not pre-seed MP cache: %s", e)

    def get_entry(self, formula: str) -> dict[str, Any] | None:
        """Fetch ground-state entry for a chemical formula (cached or via API)."""
        try:
            comp = Composition(formula)
            red_formula = comp.reduced_formula
        except Exception:
            return None

        # Fast in-memory check populated from mp_cache.sqlite
        if red_formula in self._materials_mem:
            return self._materials_mem[red_formula]

        # Check SQLite directly in case written externally after init
        with self._open_conn() as conn:
            row = conn.execute("SELECT data_json FROM materials WHERE formula = ?", (red_formula,)).fetchone()
            if row:
                data = json.loads(row[0])
                val = None if data.get("_not_found") else data
                self._materials_mem[red_formula] = val
                return val

        # If not cached, query live API if key is present
        if not self.api_key:
            self._materials_mem[red_formula] = None
            return None

        try:
            from mp_api.client import MPRester

            with MPRester(self.api_key) as mpr:
                docs = mpr.materials.summary.search(
                    formula=red_formula,
                    fields=[
                        "material_id",
                        "formula_pretty",
                        "energy_above_hull",
                        "formation_energy_per_atom",
                        "is_stable",
                        "band_gap",
                        "symmetry",
                        "elements",
                        "decomposes_to",
                        "density",
                        "volume",
                    ],
                )
                if not docs:
                    with self._open_conn() as conn:
                        conn.execute(
                            "INSERT OR REPLACE INTO materials VALUES (?, ?, datetime('now'))",
                            (red_formula, json.dumps({"_not_found": True})),
                        )
                    self._materials_mem[red_formula] = None
                    return None

                best = min(docs, key=lambda d: d.energy_above_hull if d.energy_above_hull is not None else 999.0)
                entry = {
                    "material_id": str(best.material_id),
                    "formula_pretty": best.formula_pretty,
                    "energy_above_hull_eV_atom": float(best.energy_above_hull) if best.energy_above_hull is not None else None,
                    "formation_energy_per_atom_eV": float(best.formation_energy_per_atom) if best.formation_energy_per_atom is not None else None,
                    "is_stable": bool(best.is_stable),
                    "band_gap_eV": float(best.band_gap) if best.band_gap is not None else None,
                    "crystal_system": str(best.symmetry.crystal_system) if getattr(best, "symmetry", None) else None,
                    "spacegroup_symbol": str(best.symmetry.symbol) if getattr(best, "symmetry", None) else None,
                    "elements": [str(el) for el in best.elements] if best.elements else [],
                    "decomposes_to": [
                        {"material_id": str(d.material_id), "formula": d.formula, "amount": float(d.amount)}
                        for d in getattr(best, "decomposes_to", []) or []
                    ],
                    "density": float(best.density) if getattr(best, "density", None) is not None else None,
                    "volume": float(best.volume) if getattr(best, "volume", None) is not None else None,
                    "provenance": "Materials Project (MPRester API v2)",
                }
                with self._open_conn() as conn:
                    conn.execute(
                        "INSERT OR REPLACE INTO materials VALUES (?, ?, datetime('now'))",
                        (red_formula, json.dumps(entry)),
                    )
                self._materials_mem[red_formula] = entry
                return entry
        except Exception as exc:
            log.warning("MP API query failed for %s: %s", red_formula, exc)
            return None

    def get_formation_energy_kJ_mol(self, formula: str) -> float | None:
        """Returns ΔHf (0 K DFT or standard gas) in kJ/mol for 1 formula unit."""
        if formula in COMMON_GAS_HF_KJ_MOL:
            return COMMON_GAS_HF_KJ_MOL[formula]

        try:
            comp = Composition(formula)
        except Exception:
            return None

        # Elemental standard states have ΔHf = 0
        if len(comp.elements) == 1:
            return 0.0

        entry = self.get_entry(formula)
        if not entry or entry.get("formation_energy_per_atom_eV") is None:
            return None

        ev_per_atom = entry["formation_energy_per_atom_eV"]
        n_atoms = sum(comp.values())
        return ev_per_atom * n_atoms * EV_PER_ATOM_TO_KJ_PER_MOL

    def get_reaction_energy_0k(
        self, reactants: dict[str, float], products: dict[str, float]
    ) -> dict[str, Any]:
        """Calculates ΔrH (0 K DFT proxy) in kJ/mol.

        ΔrH = sum(ν_p * ΔHf(p)) - sum(ν_r * ΔHf(r))
        """
        reac_energies: dict[str, float] = {}
        prod_energies: dict[str, float] = {}
        missing: list[str] = []

        for fmla in reactants:
            hf = self.get_formation_energy_kJ_mol(fmla)
            if hf is None:
                missing.append(fmla)
            else:
                reac_energies[fmla] = hf

        for fmla in products:
            hf = self.get_formation_energy_kJ_mol(fmla)
            if hf is None:
                missing.append(fmla)
            else:
                prod_energies[fmla] = hf

        if missing:
            return {
                "status": "missing_species",
                "missing": missing,
                "dH_rxn_0k_kJ": None,
                "note": f"Materials Project has no 0 K DFT formation energy for: {', '.join(missing)}",
            }

        total_reac = sum(reactants[fmla] * reac_energies[fmla] for fmla in reactants)
        total_prod = sum(products[fmla] * prod_energies[fmla] for fmla in products)
        dH_rxn = total_prod - total_reac

        return {
            "status": "ok",
            "dH_rxn_0k_kJ": round(dH_rxn, 2),
            "reactant_Hf_kJ_mol": reac_energies,
            "product_Hf_kJ_mol": prod_energies,
            "provenance": "Materials Project 0 K DFT ground state proxy",
        }

    def get_chemsys_stable_phases(self, chemsys: str) -> list[dict[str, Any]]:
        """Fetch stable and near-hull phases for a chemical system (e.g. 'Ba-Ti-O')."""
        sorted_sys = "-".join(sorted(chemsys.split("-")))
        if sorted_sys in self._chemsys_mem:
            return self._chemsys_mem[sorted_sys]
        with self._open_conn() as conn:
            row = conn.execute("SELECT data_json FROM chemsys WHERE chemsys = ?", (sorted_sys,)).fetchone()
            if row:
                res = json.loads(row[0])
                self._chemsys_mem[sorted_sys] = res
                return res

        if not self.api_key:
            self._chemsys_mem[sorted_sys] = []
            return []

        try:
            from mp_api.client import MPRester

            with MPRester(self.api_key) as mpr:
                docs = mpr.materials.summary.search(
                    chemsys=sorted_sys,
                    fields=["material_id", "formula_pretty", "energy_above_hull", "formation_energy_per_atom", "is_stable"],
                )
                phases = []
                for d in docs:
                    if d.energy_above_hull is not None and d.energy_above_hull <= 0.05:  # within 50 meV/atom of hull
                        phases.append({
                            "material_id": str(d.material_id),
                            "formula": d.formula_pretty,
                            "energy_above_hull_eV_atom": float(d.energy_above_hull),
                            "formation_energy_per_atom_eV": float(d.formation_energy_per_atom) if d.formation_energy_per_atom is not None else None,
                            "is_stable": bool(d.is_stable),
                        })
                with self._open_conn() as conn:
                    conn.execute(
                        "INSERT OR REPLACE INTO chemsys VALUES (?, ?, datetime('now'))",
                        (sorted_sys, json.dumps(phases)),
                    )
                self._chemsys_mem[sorted_sys] = phases
                return phases
        except Exception as exc:
            log.warning("MP API query failed for chemsys %s: %s", sorted_sys, exc)
            return []


_DEFAULT_CLIENT: MPClient | None = None


def get_mp_client() -> MPClient:
    global _DEFAULT_CLIENT
    if _DEFAULT_CLIENT is None:
        _DEFAULT_CLIENT = MPClient()
    return _DEFAULT_CLIENT
