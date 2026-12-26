"""Parser for NIST-JANAF Thermochemical Tables (NIST SRD 13)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
import pandas as pd

log = logging.getLogger(__name__)


def parse_janaf_catalog_and_tables(raw_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse species metadata catalog and all temperature-resolved thermodynamic points."""
    cat_path = raw_dir / "catalog.json"
    tables_dir = raw_dir / "tables"
    if not cat_path.exists() or not tables_dir.exists():
        log.warning("JANAF catalog or tables directory missing in %s", raw_dir)
        return pd.DataFrame(), pd.DataFrame()

    catalog = json.loads(cat_path.read_text(encoding="utf-8"))
    species_records = []
    point_records = []

    for entry in catalog:
        t_id = entry.get("table")
        formula = entry.get("formula", "").strip()
        state = entry.get("state", "").strip()
        name = entry.get("name", "").strip()
        cas = entry.get("cas", "").strip()

        species_rec = {
            "table_id": t_id,
            "formula": formula,
            "state": state,
            "name": name,
            "cas_number": cas if cas else None,
            "n_points": 0,
            "T_min_K": None,
            "T_max_K": None,
            "delta_f_H_298_kJ_mol": None,
            "data_origin": "nist_janaf"
        }

        fpath = tables_dir / f"{t_id}.txt"
        if not fpath.exists():
            species_records.append(species_rec)
            continue

        lines = fpath.read_text(encoding="utf-8", errors="ignore").splitlines()
        if len(lines) < 3:
            species_records.append(species_rec)
            continue

        t_points = []
        for l in lines[2:]:
            parts = l.split("\t")
            if len(parts) >= 8:
                try:
                    t_k = float(parts[0])
                    cp = float(parts[1]) if parts[1].strip() not in ("INFINITE", "", "NaN") else None
                    s = float(parts[2]) if parts[2].strip() not in ("INFINITE", "", "NaN") else None
                    h_diff = float(parts[4]) if parts[4].strip() not in ("INFINITE", "", "NaN") else None
                    df_h = float(parts[5]) if parts[5].strip() not in ("INFINITE", "", "NaN") else None
                    df_g = float(parts[6]) if parts[6].strip() not in ("INFINITE", "", "NaN") else None
                    log_kf = float(parts[7]) if parts[7].strip() not in ("INFINITE", "", "NaN") else None
                    
                    point_records.append({
                        "table_id": t_id,
                        "formula": formula,
                        "state": state,
                        "T_K": t_k,
                        "Cp_J_mol_K": cp,
                        "S_J_mol_K": s,
                        "H_diff_kJ_mol": h_diff,
                        "delta_f_H_kJ_mol": df_h,
                        "delta_f_G_kJ_mol": df_g,
                        "log_Kf": log_kf
                    })
                    t_points.append((t_k, df_h))
                except ValueError:
                    pass

        if t_points:
            species_rec["n_points"] = len(t_points)
            species_rec["T_min_K"] = t_points[0][0]
            species_rec["T_max_K"] = t_points[-1][0]
            # Find 298.15 K enthalpy of formation
            for tk, dfh in t_points:
                if abs(tk - 298.15) < 0.01:
                    species_rec["delta_f_H_298_kJ_mol"] = dfh
                    break
        species_records.append(species_rec)

    df_species = pd.DataFrame(species_records)
    df_points = pd.DataFrame(point_records)
    log.info("Parsed %d JANAF species and %d temperature-resolved thermodynamic points.",
             len(df_species), len(df_points))
    return df_species, df_points

