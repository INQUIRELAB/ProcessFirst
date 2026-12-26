"""Parser for NASA Chemical Equilibrium with Applications (CEA) thermodynamic database."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
import pandas as pd

log = logging.getLogger(__name__)


def parse_nasa_cea_thermo(raw_dir: Path) -> pd.DataFrame:
    inp_path = raw_dir / "thermo.inp"
    if not inp_path.exists():
        log.warning("NASA CEA thermo.inp missing in %s", raw_dir)
        return pd.DataFrame()

    lines = inp_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    start_idx = 0
    for idx, l in enumerate(lines):
        if l.strip().lower() == "thermo":
            start_idx = idx + 2
            break

    records = []
    i = start_idx
    while i < len(lines):
        l = lines[i]
        if not l.strip() or l.startswith("!"):
            i += 1
            continue
        if l.strip().upper() == "END PRODUCTS":
            i += 1
            continue
        if l.strip().lower() == "end":
            break

        species_name = l[:18].strip()
        comments = l[18:].strip()
        i += 1
        if i >= len(lines):
            break

        l2 = lines[i]
        i += 1
        try:
            n_intervals = int(l2[:2].strip())
        except (ValueError, IndexError):
            continue

        phase_char = l2[51:52] if len(l2) > 51 else "0"
        phase = "gas" if phase_char in ("0", " ", "") else "condensed"
        clean_formula = re.sub(r"\((cr|L|a|b|c|d|s|A|B|I|II|III)\)$", "", species_name).strip()

        mol_weight_str = l2[52:65].strip() if len(l2) >= 65 else ""
        hf_str = l2[65:].strip() if len(l2) >= 66 else ""
        try:
            mw = float(mol_weight_str) if mol_weight_str else None
            hf298_j = float(hf_str) if hf_str else None
            hf298_kj = (hf298_j / 1000.0) if hf298_j is not None else None
        except ValueError:
            mw, hf298_j, hf298_kj = None, None, None

        intervals = []
        overall_t_min = None
        overall_t_max = None

        if n_intervals == 0:
            if i < len(lines):
                i += 1
        else:
            for _ in range(n_intervals):
                if i + 2 >= len(lines):
                    break
                int_hdr = lines[i]
                int_c1 = lines[i + 1]
                int_c2 = lines[i + 2]
                i += 3
                try:
                    t_min = float(int_hdr[:11].strip())
                    t_max = float(int_hdr[11:22].strip())
                    if overall_t_min is None or t_min < overall_t_min:
                        overall_t_min = t_min
                    if overall_t_max is None or t_max > overall_t_max:
                        overall_t_max = t_max
                except ValueError:
                    t_min, t_max = None, None

                c1_parts = [int_c1[k * 16:(k + 1) * 16].replace("D", "E").replace("d", "E").strip() for k in range(5)]
                c2_parts = [int_c2[k * 16:(k + 1) * 16].replace("D", "E").replace("d", "E").strip() for k in range(5)]
                intervals.append({
                    "T_min_K": t_min,
                    "T_max_K": t_max,
                    "coeffs_a1_a5": c1_parts,
                    "coeffs_a6_a7_b1_b2": c2_parts
                })

        records.append({
            "species_id": f"cea:{species_name}:{len(records)}",
            "species_name": species_name,
            "clean_formula": clean_formula,
            "phase": phase,
            "comments": comments,
            "molecular_weight_g_mol": mw,
            "delta_f_H_298_J_mol": hf298_j,
            "delta_f_H_298_kJ_mol": hf298_kj,
            "n_intervals": n_intervals,
            "T_min_K": overall_t_min,
            "T_max_K": overall_t_max,
            "intervals_json": json.dumps(intervals),
            "data_origin": "nasa_cea"
        })

    df = pd.DataFrame(records)
    log.info("Parsed %d NASA CEA thermodynamic species.", len(df))
    return df

