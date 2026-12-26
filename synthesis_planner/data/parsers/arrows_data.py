"""Parser for ARROWS in situ solid-state reaction progress and phase evolution trajectories."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
import pandas as pd

log = logging.getLogger(__name__)


def parse_arrows_data(raw_dir: Path) -> pd.DataFrame:
    records = []
    # Search root and examples
    files_to_check = [
        ("root", raw_dir / "Exp.json"),
        ("LTOPO", raw_dir / "Examples" / "LTOPO" / "Exp.json"),
        ("NTMO", raw_dir / "Examples" / "NTMO" / "Exp.json"),
        ("YBCO", raw_dir / "Examples" / "YBCO" / "Exp.json"),
    ]

    for sys_name, fpath in files_to_check:
        if not fpath.exists() or fpath.stat().st_size < 100:
            continue
        try:
            data = json.loads(fpath.read_text(encoding="utf-8"))
        except Exception as e:
            log.warning("Could not read %s: %s", fpath, e)
            continue

        univ = data.get("Universal File") or {}
        common_cond = univ.get("Common Experimental Conditions") or {}
        heating_rate = common_cond.get("heating rate")
        atm = common_cond.get("atmosphere")

        for key, val in univ.items():
            if key == "Common Experimental Conditions" or not isinstance(val, dict):
                continue
            precursors = [p.strip() for p in key.split(",")]
            temps_dict = val.get("Temperatures") or {}
            
            for t_str, t_data in temps_dict.items():
                if not isinstance(t_data, dict):
                    continue
                # parse temperature in C
                m_t = re.search(r"(\d+(?:\.\d+)?)", t_str)
                t_c = float(m_t.group(1)) if m_t else None
                t_k = (t_c + 273.15) if t_c is not None else None

                products = t_data.get("products") or []
                weights = t_data.get("product weight fractions") or []
                verified = t_data.get("Experimentally Verified", True)

                # Has in situ XRD spectrum
                has_xrd = "XRD" in t_data and isinstance(t_data["XRD"], dict)
                n_xrd_points = len(t_data["XRD"].get("x", [])) if has_xrd else 0

                rec = {
                    "trajectory_id": f"arrows:{sys_name}:{len(records)}",
                    "system": sys_name,
                    "precursor_mixture": key,
                    "precursors": precursors,
                    "temperature_C": t_c,
                    "temperature_K": t_k,
                    "heating_rate": heating_rate,
                    "atmosphere": atm,
                    "products": products,
                    "product_weight_fractions": weights,
                    "has_xrd_spectrum": has_xrd,
                    "n_xrd_points": n_xrd_points,
                    "experimentally_verified": verified,
                    "data_origin": "arrows_in_situ_xrd"
                }
                records.append(rec)

    df = pd.DataFrame(records)
    log.info("Parsed %d ARROWS in situ reaction evolution points across %d systems.",
             len(df), df["system"].nunique() if not df.empty else 0)
    return df

