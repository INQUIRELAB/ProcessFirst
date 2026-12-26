"""Parser for NIST CTCMS Self-Diffusion and Impurity Diffusion database."""

from __future__ import annotations

import json
import logging
import math
import re
from pathlib import Path
import pandas as pd

log = logging.getLogger(__name__)

R_GAS_CONSTANT = 8.314462618  # J / (mol * K)
EV_TO_J_PER_MOL = 96485.3321  # 1 eV/particle = 96485.33 J/mol


def _clean_str(s: str | None) -> str | None:
    if not s or s.strip() in ("", "None", "n/a", "not available", "NaN"):
        return None
    return s.strip()


def _parse_val(val_str: str | None) -> float | None:
    if not val_str:
        return None
    s = str(val_str).strip()
    if s in ("", "not available", "NaN", "n/a"):
        return None
    # If multiple values semicolon-separated, take the primary (first)
    first = s.split(";")[0].replace("*", "").strip()
    try:
        v = float(first)
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def _parse_temp_range(ts_str: str | None) -> tuple[float | None, float | None]:
    if not ts_str:
        return None, None
    s = str(ts_str).strip()
    if s in ("", "not available", "NaN", "n/a"):
        return None, None
    m = re.match(r"(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)", s)
    if m:
        try:
            return float(m.group(1)), float(m.group(2))
        except ValueError:
            return None, None
    try:
        v = float(s)
        return v, v
    except ValueError:
        return None, None


def _extract_doi_and_citation(html_ref: str | None) -> tuple[str | None, str | None]:
    if not html_ref:
        return None, None
    s = str(html_ref).strip()
    # Extract href
    m_url = re.search(r'href=[\'"]([^\'"]+)[\'"]', s)
    url = m_url.group(1) if m_url else None
    # Strip html tags for plain citation
    plain = re.sub(r'<[^>]+>', '', s).strip()
    # Extract DOI from url if present
    doi = None
    if url:
        m_doi = re.search(r'10\.\d{4,9}/[-._;()/:A-Za-z0-9]+', url)
        if m_doi:
            doi = m_doi.group(0).rstrip(".,;")
    return doi or url, plain


def parse_nist_diffusion(raw_dir: Path) -> pd.DataFrame:
    records = []
    for fname, kind in [("impuritydiffusion.html", "impurity"), ("selfdiffusion.html", "self")]:
        fpath = raw_dir / fname
        if not fpath.exists():
            log.warning("File missing: %s", fpath)
            continue
        text = fpath.read_text(encoding="utf-8", errors="ignore")
        m = re.search(r'var docs_json = (\{.*?\});\s*var render_items', text, re.DOTALL)
        if not m:
            log.warning("Could not find docs_json in %s", fname)
            continue
        doc = json.loads(m.group(1))
        for doc_id, doc_val in doc.items():
            for ref in doc_val.get("roots", {}).get("references", []):
                if ref.get("type") != "ColumnDataSource":
                    continue
                d = ref.get("attributes", {}).get("data", {})
                if "lD0" not in d or "lDiffElmnt" not in d:
                    continue

                diffs = d["lDiffElmnt"]
                for el_idx, diff_list in enumerate(diffs):
                    if not isinstance(diff_list, list) or not diff_list:
                        continue
                    sym = d.get("sym", [""] * len(diffs))[el_idx]
                    for i in range(len(diff_list)):
                        diffusant = _clean_str(diff_list[i])
                        if not diffusant:
                            continue
                        
                        if kind == "impurity":
                            # host element is either lMatElmnt or sym
                            host = d["lMatElmnt"][el_idx][i] if "lMatElmnt" in d else sym
                        else:
                            host = sym or diffusant

                        d0_raw = d["lD0"][el_idx][i] if "lD0" in d else None
                        q_raw = d["lQ"][el_idx][i] if "lQ" in d else None
                        ts_raw = d["lTs"][el_idx][i] if "lTs" in d else None
                        struct_raw = d["lStrct"][el_idx][i] if "lStrct" in d else None
                        dir_raw = d["lDiffDr"][el_idx][i] if "lDiffDr" in d else None
                        mthd_raw = d["lMthds"][el_idx][i] if "lMthds" in d else None
                        dets_raw = d["lDets"][el_idx][i] if "lDets" in d else None
                        ref_raw = d["lRefs"][el_idx][i] if "lRefs" in d else None

                        d0_m2_s = _parse_val(d0_raw)
                        q_kj_mol = _parse_val(q_raw)
                        q_j_mol = q_kj_mol * 1000.0 if q_kj_mol is not None else None
                        q_ev = (q_j_mol / EV_TO_J_PER_MOL) if q_j_mol is not None else None
                        t_min_k, t_max_k = _parse_temp_range(ts_raw)
                        doi, citation = _extract_doi_and_citation(ref_raw)

                        # Compute D at limits if parameters exist
                        d_min = None
                        d_max = None
                        if d0_m2_s is not None and q_j_mol is not None:
                            if t_min_k and t_min_k > 0:
                                d_min = d0_m2_s * math.exp(-q_j_mol / (R_GAS_CONSTANT * t_min_k))
                            if t_max_k and t_max_k > 0:
                                d_max = d0_m2_s * math.exp(-q_j_mol / (R_GAS_CONSTANT * t_max_k))

                        method_norm = "experimental" if "exp" in str(mthd_raw).lower() else "first_principles_dft"
                        rec = {
                            "parameter_id": f"nist_diff:{kind}:{len(records)}",
                            "diffusion_type": kind,
                            "diffusant": diffusant,
                            "host": host,
                            "crystal_structure": _clean_str(struct_raw),
                            "direction": _clean_str(dir_raw),
                            "D0_m2_s": d0_m2_s,
                            "Q_kJ_mol": q_kj_mol,
                            "Q_J_mol": q_j_mol,
                            "Q_eV": q_ev,
                            "T_min_K": t_min_k,
                            "T_max_K": t_max_k,
                            "D_at_T_min_m2_s": d_min,
                            "D_at_T_max_m2_s": d_max,
                            "method": method_norm,
                            "measurement_details": _clean_str(dets_raw),
                            "source_doi": doi,
                            "citation": citation,
                            "data_origin": "nist_ctcms"
                        }
                        records.append(rec)

    df = pd.DataFrame(records)
    log.info("Parsed %d NIST diffusion records (%d impurity, %d self).",
             len(df), sum(df["diffusion_type"] == "impurity"), sum(df["diffusion_type"] == "self"))
    return df

