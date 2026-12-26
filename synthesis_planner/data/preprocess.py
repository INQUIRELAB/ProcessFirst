"""Unify, normalise and quality-flag datasets A (Kononova 2019) and B (Lee 2025).

Design rules
------------
* Raw files are never modified; outputs go to ``data/processed``.
* Missing processing parameters stay missing (NaN). They are never imputed as zero.
* No record is silently dropped. Problems are recorded in ``flags``; downstream tasks
  filter explicitly and report counts.
* Dataset B's ``conditions_forDOI`` are extracted per paper, not per reaction. Condition
  labels derived from them are marked ``conditions_scope = "paper"``.
* "No impurity reported" is NOT "success". The column is ``impurity_reported`` (bool, B only).
"""

from __future__ import annotations

import gzip
import json
import logging
import math
from collections import Counter

import numpy as np
import pandas as pd

from synthesis_planner.chem.formula import chemical_family, chemical_system, elements_supplied, try_parse
from synthesis_planner.paths import INTERIM_DIR, PROCESSED_DIR, RAW_DIR, REPORTS_DIR

log = logging.getLogger(__name__)

TEMP_TO_C = {"C": lambda v: v, "°C": lambda v: v, "K": lambda v: v - 273.15, "℃": lambda v: v}
TIME_TO_H = {"h": 1.0, "hr": 1.0, "hrs": 1.0, "hour": 1.0, "hours": 1.0, "min": 1 / 60, "mins": 1 / 60,
             "minute": 1 / 60, "minutes": 1 / 60, "s": 1 / 3600, "sec": 1 / 3600, "d": 24.0, "day": 24.0,
             "days": 24.0, "week": 168.0, "weeks": 168.0}

ATMOSPHERE_MAP = {
    "air": "air", "ambient": "air", "atmosphere": "air", "static air": "air", "flowing air": "air",
    "oxygen": "oxidizing", "o2": "oxidizing", "pure oxygen": "oxidizing",
    "argon": "inert", "ar": "inert", "nitrogen": "inert", "n2": "inert", "helium": "inert", "he": "inert",
    "inert": "inert", "vacuum": "vacuum",
    "hydrogen": "reducing", "h2": "reducing", "forming gas": "reducing", "carbon monoxide": "reducing",
    "co": "reducing", "ar/h2": "reducing", "n2/h2": "reducing", "ammonia": "reducing", "nh3": "reducing",
    "thermal carbon": "reducing", "carbon": "reducing",
    "h2s": "sulfidizing", "cs2": "sulfidizing", "sulfur": "sulfidizing", "sulfur vapor": "sulfidizing",
    "carbon dioxide": "co2", "co2": "co2",
}
# Furnace-temperature data-quality window (heuristic extraction check, documented; not a chemical rule).
T_PLAUSIBLE_C = (20.0, 2500.0)
TIME_PLAUSIBLE_H = (0.0, 2000.0)


def _num(v) -> float:
    try:
        x = float(v)
        return x if math.isfinite(x) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def _norm_formula_list(materials: list[dict]) -> tuple[list[str], list[str], list[str]]:
    reduced, raw, errors = [], [], []
    for m in materials:
        f = m.get("material_formula") or m.get("material_string") or ""
        raw.append(f)
        p, err = try_parse(f)
        if p is None:
            errors.append(err)
        else:
            reduced.append(p.reduced)
    return reduced, raw, errors


def _atm_category(s: str) -> str:
    return ATMOSPHERE_MAP.get(str(s).strip().lower(), "other")


def _base_record(source: str, idx: int, doi: str, target_raw: str, precursors: list[dict]) -> dict:
    flags: list[str] = []
    tp, terr = try_parse(target_raw)
    prec_red, prec_raw, perr = _norm_formula_list(precursors)
    if tp is None:
        flags.append("target_unparseable")
    else:
        flags += [f"target_{n}" for n in tp.normalizations]
    if perr:
        flags.append("precursor_unparseable")
    if not precursors:
        flags.append("no_precursors")
    prec_elements = set()
    for f in prec_red:
        p, _ = try_parse(f)
        prec_elements |= set(p.elements)
    rec = {
        "record_id": f"{source}:{idx}",
        "raw_id": idx,
        "source": source,
        "doi": (doi or "").strip().lower(),
        "target_raw": target_raw,
        "target": tp.reduced if tp else None,
        "target_elements": sorted(tp.elements) if tp else [],
        "family": chemical_family(tp.element_set) if tp else "unknown",
        "chemsys": chemical_system(tp.elements) if tp else None,
        "precursors_raw": prec_raw,
        "precursors": sorted(set(prec_red)),
        "precursor_parse_errors": perr,
        "target_parse_error": terr,
    }
    if tp is not None and not perr and precursors:
        sup = elements_supplied(tp.elements, prec_elements)
        if sup["missing"]:
            flags.append("target_element_not_in_precursors")
        rec["elements_missing_from_precursors"] = sup["missing"]
    else:
        rec["elements_missing_from_precursors"] = []
    rec["flags"] = flags
    return rec


def _summarise_ops(ops: list[dict]) -> dict:
    """ops: list of {type, temps_C: [..], times_h: [..], atmospheres: [..]} in document order."""
    heat = [o for o in ops if o["type"] == "Heating"]
    temps = [t for o in heat for t in o["temps_C"]]
    times = [t for o in heat for t in o["times_h"]]
    first_T = next((max(o["temps_C"]) for o in heat if o["temps_C"]), float("nan"))
    max_T = max(temps) if temps else float("nan")
    hot_op = max((o for o in heat if o["temps_C"]), key=lambda o: max(o["temps_C"]), default=None)
    atm_hot = sorted({_atm_category(a) for a in (hot_op or {}).get("atmospheres", [])})
    atm_any = sorted({_atm_category(a) for o in heat for a in o["atmospheres"]})
    return {
        "op_sequence": [o["type"] for o in ops],
        "n_heating_ops": len(heat),
        "first_heating_T_C": first_T,
        "max_heating_T_C": max_T,
        "max_heating_time_h": max(times) if times else float("nan"),
        "total_heating_time_h": sum(times) if times else float("nan"),
        "atmosphere_at_max_T": atm_hot[0] if len(atm_hot) == 1 else ("mixed" if atm_hot else None),
        "atmospheres_any": atm_any,
    }


_A_OPTYPE = {"HeatingOperation": "Heating", "MixingOperation": "Mixing", "Mixing": "Mixing",
             "ShapingOperation": "Shaping", "DryingOperation": "Drying", "QuenchingOperation": "Cooling",
             "StartingSynthesis": "Starting"}


def load_a() -> tuple[list[dict], Counter]:
    path = RAW_DIR / "A_kononova2019/solid-state_dataset_2019-06-27_upd.json"
    data = json.load(open(path, encoding="utf-8"))
    unit_issues: Counter = Counter()
    out = []
    for i, r in enumerate(data):
        rec = _base_record("A", i, r.get("doi"), (r.get("target") or {}).get("material_formula", ""),
                           r.get("precursors") or [])
        ops = []
        for op in r.get("operations") or []:
            cond = op.get("conditions") or {}
            temps, times = [], []
            for t in cond.get("heating_temperature") or []:
                conv = TEMP_TO_C.get(t.get("units"))
                vals = t.get("values") or [t.get("max_value")]
                if conv is None:
                    unit_issues[f"temp_unit:{t.get('units')}"] += 1
                    continue
                temps += [conv(_num(v)) for v in vals if not math.isnan(_num(v))]
            for t in cond.get("heating_time") or []:
                f = TIME_TO_H.get(str(t.get("units")).strip().lower())
                vals = t.get("values") or [t.get("max_value")]
                if f is None:
                    unit_issues[f"time_unit:{t.get('units')}"] += 1
                    continue
                times += [_num(v) * f for v in vals if not math.isnan(_num(v))]
            ops.append({"type": _A_OPTYPE.get(op.get("type"), op.get("type")), "temps_C": temps,
                        "times_h": times, "atmospheres": list(cond.get("atmosphere") or [])})
        rec.update(_summarise_ops(ops))
        rec["conditions_scope"] = "reaction"
        rec["reaction_string"] = r.get("reaction_string")
        rec["paragraph"] = r.get("paragraph_string")
        rec["target_mp_id"] = (r.get("target") or {}).get("mp_id")
        rec["impurity_reported"] = None
        rec["impurity_phases"] = []
        rec["has_variable_target"] = bool((r.get("target") or {}).get("amounts_vars"))
        out.append(rec)
    return out, unit_issues


def load_b() -> tuple[list[dict], Counter]:
    path = RAW_DIR / "B_lee2025_impurity/SS_rxns_80806.json.gz"
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        data = json.load(fh)
    unit_issues: Counter = Counter()
    out = []
    for i, r in enumerate(data):
        targets = r.get("target") or []
        t0 = targets[0] if targets else {}
        rec = _base_record("B", i, r.get("DOI"), t0.get("material_formula", ""), r.get("precursors") or [])
        if len(targets) > 1:
            rec["flags"].append("multiple_targets")
        ops = []
        for c in r.get("conditions_forDOI") or []:
            temps, times = [], []
            for t in c.get("temp_values") or []:
                conv = TEMP_TO_C.get(t.get("units"))
                if conv is None:
                    unit_issues[f"temp_unit:{t.get('units')}"] += 1
                    continue
                temps += [conv(_num(v)) for v in (t.get("values") or []) if not math.isnan(_num(v))]
            for t in c.get("time_values") or []:
                f = TIME_TO_H.get(str(t.get("units")).strip().lower())
                if f is None:
                    unit_issues[f"time_unit:{t.get('units')}"] += 1
                    continue
                times += [_num(v) * f for v in (t.get("values") or []) if not math.isnan(_num(v))]
            ops.append({"type": c.get("act_type"), "temps_C": temps, "times_h": times, "atmospheres": []})
        rec.update(_summarise_ops(ops))
        rec["atmosphere_at_max_T"] = None  # B env tokens are not reliable atmosphere labels (see report)
        rec["atmospheres_any"] = []
        rec["conditions_scope"] = "paper"
        tr = r.get("target_reaction") or []
        rec["reaction_string"] = tr[0][3] if tr and len(tr[0]) > 3 else None
        rec["paragraph"] = None
        rec["target_mp_id"] = t0.get("mp_id")
        rec["target_mp_eabovehull"] = t0.get("mp_eabovehull")
        imp = r.get("impurity_phase") or []
        rec["impurity_reported"] = bool(imp)
        imp_red = []
        for m in imp:
            p, _ = try_parse(m.get("material_formula") or "")
            imp_red.append(p.reduced if p else (m.get("material_formula") or m.get("material_string")))
        rec["impurity_phases"] = imp_red
        rec["has_variable_target"] = bool(t0.get("amounts_vars"))
        out.append(rec)
    return out, unit_issues


def _quality_flags(df: pd.DataFrame) -> pd.DataFrame:
    lo, hi = T_PLAUSIBLE_C
    bad_t = df["max_heating_T_C"].notna() & ~df["max_heating_T_C"].between(lo, hi)
    df.loc[bad_t, "flags"] = df.loc[bad_t, "flags"].apply(lambda f: f + ["heating_T_outside_extraction_window"])
    lo, hi = TIME_PLAUSIBLE_H
    bad_h = df["max_heating_time_h"].notna() & ~df["max_heating_time_h"].between(lo, hi, inclusive="right")
    df.loc[bad_h, "flags"] = df.loc[bad_h, "flags"].apply(lambda f: f + ["heating_time_outside_extraction_window"])
    return df


def build(years: dict[str, int | None] | None = None) -> pd.DataFrame:
    a, ua = load_a()
    b, ub = load_b()
    df = pd.DataFrame(a + b)
    df = _quality_flags(df)
    df["reaction_key"] = df.apply(
        lambda r: f"{r['target']}|{'+'.join(r['precursors'])}" if r["target"] and r["precursors"] else None, axis=1)
    # Duplicate grouping: identical (doi, reaction_key) within or across sources.
    df["dup_group"] = df.groupby(["doi", "reaction_key"], dropna=False).ngroup()
    df.loc[df["reaction_key"].isna(), "dup_group"] = -1
    grp = df[df["dup_group"] >= 0].groupby("dup_group")["source"].agg(lambda s: "".join(sorted(set(s))))
    df["dup_sources"] = df["dup_group"].map(grp)
    # Canonical row per duplicate group: prefer A (reaction-scoped conditions), merge impurity info from B.
    df["_pref"] = (df["source"] != "A").astype(int)
    df = df.sort_values(["dup_group", "_pref", "record_id"])
    df["is_canonical"] = ~df.duplicated("dup_group") | (df["dup_group"] < 0)
    imp = df[df["source"] == "B"].groupby("dup_group").agg(
        impurity_reported_b=("impurity_reported", "max"), impurity_phases_b=("impurity_phases", "sum"))
    df = df.merge(imp, left_on="dup_group", right_index=True, how="left")
    df = df.drop(columns="_pref")
    if years is not None:
        df["year"] = df["doi"].map(lambda d: years.get(d)).astype("Float64")
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out = PROCESSED_DIR / "records.parquet"
    df.to_parquet(out, index=False)
    (INTERIM_DIR / "unit_issues.json").write_text(json.dumps({"A": ua, "B": ub}, indent=2), encoding="utf-8")
    log.info("Wrote %s (%d rows)", out, len(df))
    return df


def quality_report(df: pd.DataFrame) -> dict:
    flags = Counter(f for fl in df["flags"] for f in fl)
    rep = {
        "n_records": int(len(df)),
        "by_source": df["source"].value_counts().to_dict(),
        "flags": dict(flags),
        "records_without_flags": int((df["flags"].apply(len) == 0).sum()),
        "variable_target": int(df["has_variable_target"].sum()),
        "duplicate_groups_multi_record": int((df[df.dup_group >= 0].groupby("dup_group").size() > 1).sum()),
        "rows_in_duplicate_groups": int(df[df.dup_group >= 0].duplicated("dup_group", keep=False).sum()),
        "canonical_rows": int(df["is_canonical"].sum()),
        "cross_source_groups": int((df.drop_duplicates("dup_group")["dup_sources"] == "AB").sum()),
        "family_counts_canonical": df[df.is_canonical]["family"].value_counts().to_dict(),
        "label_coverage_canonical": {
            "max_heating_T_C": int(df[df.is_canonical]["max_heating_T_C"].notna().sum()),
            "max_heating_time_h": int(df[df.is_canonical]["max_heating_time_h"].notna().sum()),
            "atmosphere_at_max_T": int(df[df.is_canonical]["atmosphere_at_max_T"].notna().sum()),
        },
        "B_impurity_reported": int(df[(df.source == "B")]["impurity_reported"].sum()),
        "unique_targets_canonical": int(df[df.is_canonical]["target"].nunique()),
        "unique_dois": int(df["doi"].nunique()),
    }
    if "year" in df:
        rep["records_without_year"] = int(df["year"].isna().sum())
        rep["year_range"] = [float(df["year"].min()), float(df["year"].max())]
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "dataset_quality.json").write_text(json.dumps(rep, indent=2, default=str), encoding="utf-8")
    return rep


def load_years() -> dict[str, int | None]:
    p = INTERIM_DIR / "doi_metadata.jsonl"
    years = {}
    if p.exists():
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            years[r["doi"]] = r.get("year")
    return years


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    df = build(load_years())
    print(json.dumps(quality_report(df), indent=2, default=str))
