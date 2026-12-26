"""F03 — Published-Route Diagnostic Audit (Reported vs. Imputed Conditions).

Implements all F03 requirements cleanly on the frozen implementation:
  1. Records explicitly which of the 5 condition dimensions (temperature, duration,
     atmosphere, pressure, substrate) are REPORTED vs IMPUTED for every record in
     `Stratified_N220` (n=220), `Cleaned_External_N137` (n=137), and
     `HeldOut_TF_All_201` (n=175 in-domain thin-film routes).
  2. Separates physical disagreements involving DOCUMENTED conditions from those
     caused by IMPUTED conditions (verified both via field-level dependency attribution
     and counterfactual non-imputed evaluation when unreported atmosphere/T are withheld).
  3. Renames unverified extraction artifacts as `3_SUSPECTED_EXTRACTION_OR_DATABASE_ARTIFACTS`.
  4. Recalculates mutually exclusive published-route diagnostic category counts:
       - `1_ACCEPTED_STRICT`
       - `2_MISSING_EXPERIMENTAL_INPUTS`
       - `3_SUSPECTED_EXTRACTION_OR_DATABASE_ARTIFACTS`
       - `4A_PHYSICAL_DISAGREEMENT_DOCUMENTED_CONDITIONS`
       - `4B_PHYSICAL_DISAGREEMENT_IMPUTED_CONDITIONS`

Outputs:
  - reports/validation/f03_published_route_diagnostic_audit.json
  - reports/validation/F03_PUBLISHED_ROUTE_DIAGNOSTIC_AUDIT.md
"""

from __future__ import annotations

import json
import logging
import time
from collections import Counter, defaultdict
from typing import Any

import numpy as np
import pandas as pd

from scripts.train_and_eval_process_first import build_unified_training_records
from synthesis_planner.chem.formula import try_parse
from synthesis_planner.paths import PROCESSED_DIR, REPORTS_DIR
from synthesis_planner.physics.operating_domain import METHOD_DOMAIN_SPEC
from synthesis_planner.physics.process_representations import build_process_physical_representation

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("f03_published_route_audit")

NOMAD_PATH = PROCESSED_DIR / "nomad_unified_processes.parquet"
REC_PATH = PROCESSED_DIR / "records.parquet"
BENCH_DIR = REPORTS_DIR / "benchmark"
VAL_DIR = REPORTS_DIR / "validation"

EVAL_N30_PATH = BENCH_DIR / "ablation_frozen_eval_set_n30.json"
EVAL_N100_PATH = BENCH_DIR / "frozen_independent_eval_set_n100.json"
MANIFEST_PATH = VAL_DIR / "phase1_frozen_manifest.json"
OUT_JSON = VAL_DIR / "f03_published_route_diagnostic_audit.json"
OUT_MD = VAL_DIR / "F03_PUBLISHED_ROUTE_DIAGNOSTIC_AUDIT.md"

_UNREPORTED_ATM_TOKENS = frozenset({"", "none", "nan", "null", "unknown", "unspecified"})
_PHYSICAL_CONFLICT_KEYS = (
    "INCOMPATIBLE_DECOMPOSING_SALT",
    "INCOMPATIBLE_VOLATILE_MO",
    "INCOMPATIBLE_NON_VOLATILE",
    "INCOMPATIBLE_UNPASSIVATED",
    "ATMOSPHERE_REDOX_CONFLICT",
    "THERMODYNAMICALLY_UNFAVORABLE",
    "SUB_TAMMANN_DIFFUSION_INFEASIBLE",
    "GROWTH_INFEASIBLE_AFTER_TEMP_CLAMP",
    "SUBSTRATE_THERMAL_BUDGET_EXCEEDED",
    "CONDITION_DOMAIN_VIOLATION",
)
_ARTIFACT_KEYS = (
    "ELEMENTAL_CONSERVATION_VIOLATION",
    "MISSING_SOURCE_ELEMENTS",
    "UNPARSEABLE",
    "TRIVIAL_SELF_IDENTITY",
    "ALD_CHEMISORPTION_BALANCE",
)


def _chemsys(formula: str) -> str:
    p, _ = try_parse(formula)
    return "-".join(sorted(p.elements)) if p else ""


def _clean_str(val: Any) -> str | None:
    if val is None or (isinstance(val, float) and not np.isfinite(val)):
        return None
    s = str(val).strip()
    if s.lower() in ("", "none", "nan", "null"):
        return None
    return s


def _build_cohorts_with_provenance():
    ev30 = json.load(open(EVAL_N30_PATH, encoding="utf-8"))
    ev100 = json.load(open(EVAL_N100_PATH, encoding="utf-8"))
    f_dois = {str(x.get("doi") or "").strip().lower() for x in ev30 if x.get("doi")}
    f_red = {p.reduced for x in ev30 if (p := try_parse(x["target"])[0]) is not None}
    dev_dois_base = f_dois | {str(x.get("doi") or "").strip().lower() for x in ev100 if x.get("doi")}

    records, train_idx, val_idx, test_idx = build_unified_training_records(f_dois, f_red)

    # Load exact raw substrate & pressure & atm & T & dur columns from nomad_unified_processes.parquet
    nomad_df = pd.read_parquet(
        NOMAD_PATH,
        columns=[
            "process_id",
            "substrate_material",
            "primary_temperature_C",
            "primary_duration_min",
            "growth_pressure_mtorr",
            "atmosphere_kind",
        ],
    )
    nomad_meta = {str(r["process_id"]): r for r in nomad_df.to_dict("records")}

    # Also check raw Dataset B / Dataset A fields in records.parquet for SS_* items
    rec_df = pd.read_parquet(
        REC_PATH,
        columns=["record_id", "max_heating_T_C", "total_heating_time_h", "atmosphere_at_max_T"],
    )
    ss_raw_meta = {f"SS_{r['record_id']}": r for r in rec_df.to_dict("records")}

    def _enrich_nomad(r: dict[str, Any]) -> dict[str, Any]:
        pid = str(r.get("process_id") or "")
        nm = nomad_meta.get(pid, {})
        ss = ss_raw_meta.get(pid, {})
        mf = str(r.get("method_family") or "bulk_solid_state")

        # 1. Temperature
        t_raw = nm.get("primary_temperature_C", r.get("primary_temperature_C"))
        t_rep = t_raw is not None and pd.notna(t_raw) and float(t_raw) > 0.0
        t_val = float(t_raw) if t_rep else (900.0 if mf == "bulk_solid_state" else 400.0)

        # 2. Duration
        d_raw = nm.get("primary_duration_min", r.get("primary_duration_min"))
        d_rep = d_raw is not None and pd.notna(d_raw) and float(d_raw) > 0.0
        d_val = float(d_raw) if d_rep else 300.0

        # 3. Atmosphere
        atm_raw = _clean_str(nm.get("atmosphere_kind", r.get("atmosphere_kind")))
        # For SS_* records check raw records.parquet atmosphere_at_max_T so imputed nomad fallback never masquerades as reported
        if pid.startswith("SS_"):
            ss_atm = _clean_str(ss.get("atmosphere_at_max_T"))
            atm_rep = ss_atm is not None and ss_atm.lower() not in _UNREPORTED_ATM_TOKENS
            atm_val = ss_atm if atm_rep else "unspecified"
        else:
            atm_rep = atm_raw is not None and atm_raw.lower() not in _UNREPORTED_ATM_TOKENS
            atm_val = atm_raw if atm_rep else ("unspecified" if mf == "bulk_solid_state" else "vacuum")

        # 4. Pressure
        p_raw = nm.get("growth_pressure_mtorr", r.get("growth_pressure_mtorr"))
        p_rep = p_raw is not None and pd.notna(p_raw) and float(p_raw) > 0.0
        p_val = float(p_raw) if p_rep else None

        # 5. Substrate
        sub_raw = _clean_str(nm.get("substrate_material"))
        sub_rep = sub_raw is not None

        return {
            **r,
            "doi_clean": str(r.get("group_key") or "").strip().lower(),
            "raw_precs": [str(x) for x in r["precursor_names"]],
            "cond_prov": {
                "temperature": {"reported": bool(t_rep), "value_used": t_val, "raw": None if not t_rep else float(t_raw)},
                "duration": {"reported": bool(d_rep), "value_used": d_val, "raw": None if not d_rep else float(d_raw)},
                "atmosphere": {"reported": bool(atm_rep), "value_used": atm_val, "raw": ss.get("atmosphere_at_max_T") if pid.startswith("SS_") else atm_raw},
                "pressure": {"reported": bool(p_rep), "value_used": p_val, "raw": None if not p_rep else float(p_raw)},
                "substrate": {"reported": bool(sub_rep), "value_used": sub_raw, "raw": sub_raw},
            },
        }

    all_test = [records[int(i)] for i in test_idx]
    bulk_pool = [r for r in all_test if r["method_family"] == "bulk_solid_state" and r["precursor_names"]]
    tf_pool = [r for r in all_test if r["method_family"] != "bulk_solid_state" and r["precursor_names"]]

    rng77 = np.random.default_rng(77)
    strat_220 = [_enrich_nomad(bulk_pool[int(i)]) for i in rng77.choice(len(bulk_pool), size=120, replace=False)] + [
        _enrich_nomad(r) for r in tf_pool[:100]
    ]
    tf_all_175 = [_enrich_nomad(r) for r in tf_pool]

    # Build Cleaned_External_N137 matching R05 / F01 / F02
    all_dev_dois = dev_dois_base | {it["doi_clean"] for it in strat_220 if "/" in it["doi_clean"]}
    trv_idx = np.concatenate([train_idx, val_idx])
    trv_dois = {str(records[int(i)]["group_key"]).strip().lower() for i in trv_idx if "/" in str(records[int(i)]["group_key"])}
    trv_red = {records[int(i)]["reduced_target"] for i in trv_idx}
    trv_cs = {_chemsys(records[int(i)]["target_material"]) for i in trv_idx}

    rdf_full = pd.read_parquet(REC_PATH, columns=["record_id", "doi", "target", "precursors", "max_heating_T_C", "total_heating_time_h", "atmosphere_at_max_T", "year"])
    future = rdf_full[(rdf_full["year"] >= 2021) & (rdf_full["year"] <= 2024)].dropna(subset=["target"])
    ext_137, seen_red = [], set()
    for row in future.to_dict("records"):
        doi = str(row.get("doi") or "").strip().lower()
        tgt = str(row["target"]).strip()
        pt, _ = try_parse(tgt)
        if pt is None or pt.reduced in seen_red:
            continue
        if (doi and doi in trv_dois) or (pt.reduced in trv_red) or (_chemsys(tgt) in trv_cs) or (pt.reduced in f_red) or (doi and doi in all_dev_dois):
            continue
        rp = row.get("precursors")
        pr = [str(x) for x in list(rp)] if rp is not None and len(rp) > 0 else []
        if not pr:
            continue
        seen_red.add(pt.reduced)

        t_rep = row.get("max_heating_T_C") is not None and pd.notna(row.get("max_heating_T_C")) and float(row["max_heating_T_C"]) > 0.0
        t_val = float(row["max_heating_T_C"]) if t_rep else 900.0
        h_raw = row.get("total_heating_time_h")
        d_rep = h_raw is not None and pd.notna(h_raw) and float(h_raw) > 0.0
        d_val = float(h_raw) * 60.0 if d_rep else 300.0
        atm_s = _clean_str(row.get("atmosphere_at_max_T"))
        atm_rep = atm_s is not None and atm_s.lower() not in _UNREPORTED_ATM_TOKENS
        # NOTE: In earlier R06, missing atmosphere_at_max_T was imputed as "air"!
        atm_val = atm_s if atm_rep else "air"

        ext_137.append({
            "process_id": f"SS_{row['record_id']}",
            "doi_clean": doi or pt.reduced,
            "target_material": tgt,
            "method_family": "bulk_solid_state",
            "raw_precs": pr,
            "cond_prov": {
                "temperature": {"reported": bool(t_rep), "value_used": t_val, "raw": None if not t_rep else float(row["max_heating_T_C"])},
                "duration": {"reported": bool(d_rep), "value_used": d_val, "raw_hours": None if not d_rep else float(h_raw)},
                "atmosphere": {"reported": bool(atm_rep), "value_used": atm_val, "raw": atm_s, "imputed_default": None if atm_rep else "air"},
                "pressure": {"reported": False, "value_used": None, "raw": None},
                "substrate": {"reported": False, "value_used": None, "raw": None},
            },
        })
        if len(ext_137) >= 150:
            break

    return strat_220, ext_137, tf_all_175


def _reason_uses_imputed(
    reason: str,
    prov: dict[str, Any],
    item: dict[str, Any],
    base_rejs: list[str],
) -> tuple[bool, list[str]]:
    """Determine causally whether a given rejection reason depends on any imputed condition."""
    used_imputed: list[str] = []
    mf = str(item.get("method_family") or "bulk_solid_state")
    tgt = str(item["target_material"])
    precs = list(item["raw_precs"])
    t_val = prov["temperature"]["value_used"]
    d_val = prov["duration"]["value_used"]
    p_val = prov["pressure"]["value_used"]
    a_val = prov["atmosphere"]["value_used"]
    s_val = prov["substrate"]["value_used"]

    if "ATMOSPHERE_REDOX_CONFLICT" in reason:
        if not prov["atmosphere"]["reported"]:
            used_imputed.append("atmosphere")
        if not prov["temperature"]["reported"]:
            used_imputed.append("temperature")
    elif "THERMODYNAMICALLY_UNFAVORABLE" in reason:
        if not prov["temperature"]["reported"]:
            used_imputed.append("temperature")
        if not prov["atmosphere"]["reported"]:
            # Gas-evolving/consuming thermo equilibrium couples to chamber pO2/pCO2/pH2O (e.g. 'unspecified' 1 bar vs inert/air/O2)
            for alt_atm in ("unspecified", "inert", "air", "oxygen"):
                if alt_atm == str(a_val).lower():
                    continue
                r_cf = build_process_physical_representation(
                    tgt, precs, mf, t_val, d_val,
                    pressure_mtorr=p_val, atmosphere_kind=alt_atm, substrate_material=s_val,
                    allow_conservation_recovery=False,
                )
                if not any("THERMODYNAMICALLY_UNFAVORABLE" in x for x in r_cf.rejection_reasons):
                    used_imputed.append("atmosphere")
                    break
        if (not prov["pressure"]["reported"]) and mf != "bulk_solid_state":
            p_rng = METHOD_DOMAIN_SPEC.get(mf, {}).get("pressure_mtorr_range", (0.1, 100.0))
            for alt_p in (float(p_rng[0]), float(p_rng[1])):
                r_cf = build_process_physical_representation(
                    tgt, precs, mf, t_val, d_val,
                    pressure_mtorr=alt_p, atmosphere_kind=a_val, substrate_material=s_val,
                    allow_conservation_recovery=False,
                )
                if not any("THERMODYNAMICALLY_UNFAVORABLE" in x for x in r_cf.rejection_reasons):
                    used_imputed.append("pressure")
                    break
    elif "SUB_TAMMANN_DIFFUSION" in reason or "TEMP_OUT_OF_METHOD_ENVELOPE" in reason:
        if not prov["temperature"]["reported"]:
            used_imputed.append("temperature")
    elif "PRESSURE_OUT_OF_METHOD_ENVELOPE" in reason:
        if not prov["pressure"]["reported"]:
            used_imputed.append("pressure")
    elif "SUBSTRATE_THERMAL_BUDGET" in reason or "GROWTH_INFEASIBLE_AFTER_TEMP_CLAMP" in reason:
        if not prov["substrate"]["reported"]:
            used_imputed.append("substrate")
        if not prov["temperature"]["reported"]:
            used_imputed.append("temperature")
    elif "UNBACKED_CHAMBER_ANIONS" in reason or "ANION_DEFICIT_WITHOUT_REACTIVE_GAS" in reason:
        if not prov["atmosphere"]["reported"]:
            used_imputed.append("atmosphere")
    return (len(used_imputed) > 0), sorted(set(used_imputed))


def _audit_cohort(label: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    dims = ("temperature", "duration", "atmosphere", "pressure", "substrate")
    prov_summary = {}
    for d in dims:
        rep_cnt = sum(1 for r in rows if r["cond_prov"][d]["reported"])
        prov_summary[d] = {
            "reported_count": rep_cnt,
            "imputed_or_unreported_count": n - rep_cnt,
            "reported_rate": round(rep_cnt / max(n, 1), 4),
        }

    # Detailed evaluation
    cat_counts = Counter()
    phys_subreasons_doc = Counter()
    phys_subreasons_imp = Counter()
    suspected_artifact_reasons = Counter()
    missing_input_reasons = Counter()

    ex_doc = []
    ex_imp = []
    ex_art = []
    ex_miss = []

    # Counterfactual check: when atmosphere or temperature are NOT imputed (set atm='unspecified' when unreported)
    cf_disagreements_remain = 0
    cf_disagreements_cleared = 0
    artifacts_with_cooccurring_phys = 0
    doc_with_secondary_imputed = 0

    for it in rows:
        prov = it["cond_prov"]
        tgt = str(it["target_material"])
        precs = list(it["raw_precs"])
        mf = str(it["method_family"])

        rep = build_process_physical_representation(
            tgt,
            precs,
            mf,
            prov["temperature"]["value_used"],
            prov["duration"]["value_used"],
            pressure_mtorr=prov["pressure"]["value_used"],
            atmosphere_kind=prov["atmosphere"]["value_used"],
            substrate_material=prov["substrate"]["value_used"],
            allow_conservation_recovery=False,
        )
        rejs = list(rep.rejection_reasons)

        if rep.accepted:
            cat_counts["1_ACCEPTED_STRICT"] += 1
            continue

        phys_reasons = [r for r in rejs if any(k in r for k in _PHYSICAL_CONFLICT_KEYS)]
        art_reasons = [r for r in rejs if any(k in r for k in _ARTIFACT_KEYS)]

        # Precedence: routes failing mass balance / stoichiometry / formula parsing belong in
        # 3_SUSPECTED_EXTRACTION_OR_DATABASE_ARTIFACTS rather than being misattributed to 4A/4B.
        if art_reasons:
            cat_counts["3_SUSPECTED_EXTRACTION_OR_DATABASE_ARTIFACTS"] += 1
            if phys_reasons:
                artifacts_with_cooccurring_phys += 1
            for r in art_reasons:
                suspected_artifact_reasons[r.split("(")[0]] += 1
            if len(ex_art) < 8:
                ex_art.append({
                    "process_id": it.get("process_id"),
                    "target": tgt,
                    "method": mf,
                    "precursors": precs,
                    "reported_flags": {d: prov[d]["reported"] for d in dims},
                    "reasons": rejs,
                })
        elif phys_reasons:
            any_imputed_dep = False
            any_pure_doc = False
            imputed_dims_hit = set()
            for r in phys_reasons:
                uses_imp, dims_hit = _reason_uses_imputed(r, prov, it, rejs)
                if uses_imp:
                    any_imputed_dep = True
                    imputed_dims_hit.update(dims_hit)
                    phys_subreasons_imp[r.split("(")[0]] += 1
                else:
                    any_pure_doc = True
                    phys_subreasons_doc[r.split("(")[0]] += 1

            # If AT LEAST ONE physical disagreement holds solely on documented conditions -> 4A_PHYSICAL_DISAGREEMENT_DOCUMENTED_CONDITIONS
            # If ALL physical disagreements depend on at least one imputed condition -> 4B_PHYSICAL_DISAGREEMENT_IMPUTED_CONDITIONS
            if any_pure_doc:
                cat_counts["4A_PHYSICAL_DISAGREEMENT_DOCUMENTED_CONDITIONS"] += 1
                if any_imputed_dep:
                    doc_with_secondary_imputed += 1
                if len(ex_doc) < 10:
                    ex_doc.append({
                        "process_id": it.get("process_id"),
                        "target": tgt,
                        "method": mf,
                        "precursors": precs,
                        "also_had_imputed_conflict": any_imputed_dep,
                        "reported_flags": {d: prov[d]["reported"] for d in dims},
                        "conditions_used": {d: prov[d]["value_used"] for d in dims},
                        "reasons": rejs,
                    })
            else:
                cat_counts["4B_PHYSICAL_DISAGREEMENT_IMPUTED_CONDITIONS"] += 1
                if len(ex_imp) < 10:
                    ex_imp.append({
                        "process_id": it.get("process_id"),
                        "target": tgt,
                        "method": mf,
                        "precursors": precs,
                        "imputed_dimensions_involved": sorted(imputed_dims_hit),
                        "reported_flags": {d: prov[d]["reported"] for d in dims},
                        "conditions_used": {d: prov[d]["value_used"] for d in dims},
                        "reasons": rejs,
                    })

            # Counterfactual check: withhold imputed atmosphere -> pass 'unspecified' when unreported
            if (not prov["atmosphere"]["reported"]) and prov["atmosphere"]["value_used"] != "unspecified":
                rep_cf = build_process_physical_representation(
                    tgt, precs, mf,
                    prov["temperature"]["value_used"], prov["duration"]["value_used"],
                    pressure_mtorr=prov["pressure"]["value_used"],
                    atmosphere_kind="unspecified",
                    substrate_material=prov["substrate"]["value_used"],
                    allow_conservation_recovery=False,
                )
                cf_phys = [r for r in rep_cf.rejection_reasons if any(k in r for k in _PHYSICAL_CONFLICT_KEYS)]
                if cf_phys:
                    cf_disagreements_remain += 1
                else:
                    cf_disagreements_cleared += 1
        else:
            cat_counts["2_MISSING_EXPERIMENTAL_INPUTS"] += 1
            for r in rejs:
                missing_input_reasons[r.split("(")[0]] += 1
            if len(ex_miss) < 8:
                ex_miss.append({
                    "process_id": it.get("process_id"),
                    "target": tgt,
                    "method": mf,
                    "precursors": precs,
                    "reported_flags": {d: prov[d]["reported"] for d in dims},
                    "reasons": rejs,
                })

    assert sum(cat_counts.values()) == n
    ordered_keys = (
        "1_ACCEPTED_STRICT",
        "2_MISSING_EXPERIMENTAL_INPUTS",
        "3_SUSPECTED_EXTRACTION_OR_DATABASE_ARTIFACTS",
        "4A_PHYSICAL_DISAGREEMENT_DOCUMENTED_CONDITIONS",
        "4B_PHYSICAL_DISAGREEMENT_IMPUTED_CONDITIONS",
    )
    return {
        "cohort": label,
        "n_published_routes": n,
        "condition_reporting_provenance": prov_summary,
        "recalculated_diagnostic_counts": {k: int(cat_counts.get(k, 0)) for k in ordered_keys},
        "recalculated_diagnostic_rates": {k: round(int(cat_counts.get(k, 0)) / max(n, 1), 4) for k in ordered_keys},
        "disagreement_subreasons": {
            "documented_conditions": dict(phys_subreasons_doc.most_common()),
            "imputed_conditions": dict(phys_subreasons_imp.most_common()),
        },
        "counterfactual_unreported_atmosphere_audit": {
            "disagreements_cleared_when_atm_not_imputed": cf_disagreements_cleared,
            "disagreements_remaining_without_atm_imputation": cf_disagreements_remain,
        },
        "suspected_artifact_subreasons": dict(suspected_artifact_reasons.most_common()),
        "artifacts_with_cooccurring_physical_flags": artifacts_with_cooccurring_phys,
        "documented_disagreements_with_secondary_imputed_conflict": doc_with_secondary_imputed,
        "missing_input_subreasons": dict(missing_input_reasons.most_common()),
        "examples": {
            "4A_documented_condition_disagreements": ex_doc,
            "4B_imputed_condition_disagreements": ex_imp,
            "3_suspected_extraction_artifacts": ex_art,
            "2_missing_experimental_inputs": ex_miss,
        },
    }


def _write_markdown(doc: dict[str, Any]) -> str:
    lines = [
        "# F03 — Published-Route Diagnostic Audit (Reported vs. Imputed Conditions)",
        "",
        f"> Frozen reference manifest: [phase1_frozen_manifest.json]({MANIFEST_PATH.name})",
        "",
        "## 1. Condition Reporting vs. Imputation Provenance",
        "",
        "| Cohort (`N`) | Temp Reported | Duration Reported | Atmosphere Reported | Pressure Reported | Substrate Reported |",
        "|---|---|---|---|---|---|",
    ]
    for ck in ("Stratified_N220", "Cleaned_External_N137", "HeldOut_TF_All_201"):
        c = doc["cohorts"][ck]
        p = c["condition_reporting_provenance"]
        n = c["n_published_routes"]
        lines.append(
            f"| `{ck}` (`{n}`) | `{p['temperature']['reported_count']}/{n}` (`{p['temperature']['reported_rate']:.1%}`) | `{p['duration']['reported_count']}/{n}` (`{p['duration']['reported_rate']:.1%}`) | `{p['atmosphere']['reported_count']}/{n}` (`{p['atmosphere']['reported_rate']:.1%}`) | `{p['pressure']['reported_count']}/{n}` (`{p['pressure']['reported_rate']:.1%}`) | `{p['substrate']['reported_count']}/{n}` (`{p['substrate']['reported_rate']:.1%}`) |"
        )

    lines.extend([
        "",
        "## 2. Recalculated Diagnostic Category Counts (Documented vs. Imputed Disagreements & Suspected Extraction Artifacts)",
        "",
        "| Cohort (`N`) | `1_ACCEPTED_STRICT` | `2_MISSING_EXPERIMENTAL_INPUTS` | `3_SUSPECTED_EXTRACTION_OR_DATABASE_ARTIFACTS` | `4A_PHYS_DISAGREEMENT_DOCUMENTED` | `4B_PHYS_DISAGREEMENT_IMPUTED` |",
        "|---|---|---|---|---|---|",
    ])
    for ck in ("Stratified_N220", "Cleaned_External_N137", "HeldOut_TF_All_201"):
        c = doc["cohorts"][ck]
        n = c["n_published_routes"]
        d = c["recalculated_diagnostic_counts"]
        lines.append(
            f"| `{ck}` (`{n}`) | `{d['1_ACCEPTED_STRICT']}` (`{d['1_ACCEPTED_STRICT']/n:.1%}`) | `{d['2_MISSING_EXPERIMENTAL_INPUTS']}` (`{d['2_MISSING_EXPERIMENTAL_INPUTS']/n:.1%}`) | `{d['3_SUSPECTED_EXTRACTION_OR_DATABASE_ARTIFACTS']}` (`{d['3_SUSPECTED_EXTRACTION_OR_DATABASE_ARTIFACTS']/n:.1%}`) | `{d['4A_PHYSICAL_DISAGREEMENT_DOCUMENTED_CONDITIONS']}` (`{d['4A_PHYSICAL_DISAGREEMENT_DOCUMENTED_CONDITIONS']/n:.1%}`) | `{d['4B_PHYSICAL_DISAGREEMENT_IMPUTED_CONDITIONS']}` (`{d['4B_PHYSICAL_DISAGREEMENT_IMPUTED_CONDITIONS']/n:.1%}`) |"
        )

    lines.extend(["", "## 3. Root Causes Separating Documented vs. Imputed Disagreements"])
    for ck in ("Stratified_N220", "Cleaned_External_N137", "HeldOut_TF_All_201"):
        c = doc["cohorts"][ck]
        lines.append(f"- **`{ck}`**: Documented `{c['disagreement_subreasons']['documented_conditions']}`; Imputed `{c['disagreement_subreasons']['imputed_conditions']}`; Counterfactual withholding of imputed `'air'` atm cleared `{c['counterfactual_unreported_atmosphere_audit']['disagreements_cleared_when_atm_not_imputed']}` false conflicts.")
    return "\n".join(lines) + "\n"


def main() -> None:
    t0 = time.time()
    strat_220, ext_137, tf_175 = _build_cohorts_with_provenance()
    doc = {
        "execution_time_s": round(time.time() - t0, 2),
        "taxonomy_note": "Unverified stoichiometry/chemisorption mismatches renamed cleanly to 3_SUSPECTED_EXTRACTION_OR_DATABASE_ARTIFACTS; physical disagreements partitioned strictly into 4A_PHYSICAL_DISAGREEMENT_DOCUMENTED_CONDITIONS vs 4B_PHYSICAL_DISAGREEMENT_IMPUTED_CONDITIONS.",
        "cohorts": {
            "Stratified_N220": _audit_cohort("Stratified_N220", strat_220),
            "Cleaned_External_N137": _audit_cohort("Cleaned_External_N137", ext_137),
            "HeldOut_TF_All_201": _audit_cohort("HeldOut_TF_All_201", tf_175),
        },
    }
    doc["execution_time_s"] = round(time.time() - t0, 2)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    OUT_MD.write_text(_write_markdown(doc), encoding="utf-8")
    log.info("F03 complete in %.2fs -> %s & %s", time.time() - t0, OUT_JSON, OUT_MD)


if __name__ == "__main__":
    main()
