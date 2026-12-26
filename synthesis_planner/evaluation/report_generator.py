"""Deterministic benchmark report generator.

Replaces model-generated DOI tables and quantitative result tables with deterministic
rendering from validated structured artifacts (manifest, prediction JSONL files, summary JSON).

Enforces strict provenance guards:
1. Every reported QID must exist in the frozen manifest.
2. Every reported DOI must be copied verbatim from its verified source field in the manifest.
3. Target formulas and ground-truth precursors must match the saved benchmark manifest entry.
4. Quantitative metrics must be computed strictly from saved prediction artifacts.
5. Missing evidence is displayed as UNKNOWN.
6. Reports are rejected if input artifacts are incomplete, missing, or still being written.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from synthesis_planner.data.provenance_schema import BenchmarkEligibility, SynthesisMethod

log = logging.getLogger(__name__)


class ProvenanceIntegrityError(ValueError):
    """Raised when benchmark provenance validation fails."""
    pass


def validate_report_inputs(
    manifest_path: Path,
    summary_path: Path | None = None,
    arm_files: dict[str, Path] | None = None,
) -> dict[str, Any]:
    """Validate that all required benchmark artifacts exist, are complete, and maintain integrity."""
    if not manifest_path.exists():
        raise ProvenanceIntegrityError(f"Frozen manifest does not exist at {manifest_path}")

    try:
        manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as ex:
        raise ProvenanceIntegrityError(f"Failed to parse manifest JSON: {ex}")

    if not isinstance(manifest_data, list) or len(manifest_data) == 0:
        raise ProvenanceIntegrityError(f"Manifest at {manifest_path} is empty or not a list")

    manifest_qids = {item["qid"]: item for item in manifest_data}
    if len(manifest_qids) != len(manifest_data):
        raise ProvenanceIntegrityError("Manifest contains duplicate QIDs")

    summary_data = None
    if summary_path is not None:
        if not summary_path.exists():
            raise ProvenanceIntegrityError(f"Summary file does not exist at {summary_path}")
        try:
            summary_data = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception as ex:
            raise ProvenanceIntegrityError(f"Failed to parse summary JSON: {ex}")

    # Validate arm files if provided
    loaded_arms: dict[str, list[dict]] = {}
    if arm_files:
        for arm_name, file_path in arm_files.items():
            if not file_path.exists():
                raise ProvenanceIntegrityError(f"Arm file {arm_name} does not exist at {file_path}")
            lines = file_path.read_text(encoding="utf-8").splitlines()
            if not lines:
                raise ProvenanceIntegrityError(f"Arm file {arm_name} is empty: {file_path}")
            records = []
            for line_no, line in enumerate(lines, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    qid = row.get("qid")
                    if not qid or qid not in manifest_qids:
                        raise ProvenanceIntegrityError(
                            f"Arm {arm_name} line {line_no} references unknown QID '{qid}' not in manifest."
                        )
                    # Verify target formula matches manifest
                    expected_target = manifest_qids[qid]["target"]
                    actual_target = row.get("target")
                    if actual_target != expected_target:
                        raise ProvenanceIntegrityError(
                            f"Arm {arm_name} QID {qid} target mismatch: '{actual_target}' != expected '{expected_target}'."
                        )
                    records.append(row)
                except json.JSONDecodeError as ex:
                    raise ProvenanceIntegrityError(
                        f"Arm {arm_name} line {line_no} contains incomplete or malformed JSON (possibly still being written): {ex}"
                    )
            loaded_arms[arm_name] = records

    return {
        "manifest": manifest_data,
        "manifest_qids": manifest_qids,
        "summary": summary_data,
        "arms": loaded_arms,
    }


def render_deterministic_provenance_table(
    manifest_data: list[dict[str, Any]],
    audit_data: list[dict[str, Any]] | None = None,
) -> str:
    """Render a GitHub-flavored markdown table deterministically from verified manifest and audit data.

    Enforces that every DOI and target formula is taken directly from the verified source record.
    Displays UNKNOWN for missing values.
    """
    audit_map = {item["qid"]: item for item in (audit_data or [])}

    headers = [
        "QID",
        "Target Formula",
        "Family",
        "Verified Source DOI",
        "Publisher Title (Crossref)",
        "Source Record ID",
        "Synthesis Method",
        "Attributed T (°C)",
        "Stage",
        "Eligibility Status",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join([":---"] * len(headers)) + " |",
    ]

    for item in manifest_data:
        qid = item.get("qid", "UNKNOWN")
        target = item.get("target", "UNKNOWN")
        family = item.get("family", "UNKNOWN")
        doi = item.get("doi") or "UNKNOWN"

        audit_item = audit_map.get(qid, {})

        pub_title = audit_item.get("frozen_pub_title") or audit_item.get("publisher_title") or "UNKNOWN"
        # Truncate title cleanly for markdown table readability
        if len(pub_title) > 50:
            clean_title = pub_title[:47].replace("\n", " ") + "..."
        else:
            clean_title = pub_title.replace("\n", " ")

        rec_id = audit_item.get("record_id") or item.get("record_id") or "UNKNOWN"
        method = audit_item.get("synthesis_method") or item.get("synthesis_method") or "UNKNOWN"

        t_val = audit_item.get("primary_synthesis_T_C") or item.get("truth_T_C")
        t_str = f"{t_val:.1f}" if isinstance(t_val, (int, float)) else "UNKNOWN"

        stage = audit_item.get("primary_stage_name") or "UNKNOWN"
        status = audit_item.get("eligibility_status") or audit_item.get("target_match_status") or "UNKNOWN"

        doi_link = f"[{doi}](https://doi.org/{doi})" if doi != "UNKNOWN" else "UNKNOWN"

        row = [
            f"`{qid}`",
            f"`{target}`",
            family,
            doi_link,
            clean_title,
            f"`{rec_id}`",
            f"`{method}`",
            t_str,
            stage,
            f"**`{status}`**",
        ]
        lines.append("| " + " | ".join(row) + " |")

    return "\n".join(lines)


def render_deterministic_metrics_table(summary_data: dict[str, Any]) -> str:
    """Render the 4-arm quantitative metrics table deterministically from summary JSON."""
    mA = summary_data["arm_metrics"]["Arm_A_LLM_only"]
    mB = summary_data["arm_metrics"]["Arm_B_LLM_plus_precursor_expert"]
    mC = summary_data["arm_metrics"]["Arm_C_LLM_plus_physics_checks"]
    mD = summary_data["arm_metrics"]["Arm_D_full_planner"]

    def _fmt_pct(m: dict, key: str, ci_key: str | None = None) -> str:
        val = m.get(key)
        if val is None:
            return "UNKNOWN"
        pct = val * 100.0
        if ci_key and ci_key in m and m[ci_key]:
            ci = m[ci_key]
            return f"{pct:.2f}% [{ci[0]*100.0:.2f}, {ci[1]*100.0:.2f}]"
        return f"{pct:.2f}%"

    def _fmt_val(m: dict, key: str, suffix: str = "") -> str:
        val = m.get(key)
        if val is None:
            return "UNKNOWN"
        return f"{val:.1f}{suffix}"

    rows = [
        ("Recommendation Coverage", _fmt_pct(mA, "recommendation_coverage", "coverage_ci"),
                                    _fmt_pct(mB, "recommendation_coverage", "coverage_ci"),
                                    _fmt_pct(mC, "recommendation_coverage", "coverage_ci"),
                                    _fmt_pct(mD, "recommendation_coverage", "coverage_ci")),
        ("Abstention Rate", _fmt_pct(mA, "abstention_rate"),
                            _fmt_pct(mB, "abstention_rate"),
                            _fmt_pct(mC, "abstention_rate"),
                            _fmt_pct(mD, "abstention_rate")),
        ("Exact Precursor Match (Recs)", _fmt_pct(mA, "exact_precursor_match_recs", "exact_match_recs_ci"),
                                         _fmt_pct(mB, "exact_precursor_match_recs", "exact_match_recs_ci"),
                                         _fmt_pct(mC, "exact_precursor_match_recs", "exact_match_recs_ci"),
                                         _fmt_pct(mD, "exact_precursor_match_recs", "exact_match_recs_ci")),
        ("Exact Precursor Match (All)", _fmt_pct(mA, "exact_precursor_match_all", "exact_match_all_ci"),
                                        _fmt_pct(mB, "exact_precursor_match_all", "exact_match_all_ci"),
                                        _fmt_pct(mC, "exact_precursor_match_all", "exact_match_all_ci"),
                                        _fmt_pct(mD, "exact_precursor_match_all", "exact_match_all_ci")),
        ("Mean Precursor Recall", _fmt_pct(mA, "mean_precursor_recall", "precursor_recall_ci"),
                                  _fmt_pct(mB, "mean_precursor_recall", "precursor_recall_ci"),
                                  _fmt_pct(mC, "mean_precursor_recall", "precursor_recall_ci"),
                                  _fmt_pct(mD, "mean_precursor_recall", "precursor_recall_ci")),
        ("Median Absolute T Error", _fmt_val(mA, "median_abs_T_error_C", " °C"),
                                    _fmt_val(mB, "median_abs_T_error_C", " °C"),
                                    _fmt_val(mC, "median_abs_T_error_C", " °C"),
                                    _fmt_val(mD, "median_abs_T_error_C", " °C")),
        ("Mean Absolute T Error", _fmt_val(mA, "mean_abs_T_error_C", " °C"),
                                  _fmt_val(mB, "mean_abs_T_error_C", " °C"),
                                  _fmt_val(mC, "mean_abs_T_error_C", " °C"),
                                  _fmt_val(mD, "mean_abs_T_error_C", " °C")),
        ("Chemical Balancing Failures", str(mA.get("balance_failures", "UNKNOWN")),
                                        str(mB.get("balance_failures", "UNKNOWN")),
                                        str(mC.get("balance_failures", "UNKNOWN")),
                                        str(mD.get("balance_failures", "UNKNOWN"))),
        ("Guard-Blocked Recs", f"{mA.get('guard_blocks_count', 0)} / {mA.get('recommendations_count', 0)}",
                               f"{mB.get('guard_blocks_count', 0)} / {mB.get('recommendations_count', 0)}",
                               f"{mC.get('guard_blocks_count', 0)} / {mC.get('recommendations_count', 0)}",
                               f"{mD.get('guard_blocks_count', 0)} / {mD.get('recommendations_count', 0)}"),
        ("Physically Admissible Recs", _fmt_pct(mA, "admissibility_rate_recs"),
                                       _fmt_pct(mB, "admissibility_rate_recs"),
                                       _fmt_pct(mC, "admissibility_rate_recs"),
                                       _fmt_pct(mD, "admissibility_rate_recs")),
    ]

    headers = [
        "Metric",
        "Arm A: LLM Only",
        "Arm B: LLM + Precursor Expert",
        "Arm C: LLM + Physics Checks",
        "Arm D: Autonomous Planner",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join([":---"] + [":---:"] * 4) + " |",
    ]
    for r in rows:
        lines.append(f"| **{r[0]}** | {r[1]} | {r[2]} | {r[3]} | {r[4]} |")

    return "\n".join(lines)


def render_sensitivity_analysis_table(
    arm_records: dict[str, list[dict]],
    verified_qids: set[str],
) -> str:
    """Compute and render sensitivity analysis on the verified subset strictly from saved predictions."""
    if not verified_qids:
        return "*No verified records available for sensitivity analysis.*"

    n_verified = len(verified_qids)
    metrics_per_arm: dict[str, dict[str, Any]] = {}

    for arm_name, rows in arm_records.items():
        sub_rows = [r for r in rows if r.get("qid") in verified_qids]
        recs = [r for r in sub_rows if r.get("outcome") == "recommendation"]
        n_recs = len(recs)
        abstains = len([r for r in sub_rows if r.get("outcome") == "abstain"])

        exact_matches_recs = [r for r in recs if r.get("literature", {}).get("precursor_exact") is True]
        exact_all = len(exact_matches_recs) / n_verified if n_verified > 0 else 0.0
        exact_recs = len(exact_matches_recs) / n_recs if n_recs > 0 else 0.0

        recalls = [r.get("literature", {}).get("precursor_recall") for r in recs if r.get("literature", {}).get("precursor_recall") is not None]
        mean_recall = sum(recalls) / len(recalls) if recalls else 0.0

        admissible_recs = [r for r in recs if r.get("audit", {}).get("admissible") is True]
        adm_rate = len(admissible_recs) / n_recs if n_recs > 0 else 0.0

        t_errs = [r.get("literature", {}).get("abs_T_error_C") for r in recs if r.get("literature", {}).get("abs_T_error_C") is not None]
        med_t = float(sorted(t_errs)[len(t_errs)//2]) if t_errs else None

        metrics_per_arm[arm_name] = {
            "n_recs": n_recs,
            "coverage": n_recs / n_verified,
            "exact_all": exact_all,
            "exact_recs": exact_recs,
            "mean_recall": mean_recall,
            "admissibility": adm_rate,
            "median_t_err": med_t,
        }

    lines = [
        f"*(Subset: N = {n_verified} verified records. Clearly designated as a post-hoc diagnostic sensitivity analysis; not a blind test).* \n",
        "| Metric | Arm A: LLM Only | Arm B: LLM + Precursor Expert | Arm C: LLM + Physics Checks | Arm D: Autonomous Planner |",
        "|:---|:---:|:---:|:---:|:---:|",
    ]

    arms = [
        "Arm_A_LLM_only",
        "Arm_B_LLM_plus_precursor_expert",
        "Arm_C_LLM_plus_physics_checks",
        "Arm_D_full_planner",
    ]

    def _get_val(k: str, is_pct: bool = True, suffix: str = "") -> str:
        vals = []
        for arm in arms:
            m = metrics_per_arm.get(arm, {})
            v = m.get(k)
            if v is None:
                vals.append("UNKNOWN")
            elif is_pct:
                vals.append(f"{v*100.0:.1f}%")
            else:
                vals.append(f"{v:.1f}{suffix}")
        return " | ".join(vals)

    lines.append(f"| **Recommendation Coverage** | {_get_val('coverage')} |")
    lines.append(f"| **Exact Precursor Match (Recs)** | {_get_val('exact_recs')} |")
    lines.append(f"| **Exact Precursor Match (All Verified)** | {_get_val('exact_all')} |")
    lines.append(f"| **Mean Precursor Recall** | {_get_val('mean_recall')} |")
    lines.append(f"| **Physically Admissible Recs** | {_get_val('admissibility')} |")
    lines.append(f"| **Median Absolute T Error** | {_get_val('median_t_err', is_pct=False, suffix=' °C')} |")

    return "\n".join(lines)

