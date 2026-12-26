"""Leakage-aware evaluation splits.

All splits operate on canonical rows (one row per duplicate group) and are written as
``record_id -> split`` maps to ``data/splits``. Four protocols:

1. ``chrono``     publication-grouped chronological split (year from DOI metadata).
                  Rows whose year is unknown are excluded (counted). ``chrono_A`` applies
                  the same rule to Dataset A rows only (used by A-only experts).
2. ``target``     held-out target compositions (grouped by reduced target formula).
3. ``chemsys``    held-out chemical systems (grouped by the target's element set).
4. ``sulfide_ood`` every sulfide target is test; models never see a sulfide target in training.

Leakage controls (applied to every protocol):
* a DOI never appears in more than one split (publication grouping);
* any val/test row whose ``reaction_key`` (target + precursor set) also occurs in train is
  removed from val/test and counted (exact-duplicate reaction leakage);
* rows whose target composition appears in train are tagged ``seen_target`` in chrono
  splits so results can be reported separately for novel targets.
"""

from __future__ import annotations

import hashlib
import json
import logging

import numpy as np
import pandas as pd

from synthesis_planner.paths import PROCESSED_DIR, SPLITS_DIR

log = logging.getLogger(__name__)
SEED = 20261027


def _hash_bucket(key: str, salt: str) -> float:
    h = hashlib.sha256(f"{salt}:{key}".encode()).hexdigest()
    return int(h[:12], 16) / float(1 << 48)


def _group_split(keys: pd.Series, frac_val: float, frac_test: float, salt: str) -> pd.Series:
    b = keys.map(lambda k: _hash_bucket(str(k), salt))
    return pd.Series(np.where(b < frac_test, "test", np.where(b < frac_test + frac_val, "val", "train")),
                     index=keys.index)


def _enforce_doi_grouping(df: pd.DataFrame, split: pd.Series) -> tuple[pd.Series, int]:
    """A DOI spanning several splits leaks paper-level context; its non-train rows are excluded."""
    s = split.copy()
    multi = df.assign(s=s).groupby("doi")["s"].nunique()
    bad = set(multi[multi > 1].index)
    mask = df["doi"].isin(bad) & (s != "train")
    s[mask] = "excluded_doi_overlap"
    return s, int(mask.sum())


def _remove_reaction_leakage(df: pd.DataFrame, split: pd.Series) -> tuple[pd.Series, int]:
    s = split.copy()
    train_keys = set(df.loc[s == "train", "reaction_key"].dropna())
    mask = s.isin(["val", "test"]) & df["reaction_key"].isin(train_keys)
    s[mask] = "excluded_reaction_in_train"
    return s, int(mask.sum())


def _chrono_split(rows: pd.DataFrame, name: str, val_year: int | None, test_year: int | None) -> dict:
    """Publication-year split; default cutoffs are the 70th/80th year percentiles of ``rows``."""
    known = rows[rows["year"].notna()]
    if known.empty:
        raise ValueError(f"{name}: no rows with a known publication year")
    if test_year is None:
        test_year = int(np.floor(known["year"].quantile(0.80)))
    if val_year is None:
        val_year = int(np.floor(known["year"].quantile(0.70)))
        if val_year >= test_year:
            val_year = test_year - 1
    y = known["year"].astype(float)
    s = pd.Series(np.where(y >= test_year, "test", np.where(y >= val_year, "val", "train")), index=known.index)
    s, n_leak = _remove_reaction_leakage(known, s)
    seen_targets = set(known.loc[s == "train", "target"])
    out = pd.DataFrame({"record_id": known["record_id"], "split": s,
                        "seen_target": known["target"].isin(seen_targets)})
    out.to_parquet(SPLITS_DIR / f"{name}.parquet", index=False)
    return {"val_year_from": val_year, "test_year_from": test_year,
            "excluded_unknown_year": int(rows["year"].isna().sum()),
            "removed_reaction_leakage": n_leak, "counts": s.value_counts().to_dict(),
            "test_novel_target_rows": int(((s == "test") & ~out["seen_target"]).sum())}


def build_splits(chrono_val_year: int | None = None, chrono_test_year: int | None = None) -> dict:
    df = pd.read_parquet(PROCESSED_DIR / "records.parquet")
    base = df[df["is_canonical"] & df["target"].notna() & (df["precursors"].apply(len) > 0)].copy()
    report: dict = {"n_canonical_usable": int(len(base))}
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. chronological: pooled corpus, and Dataset A alone (Kononova 2019 ends before the pooled
    # test cutoff, so experts trained only on A fields need their own year cutoffs).
    report["chrono_excluded_unknown_year"] = int(base["year"].isna().sum())
    report["chrono"] = _chrono_split(base, "chrono", chrono_val_year, chrono_test_year)
    report["chrono_A"] = _chrono_split(base[base["source"] == "A"], "chrono_A", None, None)

    # 2/3. grouped splits
    for name, key, salt in (("target", "target", "tgt"), ("chemsys", "chemsys", "sys")):
        s = _group_split(base[key], 0.1, 0.1, f"{SEED}:{salt}")
        s, n_doi = _enforce_doi_grouping(base, s)
        s, n_leak = _remove_reaction_leakage(base, s)
        pd.DataFrame({"record_id": base["record_id"], "split": s}).to_parquet(SPLITS_DIR / f"{name}.parquet", index=False)
        report[name] = {"removed_doi_overlap": n_doi, "removed_reaction_leakage": n_leak,
                        "counts": s.value_counts().to_dict()}

    # 4. sulfide OOD
    is_sulf = base["family"] == "sulfide"
    s = pd.Series(np.where(is_sulf, "test", "train"), index=base.index)
    nonsulf_val = (~is_sulf) & (_group_split(base["target"], 0.1, 0.0, f"{SEED}:sulf") == "val")
    s[nonsulf_val] = "val"
    s, n_doi = _enforce_doi_grouping(base, s)
    s, n_leak = _remove_reaction_leakage(base, s)
    pd.DataFrame({"record_id": base["record_id"], "split": s}).to_parquet(SPLITS_DIR / "sulfide_ood.parquet", index=False)
    report["sulfide_ood"] = {"removed_doi_overlap": n_doi, "removed_reaction_leakage": n_leak,
                             "counts": s.value_counts().to_dict()}

    (SPLITS_DIR / "split_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def load_split(name: str) -> pd.DataFrame:
    """Return canonical records joined with the named split assignment."""
    df = pd.read_parquet(PROCESSED_DIR / "records.parquet")
    sp = pd.read_parquet(SPLITS_DIR / f"{name}.parquet")
    return df.merge(sp, on="record_id", how="inner")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print(json.dumps(build_splits(), indent=2))
