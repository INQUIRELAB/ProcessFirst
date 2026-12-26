"""Canonical filesystem locations. All paths are overridable by environment variables."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

REPO_ROOT = Path(os.environ.get("SYNPLAN_REPO", Path(__file__).resolve().parents[1]))
load_dotenv(REPO_ROOT / ".env")

DATA_DIR = Path(os.environ.get("SYNPLAN_DATA", REPO_ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
SPLITS_DIR = DATA_DIR / "splits"
MANIFEST_DIR = DATA_DIR / "manifests"

CHECKPOINT_DIR = Path(os.environ.get("SYNPLAN_CHECKPOINTS", REPO_ROOT / "checkpoints"))
RECIPE_BUNDLE_DIR = Path(os.environ.get("RECIPE_BUNDLE_DIR", REPO_ROOT / "recipe_tc_k300_bundle"))
REPORTS_DIR = REPO_ROOT / "reports"
TRACES_DIR = REPORTS_DIR / "traces"
CONFIG_DIR = REPO_ROOT / "configs"

# Large LLM weights live on a fast native filesystem (WSL ext4 by default).
HF_HOME = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))


def ensure_dirs() -> None:
    for d in (RAW_DIR, INTERIM_DIR, PROCESSED_DIR, SPLITS_DIR, MANIFEST_DIR,
              CHECKPOINT_DIR, REPORTS_DIR, TRACES_DIR):
        d.mkdir(parents=True, exist_ok=True)
