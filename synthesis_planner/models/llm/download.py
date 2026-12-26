"""Download and verify official Qwen3.5 checkpoints from the Hugging Face Hub."""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

from synthesis_planner.paths import MANIFEST_DIR

log = logging.getLogger(__name__)

SUPPORTED_MODELS = {
    "Qwen/Qwen3.5-9B": "primary",
    "Qwen/Qwen3.5-27B": "stronger-model experiment",
}


class ModelVerificationError(RuntimeError):
    pass


def _sha256(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def download_model(repo_id: str, revision: str | None = None, hash_weights: bool = True) -> dict:
    """Download a pinned model snapshot, verify weights against Hub LFS hashes, write a manifest."""
    if repo_id not in SUPPORTED_MODELS:
        raise ValueError(f"Unsupported model {repo_id!r}; supported: {sorted(SUPPORTED_MODELS)}")
    api = HfApi()
    info = api.model_info(repo_id, revision=revision, files_metadata=True)
    resolved_revision = info.sha
    expected = {s.rfilename: s for s in info.siblings}
    log.info("Downloading %s @ %s", repo_id, resolved_revision)
    local_dir = Path(snapshot_download(repo_id, revision=resolved_revision))

    weight_files = sorted(p for p in local_dir.glob("*.safetensors"))
    if not weight_files:
        raise ModelVerificationError(f"No safetensors weights found in {local_dir}")
    for required in ("config.json", "tokenizer_config.json"):
        if not (local_dir / required).exists():
            raise ModelVerificationError(f"Missing {required} in {local_dir}")

    files = []
    for wf in weight_files:
        meta = expected.get(wf.name)
        record = {"file": wf.name, "size_bytes": wf.stat().st_size}
        if meta is not None and meta.size is not None and meta.size != record["size_bytes"]:
            raise ModelVerificationError(f"Size mismatch for {wf.name}: {record['size_bytes']} != {meta.size}")
        if hash_weights:
            digest = _sha256(wf)
            record["sha256"] = digest
            lfs = getattr(meta, "lfs", None) if meta is not None else None
            hub_sha = lfs.sha256 if lfs is not None else None
            record["hub_lfs_sha256"] = hub_sha
            if hub_sha and hub_sha != digest:
                raise ModelVerificationError(f"SHA-256 mismatch for {wf.name}")
        files.append(record)

    config = json.loads((local_dir / "config.json").read_text(encoding="utf-8"))
    manifest = {
        "repo_id": repo_id,
        "role": SUPPORTED_MODELS[repo_id],
        "revision": resolved_revision,
        "license": (info.card_data or {}).get("license") if info.card_data else None,
        "local_dir": str(local_dir),
        "architectures": config.get("architectures"),
        "model_type": config.get("model_type"),
        "weight_files": files,
        "total_weight_bytes": sum(f["size_bytes"] for f in files),
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
    }
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    out = MANIFEST_DIR / f"model_{repo_id.replace('/', '__')}.json"
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log.info("Wrote model manifest %s", out)
    return manifest


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("repo_id", default="Qwen/Qwen3.5-9B", nargs="?")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--no-hash", action="store_true")
    args = ap.parse_args()
    m = download_model(args.repo_id, args.revision, hash_weights=not args.no_hash)
    print(json.dumps({k: m[k] for k in ("repo_id", "revision", "model_type", "total_weight_bytes")}, indent=2))
