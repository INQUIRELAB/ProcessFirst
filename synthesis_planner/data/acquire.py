"""Download official datasets with integrity verification and provenance manifests."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

from synthesis_planner.data.sources import JANAF, SOURCES, FileSpec, Source
from synthesis_planner.paths import MANIFEST_DIR, RAW_DIR

log = logging.getLogger(__name__)

USER_AGENT = "synthesis-planner-research/0.1 (academic research; contact via repository)"
_SESSION = requests.Session()
_SESSION.headers["User-Agent"] = USER_AGENT


class IntegrityError(RuntimeError):
    pass


def _hashes(path: Path) -> tuple[str, str]:
    sha, md5 = hashlib.sha256(), hashlib.md5()
    with open(path, "rb") as fh:
        while block := fh.read(1 << 22):
            sha.update(block)
            md5.update(block)
    return sha.hexdigest(), md5.hexdigest()


def _download(url: str, dest: Path, retries: int = 4, timeout: int = 120) -> None:
    """Resumable streaming download with retries."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            headers = {}
            if tmp.exists():
                headers["Range"] = f"bytes={tmp.stat().st_size}-"
            with _SESSION.get(url, stream=True, timeout=timeout, headers=headers, allow_redirects=True) as r:
                if r.status_code == 416:  # already complete
                    break
                r.raise_for_status()
                mode = "ab" if r.status_code == 206 else "wb"
                with open(tmp, mode) as fh:
                    for chunk in r.iter_content(1 << 20):
                        fh.write(chunk)
            break
        except (requests.RequestException, OSError) as exc:
            log.warning("Download attempt %d/%d failed for %s: %s", attempt, retries, url, exc)
            if attempt == retries:
                raise
            time.sleep(2 ** attempt)
    tmp.replace(dest)


def _resolve_files(src: Source) -> tuple[list[FileSpec], dict]:
    if src.kind == "figshare":
        meta = _SESSION.get(f"https://api.figshare.com/v2/articles/{src.article_id}", timeout=60).json()
        files = [FileSpec(f["name"], f["download_url"], f.get("supplied_md5"), f.get("size")) for f in meta["files"]]
        info = {"version": meta.get("version"), "published_date": meta.get("published_date"),
                "license_reported": (meta.get("license") or {}).get("name")}
        return files, info
    if src.kind == "zenodo":
        meta = _SESSION.get(f"https://zenodo.org/api/records/{src.article_id}", timeout=60).json()
        files = []
        for f in meta.get("files", []):
            checksum = f.get("checksum", "")
            md5 = checksum.split(":", 1)[1] if checksum.startswith("md5:") else None
            files.append(FileSpec(Path(f["key"]).name, f["links"]["self"], md5, f.get("size")))
        info = {"version": meta.get("metadata", {}).get("version"),
                "published_date": meta.get("metadata", {}).get("publication_date"),
                "license_reported": (meta.get("metadata", {}).get("license") or {}).get("id")}
        return files, info
    return list(src.files), {}


def acquire_source(key: str, force: bool = False) -> dict:
    src = SOURCES[key]
    files, info = _resolve_files(src)
    out_dir = RAW_DIR / key
    records = []
    for spec in files:
        dest = out_dir / spec.name
        if force or not dest.exists():
            log.info("Downloading %s -> %s", spec.url, dest)
            _download(spec.url, dest)
        sha, md5 = _hashes(dest)
        size = dest.stat().st_size
        if spec.supplied_md5 and spec.supplied_md5 != md5:
            raise IntegrityError(f"{key}/{spec.name}: MD5 {md5} != supplied {spec.supplied_md5}")
        if spec.expected_size is not None and spec.expected_size != size:
            raise IntegrityError(f"{key}/{spec.name}: size {size} != expected {spec.expected_size}")
        records.append({"file": spec.name, "url": spec.url, "size_bytes": size, "sha256": sha, "md5": md5,
                        "supplied_md5": spec.supplied_md5, "md5_verified": spec.supplied_md5 == md5 if spec.supplied_md5 else None})
    manifest = {
        "key": key, "title": src.title, "doi": src.doi, "landing_url": src.landing_url,
        "license": src.license, "source_info": info, "notes": src.notes,
        "expected_records": src.expected_records, "files": records,
        "acquired_at": datetime.now(timezone.utc).isoformat(),
    }
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    (MANIFEST_DIR / f"dataset_{key}.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


# --------------------------------------------------------------------------- JANAF

_ROW = re.compile(
    r"<tr><td>(?P<cas>[^<]*)</td><td>(?P<formula>[^<]*)</td><td>(?P<name>[^<]*)</td>"
    r"<td>(?P<state>[^<]*)</td><td><a href=\"(?P<table>[A-Za-z]+-\d+)\.html\">"
)

ELEMENTS = (
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr "
    "Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb "
    "Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu"
).split()


def acquire_janaf(delay_s: float = 0.25, force: bool = False) -> dict:
    """Build the full JANAF species catalog from per-element index pages and fetch every table."""
    out_dir = RAW_DIR / JANAF["key"]
    tables_dir = out_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    catalog: dict[str, dict] = {}
    missing_index = []
    for el in ELEMENTS:
        r = _SESSION.get(f"{JANAF['base_url']}{el}-index.html", timeout=60)
        if r.status_code != 200:
            missing_index.append(el)
            continue
        for m in _ROW.finditer(r.text):
            d = {k: v.strip() for k, v in m.groupdict().items()}
            catalog.setdefault(d["table"], d)
        time.sleep(delay_s)
    log.info("JANAF catalog: %d tables", len(catalog))

    failures = []
    for table_id in sorted(catalog):
        dest = tables_dir / f"{table_id}.txt"
        if dest.exists() and not force:
            continue
        try:
            _download(f"{JANAF['base_url']}{table_id}.txt", dest, retries=3, timeout=60)
        except requests.RequestException as exc:
            failures.append({"table": table_id, "error": str(exc)})
        time.sleep(delay_s)

    files = []
    for table_id, entry in sorted(catalog.items()):
        dest = tables_dir / f"{table_id}.txt"
        if dest.exists():
            sha, _ = _hashes(dest)
            entry = {**entry, "sha256": sha, "size_bytes": dest.stat().st_size}
        files.append(entry)
    (out_dir / "catalog.json").write_text(json.dumps(files, indent=2), encoding="utf-8")
    manifest = {
        "key": JANAF["key"], "title": JANAF["title"], "doi": JANAF["doi"], "landing_url": JANAF["landing_url"],
        "license": JANAF["license"], "n_tables_catalogued": len(catalog),
        "n_tables_downloaded": sum(1 for f in files if "sha256" in f),
        "elements_without_index": missing_index, "download_failures": failures,
        "acquired_at": datetime.now(timezone.utc).isoformat(),
    }
    (MANIFEST_DIR / f"dataset_{JANAF['key']}.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    ap = argparse.ArgumentParser()
    ap.add_argument("keys", nargs="*", default=[*SOURCES, "E_nist_janaf"])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    for k in args.keys:
        if k == "E_nist_janaf":
            m = acquire_janaf(force=args.force)
            print(k, m["n_tables_catalogued"], m["n_tables_downloaded"], len(m["download_failures"]))
        else:
            m = acquire_source(k, force=args.force)
            print(k, [(f["file"], f["size_bytes"], f["md5_verified"]) for f in m["files"]])
