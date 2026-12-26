"""Resolve publication years for DOIs (needed for chronological, publication-grouped splits).

Primary source: OpenAlex (CC0 metadata), batched 50 DOIs/request.
Fallback: Crossref REST API (public metadata) for DOIs OpenAlex does not resolve.
Results are cached in a JSONL file so the job is resumable. Unresolved DOIs are kept
with ``year = None`` and reported; they are never assigned an invented year.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import requests

from synthesis_planner.paths import INTERIM_DIR

log = logging.getLogger(__name__)
CACHE = INTERIM_DIR / "doi_metadata.jsonl"
_S = requests.Session()
_S.headers["User-Agent"] = "synthesis-planner-research/0.1"


def _load_cache() -> dict[str, dict]:
    out = {}
    if CACHE.exists():
        with open(CACHE, encoding="utf-8") as fh:
            for line in fh:
                rec = json.loads(line)
                out[rec["doi"]] = rec
    return out


def _append(recs: list[dict]) -> None:
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with open(CACHE, "a", encoding="utf-8") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")


def _get(url: str, params: dict | None = None, retries: int = 5) -> requests.Response | None:
    for attempt in range(retries):
        try:
            r = _S.get(url, params=params, timeout=60)
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(2 ** attempt)
                continue
            return r
        except requests.RequestException as exc:
            log.warning("request failed (%s), retrying", exc)
            time.sleep(2 ** attempt)
    return None


class _OpenAlexBudget:
    """OpenAlex returns 429 'Insufficient budget' once the anonymous daily quota is used up."""
    exhausted = False


def _openalex_exhausted(r: requests.Response | None) -> bool:
    if r is not None and r.status_code == 429 and "budget" in r.text.lower():
        _OpenAlexBudget.exhausted = True
    return _OpenAlexBudget.exhausted


def _crossref_batch(dois: list[str]) -> dict[str, dict]:
    """Crossref /works with ORed doi filters (public pool: 1 list request per second)."""
    flt = ",".join(f"doi:{d}" for d in dois)
    r = _get("https://api.crossref.org/works", {"filter": flt, "rows": 1000,
                                                "select": "DOI,issued,published-print,published-online,container-title"})
    found = {}
    if r is None or r.status_code != 200:
        return found
    for m in r.json()["message"]["items"]:
        for key in ("published-print", "published-online", "issued"):
            parts = (m.get(key) or {}).get("date-parts")
            if parts and parts[0] and parts[0][0]:
                found[m["DOI"].lower()] = {"year": int(parts[0][0]), "date": "-".join(map(str, parts[0])),
                                           "venue": (m.get("container-title") or [None])[0],
                                           "meta_source": f"crossref:{key}"}
                break
    return found


def _openalex_batch(dois: list[str]) -> dict[str, dict]:
    if _OpenAlexBudget.exhausted:
        return {}
    flt = "doi:" + "|".join(f"https://doi.org/{d}" for d in dois)
    try:
        r = _S.get("https://api.openalex.org/works", timeout=60,
                   params={"filter": flt, "per-page": 200, "select": "doi,publication_year,publication_date,primary_location"})
    except requests.RequestException:
        return {}
    found = {}
    if _openalex_exhausted(r) or r.status_code != 200:
        return found
    for w in r.json().get("results", []):
        doi = (w.get("doi") or "").lower().removeprefix("https://doi.org/")
        src = ((w.get("primary_location") or {}).get("source") or {})
        found[doi] = {"year": w.get("publication_year"), "date": w.get("publication_date"),
                      "venue": src.get("display_name"), "meta_source": "openalex"}
    return found


def _openalex_single(doi: str) -> dict | None:
    if _OpenAlexBudget.exhausted:
        return None
    try:
        r = _S.get(f"https://api.openalex.org/works/https://doi.org/{doi}", timeout=60,
                   params={"select": "doi,publication_year,publication_date,primary_location"})
    except requests.RequestException:
        return None
    if _openalex_exhausted(r) or r.status_code != 200:
        return None
    w = r.json()
    if w.get("publication_year") is None:
        return None
    src = ((w.get("primary_location") or {}).get("source") or {})
    return {"year": w.get("publication_year"), "date": w.get("publication_date"),
            "venue": src.get("display_name"), "meta_source": "openalex:single"}


def _resolve_one(doi: str) -> dict:
    return (_openalex_single(doi) or _crossref(doi)
            or {"year": None, "date": None, "venue": None, "meta_source": "unresolved"})


def _crossref(doi: str) -> dict | None:
    r = _get(f"https://api.crossref.org/works/{doi}")
    if r is None or r.status_code != 200:
        return None
    m = r.json()["message"]
    for key in ("published-print", "published-online", "issued", "created"):
        parts = (m.get(key) or {}).get("date-parts")
        if parts and parts[0] and parts[0][0]:
            venue = (m.get("container-title") or [None])[0]
            return {"year": int(parts[0][0]), "date": "-".join(map(str, parts[0])), "venue": venue,
                    "meta_source": f"crossref:{key}"}
    return None


def resolve_years(dois: list[str], batch: int = 50, delay_s: float = 0.15, workers: int = 6) -> dict[str, dict]:
    from concurrent.futures import ThreadPoolExecutor

    cache = _load_cache()
    todo = sorted({d.strip().lower() for d in dois if d} - set(cache))
    log.info("DOIs total=%d cached=%d to-resolve=%d", len(set(dois)), len(cache), len(todo))
    # DOIs containing filter-syntax characters cannot go through the batched OpenAlex filter.
    batchable = [d for d in todo if not any(c in d for c in "(),|:")]
    singles = [d for d in todo if d not in set(batchable)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i in range(0, len(singles), 200):
            chunk = singles[i:i + 200]
            recs = [{"doi": d, **m} for d, m in zip(chunk, pool.map(_resolve_one, chunk))]
            _append(recs)
            cache.update({r["doi"]: r for r in recs})
            log.info("single-resolved %d/%d", min(i + 200, len(singles)), len(singles))
    todo = batchable
    for i in range(0, len(todo), batch):
        chunk = todo[i:i + batch]
        found = _openalex_batch(chunk)
        if _OpenAlexBudget.exhausted:
            found = _crossref_batch(chunk)
            time.sleep(1.05)  # Crossref public pool: 1 list request/s
        recs = []
        for d in chunk:
            meta = found.get(d)
            if meta is None or meta.get("year") is None:
                meta = _resolve_one(d)
                time.sleep(delay_s)
            recs.append({"doi": d, **meta})
        _append(recs)
        cache.update({r["doi"]: r for r in recs})
        if (i // batch) % 20 == 0:
            log.info("resolved %d/%d", min(i + batch, len(todo)), len(todo))
        time.sleep(delay_s)
    return cache


if __name__ == "__main__":
    import gzip

    from synthesis_planner.paths import RAW_DIR

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    a = json.load(open(RAW_DIR / "A_kononova2019/solid-state_dataset_2019-06-27_upd.json", encoding="utf-8"))
    with gzip.open(RAW_DIR / "B_lee2025_impurity/SS_rxns_80806.json.gz", "rt", encoding="utf-8") as fh:
        b = json.load(fh)
    dois = [r["doi"] for r in a] + [r["DOI"] for r in b]
    res = resolve_years(dois)
    n_unres = sum(1 for d in {x.lower() for x in dois} if res.get(d, {}).get("year") is None)
    print(f"resolved={len(res)} unresolved={n_unres}")
