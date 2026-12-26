"""Priority 03 Connector: PARADIM Data Collective (Molecular Beam Epitaxy).

Queries the live PARADIM Girder REST API (https://girder.portal.data.paradim.org/api/v1)
to collect public MBE growth recipes, growth logs, and linked characterization metadata
(RHEED, XRD, Hall/Resistivity, XPS, AFM/STEM) and map them into the NOMAD schema.
"""

from __future__ import annotations

import io
import json
import logging
import re
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from synthesis_planner.data.nomad_process_schema import (
    NOMADChamberEnvironment,
    NOMADMethodFamily,
    NOMADOutcomeSpec,
    NOMADPrecursorSpec,
    NOMADProcessStep,
    NOMADSubstrateSpec,
    NOMADSynthesisOutcome,
    NOMADSynthesisProcess,
)

log = logging.getLogger(__name__)

PARADIM_API_BASE = "https://girder.portal.data.paradim.org/api/v1"


def _fetch_json(url: str, timeout: int = 20) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "SynthesisPlanner-PARADIM/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _fetch_bytes(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "SynthesisPlanner-PARADIM/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _parse_molly_cmd(filename: str, content: str) -> Dict[str, Any]:
    """Extract structured MBE control points, fluxes, and target info from a Molly .cmd recipe."""
    cpoints_match = re.search(r"CPOINTS=([^\s*]+)", content)
    cpoints = [c.strip() for c in cpoints_match.group(1).split(",") if c.strip()] if cpoints_match else []

    flux_match = re.search(r"StdFlux\s*=\s*([0-9.E+\-]+)", content)
    std_flux = float(flux_match.group(1)) if flux_match else None

    grow_match = re.search(r"StdGrow\s*=\s*([0-9.E+\-]+)", content)
    std_grow = float(grow_match.group(1)) if grow_match else None

    date_match = re.search(r"CreationDate:\s*(.+)", content)
    cdate = date_match.group(1).strip() if date_match else None

    # Infer target material from filename
    stem = Path(filename).stem
    return {
        "filename": filename,
        "target_hint": stem,
        "cpoints": cpoints,
        "std_flux": std_flux,
        "std_grow": std_grow,
        "creation_date": cdate,
        "raw_preview": content[:500],
    }


def fetch_paradim_mbe_data(out_dir: Path) -> Dict[str, Any]:
    """Query public PARADIM MBE collections, characterization folders, and Molly MBE recipes."""
    out_dir.mkdir(parents=True, exist_ok=True)
    log.info("Querying PARADIM Girder API collections at %s ...", PARADIM_API_BASE)
    collections = _fetch_json(f"{PARADIM_API_BASE}/collection?limit=150")

    mbe_collections: List[Dict[str, Any]] = []
    for col in collections:
        cid = col.get("_id")
        cname = col.get("name", "")
        desc = str(col.get("description", ""))
        try:
            folders = _fetch_json(f"{PARADIM_API_BASE}/folder?parentType=collection&parentId={cid}&limit=50")
        except Exception:
            continue

        folder_names = [f.get("name", "") for f in folders]
        joined_low = (desc + " " + " ".join(folder_names)).lower()
        if any(k in joined_low for k in ("mbe", "growth", "rheed", "epitax")):
            # Inspect growth folder items & subfolders
            growth_items = []
            for fobj in folders:
                fn_low = fobj.get("name", "").lower()
                if any(g in fn_low for g in ("mbe", "growth")):
                    fid = fobj.get("_id")
                    try:
                        items = _fetch_json(f"{PARADIM_API_BASE}/item?folderId={fid}&limit=50")
                        subfolders = _fetch_json(f"{PARADIM_API_BASE}/folder?parentType=folder&parentId={fid}&limit=50")
                        for it in items:
                            growth_items.append({"name": it.get("name"), "id": it.get("_id"), "size": it.get("size"), "meta": it.get("meta")})
                        for sf in subfolders:
                            sf_items = _fetch_json(f"{PARADIM_API_BASE}/item?folderId={sf.get('_id')}&limit=20")
                            for it in sf_items:
                                growth_items.append({"name": f"{sf.get('name')}/{it.get('name')}", "id": it.get("_id"), "size": it.get("size"), "meta": it.get("meta")})
                    except Exception:
                        pass

            mbe_collections.append({
                "collection_id": cid,
                "collection_name": cname,
                "description": desc,
                "folders": folder_names,
                "has_rheed": any("rheed" in fn.lower() or "reflection high energy" in fn.lower() for fn in folder_names),
                "has_xrd": any("xrd" in fn.lower() or "diffraction" in fn.lower() or "xrr" in fn.lower() for fn in folder_names),
                "has_electrical": any("resistivity" in fn.lower() or "hall" in fn.lower() or "transport" in fn.lower() for fn in folder_names),
                "has_microscopy": any(k in fn.lower() for fn in folder_names for k in ("afm", "tem", "stem", "microscopy")),
                "has_spectroscopy": any(k in fn.lower() for fn in folder_names for k in ("xps", "ups", "arpes")),
                "growth_items": growth_items,
            })

    # Download MBE Growth Recipes.zip (item 67c10abbd2a1114ca2c5f483)
    parsed_recipes: List[Dict[str, Any]] = []
    try:
        z_bytes = _fetch_bytes(f"{PARADIM_API_BASE}/item/67c10abbd2a1114ca2c5f483/download")
        with open(out_dir / "MBE_Growth_Recipes.zip", "wb") as fz:
            fz.write(z_bytes)
        with zipfile.ZipFile(io.BytesIO(z_bytes)) as zf:
            for name in zf.namelist():
                if name.endswith(".cmd"):
                    txt = zf.read(name).decode("utf-8", "ignore")
                    parsed_recipes.append(_parse_molly_cmd(name, txt))
        log.info("Parsed %d Molly MBE .cmd recipes from PARADIM.", len(parsed_recipes))
    except Exception as e:
        log.warning("Could not fetch MBE Growth Recipes.zip: %s", e)

    payload = {
        "mbe_collections": mbe_collections,
        "parsed_molly_recipes": parsed_recipes,
    }
    with open(out_dir / "paradim_mbe_catalog.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    log.info("Saved %d PARADIM MBE collections and %d recipes to %s", len(mbe_collections), len(parsed_recipes), out_dir)
    return payload


def map_paradim_to_nomad(payload: Dict[str, Any]) -> List[NOMADSynthesisProcess]:
    """Convert PARADIM MBE collections and parsed Molly recipes into NOMADSynthesisProcess records."""
    processes: List[NOMADSynthesisProcess] = []

    # 1. Map each MBE Growth Collection (linked growth logs + characterization)
    for col in payload.get("mbe_collections", []):
        cname = col["collection_name"]
        cid = col["collection_id"]
        items = col.get("growth_items", [])
        item_names = [it.get("name", "") for it in items]

        # Extract material hints from description or item filenames
        desc = col.get("description") or ""
        target_hint = cname
        mat_matches = re.findall(r"\b([A-Z][a-z]?(?:[A-Z0-9][a-z0-9\-]*)+O[0-9]*)\b", desc + " " + " ".join(item_names[:5]))
        if mat_matches:
            target_hint = mat_matches[0]

        proc = NOMADSynthesisProcess(
            process_id=f"PARADIM_COL_{cname}",
            source_database="PARADIM",
            source_identifier=cid,
            source_doi_or_url=f"https://data.paradim.org/doi/{cname}",
            method_family=NOMADMethodFamily.MOLECULAR_BEAM_EPITAXY,
            target_material=target_hint,
            product_form="thin_film",
            substrate=NOMADSubstrateSpec(material="Epitaxial single-crystal substrate"),
            environment=NOMADChamberEnvironment(
                atmosphere_kind="ultra_high_vacuum",
                containment_kind="mbe_uhv_chamber",
            ),
            steps=[NOMADProcessStep(
                step_index=0,
                step_name="mbe_epitaxial_growth",
                step_kind="deposition",
            )],
            outcome=NOMADOutcomeSpec(
                has_xrd=col.get("has_xrd", False),
                has_rheed=col.get("has_rheed", False),
                has_electrical=col.get("has_electrical", False),
                has_sem_tem_afm=col.get("has_microscopy", False),
                synthesis_outcome=NOMADSynthesisOutcome.SUCCESS,
            ),
            notes=f"PARADIM dataset {cname}: {len(items)} MBE growth log/recipe items; folders={col.get('folders')}",
        )
        processes.append(proc)

    # 2. Map each parsed Molly .cmd recipe (with explicit effusion cell CPOINTS and fluxes)
    for idx, rec in enumerate(payload.get("parsed_molly_recipes", [])):
        cpoints = rec.get("cpoints", [])
        flux = rec.get("std_flux")
        precs: List[NOMADPrecursorSpec] = []
        gases: List[str] = []
        elements: List[str] = []
        for cp in cpoints:
            if "o2" in cp.lower() or "ozone" in cp.lower() or "valve" in cp.lower():
                gases.append(cp)
            else:
                el = cp.split("_")[0]
                if el not in elements and len(el) <= 2:
                    elements.append(el)
                precs.append(NOMADPrecursorSpec(
                    formula_or_name=cp,
                    role="effusion_cell",
                    flux_atoms_cm2_s=flux,
                ))

        stem = rec.get("target_hint", f"recipe_{idx}")
        # Clean common formula patterns from recipe stem
        fmla_match = re.search(r"([A-Z][a-zA-Z0-9\-]+O[0-9]+)", stem)
        target_mat = fmla_match.group(1) if fmla_match else stem

        sub_mat = "Si" if "on Si" in stem else ("SrSnO3" if "SrSnO3" in stem else None)
        proc = NOMADSynthesisProcess(
            process_id=f"PARADIM_RECIPE_{idx:03d}_{re.sub(r'[^A-Za-z0-9]+', '_', stem)[:30]}",
            source_database="PARADIM",
            source_identifier=rec["filename"],
            source_doi_or_url="https://data.paradim.org/doi/tsb1-7w62",
            method_family=NOMADMethodFamily.MOLECULAR_BEAM_EPITAXY,
            target_material=target_mat,
            target_elements=elements,
            product_form="thin_film",
            precursors=precs,
            substrate=NOMADSubstrateSpec(material=sub_mat),
            environment=NOMADChamberEnvironment(
                gases=gases,
                atmosphere_kind="oxygen" if gases else "ultra_high_vacuum",
                containment_kind="mbe_uhv_chamber",
            ),
            steps=[NOMADProcessStep(
                step_index=0,
                step_name="mbe_shutter_controlled_growth",
                step_kind="deposition",
            )],
            outcome=NOMADOutcomeSpec(
                has_rheed=True,
                has_xrd=True,
                synthesis_outcome=NOMADSynthesisOutcome.SUCCESS,
            ),
            notes=f"Molly MBE recipe ({rec.get('creation_date')}): StdFlux={flux}",
        )
        processes.append(proc)

    return processes
