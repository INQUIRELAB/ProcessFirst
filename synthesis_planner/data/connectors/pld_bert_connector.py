"""Priority 05 Connector: PLD-BERT & ORNL-DataMatls Literature Process Extraction.

Integrates:
  1. ORNL-DataMatls PLD Oxide annotation ontology (https://github.com/ORNL-DataMatls)
  2. PLD-BERT Figshare corpus/checkpoint metadata & CoNLL/BIO parser
     (DOIs: 10.6084/m9.figshare.24770916, 10.6084/m9.figshare.24770895)
  3. Built-in PLD parameter extractor (supporting local CoNLL BIO files or unstructured
     PLD methods text) mapping extracted entities into the unified NOMAD PLD schema.
"""

from __future__ import annotations

import json
import logging
import re
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

from synthesis_planner.chem.formula import try_parse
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

FIGSHARE_DATASET_META_URL = "https://api.figshare.com/v2/articles/24770916"
FIGSHARE_MODEL_META_URL = "https://api.figshare.com/v2/articles/24770895"
ORNL_NOTEBOOK_URL = "https://raw.githubusercontent.com/ORNL-DataMatls/pld-oxides-notebook/master/PLD-Oxides.ipynb"
ORNL_PATCH_URL = "https://raw.githubusercontent.com/ORNL-DataMatls/pld-oxides-brat-patch/master/DataMatls.patch"

# Unified ORNL + PLD-BERT entity taxonomy
PLD_ENTITY_ONTOLOGY = [
    "compound",
    "substrate",
    "growth_temperature",
    "oxygen_pressure",
    "fluence",
    "laser_energy",
    "repetition_rate",
    "wavelength",
    "film_thickness",
    "electrode",
    "target_substrate_distance",
]


def fetch_pld_bert_metadata_and_ornl(out_dir: Path) -> Dict[str, Any]:
    """Fetch ORNL-DataMatls repository artifacts and Figshare PLD-BERT API metadata."""
    out_dir.mkdir(parents=True, exist_ok=True)
    status: Dict[str, Any] = {
        "ornl_downloaded": [],
        "figshare_dataset_meta": None,
        "figshare_model_meta": None,
        "local_conll_files": [],
    }

    for fname, url in [
        ("PLD-Oxides.ipynb", ORNL_NOTEBOOK_URL),
        ("DataMatls.patch", ORNL_PATCH_URL),
    ]:
        dest = out_dir / fname
        try:
            if not dest.exists():
                req = urllib.request.Request(url, headers={"User-Agent": "SynthesisPlanner-PLD/1.0"})
                with urllib.request.urlopen(req, timeout=25) as r:
                    dest.write_bytes(r.read())
            status["ornl_downloaded"].append(str(dest))
        except Exception as e:
            log.warning("Failed to fetch ORNL %s: %s", fname, e)

    for key, url in [
        ("figshare_dataset_meta", FIGSHARE_DATASET_META_URL),
        ("figshare_model_meta", FIGSHARE_MODEL_META_URL),
    ]:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "SynthesisPlanner-PLD/1.0"})
            with urllib.request.urlopen(req, timeout=20) as r:
                meta = json.loads(r.read().decode("utf-8"))
            status[key] = {
                "title": meta.get("title"),
                "doi": meta.get("doi"),
                "files": [{"name": f["name"], "size": f["size"], "download_url": f["download_url"]} for f in meta.get("files", [])],
            }
        except Exception as e:
            log.warning("Failed to fetch Figshare metadata %s: %s", url, e)

    for txt_name in ("train.txt", "dev.txt", "test.txt"):
        p = out_dir / txt_name
        if p.exists() and p.stat().st_size > 0:
            status["local_conll_files"].append(str(p))

    with open(out_dir / "pld_bert_source_manifest.json", "w", encoding="utf-8") as f:
        json.dump(status, f, indent=2)
    return status


def parse_pld_conll_file(filepath: Path) -> List[NOMADSynthesisProcess]:
    """Parse PLD-BERT CoNLL/BIO annotated text file (train/dev/test.txt) into NOMAD PLD processes."""
    if not filepath.exists():
        return []

    sentences: List[List[tuple[str, str]]] = []
    cur: List[tuple[str, str]] = []
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                if cur:
                    sentences.append(cur)
                    cur = []
            else:
                parts = line.split()
                if len(parts) >= 2:
                    cur.append((parts[0], parts[-1]))
        if cur:
            sentences.append(cur)

    processes: List[NOMADSynthesisProcess] = []
    for s_idx, sent in enumerate(sentences):
        entities: Dict[str, List[str]] = {}
        cur_label = None
        cur_tokens: List[str] = []
        for tok, tag in sent:
            if tag.startswith("B-"):
                if cur_label and cur_tokens:
                    entities.setdefault(cur_label, []).append(" ".join(cur_tokens))
                cur_label = tag[2:]
                cur_tokens = [tok]
            elif tag.startswith("I-") and cur_label == tag[2:]:
                cur_tokens.append(tok)
            else:
                if cur_label and cur_tokens:
                    entities.setdefault(cur_label, []).append(" ".join(cur_tokens))
                cur_label = None
                cur_tokens = []
        if cur_label and cur_tokens:
            entities.setdefault(cur_label, []).append(" ".join(cur_tokens))

        # Build NOMAD process if a compound/material and at least one PLD parameter exist
        compounds = entities.get("compound") or entities.get("Material") or entities.get("MAT") or []
        if not compounds:
            continue

        target_mat = compounds[0]
        p_t, _ = try_parse(target_mat)
        t_els = list(p_t.elements) if p_t else []
        subs = entities.get("substrate") or entities.get("SUB") or []

        temp_str = " ".join(entities.get("growth_temperature") or entities.get("TEMP") or [])
        t_match = re.search(r"(\d+(?:\.\d+)?)", temp_str)
        temp_c = float(t_match.group(1)) if t_match else None

        press_str = " ".join(entities.get("oxygen_pressure") or entities.get("PRESS") or [])
        p_match = re.search(r"(\d+(?:\.\d+)?(?:e[+\-]?\d+)?)", press_str, flags=re.IGNORECASE)
        press_mtorr = float(p_match.group(1)) if p_match else None

        rep_str = " ".join(entities.get("repetition_rate") or [])
        r_match = re.search(r"(\d+(?:\.\d+)?)", rep_str)
        rep_hz = float(r_match.group(1)) if r_match else None

        raw_sent = " ".join(t for t, _ in sent)
        proc = NOMADSynthesisProcess(
            process_id=f"PLDBERT_{filepath.stem}_{s_idx:05d}",
            source_database="PLD_BERT",
            source_identifier=f"{filepath.name}#sent{s_idx}",
            source_doi_or_url="https://doi.org/10.6084/m9.figshare.24770916",
            method_family=NOMADMethodFamily.PULSED_LASER_DEPOSITION,
            target_material=target_mat,
            target_elements=t_els,
            product_form="thin_film",
            precursors=[NOMADPrecursorSpec(formula_or_name=target_mat, role="pld_target")],
            substrate=NOMADSubstrateSpec(material=subs[0] if subs else None, substrate_temperature_C=temp_c),
            environment=NOMADChamberEnvironment(
                gases=["O2"] if press_str else [],
                growth_pressure_mtorr=press_mtorr,
                pressure_range_raw=press_str or None,
                atmosphere_kind="oxygen" if press_str else "vacuum",
                containment_kind="pld_chamber",
            ),
            steps=[NOMADProcessStep(
                step_index=0,
                step_name="pld_deposition",
                step_kind="deposition",
                temperature_C=temp_c,
                laser_rep_rate_Hz=rep_hz,
            )],
            outcome=NOMADOutcomeSpec(synthesis_outcome=NOMADSynthesisOutcome.REPORTED_LITERATURE),
            notes=raw_sent[:250],
        )
        processes.append(proc)

    return processes


def extract_pld_from_literature_text(
    text: str,
    doc_id: str,
    doi: Optional[str] = None,
) -> Optional[NOMADSynthesisProcess]:
    """Lightweight rule + ontology PLD parameter extractor matching ORNL/PLD-BERT schema."""
    low = text.lower()
    if not any(kw in low for kw in ("pulsed laser deposition", "pld ", "krf excimer", "laser fluence")):
        return None

    # Extract temperature in C
    t_match = re.search(r"(\d{3,4}(?:\.\d+)?)\s*(?:°\s*C|deg\s*C|C\b)", text)
    temp_c = float(t_match.group(1)) if t_match else None

    # Extract oxygen pressure
    p_match = re.search(r"(\d+(?:\.\d+)?(?:\s*[x×]\s*10\s*[−\-]?\d+|e[+\-]?\d+)?)\s*(?:mTorr|Torr|Pa|mbar)", text, flags=re.IGNORECASE)
    press_raw = p_match.group(0) if p_match else None

    # Extract laser wavelength & rep rate & fluence
    wl_match = re.search(r"\b(248|193|266|308|355|1064)\s*nm\b", text)
    wl_nm = float(wl_match.group(1)) if wl_match else None

    hz_match = re.search(r"(\d+(?:\.\d+)?)\s*Hz\b", text)
    rep_hz = float(hz_match.group(1)) if hz_match else None

    sub_match = re.search(r"\b(SrTiO3|LaAlO3|MgO|Al2O3|sapphire|SiO2/Si|Si\(100\)|LSAT|YSZ)\b", text)
    sub_mat = sub_match.group(1) if sub_match else None

    # Target formula heuristic
    mat_matches = re.findall(r"\b([A-Z][a-z]?(?:[0-9\.]+)?(?:[A-Z][a-z]?(?:[0-9\.]+)?)+O[0-9\.]*)\b", text)
    target_mat = next((m for m in mat_matches if m != sub_mat), "Unknown_PLD_Oxide")
    p_t, _ = try_parse(target_mat)

    return NOMADSynthesisProcess(
        process_id=f"PLDLIT_{doc_id}",
        source_database="PLD_BERT_Extractor",
        source_identifier=doc_id,
        source_doi_or_url=f"https://doi.org/{doi}" if doi else None,
        method_family=NOMADMethodFamily.PULSED_LASER_DEPOSITION,
        target_material=target_mat,
        target_elements=list(p_t.elements) if p_t else [],
        product_form="thin_film",
        precursors=[NOMADPrecursorSpec(formula_or_name=target_mat, role="pld_target")],
        substrate=NOMADSubstrateSpec(material=sub_mat, substrate_temperature_C=temp_c),
        environment=NOMADChamberEnvironment(
            gases=["O2"] if press_raw else [],
            pressure_range_raw=press_raw,
            atmosphere_kind="oxygen" if press_raw else "unspecified",
            containment_kind="pld_chamber",
        ),
        steps=[NOMADProcessStep(
            step_index=0,
            step_name="pld_deposition",
            step_kind="deposition",
            temperature_C=temp_c,
            laser_rep_rate_Hz=rep_hz,
            laser_wavelength_nm=wl_nm,
        )],
        outcome=NOMADOutcomeSpec(synthesis_outcome=NOMADSynthesisOutcome.REPORTED_LITERATURE),
        notes=text[:250],
    )
