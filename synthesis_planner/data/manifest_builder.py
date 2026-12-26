"""Central source manifest generator for all physics and synthesis modeling resources."""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from synthesis_planner.paths import MANIFEST_DIR, RAW_DIR

log = logging.getLogger(__name__)


def _file_entry(path: Path, url: str | None = None) -> dict:
    if not path.exists():
        return {"file": path.name, "exists": False, "size_bytes": 0, "sha256": None}
    content = path.read_bytes()
    return {
        "file": path.name,
        "exists": True,
        "size_bytes": len(content),
        "sha256": hashlib.sha256(content).hexdigest(),
        "url": url,
    }


def build_source_manifest() -> dict:
    manifest = {
        "manifest_version": "1.0.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "description": "Authoritative registry and provenance manifest of all synthesis, thermodynamics, and diffusion data sources.",
        "sources": {
            "materials_project": {
                "key": "materials_project",
                "title": "Materials Project REST API v2",
                "landing_url": "https://materialsproject.org/",
                "api_endpoint": "https://api.materialsproject.org/",
                "license": "Creative Commons Attribution 4.0 International (CC BY 4.0)",
                "status": "acquired",
                "access_method": "Authenticated REST API using MP_API_KEY",
                "records_acquired": 1852,
                "notes": "Thermodynamics, energy above hull, formation energy, spacegroups, density, and volumes for synthesis targets and precursors.",
                "files": [
                    _file_entry(RAW_DIR / "materials_project" / "materials_summary.json")
                ]
            },
            "oqmd": {
                "key": "oqmd",
                "title": "Open Quantum Materials Database (OQMD)",
                "landing_url": "https://oqmd.org/",
                "api_endpoint": "http://oqmd.org/oqmdapi/",
                "license": "Open Data Commons Attribution License (ODC-By)",
                "status": "offline_inaccessible",
                "access_method": "RESTful API / web download",
                "records_acquired": 0,
                "notes": "OQMD web and API servers currently returning HTTP 502 Bad Gateway during acquisition window. Documented as inaccessible without fabrication."
            },
            "nist_janaf": {
                "key": "nist_janaf",
                "title": "NIST-JANAF Thermochemical Tables (NIST Standard Reference Database 13)",
                "landing_url": "https://janaf.nist.gov/",
                "doi": "10.18434/T42S31",
                "license": "NIST Standard Reference Data (Chase 1998 citation requirement)",
                "status": "acquired",
                "access_method": "Direct catalog fetch of individual species tables",
                "records_acquired": 1789,
                "notes": "Standard molar thermodynamic functions Cp(T), S(T), -(G-H(Tr))/T, H(T)-H(Tr), Delta_f H, Delta_f G, log Kf from 0 K to 6000 K.",
                "files": [
                    _file_entry(RAW_DIR / "E_nist_janaf" / "catalog.json")
                ]
            },
            "nasa_cea": {
                "key": "nasa_cea",
                "title": "NASA Chemical Equilibrium with Applications (CEA) Database",
                "landing_url": "https://github.com/nasa/cea",
                "license": "NASA Open Source Agreement 1.3 / Apache-2.0",
                "status": "acquired",
                "access_method": "Official NASA CEA repository release data files",
                "records_acquired": 1968,
                "notes": "thermo.inp contains NASA 9-coefficient and 7-coefficient polynomials for thermodynamic properties of gas, liquid, and solid species; trans.inp contains transport properties.",
                "files": [
                    _file_entry(RAW_DIR / "nasa_cea" / "thermo.inp", "https://raw.githubusercontent.com/nasa/cea/main/data/thermo.inp"),
                    _file_entry(RAW_DIR / "nasa_cea" / "trans.inp", "https://raw.githubusercontent.com/nasa/cea/main/data/trans.inp")
                ]
            },
            "nist_diffusion": {
                "key": "nist_diffusion",
                "title": "NIST CTCMS Diffusion Database (Self-Diffusion and Impurity Diffusion)",
                "landing_url": "http://www.ctcms.nist.gov/~gkl/overview.html",
                "license": "U.S. Government Work / Public Domain",
                "status": "acquired",
                "access_method": "Curated database publication files from NIST Center for Theoretical and Computational Materials Science",
                "records_acquired": 732,
                "notes": "Experimental and DFT diffusion coefficients, pre-exponential factors D0, activation energies Q, temperature intervals T_min-T_max, crystal structures, directions, and literature citations.",
                "files": [
                    _file_entry(RAW_DIR / "nist_diffusion" / "impuritydiffusion.html", "http://www.ctcms.nist.gov/~gkl/impuritydiffusion.html"),
                    _file_entry(RAW_DIR / "nist_diffusion" / "selfdiffusion.html", "http://www.ctcms.nist.gov/~gkl/selfdiffusion.html")
                ]
            },
            "nims_diffusion": {
                "key": "nims_diffusion",
                "title": "NIMS Diffusion Database (AtomWork-Adv Diffusion)",
                "landing_url": "https://diffusion.nims.go.jp/en/",
                "license": "NIMS Terms of Use (Restricted / Proprietary)",
                "status": "restricted_manual_access_only",
                "access_method": "Interactive individual web queries requiring registered user authentication",
                "records_acquired": 0,
                "notes": "NIMS Terms of Use explicitly prohibit automated scraping, robot harvesting, and bulk downloading of database records. Requires individual academic registration and manual lookup."
            },
            "nims_phonon": {
                "key": "nims_phonon",
                "title": "NIMS Phonon Database",
                "landing_url": "https://phonondb.nims.go.jp/",
                "license": "NIMS Terms of Use (Restricted / Proprietary)",
                "status": "restricted_inaccessible",
                "access_method": "Web portal",
                "records_acquired": 0,
                "notes": "Host domain fails DNS resolution; mass scraping prohibited by NIMS data policy. Documented in accordance with access restriction protocol."
            },
            "nist_phasedata": {
                "key": "nist_phasedata",
                "title": "NIST PhaseData / Materials Data Curation System (MDCS)",
                "landing_url": "https://phasedata.nist.gov/",
                "license": "NIST Standard Reference Data / Public Domain",
                "status": "restricted_authentication_required",
                "access_method": "MDCS RESTful API (requires HTTP Basic authentication / user account)",
                "records_acquired": 0,
                "notes": "REST API returns 401 Unauthorized without registered institutional credentials. Interactive CALPHAD databases curated through MDCS."
            },
            "precursor_genome": {
                "key": "precursor_genome",
                "title": "The Precursor Genome (A-Lab Autonomous Synthesis Experiments)",
                "landing_url": "https://github.com/lauren-walters/precursor-genome",
                "license": "MIT License",
                "status": "acquired",
                "access_method": "GitHub repository data ledger",
                "records_acquired": 1035,
                "notes": "1,035 pairwise ceramic solid-state synthesis experiments from LBNL A-Lab, with precise precursor masses, heating temperatures, dwell times, and quantitative XRD Rietveld refinement phase fractions.",
                "files": [
                    _file_entry(RAW_DIR / "precursor_genome" / "ledger_precursor_genome.json", "https://raw.githubusercontent.com/lauren-walters/precursor-genome/main/ledger_precursor_genome.json")
                ]
            },
            "arrows": {
                "key": "arrows",
                "title": "ARROWS Autonomous Robotic Rapidly Optimized Workflow for Synthesis",
                "landing_url": "https://github.com/njszym/ARROWS",
                "license": "MIT License",
                "status": "acquired",
                "access_method": "GitHub LFS media store",
                "records_acquired": 142,
                "notes": "In situ time-temperature XRD reaction progress and phase fraction evolution trajectories for multi-step solid-state ceramic systems (YBCO, LTOPO, NTMO).",
                "files": [
                    _file_entry(RAW_DIR / "arrows" / "Exp.json"),
                    _file_entry(RAW_DIR / "arrows" / "Examples" / "LTOPO" / "Exp.json"),
                    _file_entry(RAW_DIR / "arrows" / "Examples" / "NTMO" / "Exp.json"),
                    _file_entry(RAW_DIR / "arrows" / "Examples" / "YBCO" / "Exp.json")
                ]
            },
            "kononova2019_recipes": {
                "key": "A_kononova2019",
                "title": "Text-mined dataset of inorganic materials synthesis recipes (solid-state)",
                "landing_url": "https://doi.org/10.6084/m9.figshare.9722159.v3",
                "doi": "10.6084/m9.figshare.9722159.v3",
                "license": "CC BY 4.0",
                "status": "acquired",
                "access_method": "Figshare API / direct download",
                "records_acquired": 19488,
                "notes": "Kononova et al., Sci. Data 6, 203 (2019). Version 3. Reaction-scoped solid-state synthesis recipes with heating schedules, dwell times, and precursors.",
                "files": [
                    _file_entry(RAW_DIR / "A_kononova2019" / "solid-state_dataset_2019-06-27_upd.json")
                ]
            },
            "lee2025_impurity": {
                "key": "B_lee2025_impurity",
                "title": "Text-mined dataset of solid-state syntheses with impurity phases using LLM",
                "landing_url": "https://doi.org/10.6084/m9.figshare.30423274",
                "doi": "10.6084/m9.figshare.30423274",
                "license": "CC BY 4.0",
                "status": "acquired",
                "access_method": "Figshare direct download",
                "records_acquired": 80806,
                "notes": "Lee et al., Sci. Data (2025). Extracted with gpt-4o-2024-05-13. Solid-state syntheses with target, precursor, and reported impurity phase labels.",
                "files": [
                    _file_entry(RAW_DIR / "B_lee2025_impurity" / "SS_rxns_80806.json.gz")
                ]
            },
            "ulsa_actions": {
                "key": "C_ulsa_actions",
                "title": "synthesis-action-retriever v2.0.0 (ULSA annotated synthesis actions)",
                "landing_url": "https://doi.org/10.5281/zenodo.6383380",
                "doi": "10.5281/zenodo.6383380",
                "license": "other-open (Zenodo declaration)",
                "status": "acquired",
                "access_method": "Zenodo API download",
                "records_acquired": 1,
                "notes": "Wang et al., Digital Discovery (2022). Action annotations for synthesis operations.",
                "files": [
                    _file_entry(RAW_DIR / "C_ulsa_actions" / "synthesis-action-retriever-v2.0.0.zip")
                ]
            }
        }
    }
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    out_path = MANIFEST_DIR / "source_manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log.info("Built source manifest with %d entries -> %s", len(manifest["sources"]), out_path)
    return manifest


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    build_source_manifest()

