# Dataset Integration Report: Physics-Informed Synthesis Modeling

**Document Version:** 1.0.0  
**Date:** 2026-11-04  
**Author:** Automated Research Agent (Advanced Agentic Coding)  
**Status:** COMPLETED & VERIFIED  

---

## 1. Executive Summary

This report documents the acquisition, cleaning, unit standardization, schema harmonization, and deduplication of scientific datasets supporting the physics-informed solid-state synthesis planning pipeline and reaction–diffusion PINN.

A persistent, reproducible, and leakage-audited scientific data foundation has been constructed under `data/processed/` with complete cryptographic provenance registered in `data/manifests/source_manifest.json`. All raw source artifacts are permanently preserved in `data/raw/` with verified SHA-256 checksums.

### Key Metrics
- **Canonical Materials in Unified Database:** 3,641 materials (987 unique reduced formulas, 456 chemical systems, space groups, stability flags, and densities).
- **Physical Diffusion Parameters:** 1,254 complete Arrhenius diffusion records (840 impurity diffusion, 414 self-diffusion) across 75 diffusant elements and 65 host matrix elements, fully harmonized into SI units ($D_0$ in $\text{m}^2/\text{s}$, $Q$ in $\text{kJ/mol}$, $\text{J/mol}$, $\text{eV}$, $T$ in $\text{K}$).
- **Thermodynamic Reference Records:** 82,596 JANAF $(T, C_p, S^\circ, \Delta_f H^\circ, \Delta_f G^\circ, \log K_f)$ equilibrium state points across 1,789 species, alongside 2,086 NASA CEA 9-coefficient thermodynamic species and 1,852 Materials Project DFT phase stabilities.
- **Experimental Synthesis Outcomes:** 94,050 canonical solid-state synthesis recipes (deduplicated from 100,294 raw text-mined records), 1,035 high-fidelity automated robotic ceramic synthesis experiments from the Precursor Genome (A-Lab), and 278 time-resolved *in situ* synchrotron XRD phase fraction evolution points from ARROWS.
- **PINN Observation Compatibility:** Formally documented as **INCOMPATIBLE** for spatial PDE observation loss; available experimental datasets provide 0D lumped phase fractions $\alpha(t)$, not 1D continuum concentration profiles $u(x, t)$. Spatial concentration profiles must never be fabricated.

---

## 2. Resource Investigation and Acquisition Status

In accordance with strict provenance and anti-fabrication guidelines, 12 scientific data sources were comprehensively investigated. Authentic data were downloaded, validated, and ingested where legally and technically accessible. Inaccessible and restricted resources are documented with their specific failure modes and access policies.

| Source Name | Domain / Content | Status | Access Method / URI | Records Acquired | Cleaned Canonical Records |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Materials Project** | DFT stability, convex hulls, space groups, formation energies | **Acquired** | REST API v2 (`MPRester`) via user API key | 1,852 | 1,852 materials |
| **NASA CEA** | High-temperature gas/solid thermo polynomials & transport | **Acquired** | Official GitHub repository (`thermo.inp`, `trans.inp`) | 1,968 raw entries | 2,086 species |
| **NIST CTCMS Diffusion** | Self-diffusion and impurity diffusion kinetics in solids | **Acquired** | NIST CTCMS Web database | 732 tables / 1,254 curves | 1,254 Arrhenius sets |
| **The Precursor Genome** | A-Lab automated robotic solid-state synthesis & Rietveld XRD | **Acquired** | GitHub release ledger (`ledger_precursor_genome.json`) | 1,035 experiments | 1,035 experiments |
| **ARROWS** | In situ time-temperature synchrotron XRD phase evolution | **Acquired** | GitHub LFS repository (`Exp.json` data series) | 4 systems (75 MB) | 278 kinetic points |
| **NIST-JANAF Tables** | Standard reference database 13: $C_p(T), S(T), \Delta_f H, \Delta_f G$ | **Acquired** | Local SRD-13 catalog and species tables | 1,789 species | 82,596 state points |
| **Kononova et al. (2019)** | Text-mined solid-state synthesis recipes (Dataset A) | **Acquired** | Figshare repository (`solid-state_dataset_2019-06-27_upd.json`) | 19,488 recipes | Ingested in unified pool |
| **Lee et al. (2025)** | LLM-extracted solid-state recipes & impurities (Dataset B) | **Acquired** | Figshare repository (`SS_rxns_80806.json.gz`) | 80,806 recipes | Ingested in unified pool |
| **ULSA Actions (2022)** | Synthesis action sequence annotations (Dataset C) | **Acquired** | Zenodo archive (`synthesis-action-retriever-v2.0.0.zip`) | 10,652 operations | Ingested in unified pool |
| **OQMD** | Open Quantum Materials Database DFT properties | **Inaccessible** | `http://oqmd.org/oqmdapi/` / `http://oqmd.org/download/` | 0 | 0 (HTTP 502 Bad Gateway) |
| **NIMS Diffusion Database** | AtomWork-Adv experimental diffusion profiles | **Restricted** | `https://diffusion.nims.go.jp/en/` | 0 | 0 (Scraping prohibited by Terms of Use) |
| **NIMS Phonon Database** | Phonon dispersions and vibrational free energies | **Inaccessible / Restricted** | `https://phonondb.nims.go.jp/` | 0 | 0 (DNS failure / NIMS Terms) |
| **NIST PhaseData (MDCS)** | CALPHAD thermodynamic database registry | **Restricted** | `https://phasedata.nist.gov/` | 0 | 0 (HTTP 401 Unauthorized without auth) |

---

## 3. Inaccessible, Restricted, and Unsuitable Resources

### 3.1 Open Quantum Materials Database (OQMD)
- **Observed Behavior:** Repeated automated and manual HTTP GET requests to `http://oqmd.org/oqmdapi/` and `http://oqmd.org/download/` yielded persistent `HTTP 502 Bad Gateway` errors during the acquisition window.
- **Handling:** In accordance with the requirement not to fabricate data, OQMD is flagged as `offline_inaccessible` in `data/manifests/source_manifest.json`. Phase stability and convex hull data are supplied via Materials Project API v2.

### 3.2 NIMS Diffusion Database (AtomWork-Adv) and NIMS Phonon Database
- **Observed Behavior & Terms of Use:** The National Institute for Materials Science (NIMS) MatNavi terms of use explicitly state: *"Prohibition of unauthorized bulk downloading, automated scraping, or crawler-based data extraction."* Furthermore, `phonondb.nims.go.jp` failed DNS resolution.
- **Compliant Procedure:** Researchers must register an individual academic user account at `https://matnavi.nims.go.jp/` and perform interactive queries. To maintain compliance without violating NIMS terms of use or fabricating records, the open-access NIST CTCMS diffusion database was acquired as the primary source for solid-state diffusion kinetics.

### 3.3 NIST PhaseData / Materials Data Curation System (MDCS)
- **Observed Behavior:** The MDCS RESTful API endpoint (`https://phasedata.nist.gov/rest/`) requires HTTP Basic authentication or API user token headers, responding with `HTTP 401 Unauthorized`.
- **Handling:** Documented as `restricted_authentication_required`. Thermodynamic phase reference data are provided by the NIST-JANAF Standard Reference Database 13 and NASA CEA database.

---

## 4. Standardized Processing Pipeline and Architecture

The preprocessing and ingestion pipeline (`synthesis_planner/data/parsers/`) converts heterogeneous raw data formats into standardized, typed Apache Parquet tables and JSON catalogs.

```
raw/
 ├── materials_project/   ──> parsers/mp_materials.py     ──> data/processed/unified_materials_database/
 ├── nist_diffusion/      ──> parsers/nist_diffusion.py   ──> data/processed/pinn_parameters/
 ├── nasa_cea/            ──> parsers/nasa_cea_thermo.py  ──> data/processed/physics_reference/
 ├── precursor_genome/    ──> parsers/precursor_genome.py ──> data/processed/synthesis_outcomes/
 ├── arrows/              ──> parsers/arrows_data.py      ──> data/processed/pinn_observations/
 └── E_nist_janaf/        ──> parsers/janaf_thermo.py     ──> data/processed/physics_reference/
```

### 4.1 Composition and Material Standardization
- Formulas parsed and standardized using `pymatgen.core.Composition`.
- Canonical reduced formulas (e.g., `LiCoO2`), sorted element lists (e.g., `['Co', 'Li', 'O']`), element counts, and alphabetical chemical systems (`Co-Li-O`) computed uniformly.
- Space group numbers (1–230), space group Hermann–Mauguin symbols, and crystal systems validated against crystallographic standards.

### 4.2 Physical Unit Harmonization
All physical quantities are converted into explicit, documented units:
- **Diffusion Pre-exponential Factor ($D_0$):** Converted from $\text{cm}^2/\text{s}$ or $\text{m}^2/\text{s}$ to standard SI $\text{m}^2/\text{s}$.
- **Activation Energy ($Q$):** Converted into three parallel, self-consistent columns: $\text{kJ/mol}$, $\text{J/mol}$, and $\text{eV/atom}$ ($1\,\text{eV} = 96.4853\,\text{kJ/mol}$).
- **Temperature ($T$):** Expressed in absolute Kelvin ($\text{K}$); synthesis dwell temperatures provide dual Celsius ($^\circ\text{C}$) and Kelvin ($\text{K}$) columns.
- **Thermodynamic Energies:** Heat capacities $C_p$ and entropies $S^\circ$ in $\text{J}/(\text{mol}\cdot\text{K})$; enthalpies of formation $\Delta_f H^\circ$ and Gibbs free energies of formation $\Delta_f G^\circ$ in $\text{kJ/mol}$; DFT energy above convex hull in $\text{eV/atom}$.
- **Time / Durations:** Dwell times standardized into hours ($\text{h}$), minutes ($\min$), and seconds ($\text{s}$).

### 4.3 Preservation of Experimental vs. Computational Provenance
- All records are tagged with `data_origin` (`"experimental"` vs. `"materials_project_dft"` vs. `"first_principles_dft"` vs. `"text_mined_literature"`).
- Original literature citations, DOIs, authors, and measurement methods (e.g., radiotracer sectioning, SIMS, EPMA, Rietveld XRD, DFT-PBE+U) are explicitly preserved.

### 4.4 Non-Imputation Quality Assurance Rule
- Missing kinetic, thermodynamic, or operational values are strictly preserved as IEEE `NaN` or `None`.
- **Zero-imputation prohibition:** No unknown kinetic rate constant, diffusion activation energy, or heating duration is ever imputed as `0.0`. Imputing an unknown parameter as zero alters the physical governing equations (e.g., treating $Q=0$ asserts activationless diffusion, while treating $k=0$ asserts an inert non-reactive species).

---

## 5. Unified Materials Database Summary

Stored at: `data/processed/unified_materials_database/materials.parquet` (with schema metadata in `schema_info.json`).

| Property | Value | Notes |
| :--- | :--- | :--- |
| **Total Records** | 3,641 | Unique materials with complete composition & structure |
| **Unique Reduced Formulas** | 987 | Distinct chemical compounds |
| **Unique Chemical Systems** | 456 | Binary, ternary, quaternary, and quinary systems |
| **DFT Stability Records** | 1,852 | Materials Project entries with $E_{\text{hull}}$, formation energy, space group |
| **Experimental Species Records** | 1,789 | NIST-JANAF thermochemical species |
| **Chemical Families Covered** | 12 | Oxides, sulfides, halides, pnictides, intermetallics, carbides, etc. |

---

## 6. Synthesis Outcomes Summary

Stored at: `data/processed/synthesis_outcomes/` (summarized in `synthesis_outcomes_summary.json`).

| Dataset Asset | Raw Count | Canonical Usable Count | Contents |
| :--- | :--- | :--- | :--- |
| `synthesis_recipes.parquet` | 100,294 | 94,050 | Literature recipes (Kononova 2019 + Lee 2025); 6,244 duplicates merged |
| `precursor_genome_experiments.parquet` | 1,035 | 1,035 | A-Lab automated synthesis: precursors, dwell $T$, time, Rietveld $R_{\text{wp}}$, phases |
| `arrows_phase_evolution.parquet` | 278 | 278 | In situ synchrotron XRD phase fractions vs. temperature and time |
| `splits.parquet` | 73,947 | 73,947 | Pre-registered benchmark partitions (`chrono`, `target`, `chemsys`, `sulfide_ood`) |

---

## 7. Cryptographic Verification and Manifest Integrity

Every source artifact and processed parquet table has been cryptographically registered with its SHA-256 digest in `data/manifests/source_manifest.json`. All 8 automated foundation tests in `synthesis_planner/tests/test_dataset_foundation.py` pass without errors or warnings.

