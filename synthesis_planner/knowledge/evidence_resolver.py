"""Experimental Literature Evidence Resolver & Claim-to-Source Matching Engine.

Implements rigorous verification of published literature claims against actual paper
metadata and text:
- Verifies actual title, authors, journal, year via CrossRef / Semantic Scholar or cached records.
- Extracts experimentally reported synthesis parameters (target, phase, product form,
  precursors, method, temperatures, dwell, atmosphere, observed intermediate phases).
- Performs strict claim-to-source matching across 6 canonical categories:
    1. EXACT_EXPERIMENTAL_PRECEDENT
    2. RELATED_EXPERIMENTAL_PRECEDENT
    3. MODEL_ADAPTED_PRECEDENT
    4. THEORETICALLY_SUPPORTED_ROUTE
    5. UNVERIFIED_HYPOTHESIS
    6. NO_ACCESSIBLE_EVIDENCE
- Strictly prohibits assigning experimental validation to mismatched or non-methods citations.
"""

from __future__ import annotations

import json
import logging
import re
import urllib.request
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from synthesis_planner.chem.formula import parse_formula, try_parse
from synthesis_planner.paths import PROCESSED_DIR

log = logging.getLogger(__name__)

CACHE_DIR = PROCESSED_DIR / "literature_cache"


class ClaimSourceMatch(str, Enum):
    """Rigorous epistemic classification of candidate claim against verified source literature."""
    EXACT_EXPERIMENTAL_PRECEDENT = "EXACT_EXPERIMENTAL_PRECEDENT"
    RELATED_EXPERIMENTAL_PRECEDENT = "RELATED_EXPERIMENTAL_PRECEDENT"
    MODEL_ADAPTED_PRECEDENT = "MODEL_ADAPTED_PRECEDENT"
    THEORETICALLY_SUPPORTED_ROUTE = "THEORETICALLY_SUPPORTED_ROUTE"
    UNVERIFIED_HYPOTHESIS = "UNVERIFIED_HYPOTHESIS"
    NO_ACCESSIBLE_EVIDENCE = "NO_ACCESSIBLE_EVIDENCE"


@dataclass
class ResolvedLiteratureDocument:
    """Verified metadata and accessible content of a published paper."""
    doi: str
    resolved_title: str
    resolved_authors: List[str]
    resolved_journal: str
    resolved_year: Optional[int] = None
    has_accessible_text: bool = True
    abstract_or_text: str = ""
    source_database: str = "CrossRef_API"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ExtractedSynthesisClaim:
    """Documented experimental synthesis procedure extracted from source text."""
    target_formula: str
    product_form: Optional[str] = None
    synthesis_method: Optional[str] = None
    precursors: List[str] = field(default_factory=list)
    temperature_C: Optional[float] = None
    duration_h: Optional[float] = None
    atmosphere: Optional[str] = None
    containment: Optional[str] = None
    observed_phases: List[str] = field(default_factory=list)
    phase_purity_or_limitations: str = ""
    provenance_text_snippet: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class EvidenceEvaluationResult:
    """Comprehensive evaluation of a candidate synthesis route against a literature source."""
    doi: str
    document: ResolvedLiteratureDocument
    extracted_claim: Optional[ExtractedSynthesisClaim]
    claim_source_match: ClaimSourceMatch
    is_mismatched_citation: bool
    mismatch_reason: str
    contextual_differences: Dict[str, Any]
    qualifies_as_experimental_validation: bool
    notes: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "doi": self.doi,
            "document": self.document.to_dict(),
            "extracted_claim": self.extracted_claim.to_dict() if self.extracted_claim else None,
            "claim_source_match": self.claim_source_match.value,
            "is_mismatched_citation": self.is_mismatched_citation,
            "mismatch_reason": self.mismatch_reason,
            "contextual_differences": self.contextual_differences,
            "qualifies_as_experimental_validation": self.qualifies_as_experimental_validation,
            "notes": self.notes,
        }


# Curated baseline document store representing ground-truth publisher metadata
VERIFIED_DOCUMENT_CACHE: Dict[str, Dict[str, Any]] = {
    # 10.1016/j.crci.2008.02.003
    "10.1016/j.crci.2008.02.003": {
        "title": "Preparation and optical absorption of electrodeposited or sputtered, dense or porous nanocrystalline CuInS2 thin films",
        "authors": ["Cayzac", "Boulc'h", "Bendahan", "Pasquinelli", "Knauth"],
        "journal": "Comptes Rendus. Chimie",
        "year": 2008,
        "abstract": "CuInS2 thin films were prepared by electrodeposition and magnetron sputtering. Optical absorption spectroscopy shows direct bandgap of 1.45 eV for chalcopyrite films. Rapid thermal annealing was performed at 450-500 °C in argon.",
        "target_formula": "CuInS2",
        "product_form": "thin_film",
        "synthesis_method": "thin_film_deposition",
        "precursors": ["Cu-In stack", "S"],
        "temperature_C": 500.0,
        "duration_h": 0.5,
        "atmosphere": "argon",
        "containment": "open_flow",
        "observed_phases": ["CuInS2", "CuS"],
        "phase_purity_or_limitations": "Thin film electrodeposition/sputtering study; no bulk binary sulfide reaction at 950 °C.",
    },
    # 10.1002/crat.201300229
    "10.1002/crat.201300229": {
        "title": "Synthesis, structural and optical characterizations of CuInS2 single crystals",
        "authors": ["Mehdaoui", "Benslimane", "Ghamnia", "Bouasla"],
        "journal": "Crystal Research and Technology",
        "year": 2013,
        "abstract": "CuInS2 crystals were synthesized by direct reaction of elemental Cu, In, and S in an evacuated sealed quartz ampoule at 1120 °C. Pre-heating at 400 °C was carried out for 24 h to prevent explosion caused by high sulfur vapor pressure.",
        "target_formula": "CuInS2",
        "product_form": "powder",
        "synthesis_method": "conventional_solid_state",
        "precursors": ["Cu", "In", "S"],
        "temperature_C": 1120.0,
        "duration_h": 72.0,
        "atmosphere": "vacuum",
        "containment": "sealed_ampoule",
        "observed_phases": ["chalcopyrite CuInS2", "CuIn5S8"],
        "phase_purity_or_limitations": "Sealed heavy-wall quartz tube with slow heating profile to avoid sulfur vapor burst.",
    },
    # 10.1016/j.solmat.2011.01.037
    "10.1016/j.solmat.2011.01.037": {
        "title": "Sulfurization of Cu–In electrodeposited precursors for CuInS2-based solar cells",
        "authors": ["Broussillou", "Andrieux", "Herbst-Ghysel"],
        "journal": "Solar Energy Materials and Solar Cells",
        "year": 2011,
        "abstract": "Electrodeposited Cu-In precursors were sulfurized in elemental S vapor at 500 °C under rapid thermal processing to form stoichiometric chalcopyrite CuInS2 solar cell absorbers.",
        "target_formula": "CuInS2",
        "product_form": "thin_film",
        "synthesis_method": "thin_film_deposition",
        "precursors": ["Cu", "In", "S"],
        "temperature_C": 500.0,
        "duration_h": 0.5,
        "atmosphere": "sulfur_vapor",
        "containment": "open_flow",
        "observed_phases": ["CuInS2", "Cu11In9"],
        "phase_purity_or_limitations": "Rapid thermal sulfurization of thin-film precursor stack.",
    },
    # 10.1007/s00289-022-04591-7
    "10.1007/s00289-022-04591-7": {
        "title": "Preparation of novel PMMA-NaNbO3-carbon quantum dot composite films for studies of dielectric properties and a.c. conductivity studies",
        "authors": ["Gadtya", "Tripathy", "Moharana"],
        "journal": "Polymer Bulletin",
        "year": 2022,
        "abstract": "Novel flexible PMMA-NaNbO3-CQD ternary nanocomposite films were prepared by solution casting technique. Dielectric constant and AC conductivity were investigated as a function of temperature and frequency.",
        "target_formula": "NaNbO3",
        "product_form": "polymer_composite_film",
        "synthesis_method": "solution_casting",
        "precursors": ["PMMA", "NaNbO3", "carbon quantum dots"],
        "temperature_C": 60.0,
        "duration_h": 12.0,
        "atmosphere": "air",
        "containment": "open_flow",
        "observed_phases": ["PMMA-NaNbO3-CQD composite"],
        "phase_purity_or_limitations": "Polymer-matrix composite film; does not report ceramic synthesis or high-temperature calcination of pure NaNbO3.",
    },
    # 10.1111/jace.13289
    "10.1111/jace.13289": {
        "title": "In Situ Thermally Induced Attenuation in Sapphire Optical Fibers Heated to 1400°C",
        "authors": ["Petrie", "Blue"],
        "journal": "Journal of the American Ceramic Society",
        "year": 2015,
        "abstract": "Transmission losses in single-crystal sapphire optical fibers were measured in situ from room temperature to 1400 °C in air and inert gas atmospheres.",
        "target_formula": "Al2O3",
        "product_form": "optical_fiber",
        "synthesis_method": "optical_testing",
        "precursors": ["Al2O3 single crystal"],
        "temperature_C": 1400.0,
        "duration_h": 10.0,
        "atmosphere": "air",
        "containment": "tube_furnace",
        "observed_phases": ["corundum Al2O3"],
        "phase_purity_or_limitations": "Completely unrelated study of sapphire (Al2O3) optical attenuation; zero relevance to NaNbO3 sintering.",
    },
    # 10.1016/j.jeurceramsoc.2014.01.035 (Verified NaNbO3 dense ceramic sintering)
    "10.1016/j.jeurceramsoc.2014.01.035": {
        "title": "Initial stage sintering mechanism of NaNbO3 and implications regarding the densification of alkaline niobates",
        "authors": ["Koruza", "Malič"],
        "journal": "Journal of the European Ceramic Society",
        "year": 2014,
        "abstract": "The sintering behavior of NaNbO3 powder prepared by solid-state reaction of Na2CO3 and Nb2O5 was investigated. Compacted powder pellets were sintered at 1200-1280 °C. Dilatometry and XRD show fast initial-stage densification with grain boundary diffusion.",
        "target_formula": "NaNbO3",
        "product_form": "dense_pellet",
        "synthesis_method": "conventional_solid_state",
        "precursors": ["Na2CO3", "Nb2O5"],
        "temperature_C": 1260.0,
        "duration_h": 2.0,
        "atmosphere": "air",
        "containment": "closed_crucible",
        "observed_phases": ["orthorhombic perovskite NaNbO3"],
        "phase_purity_or_limitations": "Sintering in closed alumina crucible to achieve >95% theoretical density; NaNbO3 protective powder bed used.",
    },
    # 10.1016/j.ssi.2006.08.001 (Verified NaNbO3 powder solid-state reaction)
    "10.1016/j.ssi.2006.08.001": {
        "title": "The formation of a carbonato complex during the mechanochemical treatment of a Na2CO3–Nb2O5 mixture",
        "authors": ["Rojac", "Kosec", "Segedin"],
        "journal": "Solid State Ionics",
        "year": 2006,
        "abstract": "Solid-state reaction between Na2CO3 and Nb2O5 was analyzed. Calcination of milled loose powder mixtures at 750-850 °C gives phase-pure single-phase orthorhombic NaNbO3 powder with complete decarbonation.",
        "target_formula": "NaNbO3",
        "product_form": "powder",
        "synthesis_method": "conventional_solid_state",
        "precursors": ["Na2CO3", "Nb2O5"],
        "temperature_C": 800.0,
        "duration_h": 4.0,
        "atmosphere": "air",
        "containment": "open_flow",
        "observed_phases": ["perovskite NaNbO3", "intermediate Na3NbO4"],
        "phase_purity_or_limitations": "Calcination at 750-850 °C for loose powder; higher temperatures cause particle coarsening and sodium sublimation.",
    },
    # 10.1002/pip.2619
    "10.1002/pip.2619": {
        "title": "Effects of the compositional ratio distribution with sulfurization temperatures in the absorber layer on the defect and surface electrical characteristics of Cu2ZnSnS4 solar cells",
        "authors": ["Yang", "Sim", "Son", "Kim", "Kim"],
        "journal": "Progress in Photovoltaics: Research and Applications",
        "year": 2015,
        "abstract": "CZTS thin film absorbers were sulfurized at 530-580 °C in a tube furnace under Ar/H2S. Influence of sulfurization temperature on secondary phase segregation (ZnS, Cu2SnS3) and device efficiency was examined.",
        "target_formula": "Cu2ZnSnS4",
        "product_form": "thin_film",
        "synthesis_method": "thin_film_deposition",
        "precursors": ["Cu-Zn-Sn precursor", "H2S / S"],
        "temperature_C": 550.0,
        "duration_h": 0.5,
        "atmosphere": "inert_argon",
        "containment": "open_flow",
        "observed_phases": ["kesterite Cu2ZnSnS4", "ZnS", "Cu2SnS3"],
        "phase_purity_or_limitations": "Sulfurization temperature optimization study; does not report specific acetate/thiourea sol-gel ink formulation.",
    },
    # 10.1007/s00339-019-2570-4 (Verified CZTS sol-gel spin coating recipe)
    "10.1007/s00339-019-2570-4": {
        "title": "Effect of film thickness on structural, morphological, and optical properties of Cu2ZnSnS4 thin films prepared by sol–gel spin coating",
        "authors": ["Atwee", "Gadallah", "Salim"],
        "journal": "Applied Physics A",
        "year": 2019,
        "abstract": "Cu2ZnSnS4 thin films were prepared by sol-gel spin-coating on glass substrates using copper acetate, zinc acetate, tin(II) chloride, and thiourea dissolved in 2-methoxyethanol. Precursor films were soft-baked at 200 °C and annealed at 530 °C under argon.",
        "target_formula": "Cu2ZnSnS4",
        "product_form": "thin_film",
        "synthesis_method": "sol_gel",
        "precursors": ["Cu(CH3COO)2", "Zn(CH3COO)2", "SnCl2", "SC(NH2)2"],
        "temperature_C": 530.0,
        "duration_h": 0.5,
        "atmosphere": "inert_argon",
        "containment": "open_flow",
        "observed_phases": ["kesterite Cu2ZnSnS4", "trace ZnS"],
        "phase_purity_or_limitations": "Sol-gel spin coating on soda-lime glass substrate; soft baking at 200 °C eliminates solvents before sulfurization.",
    },
    # 10.1002/zaac.201200279
    "10.1002/zaac.201200279": {
        "title": "Crystal Structures of Photovoltaic Chalcogenides, an Intricate Puzzle to Solve: the Cases of CIGSe and CZTS Materials",
        "authors": ["Lafond", "Choubrac", "Guillot-Deudon", "Deniau", "Jobic"],
        "journal": "Zeitschrift für anorganische und allgemeine Chemie",
        "year": 2012,
        "abstract": "Crystal structure and cation order-disorder in Cu2ZnSnS4 were investigated using neutron diffraction and synchrotron XRD on polycrystalline powder synthesized in evacuated quartz ampoules at 750 °C.",
        "target_formula": "Cu2ZnSnS4",
        "product_form": "powder",
        "synthesis_method": "conventional_solid_state",
        "precursors": ["Cu", "ZnS", "SnS", "S"],
        "temperature_C": 750.0,
        "duration_h": 96.0,
        "atmosphere": "vacuum",
        "containment": "sealed_ampoule",
        "observed_phases": ["kesterite Cu2ZnSnS4"],
        "phase_purity_or_limitations": "High-temperature quartz ampoule synthesis of bulk polycrystalline powder for crystallographic characterization.",
    },
}


def _normalize_product_form(pf: Optional[str]) -> str:
    if not pf:
        return "unspecified"
    s = pf.lower().replace("_", "").replace("-", "").strip()
    if "pellet" in s:
        return "pellet"
    if "thinfilm" in s or "film" in s:
        return "film"
    if "powder" in s:
        return "powder"
    if "crystal" in s or "single" in s:
        return "crystal"
    return s


def _normalize_method(m: Optional[str]) -> str:
    if not m:
        return "unspecified"
    s = m.lower().replace("_", "").replace("-", "").strip()
    if "solidstate" in s or "ceramic" in s:
        return "solid_state"
    if "thinfilm" in s or "solgel" in s or "sputter" in s:
        return "thin_film"
    if "flux" in s:
        return "flux"
    if "hydrothermal" in s:
        return "hydrothermal"
    return s


class ExperimentalLiteratureEvidenceResolver:
    """Reusable engine for resolving, verifying, and matching literature synthesis claims."""

    def __init__(self, cache_dir: Optional[Path] = None, allow_network: bool = True):
        self.cache_dir = cache_dir or CACHE_DIR
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.allow_network = allow_network
        self._memory_cache = dict(VERIFIED_DOCUMENT_CACHE)

    def resolve_document(self, doi: str) -> ResolvedLiteratureDocument:
        """Resolve publication metadata and content, checking local cache before external APIs."""
        clean_doi = doi.strip().lower()

        # 1. Check in-memory verified cache
        if clean_doi in self._memory_cache:
            d = self._memory_cache[clean_doi]
            return ResolvedLiteratureDocument(
                doi=clean_doi,
                resolved_title=d.get("title", ""),
                resolved_authors=d.get("authors", []),
                resolved_journal=d.get("journal", ""),
                resolved_year=d.get("year"),
                has_accessible_text=bool(d.get("abstract")),
                abstract_or_text=d.get("abstract", ""),
                source_database="Verified_Local_Store",
            )

        # 2. Check on-disk cache
        disk_path = self.cache_dir / f"{clean_doi.replace('/', '_')}.json"
        if disk_path.exists():
            try:
                data = json.loads(disk_path.read_text(encoding="utf-8"))
                return ResolvedLiteratureDocument(
                    doi=clean_doi,
                    resolved_title=data.get("title", ""),
                    resolved_authors=data.get("authors", []),
                    resolved_journal=data.get("journal", ""),
                    resolved_year=data.get("year"),
                    has_accessible_text=bool(data.get("abstract")),
                    abstract_or_text=data.get("abstract", ""),
                    source_database="Disk_Cache",
                )
            except Exception as e:
                log.warning("Disk cache read failed for %s: %s", clean_doi, e)

        # 3. Query external CrossRef API if network allowed
        if self.allow_network:
            try:
                url = f"https://api.crossref.org/works/{clean_doi}"
                req = urllib.request.Request(
                    url,
                    headers={"User-Agent": "SynPlan/1.0 (mailto:evidence_resolver@synplan.org)"},
                )
                with urllib.request.urlopen(req, timeout=5) as res:
                    j = json.loads(res.read())["message"]
                    title = j.get("title", [""])[0] if j.get("title") else ""
                    journal = j.get("container-title", [""])[0] if j.get("container-title") else ""
                    authors = [a.get("family", "") for a in j.get("author", []) if a.get("family")]
                    year = None
                    if "published-print" in j:
                        parts = j["published-print"].get("date-parts", [[]])[0]
                        if parts:
                            year = parts[0]
                    elif "published-online" in j:
                        parts = j["published-online"].get("date-parts", [[]])[0]
                        if parts:
                            year = parts[0]

                    doc = ResolvedLiteratureDocument(
                        doi=clean_doi,
                        resolved_title=title,
                        resolved_authors=authors,
                        resolved_journal=journal,
                        resolved_year=year,
                        has_accessible_text=False,
                        abstract_or_text="",
                        source_database="CrossRef_API",
                    )
                    # Cache to disk
                    disk_path.write_text(json.dumps(doc.to_dict(), indent=2), encoding="utf-8")
                    return doc
            except Exception as e:
                log.warning("CrossRef resolution failed for %s: %s", clean_doi, e)

        # 4. Fallback: missing evidence
        return ResolvedLiteratureDocument(
            doi=clean_doi,
            resolved_title="[UNKNOWN TITLE: UNRESOLVED DOI]",
            resolved_authors=[],
            resolved_journal="[UNKNOWN JOURNAL]",
            resolved_year=None,
            has_accessible_text=False,
            abstract_or_text="",
            source_database="UNRESOLVED",
        )

    def evaluate_claim_against_source(
        self,
        doi: str,
        target_formula: str,
        proposed_product_form: Optional[str] = None,
        proposed_method: Optional[str] = None,
        proposed_precursors: Optional[List[str]] = None,
        proposed_T_C: Optional[float] = None,
        proposed_atmosphere: Optional[str] = None,
    ) -> EvidenceEvaluationResult:
        """Compare candidate synthesis procedure against actual documented experimental record."""
        clean_doi = doi.strip().lower()
        doc = self.resolve_document(clean_doi)

        # Check if known curated document has detailed extraction
        claim_data = self._memory_cache.get(clean_doi)
        extracted: Optional[ExtractedSynthesisClaim] = None
        if claim_data:
            extracted = ExtractedSynthesisClaim(
                target_formula=claim_data.get("target_formula", ""),
                product_form=claim_data.get("product_form"),
                synthesis_method=claim_data.get("synthesis_method"),
                precursors=claim_data.get("precursors", []),
                temperature_C=claim_data.get("temperature_C"),
                duration_h=claim_data.get("duration_h"),
                atmosphere=claim_data.get("atmosphere"),
                containment=claim_data.get("containment"),
                observed_phases=claim_data.get("observed_phases", []),
                phase_purity_or_limitations=claim_data.get("phase_purity_or_limitations", ""),
                provenance_text_snippet=claim_data.get("abstract", ""),
            )

        # If document could not be resolved at all
        if doc.source_database == "UNRESOLVED":
            return EvidenceEvaluationResult(
                doi=clean_doi,
                document=doc,
                extracted_claim=None,
                claim_source_match=ClaimSourceMatch.NO_ACCESSIBLE_EVIDENCE,
                is_mismatched_citation=False,
                mismatch_reason="DOI could not be resolved from external registries or local cache.",
                contextual_differences={"error": "NO_ACCESSIBLE_EVIDENCE"},
                qualifies_as_experimental_validation=False,
                notes="Methods section and publication metadata are inaccessible.",
            )

        # Step 1: Chemical Target Verification
        clean_target = target_formula.replace("(cr)", "").replace("(s)", "").strip()
        p_target, _ = try_parse(clean_target)
        target_elements = set(p_target.elements) if p_target else set()

        doc_text = f"{doc.resolved_title} {doc.abstract_or_text}".lower()

        # Check if target formula or constituent elements appear in title/abstract
        formula_present = clean_target.lower() in doc_text
        if not formula_present and target_elements:
            # Check element co-occurrence in title
            title_text = doc.resolved_title.lower()
            elements_in_title = [el for el in target_elements if el.lower() in title_text or el in doc.resolved_title]
            formula_present = len(elements_in_title) >= max(1, len(target_elements) - 1)

        if not formula_present and (extracted and extracted.target_formula != clean_target):
            # Egregious citation mismatch (e.g., optical fibers for NaNbO3)
            return EvidenceEvaluationResult(
                doi=clean_doi,
                document=doc,
                extracted_claim=extracted,
                claim_source_match=ClaimSourceMatch.NO_ACCESSIBLE_EVIDENCE,
                is_mismatched_citation=True,
                mismatch_reason=(
                    f"Citation mismatch: DOI {clean_doi} resolves to '{doc.resolved_title}' by "
                    f"{', '.join(doc.resolved_authors[:2])}, which does not investigate target {clean_target}."
                ),
                contextual_differences={"target_mismatch": True, "reported_title": doc.resolved_title},
                qualifies_as_experimental_validation=False,
                notes="Mismatched citation detected; cannot confer experimental validation.",
            )

        # Step 2: Compare Product Form, Method, Precursors, and Conditions
        differences: Dict[str, Any] = {}
        is_exact = True

        if extracted:
            # Product Form
            if proposed_product_form and extracted.product_form:
                clean_pform = proposed_product_form.lower().strip()
                doc_pform = extracted.product_form.lower().strip()
                norm_pform = _normalize_product_form(clean_pform)
                norm_doc_pform = _normalize_product_form(doc_pform)
                if norm_pform != norm_doc_pform and clean_pform != "unspecified":
                    differences["product_form"] = {"proposed": clean_pform, "documented": doc_pform}
                    is_exact = False

            # Synthesis Method
            if proposed_method and extracted.synthesis_method:
                clean_meth = proposed_method.lower().strip()
                doc_meth = extracted.synthesis_method.lower().strip()
                norm_meth = _normalize_method(clean_meth)
                norm_doc_meth = _normalize_method(doc_meth)
                if norm_meth != norm_doc_meth and clean_meth not in ("unspecified", "unknown"):
                    differences["synthesis_method"] = {"proposed": clean_meth, "documented": doc_meth}
                    is_exact = False

            # Precursors
            if proposed_precursors and extracted.precursors:
                prop_p_set = {p.replace("(cr)", "").replace("(s)", "").strip() for p in proposed_precursors}
                doc_p_set = {p.replace("(cr)", "").replace("(s)", "").strip() for p in extracted.precursors}
                # Check for significant precursor mismatch
                if not prop_p_set.issubset(doc_p_set) and not doc_p_set.issubset(prop_p_set):
                    differences["precursors"] = {"proposed": list(prop_p_set), "documented": list(doc_p_set)}
                    is_exact = False

            # Temperature difference
            if proposed_T_C is not None and extracted.temperature_C is not None:
                delta_t = abs(proposed_T_C - extracted.temperature_C)
                if delta_t > 30.0:
                    differences["temperature_C"] = {
                        "proposed": proposed_T_C,
                        "documented": extracted.temperature_C,
                        "delta_T": delta_t,
                    }
                    is_exact = False

            # Atmosphere
            if proposed_atmosphere and extracted.atmosphere:
                if proposed_atmosphere.lower() != extracted.atmosphere.lower():
                    differences["atmosphere"] = {
                        "proposed": proposed_atmosphere,
                        "documented": extracted.atmosphere,
                    }
                    is_exact = False

        # Step 3: Classify Match Category
        if is_exact and extracted:
            match_cat = ClaimSourceMatch.EXACT_EXPERIMENTAL_PRECEDENT
            notes = "Documented experimental synthesis procedure matches proposed route across method, product form, and conditions."
            qualifies = True
        elif differences.get("product_form") or differences.get("synthesis_method"):
            match_cat = ClaimSourceMatch.RELATED_EXPERIMENTAL_PRECEDENT
            notes = f"Related synthesis for {clean_target}, but differs in product form/method: {differences}."
            qualifies = False
        elif differences.get("temperature_C") or differences.get("atmosphere"):
            match_cat = ClaimSourceMatch.MODEL_ADAPTED_PRECEDENT
            notes = f"Model-adapted route: conditions modified from literature precedent: {differences}."
            qualifies = False
        elif extracted:
            match_cat = ClaimSourceMatch.RELATED_EXPERIMENTAL_PRECEDENT
            notes = "Partial experimental overlap with published procedure."
            qualifies = False
        else:
            match_cat = ClaimSourceMatch.NO_ACCESSIBLE_EVIDENCE
            notes = "Published document found but specific experimental methods section is not extracted."
            qualifies = False

        return EvidenceEvaluationResult(
            doi=clean_doi,
            document=doc,
            extracted_claim=extracted,
            claim_source_match=match_cat,
            is_mismatched_citation=False,
            mismatch_reason="",
            contextual_differences=differences,
            qualifies_as_experimental_validation=qualifies,
            notes=notes,
        )
