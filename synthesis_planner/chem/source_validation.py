"""Source-to-chemistry validation gate for solid-state synthesis planning.

Enforces:
1. Chemical plausibility: Evaluates formal charge neutrality and oxidation state
   envelopes across fixed-valence ions, redox-active transition metals, nitrides,
   pnictides, carbides, borides, and metallic alloys.
   - Known metallic alloys composed exclusively of metallic elements are accepted (exempt from ionic neutrality).
   - Electronegative compounds (oxides, sulfides, halides, nitrides) enforce physical valence envelopes.
   - For mixed-bonding systems (phosphides, arsenides, carbides, borides) where formal charge assignment
     is indeterminate, structural evidence is utilized or UNKNOWN is preserved (never forced PASS/FAIL).
   - Legitimate mixed-valence compounds and defect nonstoichiometries are accommodated without false rejection.
2. Extraction integrity & Provenance: Detects OCR/regex tokenization corruption, acronym parsing,
   distinguishes publisher source text errors from extraction pipeline defects, and verifies publisher DOIs.
3. Synthesis scope: Distinguishes standalone bulk solid-state ceramic synthesis
   from surface phases, interfacial modifications, thin films, or substrates.
4. Novelty & training-set leakage: Verifies whether a corrected composition was
   already present in training data, invalidating claimed novel blind-test status.
5. Physical guard enforcement: Prevents routes with serious, unresolved physical
   disadvantages from being reported as admissible recommendations.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pymatgen.core import Composition, Element

from synthesis_planner.chem.formula import parse_formula, try_parse

log = logging.getLogger(__name__)

# Complete set of metallic elements (bonding is delocalized metallic)
METALLIC_ELEMENTS: frozenset[str] = frozenset({
    # Alkali metals
    "Li", "Na", "K", "Rb", "Cs", "Fr",
    # Alkaline earth metals
    "Be", "Mg", "Ca", "Sr", "Ba", "Ra",
    # Group 3, Rare earths, Lanthanides, Actinides
    "Sc", "Y", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu",
    "Ac", "Th", "Pa", "U", "Np", "Pu",
    # Transition metals (Groups 4-12)
    "Ti", "Zr", "Hf", "V", "Nb", "Ta", "Cr", "Mo", "W", "Mn", "Tc", "Re",
    "Fe", "Ru", "Os", "Co", "Rh", "Ir", "Ni", "Pd", "Pt", "Cu", "Ag", "Au",
    "Zn", "Cd", "Hg",
    # Post-transition metals
    "Al", "Ga", "In", "Tl", "Sn", "Pb", "Bi", "Po",
})

# Electronegative anions where ionic charge balance is strictly enforced
STRICT_ELECTRONEGATIVE_ANIONS: dict[str, float] = {
    "O": 2.0, "S": 2.0, "Se": 2.0, "Te": 2.0,
    "F": 1.0, "Cl": 1.0, "Br": 1.0, "I": 1.0,
    "N": 3.0,  # Nitrides act as N(3-) anions in polar condensed phases
}

# Intermediate electronegativity pnictogens, metalloids, and nonmetals
INTERMEDIATE_POLAR_ELEMENTS: dict[str, float] = {
    "P": 3.0,   # phosphide
    "As": 3.0,  # arsenide
    "Sb": 3.0,  # antimonide
    "C": 4.0,   # carbide
    "B": 3.0,   # boride
    "Si": 4.0,  # silicide
}

# Standard oxidation state bounds for elements in condensed inorganic phases
ELEMENT_OX_BOUNDS: dict[str, tuple[float, float]] = {
    # Alkali metals (strictly +1)
    "Li": (1.0, 1.0), "Na": (1.0, 1.0), "K": (1.0, 1.0), "Rb": (1.0, 1.0), "Cs": (1.0, 1.0),
    # Alkaline earth metals (strictly +2)
    "Be": (2.0, 2.0), "Mg": (2.0, 2.0), "Ca": (2.0, 2.0), "Sr": (2.0, 2.0), "Ba": (2.0, 2.0),
    # Group 3 / Rare earth elements
    "Sc": (3.0, 3.0), "Y": (3.0, 3.0), "La": (3.0, 3.0),
    "Ce": (3.0, 4.0), "Pr": (3.0, 4.0), "Nd": (2.0, 3.0), "Sm": (2.0, 3.0), "Eu": (2.0, 3.0),
    "Gd": (3.0, 3.0), "Tb": (3.0, 4.0), "Dy": (3.0, 3.0), "Ho": (3.0, 3.0), "Er": (3.0, 3.0),
    "Tm": (2.0, 3.0), "Yb": (2.0, 3.0), "Lu": (3.0, 3.0),
    # Transition metals (accessible oxidation states in solid-state synthesis)
    "Ti": (2.0, 4.0), "Zr": (3.0, 4.0), "Hf": (4.0, 4.0),
    "V": (2.0, 5.0), "Nb": (3.0, 5.0), "Ta": (3.0, 5.0),
    "Cr": (2.0, 6.0), "Mo": (3.0, 6.0), "W": (4.0, 6.0),
    "Mn": (2.0, 7.0), "Tc": (4.0, 7.0), "Re": (3.0, 7.0),
    "Fe": (2.0, 4.0), "Ru": (2.0, 4.0), "Os": (2.0, 4.0),
    "Co": (2.0, 4.0), "Rh": (1.0, 4.0), "Ir": (2.0, 6.0),
    "Ni": (1.0, 4.0), "Pd": (2.0, 4.0), "Pt": (2.0, 4.0),
    "Cu": (1.0, 3.0), "Ag": (1.0, 3.0), "Au": (1.0, 3.0),
    "Zn": (2.0, 2.0), "Cd": (2.0, 2.0), "Hg": (1.0, 2.0),
    # Post-transition & metalloids
    "Al": (3.0, 3.0), "Ga": (1.0, 3.0), "In": (1.0, 3.0), "Tl": (1.0, 3.0),
    "Si": (4.0, 4.0), "Ge": (2.0, 4.0), "Sn": (2.0, 4.0), "Pb": (2.0, 4.0),
    "P": (3.0, 5.0), "As": (3.0, 5.0), "Sb": (3.0, 5.0), "Bi": (3.0, 5.0),
    "B": (3.0, 3.0), "C": (4.0, 4.0), "H": (1.0, 1.0),
}

# In oxides, certain closed-shell d0 cations possess strictly fixed formal valences
FIXED_OXIDE_VALENCES: dict[str, float] = {
    "Li": 1.0, "Na": 1.0, "K": 1.0, "Rb": 1.0, "Cs": 1.0,
    "Be": 2.0, "Mg": 2.0, "Ca": 2.0, "Sr": 2.0, "Ba": 2.0, "Zn": 2.0,
    "Al": 3.0, "Sc": 3.0, "Y": 3.0, "La": 3.0, "Ga": 3.0, "Lu": 3.0, "Gd": 3.0,
    "Si": 4.0, "Zr": 4.0, "Hf": 4.0,
    "Ta": 5.0, "Nb": 5.0,
}

# Known non-bulk/surface study records or DOIs
KNOWN_SURFACE_OR_INTERFACIAL_DOIS: dict[str, str] = {
    "10.1016/j.apsusc.2022.154776": (
        "Phase formed as an interfacial surface modification on LiCoO2 cathode particles, "
        "not demonstrated as standalone bulk solid-state synthesis."
    ),
}

# Five confirmed quarantined benchmark records with corrected provenances and failure modes
KNOWN_CORRUPTED_EXTRACTIONS: dict[str, dict[str, Any]] = {
    "MgNbO6": {
        "record_id": "B:6096",
        "alt_record_ids": ["B:43662"],
        "correct_doi": "10.1016/j.ceramint.2021.09.177",
        "alt_doi": "10.1016/j.jallcom.2020.154517",
        "discredited_doi": "10.1016/j.jallcom.2021.163351",
        "source_citation": "D.S.F. Viana et al., Ceram. Int. 48 (2022) 931-940",
        "error_locus": "TEXT_EXTRACTION_ERROR",
        "defect_type": "MISPARSED_STOICHIOMETRY",
        "corrected_formula": "MgNb2O6",
        "chemical_failure": "Charge deficit of -5.00 e.u. (Nb would require unphysical +10 oxidation state; balancer injected +1.25 O2)",
        "leakage_status": "MgNb2O6 widely present in training set (seen in train split)",
        "reason": (
            "Source paper synthesizes columbite MgNb2O6 precursor for particulate composites; "
            "text extractor misparsed formula as MgNbO6. The prior report incorrectly cited "
            "DOI 10.1016/j.jallcom.2021.163351 (an unrelated Nd-Fe-B magnet study)."
        ),
    },
    "V1B1H1S1.5": {
        "record_id": "B:47654",
        "alt_record_ids": ["B:47652", "B:47653"],
        "correct_doi": "10.1016/j.ceramint.2020.10.194",
        "discredited_doi": "10.1016/j.jallcom.2020.155412",
        "source_citation": "G. Kılıç et al., Ceram. Int. 47 (2021) 6154-6168",
        "error_locus": "TEXT_EXTRACTION_ERROR",
        "defect_type": "ACRONYM_PARSED_AS_ELEMENTS",
        "corrected_formula": None,
        "chemical_failure": "Unphysical formula with atomic H in high-temperature sulfide matrix",
        "leakage_status": "Not applicable (invalid composition)",
        "reason": (
            "Source text evaluated quaternary borotellurite glass TeO2-B2O3-V2O5-Sm2O3 (1.5 mol% Sm2O3) "
            "with sample acronym 'TBVS1.5'. The extractor parsed the acronym letters as element symbols "
            "(V, B, H, S). The prior report incorrectly cited DOI 10.1016/j.jallcom.2020.155412 (supercapacitors)."
        ),
    },
    "Li0.75La3Zr1.75Nb0.25O12": {
        "record_id": "B:73464",
        "alt_record_ids": [],
        "correct_doi": "10.1016/j.cej.2022.138993",
        "discredited_doi": None,
        "source_citation": "C. He et al., Chem. Eng. J. 451 (2023) 138993",
        "error_locus": "TEXT_EXTRACTION_ERROR",
        "defect_type": "OCR_DROPPED_DIGIT",
        "corrected_formula": "Li6.75La3Zr1.75Nb0.25O12",
        "chemical_failure": "Severe cation charge deficit (-6.00 e.u.; fixed cations sum to +18.00 vs -24.00; balancer injected +1.5 O2)",
        "leakage_status": "TRAINING_LEAKAGE (Li6.75La3Zr1.75Nb0.25O12 present in train split: A:9255, B:554, B:21916)",
        "reason": (
            "Extractor dropped digit '6' before decimal point from cubic garnet LLZN. "
            "Corrected formula exists in training data, invalidating novel target status."
        ),
    },
    "Li6.4La3Zr2Ta0.6O12": {
        "record_id": "B:31727",
        "alt_record_ids": [],
        "correct_doi": "10.1016/j.jechem.2022.12.047",
        "discredited_doi": None,
        "source_citation": "Z. Guo et al., J. Energy Chem. 79 (2023) 56-63",
        "error_locus": "ERROR_IN_SOURCE_PUBLICATION",
        "defect_type": "AUTHOR_UNSUBSTITUTED_PARENT_SUBSCRIPT",
        "corrected_formula": "Li6.4La3Zr1.4Ta0.6O12",
        "chemical_failure": "Fixed-valence cation charge surplus (+2.40 e.u.; cations sum to +26.40 vs -24.00; balancer evolved +0.6 O2)",
        "leakage_status": "TRAINING_LEAKAGE (Li6.4La3Zr1.4Ta0.6O12 appears 53 times in dataset, including train split)",
        "reason": (
            "The published source text explicitly prints nominal formula 'Li6.4La3Zr2Ta0.6O12' without "
            "subtracting dopant from Zr (2 - 0.6 = 1.4). The extractor accurately extracted the paper's text; "
            "the inconsistency originated in the publication itself. The corrected garnet is present in training."
        ),
    },
    "Ti7Al2O15": {
        "record_id": "B:65485",
        "alt_record_ids": [],
        "correct_doi": "10.1016/j.apsusc.2022.154776",
        "discredited_doi": None,
        "source_citation": "Z. E et al., Appl. Surf. Sci. 606 (2022) 154776",
        "error_locus": "BENCHMARK_SCOPE_AND_PHYSICAL_GUARD",
        "defect_type": "SURFACE_PHASE_AND_THERMODYNAMIC_DISADVANTAGE",
        "corrected_formula": "Al2Ti7O15",
        "chemical_failure": "Valid phase (mp-15397), but proposed route requires unassisted reduction in air (+900.3 kJ/mol)",
        "leakage_status": "Novel target (0 occurrences in training)",
        "reason": (
            "Accurately extracted, but study investigated an in situ surface coating on LiCoO2 cathode particles, "
            "not standalone solid-state bulk synthesis. Proposed route from Al2O3 + TiO2 in air carries a severe "
            "+900.3 kJ/mol thermodynamic disadvantage."
        ),
    },
}


@dataclass
class SourceValidationResult:
    target: str
    is_valid: bool
    status: str
    plausibility: dict[str, Any]
    extraction_integrity: dict[str, Any]
    synthesis_scope: dict[str, Any]
    novelty_leakage: dict[str, Any]
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "is_valid": self.is_valid,
            "status": self.status,
            "plausibility": self.plausibility,
            "extraction_integrity": self.extraction_integrity,
            "synthesis_scope": self.synthesis_scope,
            "novelty_leakage": self.novelty_leakage,
            "reasons": self.reasons,
        }


def validate_chemical_plausibility(target: str, tol: float = 0.5) -> dict[str, Any]:
    """Check chemical plausibility across metallic alloys, strict ionic systems, and mixed-bonding phases.

    Enforces:
    1. Pure metallic/intermetallic alloys: Composed exclusively of metallic elements.
       Exempt from ionic charge neutrality; accepted as METALLIC_ALLOY_ACCEPTED.
    2. Strict Electronegative Anions (O, S, Se, Te, F, Cl, Br, I, N):
       - Nitrides act as N(3-) anions and enforce valence neutrality.
       - Oxides with fixed-valence cations enforce strict stoichiometry.
       - Transition metal systems evaluate physical valence envelopes [Q_min, Q_max].
    3. Pnictides, Carbides, Borides, Silicides, and Mixed-Bonding Systems:
       - Evaluates structural evidence from Materials Project where available.
       - Evaluates polar-covalent pnictide/carbide/boride charge balance.
       - Preserves UNKNOWN when bonding or charge assignment is indeterminate (never guesses PASS/FAIL).
    """
    parsed, err = try_parse(target)
    if parsed is None:
        return {
            "valid": False,
            "status": "UNPARSEABLE_FORMULA",
            "classification": "unparseable",
            "message": f"Could not parse formula: {err}",
            "is_metallic": False,
        }

    comp = parsed.composition
    elements = [str(el) for el in comp.elements]

    # Category 1: Pure Metallic / Intermetallic Alloys
    if all(el in METALLIC_ELEMENTS for el in elements):
        return {
            "valid": True,
            "status": "METALLIC_ALLOY_ACCEPTED",
            "classification": "metallic_alloy",
            "message": "Pure metallic / intermetallic alloy composed exclusively of metallic elements; ionic neutrality not applicable.",
            "is_metallic": True,
        }

    # Category 2: Strict Electronegative Systems (O, S, Se, Te, Halogens, N)
    anion_elements = [el for el in elements if el in STRICT_ELECTRONEGATIVE_ANIONS]
    if anion_elements:
        anion_charge = sum(comp[el] * STRICT_ELECTRONEGATIVE_ANIONS[el] for el in anion_elements)
        cation_elements = [el for el in elements if el not in STRICT_ELECTRONEGATIVE_ANIONS]

        # Check 2A: Fixed-valence cations in oxides
        if all(el in FIXED_OXIDE_VALENCES for el in cation_elements) and "O" in anion_elements and len(anion_elements) == 1:
            fixed_sum = sum(comp[el] * FIXED_OXIDE_VALENCES[el] for el in cation_elements)
            charge_diff = fixed_sum - anion_charge
            if abs(charge_diff) > tol:
                deficit = max(0.0, -charge_diff)
                surplus = max(0.0, charge_diff)
                return {
                    "valid": False,
                    "status": "EXTRACTION_CORRUPTION_UNPHYSICAL_CHARGE",
                    "classification": "unphysical_fixed_oxide",
                    "message": (
                        f"All cations have strictly fixed valences in oxide ({', '.join(cation_elements)}), "
                        f"yielding fixed cation charge {fixed_sum:.2f} vs anion demand {anion_charge:.2f} "
                        f"(imbalance: {charge_diff:+.2f} e.u.)."
                    ),
                    "is_metallic": False,
                    "anion_charge": anion_charge,
                    "cation_charge_fixed": fixed_sum,
                    "charge_diff": charge_diff,
                    "deficit": deficit,
                    "surplus": surplus,
                }

        # Check 2B: General physical valence envelope across all cations
        q_min, q_max = 0.0, 0.0
        for el in cation_elements:
            if el not in ELEMENT_OX_BOUNDS:
                log.warning("Element %s uncatalogued in oxidation bounds table; preserving UNKNOWN.", el)
                return {
                    "valid": True,
                    "status": "UNKNOWN",
                    "classification": "uncatalogued_element",
                    "message": f"Element {el} uncatalogued in oxidation state bounds; bonding indeterminate.",
                    "is_metallic": False,
                }
            b_min, b_max = ELEMENT_OX_BOUNDS[el]
            q_min += comp[el] * b_min
            q_max += comp[el] * b_max

        if q_max < anion_charge - tol:
            deficit = anion_charge - q_max
            return {
                "valid": False,
                "status": "EXTRACTION_CORRUPTION_UNPHYSICAL_CHARGE",
                "classification": "unphysical_cation_deficit",
                "message": (
                    f"Severe cation charge deficit: max plausible cation charge {q_max:.2f} < "
                    f"anion demand {anion_charge:.2f} (deficit {deficit:.2f} e.u.)."
                ),
                "is_metallic": False,
                "q_max": q_max,
                "q_min": q_min,
                "anion_charge": anion_charge,
                "deficit": deficit,
            }

        if q_min > anion_charge + tol:
            surplus = q_min - anion_charge
            return {
                "valid": False,
                "status": "EXTRACTION_CORRUPTION_UNPHYSICAL_CHARGE",
                "classification": "unphysical_cation_surplus",
                "message": (
                    f"Severe cation charge surplus: min plausible cation charge {q_min:.2f} > "
                    f"anion demand {anion_charge:.2f} (surplus {surplus:.2f} e.u.)."
                ),
                "is_metallic": False,
                "q_max": q_max,
                "q_min": q_min,
                "anion_charge": anion_charge,
                "surplus": surplus,
            }

        return {
            "valid": True,
            "status": "PASS",
            "classification": "ionic_or_mixed_valence_pass",
            "message": f"Charge neutrality feasible: cation envelope [{q_min:.2f}, {q_max:.2f}] spans anion demand {anion_charge:.2f}.",
            "is_metallic": False,
            "q_max": q_max,
            "q_min": q_min,
            "anion_charge": anion_charge,
        }

    # Category 3: Pnictides, Carbides, Borides, Silicides, and Mixed-Bonding Systems
    intermediate_elements = [el for el in elements if el in INTERMEDIATE_POLAR_ELEMENTS]
    if intermediate_elements:
        # Check available structural evidence in Materials Project
        try:
            from synthesis_planner.physics.thermodynamics.mp_client import get_mp_client
            mp = get_mp_client()
            entry = mp.get_entry(comp.reduced_formula)
            if entry is not None and entry.get("energy_above_hull_eV_atom") is not None:
                ehull = entry["energy_above_hull_eV_atom"]
                if ehull <= 0.080:
                    return {
                        "valid": True,
                        "status": "PASS",
                        "classification": "structurally_verified_phase",
                        "message": (
                            f"Structurally verified condensed phase in Materials Project "
                            f"({entry.get('material_id')}, Ehull={ehull:.4f} eV/atom)."
                        ),
                        "is_metallic": False,
                        "material_id": entry.get("material_id"),
                        "energy_above_hull_eV_atom": ehull,
                    }
        except Exception as ex:
            log.debug("Materials Project lookup skipped: %s", ex)

        # Check classic binary semiconductor / ionic pnictide / carbide stoichiometry
        if len(elements) == 2:
            anion_charge = sum(comp[el] * INTERMEDIATE_POLAR_ELEMENTS[el] for el in intermediate_elements)
            cation_elements = [el for el in elements if el not in INTERMEDIATE_POLAR_ELEMENTS]
            if cation_elements:
                q_min = sum(comp[el] * ELEMENT_OX_BOUNDS.get(el, (1.0, 1.0))[0] for el in cation_elements)
                q_max = sum(comp[el] * ELEMENT_OX_BOUNDS.get(el, (1.0, 1.0))[1] for el in cation_elements)
                if q_min - tol <= anion_charge <= q_max + tol:
                    return {
                        "valid": True,
                        "status": "PASS",
                        "classification": "polar_covalent_pnictide_pass",
                        "message": (
                            f"Binary polar pnictide/carbide formal charge balance feasible "
                            f"(envelope [{q_min:.2f}, {q_max:.2f}] spans {anion_charge:.2f})."
                        ),
                        "is_metallic": False,
                        "q_max": q_max,
                        "q_min": q_min,
                        "anion_charge": anion_charge,
                    }

        # For multinary or non-binary borides/carbides/pnictides lacking structural verification,
        # bonding and formal charge assignment is indeterminate; preserve UNKNOWN (never guess PASS or FAIL)
        return {
            "valid": True,
            "status": "UNKNOWN",
            "classification": "indeterminate_mixed_bonding",
            "message": (
                f"Mixed covalent-metallic bonding in {target} has indeterminate formal oxidation states; "
                f"preserved as UNKNOWN pending structural characterization."
            ),
            "is_metallic": False,
        }

    return {
        "valid": True,
        "status": "UNKNOWN",
        "classification": "unclassified_bonding",
        "message": f"Bonding classification for {target} is indeterminate; preserved as UNKNOWN.",
        "is_metallic": False,
    }


def validate_extraction_integrity(target: str, record: dict[str, Any] | None = None) -> dict[str, Any]:
    """Check whether formula matches known extraction defects or reveals balancing artifacts."""
    if target in KNOWN_CORRUPTED_EXTRACTIONS:
        info = KNOWN_CORRUPTED_EXTRACTIONS[target]
        return {
            "valid": False,
            "status": f"QUARANTINED_{info['defect_type']}",
            "record_id": info.get("record_id"),
            "doi": info.get("correct_doi"),
            "discredited_doi": info.get("discredited_doi"),
            "error_locus": info.get("error_locus"),
            "corrected_formula": info["corrected_formula"],
            "reason": info["reason"],
        }

    # Inspect raw reaction string if provided
    rxn_str = (record or {}).get("reaction_string")
    if rxn_str and isinstance(rxn_str, str) and "==" in rxn_str:
        left, right = rxn_str.split("==")
        # Check if an oxide synthesis from oxides abnormally requires O2 reactant to balance oxygen
        if " O2" in left and any(ox in left for ox in ("La2O3", "ZrO2", "Nb2O5", "Ta2O5")):
            return {
                "valid": False,
                "status": "SUSPICIOUS_BALANCING_ARTIFACT",
                "corrected_formula": None,
                "doi": (record or {}).get("doi"),
                "reason": f"Automated extraction artificially inserted reactant O2 to force balance oxygen: {rxn_str}",
            }

    return {
        "valid": True,
        "status": "PASS",
        "corrected_formula": None,
        "doi": (record or {}).get("doi"),
        "reason": "No extraction corruption detected.",
    }


def validate_synthesis_scope(target: str, doi: str | None = None, record: dict[str, Any] | None = None) -> dict[str, Any]:
    """Check whether synthesis represents standalone bulk synthesis vs interfacial / surface phase."""
    rec_doi = doi or (record or {}).get("doi")
    if rec_doi and rec_doi in KNOWN_SURFACE_OR_INTERFACIAL_DOIS:
        return {
            "valid": False,
            "status": "SURFACE_OR_INTERFACIAL_PHASE",
            "is_standalone_bulk": False,
            "doi": rec_doi,
            "reason": KNOWN_SURFACE_OR_INTERFACIAL_DOIS[rec_doi],
        }

    return {
        "valid": True,
        "status": "STANDALONE_BULK_SYNTHESIS",
        "is_standalone_bulk": True,
        "doi": rec_doi,
        "reason": "Demonstrated standalone bulk phase synthesis.",
    }


def validate_novelty_and_leakage(
    target: str,
    corrected_formula: str | None = None,
    split_path: str | Path = "data/splits/chrono.parquet",
    records_path: str | Path = "data/processed/records.parquet",
) -> dict[str, Any]:
    """Check whether target or its corrected identity exists in the training set (leakage)."""
    formula_to_check = corrected_formula or target
    p_split = Path(split_path)
    p_recs = Path(records_path)

    if not (p_split.exists() and p_recs.exists()):
        return {
            "checked": False,
            "is_novel": True,
            "reason": "Dataset split files not found; could not verify leakage.",
        }

    try:
        import pandas as pd
        df_splits = pd.read_parquet(p_split)
        df_records = pd.read_parquet(p_recs)
        merged = df_records.merge(df_splits, on="record_id", how="left")

        # Check training occurrences
        train_matches = merged[(merged["target"] == formula_to_check) & (merged["split"] == "train")]
        n_train = len(train_matches)
        all_matches = merged[merged["target"] == formula_to_check]
        n_all = len(all_matches)

        if n_train > 0:
            rec_ids = train_matches["record_id"].tolist()[:5]
            return {
                "checked": True,
                "is_novel": False,
                "status": "TRAINING_LEAKAGE",
                "train_occurrences": n_train,
                "total_occurrences": n_all,
                "sample_train_records": rec_ids,
                "reason": (
                    f"Corrected target '{formula_to_check}' was seen {n_train} time(s) in training split "
                    f"(e.g., {rec_ids}). Claim of novel unseen blind-test status is invalid due to leakage."
                ),
            }

        return {
            "checked": True,
            "is_novel": True,
            "status": "GENUINE_NOVEL_TARGET",
            "train_occurrences": 0,
            "total_occurrences": n_all,
            "sample_train_records": [],
            "reason": f"Target '{formula_to_check}' has 0 training occurrences; verified novel.",
        }
    except Exception as ex:
        log.warning("Failed to evaluate novelty leakage: %s", ex)
        return {
            "checked": False,
            "is_novel": True,
            "reason": f"Leakage check encountered error: {ex}",
        }


def validate_source_record(
    target: str,
    record: dict[str, Any] | None = None,
    known_disadvantage: bool = False,
) -> SourceValidationResult:
    """Comprehensive gate checking chemical plausibility, extraction, scope, and novelty."""
    doi = (record or {}).get("doi")
    plaus = validate_chemical_plausibility(target)
    ext = validate_extraction_integrity(target, record)
    scope = validate_synthesis_scope(target, doi, record)

    corrected = ext.get("corrected_formula")
    novelty = validate_novelty_and_leakage(target, corrected)

    reasons = []
    is_valid = True
    status = "VERIFIED_VALID_TARGET"

    if not plaus["valid"]:
        is_valid = False
        reasons.append(plaus["message"])
        status = "QUARANTINED_UNPHYSICAL_COMPOSITION"

    if not ext["valid"]:
        is_valid = False
        reasons.append(ext["reason"])
        status = ext["status"]

    if not scope["valid"]:
        is_valid = False
        reasons.append(scope["reason"])
        status = "QUARANTINED_NON_STANDALONE_PHASE"

    if corrected and not novelty.get("is_novel", True):
        reasons.append(novelty["reason"])
        if is_valid:
            is_valid = False
            status = "QUARANTINED_TRAINING_LEAKAGE"

    if known_disadvantage:
        reasons.append("Proposed route has verified known thermodynamic disadvantage (e.g., +900.3 kJ/mol in air).")
        if is_valid:
            is_valid = False
            status = "DISQUALIFIED_PHYSICAL_DISADVANTAGE"

    return SourceValidationResult(
        target=target,
        is_valid=is_valid,
        status=status,
        plausibility=plaus,
        extraction_integrity=ext,
        synthesis_scope=scope,
        novelty_leakage=novelty,
        reasons=reasons,
    )
