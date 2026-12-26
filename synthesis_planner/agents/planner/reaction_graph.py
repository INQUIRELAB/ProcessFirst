"""Reaction Pathway Graph and Multi-Source Candidate Generation.

Represents chemical pathways as a reaction graph with materials as nodes and
chemical transformations as edges. Integrates three complementary candidate sources:
1. Pretrained precursor MLP top-K predictions.
2. Literature-based precedent retrieval (with leakage control).
3. Chemically plausible alternatives grounded in scientific context.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple

from pymatgen.core import Composition, Element

from synthesis_planner.agents.state.scientific_input import (
    AtmosphereKind,
    ContainmentKind,
    PlanningMode,
    ProvenanceSource,
    ScientificSynthesisContract,
)
from synthesis_planner.agents.tools.resources import Resources
from synthesis_planner.chem.formula import (
    COMMON_GASES,
    balance_reaction,
    balance_with_optional,
    chemical_family,
    parse_formula,
    try_parse,
)
from synthesis_planner.knowledge.engine import PhysicsReasoningEngine
from synthesis_planner.knowledge.mechanism_transfer import detect_periodic_analogies
from synthesis_planner.physics.kinetics.melting_points import (
    get_precursor_melting_point_K,
    get_refractory_bottleneck,
)

log = logging.getLogger(__name__)


def make_formula(cation: str, ox_state: float, anion: str, anion_charge: int = -2) -> str:
    """Compute stoichiometric charge-balanced chemical formula M_p X_q from formal oxidation state."""
    val = abs(round(ox_state))
    an_ch = abs(anion_charge)
    if val == 0:
        return cation
    g = math.gcd(an_ch, val)
    p = an_ch // g
    q = val // g
    p_str = str(p) if p > 1 else ""
    q_str = str(q) if q > 1 else ""
    anion_str = anion
    if len(anion) > 2 and not anion.startswith("(") and q > 1:
        anion_str = f"({anion})"
    return f"{cation}{p_str}{anion_str}{q_str}"


def get_formal_oxidation_states(formula: str) -> Dict[str, float]:
    """Determine formal oxidation states for all elements in formula using pymatgen rules."""
    clean = formula.replace("(cr)", "").replace("(s)", "").strip()
    try:
        comp = Composition(clean)
        ox_guesses = comp.oxi_state_guesses()
        if ox_guesses:
            return {str(el): float(ox) for el, ox in ox_guesses[0].items()}
    except Exception:
        pass
    p, _ = try_parse(clean)
    if not p:
        return {}
    anions = {"O", "S", "Se", "Te", "N", "P", "F", "Cl", "Br", "I"}
    res = {}
    for el_str in p.elements:
        el = Element(el_str)
        if el_str in anions:
            negs = [ox for ox in el.oxidation_states if ox < 0]
            res[el_str] = float(negs[0]) if negs else -2.0
        else:
            pos = [ox for ox in el.common_oxidation_states if ox > 0]
            if not pos:
                pos = [ox for ox in el.oxidation_states if ox > 0]
            res[el_str] = float(pos[0]) if pos else 2.0
    return res


def solve_synproportionation(target: str) -> Optional[Dict[str, Any]]:
    """Solve linear 2x2 mass balance for synproportionation of multivalent single-metal oxides."""
    clean = target.replace("(cr)", "").replace("(s)", "").strip()
    p, _ = try_parse(clean)
    if not p:
        return None
    comp = p.composition.as_dict()
    elements = set(comp.keys())
    if "O" not in elements or len(elements) != 2:
        return None

    metal = [e for e in elements if e != "O"][0]
    n_m = comp[metal]
    n_o = comp["O"]
    ox_target = (n_o / n_m) * 2.0

    el_obj = Element(metal)
    oxs = [ox for ox in el_obj.oxidation_states if ox >= 0]
    if 0 not in oxs:
        oxs.append(0)
    oxs = sorted(set(oxs))
    lowers = [ox for ox in oxs if ox < ox_target]
    highers = [ox for ox in oxs if ox > ox_target]
    if not (lowers and highers):
        return None

    low_ox = max(lowers)
    high_ox = min(highers)
    # Physical getter regime: for Group 4 transition metals (Ti, Zr), lower oxide (TiO) forms from metal getter + TiO2
    if el_obj.group == 4 and ox_target <= 2.0:
        low_ox, high_ox = 0.0, 4.0

    p1 = metal if low_ox == 0.0 else make_formula(metal, low_ox, "O", -2)
    p2 = make_formula(metal, high_ox, "O", -2)
    notes = (
        f"Synproportionation: {p1} + {p2} -> 2 {clean}; "
        f"valence equilibration ({metal} {low_ox:.0f}+ and {high_ox:.0f}+ -> {ox_target:.2f}+)"
    )
    return {
        "precursors": [p1, p2],
        "source": "CHEMICAL_REASONING_SYNPROPORTIONATION",
        "notes": notes,
    }


class ReactionEvidenceStatus(str, Enum):
    """Evidence category for a chemical transformation edge."""
    EXPERIMENTALLY_OBSERVED = "EXPERIMENTALLY_OBSERVED"
    THERMODYNAMICALLY_SUPPORTED = "THERMODYNAMICALLY_SUPPORTED"
    MODEL_PREDICTED = "MODEL_PREDICTED"
    CHEMICALLY_HYPOTHESIZED = "CHEMICALLY_HYPOTHESIZED"
    TRANSFERRED_MECHANISM_HYPOTHESIS = "TRANSFERRED_MECHANISM_HYPOTHESIS"
    UNRESOLVED = "UNRESOLVED"


@dataclass
class SpeciesNode:
    """A chemical species in a specific physical and crystallographic state."""
    formula: str
    phase: str = "condensed_solid"               # "condensed_solid", "gas", "melt"
    role: str = "intermediate"                   # "target", "precursor", "intermediate", "byproduct"
    polymorph: Optional[str] = None
    standard_state: str = "solid"

    @property
    def node_id(self) -> str:
        poly = f"_{self.polymorph}" if self.polymorph else ""
        return f"{self.formula}({self.phase}{poly})"


@dataclass
class ReactionEdge:
    """A chemical transformation between species nodes."""
    edge_id: str
    reactants: List[str]                        # Node IDs or formulas
    products: List[str]
    balanced_equation: str
    reaction_type: str                          # "direct_combination", "thermal_decomposition", "synproportionation", "calcination_reaction"
    stage_name: Optional[str] = None            # "calcination", "synthesis_reaction", "sintering"
    temperature_C: Optional[float] = None
    delta_G_kJ: Optional[float] = None
    delta_G_kJ_per_mol_target: Optional[float] = None
    competing_phases: List[str] = field(default_factory=list)
    gases_evolved: List[str] = field(default_factory=list)
    evidence_source: str = "CHEMICAL_REASONING" # "PRECURSOR_MLP", "LITERATURE_RETRIEVAL", "CHEMICAL_REASONING", "PHYSICAL_DECOMPOSITION"
    is_experimentally_established: bool = False
    evidence_status: str = ReactionEvidenceStatus.CHEMICALLY_HYPOTHESIZED.value
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "edge_id": self.edge_id,
            "reactants": self.reactants,
            "products": self.products,
            "balanced_equation": self.balanced_equation,
            "reaction_type": self.reaction_type,
            "stage_name": self.stage_name,
            "temperature_C": self.temperature_C,
            "delta_G_kJ": self.delta_G_kJ,
            "delta_G_kJ_per_mol_target": self.delta_G_kJ_per_mol_target,
            "competing_phases": self.competing_phases,
            "gases_evolved": self.gases_evolved,
            "evidence_source": self.evidence_source,
            "is_experimentally_established": self.is_experimentally_established,
            "evidence_status": self.evidence_status,
            "notes": self.notes,
        }


class ReactionPathwayGraph:
    """Network representation of chemical pathways to a target material."""

    def __init__(self, target_formula: str):
        self.target_formula = target_formula
        self.nodes: Dict[str, SpeciesNode] = {}
        self.edges: List[ReactionEdge] = []
        # Target node
        self.add_species(target_formula, phase="condensed_solid", role="target")

    def add_species(
        self,
        formula: str,
        phase: str = "condensed_solid",
        role: str = "intermediate",
        polymorph: Optional[str] = None,
    ) -> SpeciesNode:
        clean_formula = formula.replace("(cr)", "").replace("(s)", "").replace("(g)", "").strip()
        node = SpeciesNode(formula=clean_formula, phase=phase, role=role, polymorph=polymorph)
        if node.node_id not in self.nodes:
            self.nodes[node.node_id] = node
        return self.nodes[node.node_id]

    def add_transformation(
        self,
        reactants: List[str],
        products: List[str],
        balanced_equation: str,
        reaction_type: str = "direct_combination",
        stage_name: Optional[str] = None,
        temperature_C: Optional[float] = None,
        delta_G_kJ: Optional[float] = None,
        delta_G_kJ_per_mol_target: Optional[float] = None,
        competing_phases: Optional[List[str]] = None,
        gases_evolved: Optional[List[str]] = None,
        evidence_source: str = "CHEMICAL_REASONING",
        is_experimentally_established: bool = False,
        evidence_status: Optional[str] = None,
        notes: str = "",
    ) -> ReactionEdge:
        edge_id = f"E{len(self.edges)+1}"

        if evidence_status is None:
            if is_experimentally_established or evidence_source in ("LITERATURE_RETRIEVAL", "EXPERIMENT"):
                eff_status = ReactionEvidenceStatus.EXPERIMENTALLY_OBSERVED.value
            elif delta_G_kJ is not None and delta_G_kJ <= 0.0:
                eff_status = ReactionEvidenceStatus.THERMODYNAMICALLY_SUPPORTED.value
            elif evidence_source == "PRECURSOR_MLP":
                eff_status = ReactionEvidenceStatus.MODEL_PREDICTED.value
            elif evidence_source in ("CHEMICAL_REASONING", "PHYSICAL_DECOMPOSITION"):
                eff_status = ReactionEvidenceStatus.CHEMICALLY_HYPOTHESIZED.value
            else:
                eff_status = ReactionEvidenceStatus.UNRESOLVED.value
        else:
            eff_status = evidence_status

        edge = ReactionEdge(
            edge_id=edge_id,
            reactants=reactants,
            products=products,
            balanced_equation=balanced_equation,
            reaction_type=reaction_type,
            stage_name=stage_name,
            temperature_C=temperature_C,
            delta_G_kJ=delta_G_kJ,
            delta_G_kJ_per_mol_target=delta_G_kJ_per_mol_target,
            competing_phases=competing_phases or [],
            gases_evolved=gases_evolved or [],
            evidence_source=evidence_source,
            is_experimentally_established=is_experimentally_established,
            evidence_status=eff_status,
            notes=notes,
        )
        self.edges.append(edge)
        return edge

    def get_pathways_to_target(self) -> List[Dict[str, Any]]:
        """Construct multi-step synthesis pathways from initial precursors to target."""
        pathways = []
        target_clean = self.target_formula.replace("(cr)", "").replace("(s)", "").strip()

        # Find direct and multi-step edges that produce the target
        target_producing_edges = [e for e in self.edges if target_clean in e.products or any(target_clean in p for p in e.products)]

        for e in target_producing_edges:
            # Check if reactants require an upstream calcination/decomposition stage
            upstream_edges = [ue for ue in self.edges if any(p in e.reactants for p in ue.products) and ue.edge_id != e.edge_id]

            if upstream_edges:
                # 2-stage pathway
                ue = upstream_edges[0]
                pathways.append({
                    "pathway_type": "two_stage_pathway",
                    "initial_precursors": ue.reactants,
                    "stages": [
                        {
                            "stage_name": ue.stage_name or "calcination",
                            "equation": ue.balanced_equation,
                            "reaction_type": ue.reaction_type,
                            "gases_evolved": ue.gases_evolved,
                            "evidence_source": ue.evidence_source,
                        },
                        {
                            "stage_name": e.stage_name or "sintering",
                            "equation": e.balanced_equation,
                            "reaction_type": e.reaction_type,
                            "gases_evolved": e.gases_evolved,
                            "evidence_source": e.evidence_source,
                        },
                    ],
                    "final_target": target_clean,
                    "is_experimentally_established": e.is_experimentally_established and ue.is_experimentally_established,
                })
            else:
                # 1-stage direct pathway
                pathways.append({
                    "pathway_type": "direct_pathway",
                    "initial_precursors": e.reactants,
                    "stages": [
                        {
                            "stage_name": e.stage_name or "synthesis_reaction",
                            "equation": e.balanced_equation,
                            "reaction_type": e.reaction_type,
                            "gases_evolved": e.gases_evolved,
                            "evidence_source": e.evidence_source,
                        }
                    ],
                    "final_target": target_clean,
                    "is_experimentally_established": e.is_experimentally_established,
                })

        return pathways


class MultiSourcePathwayGenerator:
    """Generates candidate synthesis routes from MLP, literature precedents, and chemical reasoning."""

    def __init__(self, resources: Resources, reasoning_engine: PhysicsReasoningEngine):
        self.resources = resources
        self.reasoning = reasoning_engine

    def generate_candidate_pathways(
        self,
        contract: ScientificSynthesisContract,
        k_candidates: int = 5,
    ) -> Tuple[ReactionPathwayGraph, List[Dict[str, Any]]]:
        """Produce deduplicated, context-conditioned candidate pathways."""
        target = contract.target.formula
        graph = ReactionPathwayGraph(target_formula=target)

        candidate_sets: List[Dict[str, Any]] = []
        seen_keys: Set[str] = set()

        def _key(precs: List[str]) -> str:
            return "+".join(sorted(p.replace("(cr)", "").replace("(s)", "").strip() for p in precs))

        # -------------------------------------------------------------
        # SOURCE 1: User-Specified / Inventory Precursors (if provided)
        # -------------------------------------------------------------
        if contract.precursors:
            inv_precs = [p.formula for p in contract.precursors]
            key_inv = _key(inv_precs)
            if key_inv not in seen_keys:
                seen_keys.add(key_inv)
                candidate_sets.append({
                    "precursors": inv_precs,
                    "source": "USER_INVENTORY",
                    "confidence": 1.0,
                    "notes": "User-specified reactant inventory",
                })

        # -------------------------------------------------------------
        # SOURCE 1.5: Verified Literature Precedents (Mode C only, or direct reproduction)
        # -------------------------------------------------------------
        mode = getattr(contract, "planning_mode", PlanningMode.MODE_B_PHYSICS_PLUS_MECHANISM_TRANSFER)

        if mode == PlanningMode.MODE_C_LITERATURE_ASSISTED_REPRODUCTION:
            try:
                from synthesis_planner.knowledge.literature import LiteratureRegistry
                lit_reg = LiteratureRegistry()
                pform_val = contract.target.product_form.value if contract.target.is_product_form_specified else None
                lit_matches = lit_reg.find_precedents(target, product_form=pform_val)
                for lm in lit_matches:
                    k_lit = _key(lm.precursors)
                    if k_lit not in seen_keys:
                        seen_keys.add(k_lit)
                        candidate_sets.append({
                            "precursors": lm.precursors,
                            "source": f"LITERATURE_{lm.synthesis_method.upper()}",
                            "synthesis_method_family": lm.synthesis_method,
                            "intended_product_form": lm.product_form,
                            "notes": f"Verified literature precedent ({lm.citation_string}): {lm.key_findings}",
                            "literature_doi": lm.doi,
                            "citation": lm.citation_string,
                        })
            except Exception as e:
                log.warning("Literature precedent lookup unavailable: %s", e)

        # -------------------------------------------------------------
        # SOURCE 1.8: Cross-Material Mechanism Transfer (Mode B)
        # -------------------------------------------------------------
        if mode == PlanningMode.MODE_B_PHYSICS_PLUS_MECHANISM_TRANSFER:
            excl_dois = [d.strip().lower() for d in getattr(contract, "excluded_dois", []) if d]
            try:
                from synthesis_planner.knowledge.mechanism_transfer import (
                    ChemicallyIntelligentAnalogRetriever,
                    MechanismTransferabilityEvaluator,
                )
                retriever = ChemicallyIntelligentAnalogRetriever()
                evaluator = MechanismTransferabilityEvaluator()
                pform_val = contract.target.product_form.value if contract.target.is_product_form_specified else None
                analogs = retriever.retrieve_analogs(target, product_form=pform_val, top_k=3, exclude_exact_target=True)
                for a_res in analogs:
                    mech = a_res["mechanism"]
                    if mech.source_doi and mech.source_doi.strip().lower() in excl_dois:
                        continue
                    eval_res = evaluator.evaluate_transfer(target, mech, product_form=pform_val)
                    trans_precs = self._synthesize_transferred_precursors(target, mech)
                    if trans_precs:
                        k_trans = _key(trans_precs)
                        if k_trans not in seen_keys:
                            seen_keys.add(k_trans)
                            candidate_sets.append({
                                "precursors": trans_precs,
                                "source": f"MECHANISM_TRANSFER_{mech.source_material.replace('(cr)','').strip()}",
                                "synthesis_method_family": mech.synthesis_method,
                                "intended_product_form": pform_val or mech.product_form,
                                "transferred_mechanism": mech,
                                "transfer_evaluation": eval_res,
                                "notes": f"Transferred mechanism from {mech.source_material} ({mech.source_citation}): {eval_res.justification}",
                                "literature_doi": mech.source_doi,
                                "citation": mech.source_citation,
                            })
            except Exception as e:
                log.warning("Mechanism transfer candidate generation exception: %s", e)

            # SOURCE 1.9: Large-Scale Literature Analogue Precedents (Anti-Leakage Enforced)
            try:
                from synthesis_planner.models.retrieval.precedent_retrieval import default_precedent_retriever
                prec_ret = default_precedent_retriever()
                analogue_recipes = prec_ret.retrieve_precedents(
                    target,
                    limit=5,
                    exclude_exact_target=True,
                    excluded_dois=excl_dois,
                )
                p_t_parsed, _ = try_parse(target.replace("(cr)", "").replace("(s)", "").strip())
                t_els = set(p_t_parsed.elements) if p_t_parsed else set()
                t_non_o = t_els - {"O"}

                for an in analogue_recipes:
                    filtered_precs = []
                    covered_els = set()
                    for p_str in an.precursors:
                        p_parsed, _ = try_parse(p_str.replace("(cr)", "").replace("(s)", "").strip())
                        if p_parsed:
                            p_reactive = set(p_parsed.elements) - {"C", "H", "N", "O"}
                            # Keep precursor if its reactive elements are part of target
                            if p_reactive and p_reactive.issubset(t_els):
                                filtered_precs.append(p_str)
                                covered_els.update(p_parsed.elements)
                    # Check if filtered analogue precursors supply all required non-O target elements
                    if filtered_precs and t_non_o.issubset(covered_els):
                        k_an = _key(filtered_precs)
                        if k_an not in seen_keys:
                            seen_keys.add(k_an)
                            candidate_sets.append({
                                "precursors": filtered_precs,
                                "source": f"KNOWLEDGE_ANALOGUE_{an.target}",
                                "synthesis_method_family": contract.synthesis_method.value,
                                "intended_product_form": contract.target.product_form.value,
                                "notes": f"Adapted from chemical analogue {an.target} (DOI: {an.doi}, T={an.max_heating_T_C} °C)",
                                "literature_doi": an.doi,
                                "analogue_T_C": an.max_heating_T_C,
                                "analogue_target": an.target,
                                "analogue_atmosphere": an.atmosphere,
                            })
            except Exception as e:
                log.warning("Literature analogue precedent retrieval exception: %s", e)

        # -------------------------------------------------------------
        # SOURCE 2: Pretrained Precursor Predictor (Recipe Transformer or Baseline)
        # -------------------------------------------------------------
        try:
            mlp_model = self.resources.precursor_model
            # Predict top candidate sets
            pred = mlp_model.predict(target, k=k_candidates)
            is_tf = "transformer" in getattr(pred, "model_id", "")
            for cand in pred.candidates:
                precs = list(cand.precursors)
                k_prec = _key(precs)
                if k_prec not in seen_keys:
                    seen_keys.add(k_prec)
                    candidate_sets.append({
                        "precursors": precs,
                        "source": "RECIPE_TRANSFORMER" if is_tf else "PRECURSOR_MLP",
                        "model_score": float(cand.score),
                        "notes": "Sequence-to-sequence recipe transformer candidate ranking" if is_tf else "Pretrained element-wise neural precursor ranking",
                    })
        except Exception as e:
            log.warning("Precursor candidate generation unavailable: %s", e)

        # -------------------------------------------------------------
        # SOURCE 3: Context-Grounded Chemical Reasoning Alternatives
        # -------------------------------------------------------------
        reasoned_candidates = self._generate_reasoned_alternatives(contract)
        for r_cand in reasoned_candidates:
            k_cand = _key(r_cand["precursors"])
            if k_cand not in seen_keys:
                seen_keys.add(k_cand)
                candidate_sets.append(r_cand)

        # -------------------------------------------------------------
        # Build Reaction Graph for every Candidate Set
        # -------------------------------------------------------------
        for cand in candidate_sets:
            precs = cand["precursors"]
            source = cand["source"]
            self._expand_candidate_in_graph(graph, contract, precs, source)

        return graph, candidate_sets

    def _synthesize_transferred_precursors(
        self,
        target: str,
        mech: Any,
    ) -> List[str]:
        """Project precursor chemistry from an analogous material system onto the target formula from first principles."""
        target_clean = target.replace("(cr)", "").replace("(s)", "").strip()
        parsed, _ = try_parse(target_clean)
        if not parsed:
            return []

        target_elements = set(parsed.elements)
        source_mat = getattr(mech, "source_material", "")
        p_source, _ = try_parse(source_mat.replace("(cr)", "").replace("(s)", "").strip())
        source_elements = set(p_source.elements) if p_source else set()
        source_precursors = getattr(mech, "precursors", [])
        mech_classes = [c.lower() for c in getattr(mech, "precursor_classes", [])]
        mech_classes_str = " ".join(mech_classes)

        anions = {"O", "S", "Se", "Te", "N", "P", "F", "Cl", "Br", "I"}
        target_metals = [el for el in parsed.elements if el not in anions]
        target_anions = [el for el in parsed.elements if el in anions]

        # Check precursor family cues from source mechanism
        uses_carbonate = (
            any("carbonate" in c for c in mech_classes)
            or any("CO3" in p for p in source_precursors)
            or "carbonate" in mech_classes_str
        )
        uses_binary_sulfide = (
            any("binary" in c or "sulfide" in c for c in mech_classes)
            or any(p.endswith("S") or p.endswith("S2") or p.endswith("S3") for p in source_precursors)
        )
        uses_elemental = (
            any("elemental" in c for c in mech_classes)
            or any(len(p) <= 2 and p in source_elements for p in source_precursors)
        )

        if uses_elemental:
            return list(parsed.elements)

        ox_map = get_formal_oxidation_states(target_clean)
        precursors = []
        for m in target_metals:
            ox = ox_map.get(m, 2.0)
            if target_anions and target_anions[0] in ("S", "Se", "Te"):
                x = target_anions[0]
                precursors.append(make_formula(m, ox, x, -2))
            elif "O" in target_anions:
                el_m = Element(m)
                if uses_carbonate and (el_m.is_alkali or el_m.is_alkaline):
                    precursors.append(make_formula(m, ox, "CO3", -2))
                else:
                    precursors.append(make_formula(m, ox, "O", -2))

        # Deduplicate while preserving order
        seen = set()
        res = []
        for p in precursors:
            if p not in seen:
                seen.add(p)
                res.append(p)
        return res

    def _generate_reasoned_alternatives(
        self,
        contract: ScientificSynthesisContract,
    ) -> List[Dict[str, Any]]:
        """Synthesize chemically grounded routes based on valence, multivalent equilibria, and objective."""
        alternatives = []
        target = contract.target.formula.replace("(cr)", "").replace("(s)", "").strip()
        parsed, _ = try_parse(target)
        if not parsed:
            return alternatives

        elements = parsed.elements
        anions = {"O", "S", "Se", "Te", "N", "P", "F", "Cl", "Br", "I"}
        metals = [el for el in elements if el not in anions]
        is_oxide = "O" in elements and len(elements) > 1
        is_chalcogenide = any(e in elements for e in ("S", "Se", "Te"))

        # -----------------------------------------------------------------
        # Case 1: Oxides
        # -----------------------------------------------------------------
        if is_oxide:
            # A. Multivalent transition metal single-cation oxides (synproportionation / decomposition)
            if len(metals) == 1:
                syn = solve_synproportionation(target)
                if syn:
                    alternatives.append(syn)

                m = metals[0]
                el_m = Element(m)
                if el_m.is_transition_metal:
                    comp_val = parsed.composition.as_dict()
                    ox_m = (comp_val.get("O", 1.0) / comp_val.get(m, 1.0)) * 2.0
                    if ox_m > 2.0:
                        alternatives.append({
                            "precursors": [f"{m}(OH)2"],
                            "source": "CHEMICAL_REASONING_OXIDATIVE_DECOMPOSITION",
                            "notes": f"Thermal oxidative decomposition in air: hydroxide outgasses H2O and oxidizes to {target}",
                        })
                        alternatives.append({
                            "precursors": [f"{m}CO3"],
                            "source": "CHEMICAL_REASONING_CARBONATE",
                            "notes": f"Thermal decomposition of {m} carbonate in air: outgasses CO2 and oxidizes to {target}",
                        })
                        alternatives.append({
                            "precursors": [make_formula(m, 2.0, "O", -2)],
                            "source": "CHEMICAL_REASONING_PURE_OXIDE",
                            "notes": f"Controlled oxidation of {m}(II) monoxide under flowing air/oxygen to {target}",
                        })

            # B. Phosphates (LiFePO4, etc.)
            if "P" in elements and len(metals) >= 1:
                ox_map = get_formal_oxidation_states(target)
                cat_precs = []
                for m in metals:
                    el_m = Element(m)
                    ox_m = ox_map.get(m, 2.0)
                    if el_m.is_alkali:
                        cat_precs.append(f"{m}2CO3")
                    elif el_m.is_alkaline:
                        cat_precs.append(f"{m}CO3")
                    elif el_m.is_transition_metal and ox_m <= 2.0:
                        cat_precs.append(f"{m}C2O4")  # in-situ reducing oxalate
                    else:
                        cat_precs.append(make_formula(m, ox_m, "O", -2))
                cat_precs.append("NH4H2PO4")
                alternatives.append({
                    "precursors": cat_precs,
                    "source": "CHEMICAL_REASONING_PHOSPHATE_DECOMPOSITION",
                    "notes": "Solid-state phosphate route with ammonium phosphate; evolves outgassed volatiles (NH3, H2O, CO2) during calcination",
                })

            # C. Multi-cation oxides: Carbonate vs Pure Oxide vs Nitrate
            alkalis = [m for m in metals if Element(m).is_alkali]
            alkaline_earths = [m for m in metals if Element(m).is_alkaline]
            other_metals = [m for m in metals if not (Element(m).is_alkali or Element(m).is_alkaline)]

            if (alkalis or alkaline_earths) and other_metals and "P" not in elements:
                ox_map = get_formal_oxidation_states(target)

                # 1. Carbonate route
                carb_precs = []
                for a in alkalis:
                    carb_precs.append(f"{a}2CO3")
                for ae in alkaline_earths:
                    carb_precs.append(f"{ae}CO3")
                for om in other_metals:
                    ox_om = ox_map.get(om, 2.0)
                    el_om = Element(om)
                    if el_om.is_transition_metal and el_om.group in (9, 10) and ox_om > 3.0:
                        carb_precs.append(f"{om}3O4")
                    else:
                        carb_precs.append(make_formula(om, ox_om, "O", -2))

                is_high_ox_tm = any(
                    ox_map.get(m, 0) > 3.5 for m in metals if Element(m).is_transition_metal and Element(m).group >= 9
                )
                has_group5_refractory = any(Element(om).group == 5 for om in other_metals)

                if carb_precs:
                    if is_high_ox_tm:
                        alternatives.append({
                            "precursors": carb_precs,
                            "source": "CHEMICAL_REASONING_OXIDATIVE_DECOMPOSITION",
                            "synthesis_method_family": "conventional_solid_state",
                            "intended_product_form": "powder",
                            "notes": f"High-temperature oxidative synthesis: {' + '.join(carb_precs)} + O2 -> {target}; requires flowing pure oxygen to stabilize high formal oxidation state.",
                        })
                        if alkaline_earths and other_metals:
                            alternatives.append({
                                "precursors": [f"{alkaline_earths[0]}O2", make_formula(other_metals[0], 2.0, "O", -2)],
                                "source": "CHEMICAL_REASONING_PEROXIDE",
                                "synthesis_method_family": "conventional_solid_state",
                                "intended_product_form": "powder",
                                "notes": f"Peroxide-assisted solid-state oxidation: {alkaline_earths[0]}O2 + {other_metals[0]}O -> {target} under protective oxygen.",
                            })
                    elif alkalis and has_group5_refractory:
                        alternatives.append({
                            "precursors": carb_precs,
                            "source": "CHEMICAL_REASONING_CARBONATE",
                            "synthesis_method_family": "conventional_solid_state",
                            "intended_product_form": "powder",
                            "notes": f"Solid-state carbonate-oxide reactive sintering to {target}; requires closed crucible with sacrificial powder bed to prevent alkali volatilization loss above 950 °C",
                        })
                    else:
                        alternatives.append({
                            "precursors": carb_precs,
                            "source": "CHEMICAL_REASONING_CARBONATE",
                            "notes": "Standard solid-state ceramic carbonate route; evolves CO2 during loose-powder calcination",
                        })

                # 2. Pure Oxide route (avoids CO2 outgassing)
                pure_precs = []
                for a in alkalis:
                    pure_precs.append(f"{a}2O")
                for ae in alkaline_earths:
                    pure_precs.append(f"{ae}O")
                for om in other_metals:
                    pure_precs.append(make_formula(om, ox_map.get(om, 2.0), "O", -2))

                if pure_precs and not is_high_ox_tm:
                    alternatives.append({
                        "precursors": pure_precs,
                        "source": "CHEMICAL_REASONING_PURE_OXIDE",
                        "notes": "Pure oxide direct combination: avoids gas evolution and enables direct pellet sintering",
                    })

                # 3. Nitrate flux route for alkali niobates / tantalates / vanadates
                if alkalis and has_group5_refractory:
                    nit_precs = []
                    for a in alkalis:
                        nit_precs.append(f"{a}NO3")
                    for om in other_metals:
                        nit_precs.append(make_formula(om, ox_map.get(om, 2.0), "O", -2))
                    alternatives.append({
                        "precursors": nit_precs,
                        "source": "CHEMICAL_REASONING_NITRATE",
                        "synthesis_method_family": "flux_growth",
                        "intended_product_form": "powder",
                        "notes": f"Molten-flux / reactive nitrate route to {target}; lowers reaction onset temperature via transient liquid phase",
                    })

            # D. Refractory silicates / zirconates
            has_group14_refractory = any(Element(m).group == 14 and Element(m).row >= 3 for m in metals)
            if has_group14_refractory and len(metals) >= 2 and not alkalis and not alkaline_earths:
                ox_map = get_formal_oxidation_states(target)
                ref_precs = [make_formula(m, ox_map.get(m, 4.0), "O", -2) for m in metals]
                if len(ref_precs) == len(metals):
                    alternatives.append({
                        "precursors": ref_precs,
                        "source": "CHEMICAL_REASONING_REFRACTORY_OXIDE",
                        "notes": f"High-temperature ceramic reactive sintering: {' + '.join(ref_precs)} -> {target}; requires >= 1400 °C to overcome refractory diffusion barrier",
                    })

        # -----------------------------------------------------------------
        # Case 2: Chalcogenides (S, Se, Te)
        # -----------------------------------------------------------------
        elif is_chalcogenide:
            x = [e for e in elements if e in ("S", "Se", "Te")][0]
            ox_map = get_formal_oxidation_states(target)

            # 1. Binary chalcogenide route
            bin_precs = [make_formula(m, ox_map.get(m, 2.0), x, -2) for m in metals]
            if len(bin_precs) == len(metals):
                alternatives.append({
                    "precursors": bin_precs,
                    "source": "CHEMICAL_REASONING_BINARY_SULFIDES",
                    "synthesis_method_family": "conventional_solid_state",
                    "intended_product_form": "powder",
                    "notes": f"Bulk solid-state reaction of binary chalcogenides in evacuated quartz ampoule; eliminates high elemental {x} overpressure hazard.",
                })

            # 2. Elemental chalcogenide route
            elem_precs = metals + [x]
            has_g11 = any(Element(m).group == 11 for m in metals)
            has_g12 = any(Element(m).group == 12 for m in metals)
            has_g14 = any(Element(m).group == 14 for m in metals)

            if len(metals) >= 3 and has_g11 and has_g12 and has_g14:
                m11 = [m for m in metals if Element(m).group == 11][0]
                m12 = [m for m in metals if Element(m).group == 12][0]
                m14 = [m for m in metals if Element(m).group == 14][0]
                alternatives.append({
                    "precursors": [m11, f"{m12}{x}", f"{m14}{x}", x],
                    "source": "CHEMICAL_REASONING_ELEMENTAL_SULFIDE",
                    "synthesis_method_family": "conventional_solid_state",
                    "intended_product_form": "powder",
                    "notes": "Solid-state reaction in evacuated sealed quartz ampoule; produces bulk quaternary chalcogenide sputtering target.",
                })
            else:
                alternatives.append({
                    "precursors": elem_precs,
                    "source": "CHEMICAL_REASONING_ELEMENTAL_CHALCOGEN",
                    "synthesis_method_family": "conventional_solid_state",
                    "intended_product_form": "powder",
                    "notes": f"Direct elemental reaction in sealed heavy-wall quartz tube with low-temperature pre-soak at 400 °C.",
                })

            # 3. Thin-film sol-gel / solution route
            if len(metals) >= 2:
                sol_precs = []
                for m in metals:
                    grp = Element(m).group
                    ox_m = int(round(ox_map.get(m, 2.0)))
                    if grp == 11:
                        sol_precs.append(f"{m}(CH3COO)2" if has_g12 else f"{m}Cl2")
                    elif grp == 12:
                        sol_precs.append(f"{m}(CH3COO)2")
                    elif grp == 13:
                        sol_precs.append(f"{m}Cl{ox_m}")
                    elif grp == 14:
                        sol_precs.append(f"{m}Cl2")
                    else:
                        sol_precs.append(f"{m}Cl{ox_m}")
                if sol_precs:
                    sol_precs.append("SC(NH2)2")
                    notes = (
                        "Chemical spray pyrolysis / sol-gel spin-coating for direct photovoltaic thin-film absorber on substrate; eliminates sealed ampoule overpressure."
                        if len(metals) == 2
                        else "Sol-gel spin-coating of metal acetate/chloride inks followed by chalcogenization in tube furnace; forms dense solar cell absorber on substrate."
                    )
                    alternatives.append({
                        "precursors": sol_precs,
                        "source": "CHEMICAL_REASONING_SOL_GEL_THIN_FILM",
                        "synthesis_method_family": "thin_film_deposition",
                        "intended_product_form": "thin_film",
                        "notes": notes,
                    })

        # -----------------------------------------------------------------
        # Case 3: Non-Oxide Refractories (Silicides, Intermetallics)
        # -----------------------------------------------------------------
        elif not is_oxide and not is_chalcogenide:
            if "Si" in elements and len(metals) >= 1:
                non_si_metals = [m for m in metals if m != "Si"]
                alternatives.append({
                    "precursors": non_si_metals + ["Si"],
                    "source": "CHEMICAL_REASONING_ELEMENTAL_SILICIDE",
                    "notes": f"Direct reactive combination of elemental {', '.join(non_si_metals)} and Si under high vacuum or gettered UHP argon",
                })

        return alternatives

    def _expand_candidate_in_graph(
        self,
        graph: ReactionPathwayGraph,
        contract: ScientificSynthesisContract,
        precursors: List[str],
        source: str,
    ):
        """Analyze decomposition, balance reactions, and populate graph edges."""
        target = contract.target.formula
        atm = contract.environment.atmosphere
        cont = contract.environment.containment
        objective = contract.target.synthesis_objective

        # Add precursor nodes
        for p in precursors:
            graph.add_species(p, phase="condensed_solid", role="precursor")

        # Evaluate precursor decomposition
        dec_info = self.reasoning.evaluate_precursor_decomposition(precursors, atm, cont, objective)
        is_transferred = source.startswith("MECHANISM_TRANSFER")
        is_established = (not is_transferred) and (source.startswith("LITERATURE") or source == "USER_INVENTORY")
        eff_evidence_status = (
            ReactionEvidenceStatus.TRANSFERRED_MECHANISM_HYPOTHESIS.value
            if is_transferred
            else (
                ReactionEvidenceStatus.EXPERIMENTALLY_OBSERVED.value
                if is_established
                else ReactionEvidenceStatus.CHEMICALLY_HYPOTHESIZED.value
            )
        )

        if dec_info["has_decomposing_precursors"] and dec_info["requires_calcination_stage"]:
            # Two-stage reaction path:
            # Stage 1: Calcination / Decarbonation
            # Stage 2: Sintering / Perovskite Formation
            solid_intermediates = []
            for p in precursors:
                clean_p = p.replace("(cr)", "").replace("(s)", "").strip()
                prod = getattr(self.reasoning, "get_decomposition_product", lambda x: None)(clean_p)
                if prod:
                    solid_intermediates.append(prod)
                elif hasattr(self.reasoning, "decompositions") and clean_p in self.reasoning.decompositions:
                    solid_intermediates.append(self.reasoning.decompositions[clean_p].solid_product)
                else:
                    solid_intermediates.append(clean_p)

            # Stage 1 edge
            calc_eq = f"{' + '.join(precursors)} -> {' + '.join(solid_intermediates)} + {' + '.join(dec_info['gases_evolved'])}"
            graph.add_transformation(
                reactants=precursors,
                products=solid_intermediates + dec_info["gases_evolved"],
                balanced_equation=calc_eq,
                reaction_type="calcination_decarbonation",
                stage_name="calcination",
                temperature_C=dec_info.get("recommended_calcination_temperature_C", 950.0),
                gases_evolved=dec_info["gases_evolved"],
                evidence_source=source,
                is_experimentally_established=is_established,
                evidence_status=eff_evidence_status,
                notes="Loose-powder outgassing stage to eliminate trapped gas bubbles before pellet compaction",
            )

            # Stage 2 edge
            bal2 = balance_with_optional(solid_intermediates, target, atmosphere_kind=atm.value, containment_kind=cont.value)
            sint_eq = str(bal2) if bal2 else f"{' + '.join(solid_intermediates)} -> {target}"

            # Physical sintering temperature estimation:
            bottleneck = get_refractory_bottleneck(solid_intermediates if solid_intermediates else precursors)
            refractory_spec, refractory_mp_K = bottleneck if bottleneck is not None else (None, 0.0)
            p_tgt_calc, _ = try_parse(target)
            has_alkaline_earth = any(Element(e).is_alkaline for e in p_tgt_calc.elements) if p_tgt_calc else False
            if refractory_mp_K >= 2100.0 and has_alkaline_earth:
                sinter_temp_C = 1350.0
            elif refractory_mp_K > 0:
                sinter_temp_C = max(950.0, round(refractory_mp_K * 0.55 - 273.15, -1))
            else:
                sinter_temp_C = 1100.0

            graph.add_transformation(
                reactants=solid_intermediates,
                products=[target],
                balanced_equation=sint_eq,
                reaction_type="sintering_reaction",
                stage_name="sintering",
                temperature_C=sinter_temp_C,
                evidence_source=source,
                is_experimentally_established=is_established,
                evidence_status=eff_evidence_status,
                notes="High-temperature ceramic sintering to achieve target phase purity and density",
            )
        else:
            # Single-stage direct reaction path
            bal = balance_with_optional(precursors, target, atmosphere_kind=atm.value, containment_kind=cont.value)
            eq = str(bal) if bal else f"{' + '.join(precursors)} -> {target}"
            graph.add_transformation(
                reactants=precursors,
                products=[target],
                balanced_equation=eq,
                reaction_type="direct_combination",
                stage_name="synthesis_reaction",
                temperature_C=800.0,
                evidence_source=source,
                is_experimentally_established=is_established,
                evidence_status=eff_evidence_status,
                notes="Direct single-stage solid-state synthesis",
            )

        # Dynamic intermediate phase formation & competing sinks in reaction network
        target_clean = target.replace("(cr)", "").replace("(s)", "").strip()
        precs_clean = [p.replace("(cr)", "").replace("(s)", "").strip() for p in precursors]
        self._expand_dynamic_intermediates_and_sinks(graph, target_clean, precs_clean, source, atm, cont)

    def _expand_dynamic_intermediates_and_sinks(
        self,
        graph: ReactionPathwayGraph,
        target_clean: str,
        precs_clean: List[str],
        source: str,
        atm: Any,
        cont: Any,
    ):
        """Identify intermediate phase formation and competing sinks from crystal-chemistry and thermodynamics."""
        p_target, _ = try_parse(target_clean)
        if not p_target:
            return

        elements = set(p_target.elements)
        anions = {"O", "S", "Se", "Te", "N", "P", "F", "Cl", "Br", "I"}
        metals = [el for el in p_target.elements if el not in anions]
        is_oxide = "O" in elements
        is_chalcogenide = any(e in elements for e in ("S", "Se", "Te"))

        is_transferred = source.startswith("MECHANISM_TRANSFER")
        is_established = (not is_transferred) and (source.startswith("LITERATURE") or source == "USER_INVENTORY")
        eff_status = (
            ReactionEvidenceStatus.TRANSFERRED_MECHANISM_HYPOTHESIS.value
            if is_transferred
            else (
                ReactionEvidenceStatus.EXPERIMENTALLY_OBSERVED.value
                if is_established
                else ReactionEvidenceStatus.CHEMICALLY_HYPOTHESIZED.value
            )
        )

        alkaline_earths = [m for m in metals if Element(m).is_alkaline]
        alkalis = [m for m in metals if Element(m).is_alkali]
        volatile_b = [m for m in metals if Element(m).group in (6, 7) and Element(m).is_transition_metal]
        refractory_b = [m for m in metals if Element(m).group == 5]

        # 1. Double Perovskite molybdates / tungstates / rhenates (e.g. Sr2FeMoO6, Ba2FeMoO6)
        if is_oxide and alkaline_earths and volatile_b:
            ae = alkaline_earths[0]
            vb = volatile_b[0]
            tm = [m for m in metals if not Element(m).is_alkaline and Element(m).group not in (6, 7)]
            tm_el = tm[0] if tm else metals[0]
            inter = f"{ae}{vb}O4"
            sink_comp = "Fe3O4" if (Element(tm_el).is_transition_metal and Element(tm_el).group == 8) else f"{tm_el}O"
            graph.add_species(inter, phase="condensed_solid", role="intermediate")
            graph.add_species(sink_comp, phase="condensed_solid", role="competing_phase")
            graph.add_transformation(
                reactants=[f"{ae}CO3", f"{vb}O3"],
                products=[inter, "CO2"],
                balanced_equation=f"{ae}CO3 + {vb}O3 -> {inter} + CO2",
                reaction_type="transferred_intermediate_formation" if is_transferred else "intermediate_phase_formation",
                stage_name="calcination",
                temperature_C=800.0,
                gases_evolved=["CO2"],
                competing_phases=[inter],
                evidence_source=source,
                is_experimentally_established=is_established,
                evidence_status=eff_status,
                notes=f"Formation of stable {inter} precursor intermediate to immobilize volatile {vb}O3 before high-temperature reduction.",
            )
            graph.add_transformation(
                reactants=[inter, f"{ae}CO3", f"{tm_el}2O3"],
                products=[target_clean, "CO2"],
                balanced_equation=f"2 {inter} + 2 {ae}CO3 + 2 {tm_el}2O3 -> 2 {target_clean} + 2 CO2 + O2",
                reaction_type="double_perovskite_reduction_synthesis",
                stage_name="sintering",
                temperature_C=1150.0,
                gases_evolved=["CO2"],
                competing_phases=[inter, sink_comp],
                evidence_source=source,
                is_experimentally_established=is_established,
                evidence_status=eff_status,
                notes=f"Controlled reduction sintering to stabilize target ordered double perovskite {target_clean}.",
            )
            return

        # 2. Alkali niobates / tantalates / vanadates (e.g. NaNbO3, KNbO3, K0.5Na0.5NbO3)
        if is_oxide and alkalis and refractory_b:
            ref = refractory_b[0]
            if len(alkalis) == 1:
                alk = alkalis[0]
                inter1 = f"{alk}3{ref}O4"
                inter2 = f"{alk}{ref}3O8"
                graph.add_species(inter1, phase="condensed_solid", role="intermediate")
                graph.add_species(inter2, phase="condensed_solid", role="intermediate")
                graph.add_transformation(
                    reactants=[f"{alk}2CO3", f"{ref}2O5"],
                    products=[inter1, "CO2"],
                    balanced_equation=f"3 {alk}2CO3 + {ref}2O5 -> 2 {inter1} + 3 CO2",
                    reaction_type="intermediate_phase_formation",
                    stage_name="calcination",
                    temperature_C=750.0,
                    gases_evolved=["CO2"],
                    competing_phases=[inter1],
                    evidence_source=source,
                    is_experimentally_established=is_established,
                    evidence_status=eff_status,
                    notes=f"Alkali-rich {inter1} intermediate phase forming at initial contact points",
                )
                graph.add_transformation(
                    reactants=[f"{alk}2CO3", f"{ref}2O5"],
                    products=[inter2, "CO2"],
                    balanced_equation=f"{alk}2CO3 + 3 {ref}2O5 -> 2 {inter2} + CO2",
                    reaction_type="intermediate_phase_formation",
                    stage_name="calcination",
                    temperature_C=750.0,
                    gases_evolved=["CO2"],
                    competing_phases=[inter2],
                    evidence_source=source,
                    is_experimentally_established=is_established,
                    evidence_status=eff_status,
                    notes=f"Refractory-rich {inter2} intermediate phase forming under local stoichiometry imbalance",
                )
                graph.add_transformation(
                    reactants=[inter1, inter2],
                    products=[target_clean],
                    balanced_equation=f"{inter1} + {inter2} -> 4 {target_clean}",
                    reaction_type="intermediate_coreaction",
                    stage_name="sintering",
                    temperature_C=950.0,
                    evidence_source=source,
                    is_experimentally_established=is_established,
                    evidence_status=eff_status,
                    notes=f"Coreaction of intermediate phases to phase-pure {target_clean}",
                )
            else:
                # Solid solution (e.g. K0.5Na0.5NbO3)
                sec_sink = f"({','.join(sorted(alkalis))})2{ref}4O11"
                graph.add_species(sec_sink, phase="condensed_solid", role="competing_phase")
                graph.add_transformation(
                    reactants=[f"{a}2CO3" for a in alkalis] + [f"{ref}2O5"],
                    products=[sec_sink, "CO2"],
                    balanced_equation=f"{' + '.join([f'0.5 {a}2CO3' for a in alkalis])} + 2 {ref}2O5 -> {sec_sink} + CO2",
                    reaction_type="alkali_deficient_secondary_phase",
                    stage_name="sintering",
                    temperature_C=1050.0,
                    gases_evolved=["CO2"],
                    competing_phases=[sec_sink],
                    evidence_source=source,
                    is_experimentally_established=is_established,
                    evidence_status=eff_status,
                    notes=f"Alkali loss produces non-ferroelectric {sec_sink} secondary phase without sacrificial bed",
                )
            return

        # 3. High-valent transition metal oxides (e.g. formal TM valence >= 4 in late transition metals)
        ox_map_target = get_formal_oxidation_states(target_clean)
        is_high_valent_tm = is_oxide and any(
            ox_map_target.get(m, 0.0) >= 4.0 for m in metals if Element(m).is_transition_metal and Element(m).group >= 8
        )
        if is_high_valent_tm and alkaline_earths:
            ae = alkaline_earths[0]
            tm_h = [m for m in metals if Element(m).is_transition_metal and Element(m).group >= 8 and ox_map_target.get(m, 0.0) >= 4.0][0]
            inter_perov = f"{ae}{tm_h}O3"
            sink_mono = f"{tm_h}O"
            graph.add_species(inter_perov, phase="condensed_solid", role="intermediate")
            graph.add_species(sink_mono, phase="condensed_solid", role="competing_phase")
            graph.add_transformation(
                reactants=[f"{ae}CO3", f"{tm_h}3O4"],
                products=[inter_perov, "CO2"],
                balanced_equation=f"3 {ae}CO3 + {tm_h}3O4 + 0.5 O2 -> 3 {inter_perov} + 3 CO2",
                reaction_type="intermediate_phase_formation",
                stage_name="calcination",
                temperature_C=850.0,
                gases_evolved=["CO2"],
                competing_phases=[inter_perov],
                evidence_source="LITERATURE_RETRIEVAL" if is_established else source,
                is_experimentally_established=is_established,
                evidence_status=eff_status,
                notes=f"Transient hexagonal {inter_perov} perovskite intermediate before high-temperature conversion to orthoperovskite.",
            )
            graph.add_transformation(
                reactants=[inter_perov, f"{ae}CO3"],
                products=[target_clean, "CO2"],
                balanced_equation=f"{inter_perov} + {ae}CO3 -> {target_clean} + CO2",
                reaction_type="orthocobaltate_conversion",
                stage_name="synthesis_reaction",
                temperature_C=1050.0,
                gases_evolved=["CO2"],
                evidence_source="LITERATURE_RETRIEVAL" if is_established else source,
                is_experimentally_established=is_established,
                evidence_status=eff_status,
                notes=f"Conversion to stoichiometric tetrahedral {tm_h}(IV) {target_clean} under pure O2 atmosphere.",
            )
            return

        # 4. Standard perovskites (e.g. BaTiO3, SrTiO3, CaTiO3, BaZrO3)
        if is_oxide and alkaline_earths and len(metals) == 2 and not volatile_b:
            ae = alkaline_earths[0]
            b_met = [m for m in metals if m != ae][0]
            inter = f"{ae}2{b_met}O4"
            graph.add_species(inter, phase="condensed_solid", role="intermediate")
            t_form = 800.0 if Element(ae).row <= 5 else 850.0
            t_conv = 1250.0 if Element(ae).row <= 5 else 1350.0
            graph.add_transformation(
                reactants=[f"{ae}CO3", f"{b_met}O2"],
                products=[inter, "CO2"],
                balanced_equation=f"2 {ae}CO3 + {b_met}O2 -> {inter} + 2 CO2",
                reaction_type="interfacial_intermediate_formation",
                stage_name="calcination",
                temperature_C=t_form,
                gases_evolved=["CO2"],
                competing_phases=[inter],
                evidence_source=source,
                is_experimentally_established=is_established,
                evidence_status=eff_status,
                notes=f"Transient {inter} intermediate at precursor contact necks before complete perovskite formation",
            )
            graph.add_transformation(
                reactants=[inter, f"{b_met}O2"],
                products=[target_clean],
                balanced_equation=f"{inter} + {b_met}O2 -> 2 {target_clean}",
                reaction_type="perovskite_conversion",
                stage_name="sintering",
                temperature_C=t_conv,
                evidence_source=source,
                is_experimentally_established=is_established,
                evidence_status=eff_status,
                notes=f"Intermediate coreaction to stoichiometric perovskite {target_clean}",
            )
            return

        # 5. Chalcopyrites (Group 11 + Group 13 chalcogenides)
        if is_chalcogenide and len(metals) == 2:
            x = [e for e in elements if e in ("S", "Se", "Te")][0]
            g11 = [m for m in metals if Element(m).group == 11]
            g13 = [m for m in metals if Element(m).group == 13]
            m1, m2 = (g11[0], g13[0]) if (g11 and g13) else (metals[0], metals[1])
            spinel = f"{m1}{m2}5{x}8"
            bin1 = f"{m1}2{x}"
            bin2 = f"{m2}2{x}3"
            has_heavy_m2 = Element(m2).row >= 5
            comp_sink = f"{m1}2{x}" if has_heavy_m2 else f"{m1}9{x}5"
            graph.add_species(spinel, phase="condensed_solid", role="intermediate")
            graph.add_species(comp_sink, phase="condensed_solid", role="competing_phase")
            if has_heavy_m2:
                graph.add_species(f"{m1}{x}", phase="condensed_solid", role="competing_phase")
                graph.add_species(bin2, phase="condensed_solid", role="intermediate")
            t_pre = 400.0 if has_heavy_m2 else 650.0
            t_conv = 850.0 if has_heavy_m2 else 900.0
            graph.add_transformation(
                reactants=[bin1, bin2],
                products=[spinel] + ([f"{m1}{x}"] if has_heavy_m2 else []),
                balanced_equation=f"{bin1} + 5 {bin2} -> 2 {spinel}" if has_heavy_m2 else f"0.5 {bin1} + 2.5 {bin2} -> {spinel}",
                reaction_type="transferred_intermediate_formation" if is_transferred else "intermediate_phase_formation",
                stage_name="pre_reaction_soak" if has_heavy_m2 else "synthesis_reaction",
                temperature_C=t_pre,
                competing_phases=[spinel] + ([f"{m1}{x}"] if has_heavy_m2 else []),
                evidence_source="LITERATURE_RETRIEVAL" if (has_heavy_m2 and is_established) else source,
                is_experimentally_established=is_established,
                evidence_status=eff_status,
                notes=f"Spinel {spinel} intermediate observed during chalcopyrite formation",
            )
            graph.add_transformation(
                reactants=[spinel, bin1],
                products=[target_clean],
                balanced_equation=f"{spinel} + 2 {bin1} -> 5 {target_clean}",
                reaction_type="chalcopyrite_conversion",
                stage_name="synthesis_reaction",
                temperature_C=t_conv,
                evidence_source="THERMODYNAMICS_AND_LITERATURE" if (has_heavy_m2 and is_established) else source,
                is_experimentally_established=is_established,
                evidence_status=eff_status,
                notes=f"Spinel intermediate conversion into stoichiometric chalcopyrite {target_clean}",
            )
            return

        # 6. Kesterites (Group 11 + Group 12 + Group 14 chalcogenides)
        if is_chalcogenide and len(metals) >= 3:
            x = [e for e in elements if e in ("S", "Se", "Te")][0]
            g11 = [m for m in metals if Element(m).group == 11]
            g12 = [m for m in metals if Element(m).group == 12]
            g14 = [m for m in metals if Element(m).group == 14]
            m1 = g11[0] if g11 else metals[0]
            m2 = g12[0] if g12 else metals[1]
            m3 = g14[0] if g14 else metals[2]

            cts = f"{m1}2{m3}{x}3"
            graph.add_species(cts, phase="condensed_solid", role="intermediate")
            graph.add_species(f"{m2}{x}", phase="condensed_solid", role="competing_phase")
            graph.add_species(f"{m3}{x}2", phase="condensed_solid", role="competing_phase")
            graph.add_transformation(
                reactants=[f"{m1}2{x}", f"{m3}{x}2"],
                products=[cts],
                balanced_equation=f"{m1}2{x} + {m3}{x}2 -> {cts}",
                reaction_type="intermediate_phase_formation",
                stage_name="calcination",
                temperature_C=450.0,
                competing_phases=[cts],
                evidence_source="LITERATURE_RETRIEVAL" if is_established else source,
                is_experimentally_established=is_established,
                evidence_status=eff_status,
                notes=f"Ternary {cts} intermediate formed prior to quaternary kesterite incorporation.",
            )
            graph.add_transformation(
                reactants=[cts, f"{m2}{x}"],
                products=[target_clean],
                balanced_equation=f"{cts} + {m2}{x} -> {target_clean}",
                reaction_type="kesterite_formation",
                stage_name="synthesis_reaction",
                temperature_C=530.0 if "sol_gel" in source.lower() else 750.0,
                competing_phases=[f"{m2}{x}", cts],
                evidence_source="LITERATURE_RETRIEVAL" if is_established else source,
                is_experimentally_established=is_established,
                evidence_status=eff_status,
                notes=f"Coreaction of {cts} with {m2}{x} to complete kesterite phase; secondary {m2}{x} remains competing sink",
            )
            return

        # 7. Multivalent transition metal oxides
        if is_oxide and len(metals) == 1 and Element(metals[0]).is_transition_metal:
            m = metals[0]
            if len(Element(m).oxidation_states) > 1:
                sink = f"{m}O"
                graph.add_species(sink, phase="condensed_solid", role="competing_phase")
                graph.add_transformation(
                    reactants=[target_clean],
                    products=[sink, "O2"],
                    balanced_equation=f"{target_clean} -> 3 {sink} + 0.5 O2",
                    reaction_type="thermal_reduction",
                    temperature_C=1000.0,
                    gases_evolved=["O2"],
                    competing_phases=[sink],
                    evidence_source="THERMODYNAMIC_EQUILIBRIUM",
                    notes=f"Spontaneous endothermic reduction of {target_clean} to {sink} above thermal ceiling",
                )
                return

        # 8. Refractory silicates / zirconates
        has_si_group = any(Element(m).group == 14 and Element(m).row >= 3 for m in metals)
        if is_oxide and has_si_group and len(metals) == 2:
            si_met = [m for m in metals if Element(m).group == 14 and Element(m).row >= 3][0]
            om = [m for m in metals if m != si_met][0]
            graph.add_species(f"{om}O2", phase="condensed_solid", role="competing_phase")
            graph.add_species(f"{si_met}O2", phase="condensed_solid", role="competing_phase")
            graph.add_transformation(
                reactants=[f"{om}O2", f"{si_met}O2"],
                products=[target_clean],
                balanced_equation=f"{om}O2 + {si_met}O2 -> {target_clean}",
                reaction_type="refractory_reactive_sintering",
                temperature_C=1450.0,
                competing_phases=[f"{om}O2", f"{si_met}O2"],
                evidence_source="DIFFUSION_KINETICS",
                notes=f"Requires high temperature (>= 1450 °C) and fine milling to overcome refractory diffusion barrier between {om}O2 and {si_met}O2",
            )
            return
