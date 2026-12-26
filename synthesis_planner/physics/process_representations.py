"""Process-Specific Physical Representations Connecting Generative Models and Shared Physics.

Preserves:
  - Frozen Stage 1 (`ProcessProtocolPredictor`) & Stage 2 (`ProcessPrecursorSelector`) models.
  - Shared mathematical physics infrastructure (`solution_thermo`, `potentials`, `closed_system`,
    `transport`, `kinetics/verification`, `PhysicsReasoningEngine`, `chem.formula`).

Restores earlier-planner physical capabilities inside typed per-process representations:
  1. `BulkSolidStateRepresentation`:
     - Inviolable elemental-conservation gate + non-oxide (`C`/`N`) deficit recovery (`Ho(AlC)3`).
     - Precursor-decomposition-coupled `preliminary_calcination` stage (specificity restored).
     - Volatility & vapor-pressure containment (`sealed_ampoule` + `pre_reaction_soak` vs `open_flow`).
     - Atmosphere valence-redox checks (`PhysicsReasoningEngine` + `potentials.predominance`).
     - Kinetics (`verify_route_kinetics` D4 + Tammann `T/Tm`) and cooling/quench detection.
     - Calibrated thermodynamic + identity-avoidance scoring (`BaTiO3 -> BaTiO3` never beats `BaCO3+TiO2`).
  2. `PVDPlasmaRepresentation` (`pulsed_laser_deposition`, `sputter_deposition`, `physical_vapor_deposition_other`):
     - Target-to-film stoichiometry (compound/alloy targets valid), kinetic gas mean-free-path plume
       thermalization (`lambda / d_TS`), `potentials.predominance`, adatom `T_sub/Tm`, and substrate budget.
  3. `MBEEpitaxyRepresentation` (`molecular_beam_epitaxy`):
     - Effusion + oxidant beam balance, UHV chemical potentials (`potentials.predominance`), and substrate limits.
  4. `ALDChemisorptionRepresentation` (`atomic_layer_deposition`):
     - IUPAC-expanded organometallic stoichiometric balancing (`CH4`, `C2H6`, `HCl`, etc. byproducts),
       `ald_precursor_properties.json` temperature/pressure/GPC window alignment, and substrate ceiling.
"""

from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Iterable

from pymatgen.core import Composition, Element

from synthesis_planner.agents.state.scientific_input import (
    AtmosphereKind,
    ContainmentKind,
    TargetSpecification,
)
from synthesis_planner.chem.formula import COMMON_GASES, balance_with_optional, try_parse
from synthesis_planner.data.nomad_process_schema import NOMADMethodFamily
from synthesis_planner.knowledge.engine import PhysicsReasoningEngine
from synthesis_planner.models.process.process_precursor_selector import (
    _IUPAC_LIGANDS,
    _PLASMA_RE,
    canonicalize_process_precursor,
)
from synthesis_planner.models.process.process_predictor import ProcessPrediction
from synthesis_planner.paths import DATA_DIR
from synthesis_planner.physics.kinetics.melting_points import get_precursor_melting_point_K
from synthesis_planner.physics.kinetics.verification import verify_route_kinetics
from synthesis_planner.physics.operating_domain import (
    ANION_FRAMEWORK_ELEMENTS,
    METHOD_DOMAIN_SPEC,
    UNMAPPED_INDUSTRIAL_SUBSTRATES,
    classify_method_precursor_compatibility,
    classify_open_system_pvd_conservation,
    evaluate_clamped_growth_feasibility,
    evaluate_method_condition_domain,
    normalize_reaction_energy_basis,
    resolve_ald_temperature_window,
)
from synthesis_planner.physics.process_graph import (
    ProcessProtocolGraph,
    build_process_protocol_graph,
)
from synthesis_planner.physics.thermodynamics.potentials import GasPotentialSpec, predominance
from synthesis_planner.physics.thermodynamics.solution_thermo import (
    MTORR_TO_BAR,
    evaluate_process_physics,
    process_chamber_partial_pressures,
)

log = logging.getLogger(__name__)

_REASONING_ENGINE: PhysicsReasoningEngine | None = None

# Volatile organic / halide / proton cleavage gases emitted in self-limiting ALD surface reactions
ALD_BYPRODUCT_GASES: tuple[str, ...] = COMMON_GASES + (
    "CH4",
    "C2H6",
    "C3H8",
    "C4H10",
    "C5H6",
    "C6H6",
    "HN(CH3)2",
    "HN(C2H5)2",
    "HN(C3H7)2",
    "NH2(C4H9)",
    "CH3OH",
    "C2H5OH",
    "C3H7OH",
    "C4H9OH",
    "C5H8O2",
    "C11H20O2",
    "C5H2F6O2",
)

# Physical substrate thermal/reactivity ceiling database (derived from substrate materials properties)
_SUBSTRATE_LIMITS_C: dict[str, dict[str, Any]] = {
    "pmma": {"max_T_C": 120.0, "class": "polymer", "note": "Poly(methyl methacrylate) softens above ~105-120 C"},
    "polymer": {"max_T_C": 180.0, "class": "polymer", "note": "Polymeric foil substrate thermal degradation onset"},
    "pet": {"max_T_C": 150.0, "class": "polymer", "note": "PET thermal distortion threshold"},
    "polyimide": {"max_T_C": 350.0, "class": "polymer", "note": "Kapton/polyimide upper stable limit"},
    "glass": {"max_T_C": 550.0, "class": "amorphous_oxide", "note": "Soda-lime/borosilicate strain/softening onset (~550 C)"},
    "si": {"max_T_C": 900.0, "class": "semiconductor", "note": "Si thermal oxidation / silicide interdiffusion risk above ~900 C"},
    "silicon": {"max_T_C": 900.0, "class": "semiconductor", "note": "Si thermal oxidation / silicide interdiffusion risk above ~900 C"},
    "sio2/si": {"max_T_C": 1000.0, "class": "passivated_si", "note": "Thermal SiO2 barrier delays interdiffusion up to ~1000 C"},
    "srtio3": {"max_T_C": 1250.0, "class": "perovskite_single_crystal", "note": "Epitaxial perovskite oxide substrate stable up to ~1250 C"},
    "lsat": {"max_T_C": 1350.0, "class": "perovskite_single_crystal", "note": "LSAT epitaxial substrate stable up to ~1350 C"},
    "laalo3": {"max_T_C": 1350.0, "class": "perovskite_single_crystal", "note": "LaAlO3 epitaxial substrate stable up to ~1350 C"},
    "mgo": {"max_T_C": 1400.0, "class": "rocksalt_single_crystal", "note": "MgO single-crystal substrate stable up to ~1400 C"},
    "al2o3": {"max_T_C": 1450.0, "class": "sapphire_single_crystal", "note": "c-plane Al2O3 sapphire stable up to ~1450 C"},
    "sapphire": {"max_T_C": 1450.0, "class": "sapphire_single_crystal", "note": "c-plane Al2O3 sapphire stable up to ~1450 C"},
}


def _get_engine() -> PhysicsReasoningEngine:
    global _REASONING_ENGINE
    if _REASONING_ENGINE is None:
        _REASONING_ENGINE = PhysicsReasoningEngine()
    return _REASONING_ENGINE


@lru_cache(maxsize=1)
def _load_ald_property_records() -> list[dict[str, Any]]:
    p = DATA_DIR / "external" / "ald" / "ald_precursor_properties.json"
    if not p.exists():
        return []
    try:
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


def expand_precursor_formula(raw_precursor: str) -> str:
    """Canonicalize port labels and expand IUPAC ligand abbreviations into valid chemical formulas."""
    canon = canonicalize_process_precursor(raw_precursor) or raw_precursor
    s = _PLASMA_RE.sub("", canon).strip()
    expanded = s
    for abbr, formula in _IUPAC_LIGANDS:
        expanded = re.sub(
            rf"(?:^|(?<=[(\[\dA-Za-z])){re.escape(abbr)}(?=[)\]\dA-Z]|$)",
            f"({formula})",
            expanded,
        )
    expanded = expanded.replace("[", "(").replace("]", ")")
    return re.sub(r"\(\(([^()]+)\)\)", r"(\1)", expanded)


def _map_atm_enum(atmosphere_kind: str) -> AtmosphereKind:
    s = (atmosphere_kind or "").lower()
    if "air" in s:
        return AtmosphereKind.AIR
    if "oxygen" in s or "o2" in s or "o3" in s:
        return AtmosphereKind.OXYGEN
    if "nitrogen" in s or "n2" in s:
        return AtmosphereKind.INERT_NITROGEN
    if "inert" in s or "argon" in s or "ar" in s:
        return AtmosphereKind.INERT_ARGON
    if "reduc" in s or "h2" in s or "forming" in s:
        return AtmosphereKind.REDUCING_H2_AR
    if "vac" in s or "uhv" in s:
        return AtmosphereKind.VACUUM
    return AtmosphereKind.UNKNOWN


def evaluate_substrate_compatibility(
    substrate_material: str | None,
    T_C: float,
    method_family: str,
) -> dict[str, Any]:
    """Evaluate substrate thermal budget & chemical/epitaxial compatibility."""
    if not substrate_material or substrate_material.lower() in ("none", "unspecified", "null"):
        return {"specified": False, "compatible": True, "max_safe_T_C": None, "adjusted_T_C": T_C, "note": "No substrate constraint specified"}
    key = substrate_material.strip().lower()
    spec = None
    for k, val in _SUBSTRATE_LIMITS_C.items():
        if k == key or k in key:
            spec = val
            break
    if spec is None:
        is_unmapped_ind = any(u in key for u in UNMAPPED_INDUSTRIAL_SUBSTRATES)
        return {
            "specified": True,
            "substrate": substrate_material,
            "compatible": True,
            "verified_ceiling": False,
            "ceiling_status": "UNMAPPED_INDUSTRIAL_SUBSTRATE" if is_unmapped_ind else "UNMAPPED_CUSTOM_SUBSTRATE",
            "max_safe_T_C": None,
            "adjusted_T_C": T_C,
            "temperature_clamped": False,
            "note": (
                f"Industrial substrate '{substrate_material}' thermal ceiling is not tabulated in physical substrate limits; thermal budget unverified."
                if is_unmapped_ind
                else f"Custom substrate '{substrate_material}': no hard thermal ceiling tabulated"
            ),
        }
    max_t = float(spec["max_T_C"])
    exceeded = T_C > max_t
    # For thin films (PVD/ALD/MBE), cap effective substrate temperature to safe thermal ceiling
    adj_t = min(T_C, max_t - 25.0) if (exceeded and method_family != "bulk_solid_state") else T_C
    return {
        "specified": True,
        "substrate": substrate_material,
        "substrate_class": spec["class"],
        "max_safe_T_C": max_t,
        "compatible": not exceeded,
        "verified_ceiling": not exceeded,
        "ceiling_status": "EXCEEDS_MAPPED_CEILING" if exceeded else "MAPPED_WITHIN_CEILING",
        "adjusted_T_C": round(adj_t, 1),
        "temperature_clamped": adj_t < T_C,
        "note": spec["note"] + (f" (requested {T_C:.0f} C exceeds limit; lowered T_sub to {adj_t:.0f} C)" if exceeded and adj_t < T_C else ""),
    }


def _plume_mean_free_path_m(T_K: float, pressure_mtorr: float | None) -> dict[str, Any]:
    """Compute kinetic gas mean free path lambda = k_B*T / (sqrt(2)*pi*d^2*P) relative to d_TS = 0.05 m."""
    p_bar = (float(pressure_mtorr) * MTORR_TO_BAR) if (pressure_mtorr and pressure_mtorr > 0) else 5e-5
    p_pa = max(p_bar * 1e5, 1e-9)
    k_b = 1.380649e-23
    d_m = 3.5e-10  # O2 / Ar kinetic collision diameter
    lam_m = (k_b * T_K) / (math.sqrt(2.0) * math.pi * (d_m ** 2) * p_pa)
    d_ts = 0.05  # standard 5 cm target-substrate distance
    kn = lam_m / d_ts
    regime = "ballistic" if kn >= 1.0 else ("thermalized_plume" if kn >= 0.05 else "collisional_diffusive")
    return {
        "mean_free_path_cm": round(lam_m * 100.0, 3),
        "knudsen_lambda_over_dTS": round(kn, 4),
        "plume_regime": regime,
    }


@lru_cache(maxsize=4096)
def _predominance_single_cation(cation: str, t_round_k: float, log_po2_round: float) -> dict[str, Any] | None:
    try:
        spec = GasPotentialSpec({"O2": 10.0 ** log_po2_round})
        r = predominance(cation, t_round_k, spec, include_vapour=False)
        if r.status == "ok" and r.stable_phase:
            ph_oxi = {}
            try:
                c_ph = Composition(r.stable_phase)
                if c_ph.num_atoms <= 16:
                    g = c_ph.oxi_state_guesses(max_sites=-16)
                    ph_oxi = dict(g[0]) if g else {}
            except Exception:
                pass
            return {
                "stable_binary": r.stable_phase,
                "margin_kJ": round(r.margin_kJ_to_next, 2) if r.margin_kJ_to_next is not None else None,
                "stable_ox": ph_oxi.get(cation),
            }
    except Exception:
        return None
    return None


@lru_cache(maxsize=4096)
def _cached_kinetics_dict(target: str, precs_key: tuple[str, ...], t_c_round: float, dur_h_round: float) -> dict[str, Any]:
    return verify_route_kinetics(target, list(precs_key), t_c_round, duration_h=dur_h_round).to_dict()


_FIXED_OXIDATION_STATES: dict[str, float] = {
    "O": -2.0, "F": -1.0, "Cl": -1.0, "Br": -1.0, "I": -1.0,
    "S": -2.0, "Se": -2.0, "Te": -2.0, "N": -3.0,
    "Li": 1.0, "Na": 1.0, "K": 1.0, "Rb": 1.0, "Cs": 1.0, "Ag": 1.0, "H": 1.0,
    "Mg": 2.0, "Ca": 2.0, "Sr": 2.0, "Ba": 2.0, "Zn": 2.0, "Cd": 2.0, "Be": 2.0,
    "B": 3.0, "Al": 3.0, "Ga": 3.0, "In": 3.0, "Sc": 3.0, "Y": 3.0,
    "La": 3.0, "Ce": 3.0, "Pr": 3.0, "Nd": 3.0, "Sm": 3.0, "Gd": 3.0, "Dy": 3.0, "Ho": 3.0, "Er": 3.0, "Yb": 3.0, "Lu": 3.0,
    "Si": 4.0, "Zr": 4.0, "Hf": 4.0, "Th": 4.0,
    "Nb": 5.0, "Ta": 5.0, "P": 5.0,
}


def _resolve_nominal_oxidation_states(parsed_comp: Composition) -> tuple[dict[str, float], str]:
    """Resolve cation oxidation states cleanly for both integer and fractional solid solutions."""
    try:
        red_comp = parsed_comp.reduced_composition
        if red_comp.num_atoms <= 16:
            oxi = red_comp.oxi_state_guesses(max_sites=-16)
            if oxi:
                return {str(k): float(v) for k, v in oxi[0].items()}, "pymatgen_exact"
    except Exception:
        pass

    el_amt = parsed_comp.get_el_amt_dict()
    fixed_charge = 0.0
    var_cations: dict[str, float] = {}
    for el, amt in el_amt.items():
        if el in _FIXED_OXIDATION_STATES:
            fixed_charge += float(amt) * _FIXED_OXIDATION_STATES[el]
        else:
            var_cations[el] = float(amt)

    if not var_cations:
        if abs(fixed_charge) <= 1e-3:
            return {el: _FIXED_OXIDATION_STATES[el] for el in el_amt if el in _FIXED_OXIDATION_STATES}, "pymatgen_exact"
        return {}, "unresolved_oxidation_state"

    tot_var_moles = sum(var_cations.values())
    if tot_var_moles <= 0:
        return {}, "unresolved_oxidation_state"
    # Charge-balance nominal average transition-metal valence for fractional solid solutions
    nominal_val = -fixed_charge / tot_var_moles
    if not (1.0 <= nominal_val <= 7.5):
        return {}, "unresolved_oxidation_state"
    resolved = {el: _FIXED_OXIDATION_STATES[el] for el in el_amt if el in _FIXED_OXIDATION_STATES}
    for el in var_cations:
        resolved[el] = round(float(nominal_val), 3)
    return resolved, "charge_balance_nominal"


def _evaluate_predominance_redox(
    target: str,
    T_K: float,
    atmosphere_kind: str,
    pressure_mtorr: float | None,
) -> dict[str, Any]:
    """Run shared `potentials.predominance` + formal/nominal oxidation state check."""
    parsed, _ = try_parse(target)
    if not parsed:
        return {"evaluated": False, "compatible": True, "oxidation_state_resolution": "unresolved_oxidation_state", "coverage_status": "UNRESOLVED_OXIDATION_STATE", "notes": []}
    els = list(parsed.elements)
    pp = process_chamber_partial_pressures("bulk_solid_state", atmosphere_kind=atmosphere_kind, pressure_mtorr=pressure_mtorr)
    p_o2 = max(pp.get("O2", 1e-6), 1e-22)

    target_oxi, ox_mode = _resolve_nominal_oxidation_states(parsed.composition)
    cations = [e for e in els if e not in {"O", "S", "Se", "Te", "F", "Cl", "Br", "I", "N", "C", "H", "P"}]
    cation_details: dict[str, Any] = {}
    missing_redox_cations: list[str] = []
    unresolved_ox_cations: list[str] = []
    notes: list[str] = []
    compatible = True

    if "O" in els and cations:
        t_round = round(T_K, 0)
        log_p = round(math.log10(p_o2), 2)
        for m in cations[:4]:
            t_ox = target_oxi.get(m)
            if t_ox is None:
                unresolved_ox_cations.append(m)
            res = _predominance_single_cation(m, t_round, log_p)
            if res is not None:
                entry = {
                    **res,
                    "target_ox": t_ox,
                    "target_ox_source": ox_mode if t_ox is not None else "unresolved_oxidation_state",
                }
                if res.get("margin_kJ") is None and t_ox is None:
                    missing_redox_cations.append(m)
                    notes.append(f"{m}: single condensed phase only in JANAF ({res['stable_binary']}) and target valence unresolved.")
                elif res.get("margin_kJ") is None:
                    # Single binary condensed phase (e.g. Mn0 or Ni0) CAN still conflict if target_ox is resolved high (+3/+4)!
                    missing_redox_cations.append(m)
                    notes.append(f"{m}: JANAF stable phase {res['stable_binary']} ({res.get('stable_ox')}); target nominal {m}{t_ox:+g} ({ox_mode}).")
                elif res.get("stable_ox") is not None and t_ox is not None:
                    if abs(res["stable_ox"] - t_ox) > 0.5:
                        notes.append(f"{m}: binary stability favors {m}{res['stable_ox']:+g} ({res['stable_binary']}) vs target {m}{t_ox:+g} ({ox_mode})")
                cation_details[m] = entry
            else:
                missing_redox_cations.append(m)
                notes.append(f"{m}: insufficient finite-T JANAF oxide predominance data to bound {m} oxidation state.")

    if ox_mode == "unresolved_oxidation_state" or unresolved_ox_cations:
        coverage_status = "UNRESOLVED_OXIDATION_STATE"
    elif missing_redox_cations:
        coverage_status = "PARTIAL_MISSING_JANAF_REDOX"
    elif cation_details or "O" not in els:
        coverage_status = "COVERED"
    else:
        coverage_status = "UNCOVERED"

    return {
        "evaluated": bool(cation_details) or ("O" not in els),
        "oxidation_state_resolution": ox_mode,
        "unresolved_oxidation_cations": unresolved_ox_cations,
        "coverage_status": coverage_status,
        "missing_redox_cations": missing_redox_cations,
        "p_O2_bar": p_o2,
        "compatible": compatible,
        "cation_predominance": cation_details,
        "notes": notes,
    }


def recover_nonoxide_conservation(
    target: str,
    raw_precursors: list[str],
    method_family: str,
    atmosphere_kind: str,
) -> tuple[list[str], bool]:
    """Deterministically repair missing non-oxide framework element (e.g. carbide C in Ho(AlC)3)."""
    p_t, _ = try_parse(target)
    if p_t is None or method_family != NOMADMethodFamily.BULK_SOLID_STATE.value:
        return raw_precursors, False
    t_els = set(p_t.elements)
    if "O" in t_els:
        return raw_precursors, False

    supplied: set[str] = set()
    for p in raw_precursors:
        pp, _ = try_parse(p)
        if pp:
            supplied.update(pp.elements)
    missing = t_els - supplied
    if not missing or not (missing <= {"C", "N"}):
        return raw_precursors, False

    candidate = list(raw_precursors)
    if "C" in missing and "C" not in candidate:
        candidate.append("C")
    if "N" in missing and "N2" not in candidate:
        candidate.append("N2")

    bal = balance_with_optional(candidate, target, atmosphere_kind="inert", check_plausibility=True)
    if bal is not None:
        return sorted(candidate), True
    return raw_precursors, False


@dataclass
class ProcessPhysicalRepresentation:
    target: str
    method_family: str
    raw_precursors: list[str]
    effective_precursors: list[str]
    conservation_recovered: bool
    balanced_ok: bool
    is_trivial_identity: bool
    T_C: float
    duration_min: float
    pressure_mtorr: float | None
    atmosphere_kind: str
    containment_kind: str
    steps: list[str]
    cooling_mode: str
    delta_G_eff_kJ_mol: float | None
    post_calcination_dG_kJ_mol: float | None
    thermo_tier: str
    homologous_T_over_Tm: float | None
    kinetics: dict[str, Any]
    redox: dict[str, Any]
    volatility: dict[str, Any]
    decomposition: dict[str, Any]
    substrate_compatibility: dict[str, Any]
    process_observables: dict[str, Any]
    physics_score: float
    accepted: bool
    rejection_reasons: list[str] = field(default_factory=list)
    conservation_status: str = "bulk_stoichiometric_conserved"
    conditionally_accepted: bool = False
    growth_feasible: bool = True
    growth_feasibility: dict[str, Any] = field(default_factory=dict)
    temperature_recommendation: dict[str, Any] = field(default_factory=dict)
    thermo_uncertainty: dict[str, Any] | None = None
    operating_domain_spec: dict[str, Any] = field(default_factory=dict)
    normalized_phi: dict[str, float] = field(default_factory=dict)
    hard_constraints_g: dict[str, float] = field(default_factory=dict)
    score_weights: dict[str, float] = field(default_factory=dict)
    process_graph: ProcessProtocolGraph | None = None

    def to_physics_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "method_family": self.method_family,
            "raw_precursors": self.raw_precursors,
            "effective_precursors": self.effective_precursors,
            "conservation_recovered": self.conservation_recovered,
            "conservation_status": self.conservation_status,
            "balanced_ok": self.balanced_ok,
            "conditionally_accepted": self.conditionally_accepted,
            "is_trivial_identity": self.is_trivial_identity,
            "T_C": None if self.temperature_recommendation.get("abstained") else round(self.T_C, 1),
            "duration_min": round(self.duration_min, 1),
            "pressure_mtorr": self.pressure_mtorr,
            "atmosphere_kind": self.atmosphere_kind,
            "containment_kind": self.containment_kind,
            "steps": self.steps,
            "cooling_mode": self.cooling_mode,
            "delta_G_eff_kJ_mol": self.delta_G_eff_kJ_mol,
            "post_calcination_dG_kJ_mol": self.post_calcination_dG_kJ_mol,
            "thermo_tier": self.thermo_tier,
            "thermo_uncertainty": self.thermo_uncertainty,
            "homologous_T_over_Tm": self.homologous_T_over_Tm,
            "kinetics": self.kinetics,
            "redox": self.redox,
            "volatility": self.volatility,
            "decomposition": self.decomposition,
            "substrate_compatibility": self.substrate_compatibility,
            "growth_feasible": self.growth_feasible,
            "growth_feasibility": self.growth_feasibility,
            "temperature_recommendation": self.temperature_recommendation,
            "operating_domain_spec": self.operating_domain_spec,
            "process_observables": self.process_observables,
            "normalized_phi": {k: round(float(v), 4) for k, v in self.normalized_phi.items()},
            "hard_constraints_g": {k: round(float(v), 4) for k, v in self.hard_constraints_g.items()},
            "score_weights": {k: round(float(v), 4) for k, v in self.score_weights.items()},
            "process_graph": self.process_graph.to_dict() if self.process_graph is not None else None,
            "artifact_classification": (
                self.process_graph.artifact_classification
                if self.process_graph is not None
                else "physically_screened_synthesis_route_proposal"
            ),
            "physics_score": round(self.physics_score, 4),
            "accepted": self.accepted,
            "rejection_reasons": self.rejection_reasons,
        }


DEFAULT_SCORE_WEIGHTS: dict[str, float] = {
    "thermo": 1.0,
    "kinetics": 0.8,
    "redox": 0.8,
    "containment": 0.4,
    "precursor_chem": 0.6,
}

GATE_PENALTY_LAMBDA: float = 5.0


def compute_constrained_physics_score(
    phi: dict[str, float],
    hard_g: dict[str, float],
    weights: dict[str, float] | None = None,
) -> tuple[float, dict[str, float]]:
    """Evaluate S_phys = sum_j w_j * phi_j - Lambda * sum_i max(0, g_i)."""
    w = {**DEFAULT_SCORE_WEIGHTS, **(weights or {})}
    soft_sum = sum(float(w.get(k, 1.0)) * float(v) for k, v in phi.items())
    hard_pen = GATE_PENALTY_LAMBDA * sum(max(0.0, float(v)) for v in hard_g.values())
    return float(soft_sum - hard_pen), w


def build_process_physical_representation(
    target: str,
    precursors: list[str],
    method_family: str,
    T_C: float,
    duration_min: float,
    pressure_mtorr: float | None = None,
    atmosphere_kind: str = "air",
    stage1_pred: ProcessPrediction | None = None,
    substrate_material: str | None = None,
    allow_conservation_recovery: bool = True,
    requested_T_C: float | None = None,
    max_temp_C: float | None = None,
    source_fluxes: dict[str, float] | None = None,
    score_weights: dict[str, float] | None = None,
    excluded_ald_dois: Iterable[str] | None = None,
    incorporation_efficiencies: dict[str, float] | None = None,
    adsorption_controlled: bool | None = None,
) -> ProcessPhysicalRepresentation:
    """Connect preserved generative outputs with shared physics through process-specific laws."""
    eng = _get_engine()
    mf = method_family
    domain_spec = dict(METHOD_DOMAIN_SPEC.get(mf, {"tier": "TIER_3_EXPLORATORY_ONLY", "temp_calibrated": False}))
    sub_compat = evaluate_substrate_compatibility(substrate_material, T_C, mf)
    T_eff_C = float(sub_compat.get("adjusted_T_C", T_C))
    if max_temp_C is not None and T_eff_C > float(max_temp_C):
        T_eff_C = float(max_temp_C)
    req_T = float(requested_T_C) if requested_T_C is not None else float(T_C)
    T_K = max(T_eff_C + 273.15, 298.15)
    parsed_t, _ = try_parse(target)
    t_reduced = parsed_t.reduced if parsed_t else target
    t_els = set(parsed_t.elements) if parsed_t else set()
    anion_frac = (
        sum(
            amt for el, amt in parsed_t.composition.fractional_composition.get_el_amt_dict().items()
            if el in ANION_FRAMEWORK_ELEMENTS
        )
        if parsed_t is not None else 0.0
    )

    # Check if precursors represent a degenerate target==precursor self-identity
    prec_reduced = {
        p_parsed.reduced
        for p in precursors
        for p_parsed, _ in [try_parse(p)]
        if p_parsed is not None
    }
    is_trivial_identity = (prec_reduced == {t_reduced}) and len(precursors) == 1

    # ==================================================================
    # Dispatch into the exact Process-Specific Physical Representation
    # ==================================================================
    if mf == NOMADMethodFamily.BULK_SOLID_STATE.value:
        # 1. Restore Precursor Decomposition + Containment/Volatility + Atmosphere/Redox
        raw_atm = atmosphere_kind
        # Ensure non-oxides aren't evaluated under oxidizing air when default is unspecified
        if stage1_pred is None and not atmosphere_kind:
            raw_atm = "air" if "O" in t_els else "inert"
        atm_enum = _map_atm_enum(raw_atm)

        dec_info = eng.evaluate_precursor_decomposition(precursors, atm_enum, ContainmentKind.OPEN_FLOW, "solid_state")
        vol_open = eng.evaluate_volatility_and_containment(target, precursors, T_eff_C, ContainmentKind.OPEN_FLOW, duration_h=duration_min / 60.0)
        needs_ampoule = (not vol_open.get("is_compatible", True)) and (vol_open.get("required_containment") == "sealed_ampoule")
        containment = ContainmentKind.SEALED_AMPOULE if needs_ampoule else ContainmentKind.OPEN_FLOW
        vol_final = (
            eng.evaluate_volatility_and_containment(target, precursors, T_eff_C, containment, duration_h=duration_min / 60.0)
            if needs_ampoule else vol_open
        )

        # 2. Conservation + optional deterministic non-oxide recovery (`Ho(AlC)3`)
        eff_precs = list(precursors)
        recovered = False
        phys = evaluate_process_physics(
            target=target, precursors=eff_precs, method_family=mf,
            T_C=T_eff_C, duration_min=duration_min, pressure_mtorr=pressure_mtorr,
            atmosphere_kind=raw_atm, containment_kind=containment.value,
        )
        if not phys["balanced_ok"] and allow_conservation_recovery:
            rec_p, did_rec = recover_nonoxide_conservation(target, eff_precs, mf, raw_atm)
            if did_rec:
                eff_precs = rec_p
                recovered = True
                phys = evaluate_process_physics(
                    target=target, precursors=eff_precs, method_family=mf,
                    T_C=T_eff_C, duration_min=duration_min, pressure_mtorr=pressure_mtorr,
                    atmosphere_kind=raw_atm, containment_kind=containment.value,
                )

        # 3. Post-calcination driving force (if carbonates/hydroxides/oxalates decompose above decomp T)
        post_calc_dG = None
        if dec_info.get("has_decomposing_precursors"):
            decomp_oxides = []
            for p in eff_precs:
                sp = eng.get_decomposition_product(p)
                decomp_oxides.append(sp if sp else p)
            if set(decomp_oxides) != set(eff_precs):
                post_phys = evaluate_process_physics(
                    target=target, precursors=list(dict.fromkeys(decomp_oxides)), method_family=mf,
                    T_C=T_eff_C, duration_min=duration_min, pressure_mtorr=pressure_mtorr,
                    atmosphere_kind=raw_atm, containment_kind=containment.value,
                )
                post_calc_dG = post_phys.get("delta_G_eff_kJ_mol")

        # 4. Restored Atmosphere Valence-Redox Compatibility
        pp_bar = process_chamber_partial_pressures(mf, raw_atm, pressure_mtorr)
        redox_eng = eng.evaluate_redox_compatibility(target, eff_precs, atm_enum, float(pp_bar.get("O2", 1e-6)), T_eff_C)
        pred_redox = _evaluate_predominance_redox(target, T_K, raw_atm, pressure_mtorr)
        redox_ok = bool(redox_eng.get("is_compatible", True))
        severe_redox_conflict = False
        # Hard-block guaranteed chemical incompatibility: non-oxides (TiN/AlN/carbides) in >=500 C air/O2
        if ("O" not in t_els) and (t_els & {"N", "C", "S", "Se", "Te"}) and atm_enum in (AtmosphereKind.AIR, AtmosphereKind.OXYGEN) and T_eff_C >= 500.0:
            redox_ok = False
            severe_redox_conflict = True
        # Hard-block predominance-verified reduction conflict under strict H2/reducing atmosphere
        if atm_enum == AtmosphereKind.REDUCING_H2_AR and pred_redox.get("cation_predominance"):
            for _m, _cdet in pred_redox["cation_predominance"].items():
                if _cdet.get("stable_ox") is not None and _cdet.get("target_ox") is not None and _cdet["target_ox"] - _cdet["stable_ox"] >= 0.8:
                    redox_ok = False
                    severe_redox_conflict = True
                    break
        redox_info = {
            "compatible": redox_ok,
            "severe_conflict": severe_redox_conflict,
            "oxidation_state_resolution": pred_redox.get("oxidation_state_resolution"),
            "unresolved_oxidation_cations": pred_redox.get("unresolved_oxidation_cations", []),
            "coverage_status": pred_redox.get("coverage_status"),
            "missing_redox_cations": pred_redox.get("missing_redox_cations", []),
            "engine_check": redox_eng,
            "predominance": pred_redox,
        }

        # 5. Restored Kinetics (Tammann T/Tm + D4 diffusion conversion) & Polymorph Cooling
        kin_dict = _cached_kinetics_dict(target, tuple(sorted(eff_precs)), round(T_eff_C, 1), round(max(duration_min / 60.0, 0.5), 2))
        poly_info = eng.evaluate_cooling_and_polymorph(TargetSpecification(formula=target))

        # 6. Process-coupled staging (restoring calcination specificity, pre_reaction_soak, cooling)
        steps: list[str] = []
        op_probs = stage1_pred.operation_probabilities if stage1_pred else {}
        if op_probs.get("mechanical_mixing", 0.5) >= 0.55 and not needs_ampoule:
            steps.append("mechanical_mixing")
        if op_probs.get("solution_mixing", 0.0) >= 0.5:
            steps.append("solution_mixing_drying")
        if needs_ampoule and vol_final.get("stage_advice"):
            steps.append("pre_reaction_soak")
        if dec_info.get("requires_calcination_stage") or (dec_info.get("has_decomposing_precursors") and len(eff_precs) >= 2):
            steps.append("preliminary_calcination")
        if op_probs.get("shaping_pellet", 0.0) >= 0.5 and not needs_ampoule:
            steps.append("pellet_shaping")
        steps.append("high_temperature_reaction")
        # Restore controlled cooling whenever Stage 1 or polymorph transition or standard ceramic sintering runs
        cooling_mode = poly_info.get("recommended_cooling_method") or ("furnace_cool" if op_probs.get("cooling_stage", 0.4) >= 0.35 or len(steps) >= 2 else "standard_cool")
        steps.append(f"controlled_cooling ({cooling_mode})")

        # 7. Formal constrained scoring: S_phys = sum_j w_j*phi_j - Lambda * sum_i max(0, g_i)
        rejection_reasons: list[str] = []
        bal_ok = bool(phys["balanced_ok"])
        if not bal_ok:
            rejection_reasons.append("ELEMENTAL_CONSERVATION_VIOLATION")
        if is_trivial_identity:
            rejection_reasons.append("TRIVIAL_SELF_IDENTITY_PRECURSOR")

        dg_full = phys.get("delta_G_eff_kJ_mol")
        decomp_onset = float(dec_info.get("calcination_temperature_C", 800.0))
        dg_eval = post_calc_dG if (post_calc_dG is not None and T_eff_C >= decomp_onset and dg_full is not None and dg_full < 5.0) else dg_full
        thermo_norm = normalize_reaction_energy_basis(dg_eval, target, T_K)
        phi_thermo = 0.0
        if thermo_norm["delta_G_kJ_per_mol_atom"] is not None:
            rt_kj = 8.314462618 * T_K / 1000.0
            phi_thermo = float(max(-1.0, min(1.0, -math.tanh(float(thermo_norm["delta_G_kJ_per_mol_atom"]) / max(5.0 * rt_kj, 0.2)))))
        thermo_blocked = bool(thermo_norm["thermo_blocked"])
        if thermo_blocked:
            rejection_reasons.append("THERMODYNAMICALLY_UNFAVORABLE_POSITIVE_DG")
        if not redox_ok:
            rejection_reasons.append("ATMOSPHERE_REDOX_CONFLICT")
        src_compat = classify_method_precursor_compatibility(eff_precs, mf, raw_atm, pressure_mtorr)
        cond_dom = evaluate_method_condition_domain(mf, T_eff_C, pressure_mtorr, raw_atm, temp_abstained=False)
        if not cond_dom["within_domain"]:
            rejection_reasons.extend(cond_dom["violations"])

        t_tm = phys.get("homologous_T_over_Tm")
        phi_kin = 0.0
        if t_tm is not None:
            if t_tm < 0.45:
                phi_kin = float(max(-1.0, -((0.45 - t_tm) / 0.25)))
            elif t_tm <= 0.90:
                phi_kin = float(0.4 + 0.4 * (t_tm - 0.45) / 0.45)
            elif t_tm <= 1.25:
                phi_kin = 0.4
            else:
                phi_kin = float(max(-0.8, 0.4 - 0.8 * (t_tm - 1.25)))

        phi_redox = (
            -0.9 if not redox_ok
            else (0.5 if redox_info.get("coverage_status") == "COVERED" else 0.0)
        )
        phi_containment = -0.35 if needs_ampoule else 0.25
        phi_prec_chem = -1.0 if is_trivial_identity else (-0.25 if recovered else 0.15)

        temp_clamped = bool((req_T > T_eff_C + 0.5) or not sub_compat.get("compatible", True))
        feas = evaluate_clamped_growth_feasibility(
            method_family=mf,
            requested_T_C=req_T,
            effective_T_C=T_eff_C,
            temperature_clamped=temp_clamped,
            substrate_compat=sub_compat,
            homologous_T_over_Tm=t_tm,
            delta_G_eff_kJ_mol=dg_full,
            kinetics_dict=kin_dict,
            target=target,
        )
        if not feas["growth_feasible"]:
            rejection_reasons.append("GROWTH_INFEASIBLE_AFTER_TEMP_CLAMP")

        normalized_phi = {
            "thermo": phi_thermo,
            "kinetics": phi_kin,
            "redox": phi_redox,
            "containment": phi_containment,
            "precursor_chem": phi_prec_chem,
        }
        tammann_severe_fail = bool(t_tm is not None and float(t_tm) < 0.35 and kin_dict and not kin_dict.get("tammann_passed", True))
        if tammann_severe_fail:
            rejection_reasons.append("SUB_TAMMANN_DIFFUSION_INFEASIBLE")

        hard_g = {
            "g_conservation": 0.0 if bal_ok else 1.0,
            "g_growth_feasibility": 0.0 if (feas["growth_feasible"] and not tammann_severe_fail) else 1.0,
            "g_trivial_identity": 1.0 if is_trivial_identity else 0.0,
            "g_substrate_budget": 0.0 if sub_compat.get("compatible", True) else 1.0,
            "g_redox_conflict": 1.0 if severe_redox_conflict else 0.0,
            "g_thermo_unfavorable": 1.0 if thermo_blocked else 0.0,
            "g_condition_domain": 0.0 if cond_dom["within_domain"] else 1.0,
        }
        score, used_weights = compute_constrained_physics_score(normalized_phi, hard_g, weights=score_weights)

        graph = build_process_protocol_graph(
            target=target,
            method_family=mf,
            effective_precursors=eff_precs,
            T_eff_C=T_eff_C,
            duration_min=duration_min,
            pressure_mtorr=pressure_mtorr,
            atmosphere_kind=raw_atm,
            containment_kind=containment.value,
            op_probs=op_probs,
            pre_heat_T_C=stage1_pred.pre_heating_temperature_C if stage1_pred else None,
            decomposition_info=dec_info,
            volatility_info=vol_final,
            cooling_mode=cooling_mode,
            substrate_material=substrate_material,
            has_decomposing_precursors=bool(dec_info.get("has_decomposing_precursors")),
        )

        accepted = bool(bal_ok and feas["growth_feasible"] and (not tammann_severe_fail) and (not is_trivial_identity) and (not severe_redox_conflict) and (not thermo_blocked) and cond_dom["within_domain"])
        cons_status = "bulk_stoichiometric_conserved" if bal_ok else "conservation_violated"
        q80 = domain_spec.get("temp_conformal_q80_C")
        q90 = domain_spec.get("temp_conformal_q90_C")
        temp_rec = {
            "status": "CALIBRATED_CONFORMAL_BOUND" if feas["growth_feasible"] else "TEMP_CLAMPED_INFEASIBLE",
            "abstained": False,
            "recommended_T_C": round(T_eff_C, 1),
            "conformal_interval_80_C": [round(max(25.0, T_eff_C - q80), 1), round(T_eff_C + q80, 1)] if q80 else None,
            "conformal_interval_90_C": [round(max(25.0, T_eff_C - q90), 1), round(T_eff_C + q90, 1)] if q90 else None,
            "source": "ProcessProtocolPredictor + conformal_calibration",
        }
        return ProcessPhysicalRepresentation(
            target=target, method_family=mf, raw_precursors=list(precursors),
            effective_precursors=eff_precs, conservation_recovered=recovered,
            balanced_ok=bal_ok, is_trivial_identity=is_trivial_identity,
            T_C=T_eff_C, duration_min=duration_min, pressure_mtorr=pressure_mtorr,
            atmosphere_kind=raw_atm, containment_kind=containment.value,
            steps=steps, cooling_mode=cooling_mode,
            delta_G_eff_kJ_mol=dg_full, post_calcination_dG_kJ_mol=post_calc_dG,
            thermo_tier=phys["thermo_tier"], homologous_T_over_Tm=t_tm,
            kinetics=kin_dict, redox=redox_info, volatility=vol_final,
            decomposition=dec_info, substrate_compatibility=sub_compat,
            process_observables={
                "tammann_passed": kin_dict.get("tammann_passed"),
                "alpha_conversion": kin_dict.get("final_conversion_alpha"),
                "source_compatibility": src_compat,
                "condition_domain": cond_dom,
                "thermo_basis": thermo_norm,
            },
            physics_score=score, accepted=accepted, rejection_reasons=rejection_reasons,
            conservation_status=cons_status, conditionally_accepted=False,
            growth_feasible=bool(feas["growth_feasible"]), growth_feasibility=feas,
            temperature_recommendation=temp_rec, thermo_uncertainty=phys.get("thermo_uncertainty"),
            operating_domain_spec=domain_spec,
            normalized_phi=normalized_phi,
            hard_constraints_g=hard_g,
            score_weights=used_weights,
            process_graph=graph,
        )

    elif mf == NOMADMethodFamily.ATOMIC_LAYER_DEPOSITION.value:
        # 1. Resolve curated ALD window BEFORE physics & NEVER emit biased Stage 1 ALD neural T (MAE 317.4 C)
        expanded_precs = [expand_precursor_formula(p) for p in precursors]
        eff_atm = atmosphere_kind or "vacuum"
        p_eval = pressure_mtorr if (pressure_mtorr and pressure_mtorr > 0) else 1000.0
        excl_dois = {str(d).strip().lower() for d in (excluded_ald_dois or ()) if str(d).strip()}
        ald_props = _load_ald_property_records()
        matched_ald = [
            rec for rec in ald_props
            if any(rec["precursor"].lower() == p.lower() for p in precursors)
            and (not excl_dois or str(rec.get("doi") or "").strip().lower() not in excl_dois)
        ]

        if stage1_pred is not None:
            ald_temp_res = resolve_ald_temperature_window(
                stage1_T_C=req_T,
                matched_ald_records=matched_ald,
                substrate_compat=sub_compat,
                max_temp_C=max_temp_C,
            )
            if ald_temp_res.get("recommended_T_C") is not None:
                T_eff_C = float(ald_temp_res["recommended_T_C"])
                sub_compat = evaluate_substrate_compatibility(substrate_material, T_eff_C, mf)
                T_eff_C = float(sub_compat.get("adjusted_T_C", T_eff_C))
                T_K = max(T_eff_C + 273.15, 298.15)
        else:
            ald_temp_res = {
                "status": "CALLER_SPECIFIED_TEMP",
                "abstained": False,
                "recommended_T_C": round(T_eff_C, 1),
                "recommended_T_range_C": None,
                "source": "caller_specified",
                "suppressed_neural_T_C": None,
            }

        opt_reac = () if (not ("O" in t_els) or any("O" in parse_els_safe(ep) for ep in expanded_precs)) else ("O2",)
        phys = evaluate_process_physics(
            target=target, precursors=expanded_precs, method_family=mf,
            T_C=T_eff_C, duration_min=duration_min, pressure_mtorr=p_eval,
            atmosphere_kind=eff_atm, optional_species=ALD_BYPRODUCT_GASES,
            optional_reactants=opt_reac,
        )
        pred_redox = _evaluate_predominance_redox(target, T_K, eff_atm, p_eval)
        src_compat = classify_method_precursor_compatibility(precursors, mf, eff_atm, p_eval)
        bal_ok = bool(phys["balanced_ok"])
        temp_clamped = bool((req_T > T_eff_C + 0.5 and stage1_pred is None) or not sub_compat.get("compatible", True))
        feas = evaluate_clamped_growth_feasibility(
            method_family=mf,
            requested_T_C=req_T,
            effective_T_C=T_eff_C,
            temperature_clamped=temp_clamped,
            substrate_compat=sub_compat,
            ald_window_info=ald_temp_res,
            target=target,
        )

        rejection_reasons = [] if bal_ok else ["ALD_CHEMISORPTION_BALANCE_UNSATISFIED"]
        if not src_compat["compatible"]:
            rejection_reasons.extend(src_compat["rejection_reasons"])
        if not sub_compat.get("compatible", True):
            rejection_reasons.append("SUBSTRATE_THERMAL_BUDGET_EXCEEDED")
        if not feas["growth_feasible"]:
            rejection_reasons.append("GROWTH_INFEASIBLE_AFTER_CLAMP")
        if ald_temp_res.get("abstained"):
            rejection_reasons.append("ALD_NEURAL_TEMPERATURE_ABSTAINED_NO_CURATED_WINDOW")

        dg = phys.get("delta_G_eff_kJ_mol")
        thermo_norm = normalize_reaction_energy_basis(dg, target, T_K)
        # Never block conditionally-accepted ALD routes using ΔG evaluated at an explicitly abstained biased Stage 1 T
        thermo_blocked = bool(thermo_norm["thermo_blocked"]) and (not bool(ald_temp_res.get("abstained")))
        if thermo_blocked:
            rejection_reasons.append("THERMODYNAMICALLY_UNFAVORABLE_POSITIVE_DG")
        phi_thermo = 0.0
        if thermo_norm["delta_G_kJ_per_mol_atom"] is not None:
            rt_kj = 8.314462618 * T_K / 1000.0
            phi_thermo = float(max(-1.0, min(1.0, -math.tanh(float(thermo_norm["delta_G_kJ_per_mol_atom"]) / max(5.0 * rt_kj, 0.2)))))
        phi_kin = 0.7 if matched_ald else 0.0
        if ald_temp_res.get("recommended_T_range_C"):
            lo_a, hi_a = ald_temp_res["recommended_T_range_C"]
            if lo_a <= T_eff_C <= hi_a:
                phi_kin = 0.85
            else:
                phi_kin = -0.6
        phi_redox = 0.5 if pred_redox.get("coverage_status") == "COVERED" else 0.0
        phi_containment = 0.25 if matched_ald else 0.0
        phi_prec_chem = 0.5 if (matched_ald and src_compat["compatible"]) else (-0.8 if not src_compat["compatible"] else 0.0)

        cond_dom = evaluate_method_condition_domain(mf, T_eff_C, p_eval, eff_atm, temp_abstained=bool(ald_temp_res.get("abstained")))
        if not cond_dom["within_domain"]:
            rejection_reasons.extend(cond_dom["violations"])

        normalized_phi = {
            "thermo": phi_thermo,
            "kinetics": phi_kin,
            "redox": phi_redox,
            "containment": phi_containment,
            "precursor_chem": phi_prec_chem,
        }
        hard_g = {
            "g_conservation": 0.0 if bal_ok else 1.0,
            "g_growth_feasibility": 0.0 if feas["growth_feasible"] else 1.0,
            "g_substrate_budget": 0.0 if sub_compat.get("compatible", True) else 1.0,
            "g_trivial_identity": 1.0 if is_trivial_identity else 0.0,
            "g_source_compatibility": 0.0 if src_compat["compatible"] else 1.0,
            "g_thermo_unfavorable": 1.0 if thermo_blocked else 0.0,
            "g_condition_domain": 0.0 if cond_dom["within_domain"] else 1.0,
        }
        score, used_weights = compute_constrained_physics_score(normalized_phi, hard_g, weights=score_weights)

        temp_abstained = bool(ald_temp_res.get("abstained"))
        accepted = bool(bal_ok and feas["growth_feasible"] and src_compat["compatible"] and (not thermo_blocked) and (not temp_abstained) and (not is_trivial_identity) and cond_dom["within_domain"])
        cond_acc = bool(bal_ok and feas["growth_feasible"] and src_compat["compatible"] and (not thermo_blocked) and temp_abstained and (not is_trivial_identity) and cond_dom["within_domain"])
        cons_status = "ald_chemisorption_conserved" if bal_ok else "conservation_violated"

        graph = build_process_protocol_graph(
            target=target,
            method_family=mf,
            effective_precursors=list(precursors),
            T_eff_C=None if temp_abstained else T_eff_C,
            duration_min=duration_min,
            pressure_mtorr=p_eval,
            atmosphere_kind=eff_atm,
            containment_kind="ald_reactor",
            op_probs=stage1_pred.operation_probabilities if stage1_pred else {},
            substrate_material=substrate_material,
            growth_per_cycle_A=stage1_pred.growth_per_cycle_A if stage1_pred else None,
        )

        return ProcessPhysicalRepresentation(
            target=target, method_family=mf, raw_precursors=list(precursors),
            effective_precursors=list(precursors), conservation_recovered=False,
            balanced_ok=bal_ok, is_trivial_identity=False,
            T_C=T_eff_C, duration_min=duration_min, pressure_mtorr=p_eval,
            atmosphere_kind=eff_atm, containment_kind="ald_reactor",
            steps=[n.operation for n in graph.nodes],
            cooling_mode="chamber_cooldown",
            delta_G_eff_kJ_mol=dg, post_calcination_dG_kJ_mol=None,
            thermo_tier=phys["thermo_tier"], homologous_T_over_Tm=phys.get("homologous_T_over_Tm"),
            kinetics={"regime": "self_limiting_surface_chemisorption"},
            redox=pred_redox, volatility={"regime": "ald_pulsed_vapor", "matched_ald_properties": matched_ald},
            decomposition={"has_decomposing_precursors": False}, substrate_compatibility=sub_compat,
            process_observables={
                "expanded_formulas": expanded_precs,
                "matched_ald_records": len(matched_ald),
                "source_compatibility": src_compat,
                "condition_domain": cond_dom,
                "thermo_basis": thermo_norm,
                "expected_gpc_A": stage1_pred.growth_per_cycle_A if stage1_pred else None,
                "gpc_conformal_q80_A": domain_spec.get("gpc_conformal_q80_A"),
            },
            physics_score=score, accepted=accepted, rejection_reasons=rejection_reasons,
            conservation_status=cons_status, conditionally_accepted=cond_acc,
            growth_feasible=bool(feas["growth_feasible"]), growth_feasibility=feas,
            temperature_recommendation=ald_temp_res, thermo_uncertainty=phys.get("thermo_uncertainty"),
            operating_domain_spec=domain_spec,
            normalized_phi=normalized_phi,
            hard_constraints_g=hard_g,
            score_weights=used_weights,
            process_graph=graph,
        )

    else:
        # PVD (PLD, Sputter, PVD-other) and MBE thin-film vapor transport representations
        expanded_precs = [expand_precursor_formula(p) for p in precursors]
        eff_atm = atmosphere_kind or ("vacuum" if mf == NOMADMethodFamily.MOLECULAR_BEAM_EPITAXY.value else "oxygen")
        p_eval = pressure_mtorr if (pressure_mtorr and pressure_mtorr > 0) else (1e-4 if mf == NOMADMethodFamily.MOLECULAR_BEAM_EPITAXY.value else 50.0)
        src_compat = classify_method_precursor_compatibility(precursors, mf, eff_atm, p_eval)
        # Allow organic ligand byproducts ONLY for valid gas-source/MO-MBE vapor chemistry (never in solid-target PLD/sputter!)
        allow_mo_mbe_gas = (
            mf == NOMADMethodFamily.MOLECULAR_BEAM_EPITAXY.value
            and src_compat["compatible"]
            and any("C" in p_el and "C" not in t_els for ep in expanded_precs for p_el in [parse_els_safe(ep)])
        )
        opt_sp = ALD_BYPRODUCT_GASES if allow_mo_mbe_gas else None
        opt_reac_pvd = (() if not allow_mo_mbe_gas else (
            () if (not ("O" in t_els) or any("O" in parse_els_safe(ep) for ep in expanded_precs)) else ("O2",)
        )) if allow_mo_mbe_gas else None
        phys = evaluate_process_physics(
            target=target, precursors=expanded_precs, method_family=mf,
            T_C=T_eff_C, duration_min=duration_min, pressure_mtorr=p_eval,
            atmosphere_kind=eff_atm, optional_species=opt_sp, optional_reactants=opt_reac_pvd,
        )
        plume = _plume_mean_free_path_m(T_K, p_eval)
        pred_redox = _evaluate_predominance_redox(target, T_K, eff_atm, p_eval)

        # Distinguish open-system conservation: missing/zero flux, incident vs incorporated, adsorption-controlled excess
        pvd_cons = classify_open_system_pvd_conservation(
            target=target,
            expanded_precursors=expanded_precs,
            lp_balanced_ok=bool(phys["balanced_ok"]),
            atmosphere_kind=eff_atm,
            method_family=mf,
            source_fluxes=source_fluxes,
            incorporation_efficiencies=incorporation_efficiencies,
            adsorption_controlled=adsorption_controlled,
        )
        temp_clamped = bool((req_T > T_eff_C + 0.5) or not sub_compat.get("compatible", True))
        feas = evaluate_clamped_growth_feasibility(
            method_family=mf,
            requested_T_C=req_T,
            effective_T_C=T_eff_C,
            temperature_clamped=temp_clamped,
            substrate_compat=sub_compat,
            homologous_T_over_Tm=phys.get("homologous_T_over_Tm"),
            delta_G_eff_kJ_mol=phys.get("delta_G_eff_kJ_mol"),
            target=target,
        )

        cons_status = pvd_cons["conservation_status"]
        bal_ok = bool(phys["balanced_ok"])
        rejection_reasons: list[str] = []
        if not src_compat["compatible"]:
            rejection_reasons.extend(src_compat["rejection_reasons"])
        if cons_status == "unresolved_composition_feasibility" and pvd_cons.get("rejection_reason"):
            rejection_reasons.append(str(pvd_cons["rejection_reason"]))
        elif cons_status == "source_available_flux_unconstrained":
            rejection_reasons.append("OPEN_SYSTEM_FLUX_UNCONSTRAINED_CONDITIONAL")
        if not sub_compat.get("compatible", True):
            rejection_reasons.append("SUBSTRATE_THERMAL_BUDGET_EXCEEDED")
        if not feas["growth_feasible"]:
            rejection_reasons.append("GROWTH_INFEASIBLE_AFTER_CLAMP")

        dg = phys.get("delta_G_eff_kJ_mol")
        thermo_norm = normalize_reaction_energy_basis(dg, target, T_K)
        thermo_blocked = bool(thermo_norm["thermo_blocked"])
        if thermo_blocked:
            rejection_reasons.append("THERMODYNAMICALLY_UNFAVORABLE_POSITIVE_DG")
        phi_thermo = 0.0
        if thermo_norm["delta_G_kJ_per_mol_atom"] is not None:
            rt_kj = 8.314462618 * T_K / 1000.0
            phi_thermo = float(max(-1.0, min(1.0, -math.tanh(float(thermo_norm["delta_G_kJ_per_mol_atom"]) / max(5.0 * rt_kj, 0.2)))))
        t_over_tm_pvd = phys.get("homologous_T_over_Tm")
        phi_kin = (
            float(0.6 * math.exp(-((float(t_over_tm_pvd) - 0.35) ** 2) / 0.12))
            if t_over_tm_pvd is not None else 0.1
        )
        phi_redox = 0.4 if pred_redox.get("coverage_status") == "COVERED" else 0.0
        phi_containment = 0.3 if plume.get("plume_regime") in ("thermalized_plume", "ballistic") else -0.1
        phi_prec_chem = (
            -1.0 if not src_compat["compatible"]
            else (0.6 if (is_trivial_identity and mf in (NOMADMethodFamily.PULSED_LASER_DEPOSITION.value, NOMADMethodFamily.SPUTTER_DEPOSITION.value)) else 0.1)
        )
        temp_abstained_pvd = bool(mf == NOMADMethodFamily.MOLECULAR_BEAM_EPITAXY.value or not domain_spec.get("temp_calibrated", False))
        cond_dom = evaluate_method_condition_domain(mf, T_eff_C, p_eval, eff_atm, temp_abstained=temp_abstained_pvd)
        if not cond_dom["within_domain"]:
            rejection_reasons.extend(cond_dom["violations"])

        normalized_phi = {
            "thermo": phi_thermo,
            "kinetics": phi_kin,
            "redox": phi_redox,
            "containment": phi_containment,
            "precursor_chem": phi_prec_chem,
        }
        hard_g = {
            "g_conservation": 1.0 if cons_status == "unresolved_composition_feasibility" else 0.0,
            "g_flux_unconstrained": 0.4 if cons_status == "source_available_flux_unconstrained" else 0.0,
            "g_growth_feasibility": 0.0 if feas["growth_feasible"] else 1.0,
            "g_substrate_budget": 0.0 if sub_compat.get("compatible", True) else 1.0,
            "g_source_compatibility": 0.0 if src_compat["compatible"] else 1.0,
            "g_thermo_unfavorable": 1.0 if thermo_blocked else 0.0,
            "g_condition_domain": 0.0 if cond_dom["within_domain"] else 1.0,
        }
        score, used_weights = compute_constrained_physics_score(normalized_phi, hard_g, weights=score_weights)

        if temp_abstained_pvd:
            temp_rec = {
                "status": "ABSTAINED_TIER3_EXPLORATORY_TEMP",
                "abstained": True,
                "recommended_T_C": None,
                "suppressed_neural_T_C": round(T_eff_C, 1),
                "suppression_reason": domain_spec.get("temp_suppression_reason"),
                "source": "abstained_tier3_exploratory",
            }
        else:
            q80 = domain_spec.get("temp_conformal_q80_C")
            q90 = domain_spec.get("temp_conformal_q90_C")
            temp_rec = {
                "status": "CALIBRATED_CONFORMAL_BOUND" if feas["growth_feasible"] else "TEMP_CLAMPED_INFEASIBLE",
                "abstained": False,
                "recommended_T_C": round(T_eff_C, 1),
                "conformal_interval_80_C": [round(max(25.0, T_eff_C - q80), 1), round(T_eff_C + q80, 1)] if q80 else None,
                "conformal_interval_90_C": [round(max(25.0, T_eff_C - q90), 1), round(T_eff_C + q90, 1)] if q90 else None,
                "source": "ProcessProtocolPredictor + conformal_calibration",
            }

        kin_pvd = {
            "regime": "surface_adatom_diffusion",
            "homologous_T_over_Tm": phys.get("homologous_T_over_Tm"),
            "adatom_Tm_validity": (
                "UNVALIDATED_Q4_HIGH_ANION_ELEMENTAL_TM"
                if anion_frac >= 0.45
                else "VALID_Q1_Q3_ADATOM_SCALING"
            ),
        }

        accepted = bool(pvd_cons["accepted"]) and bool(feas["growth_feasible"]) and bool(src_compat["compatible"]) and (not thermo_blocked) and cond_dom["within_domain"]
        cond_acc = bool(pvd_cons["conditionally_accepted"]) and bool(feas["growth_feasible"]) and bool(src_compat["compatible"]) and (not thermo_blocked) and cond_dom["within_domain"]
        cont_name = "mbe_uhv_chamber" if mf == NOMADMethodFamily.MOLECULAR_BEAM_EPITAXY.value else "pvd_vacuum_chamber"
        graph = build_process_protocol_graph(
            target=target,
            method_family=mf,
            effective_precursors=list(precursors),
            T_eff_C=None if temp_rec.get("abstained") else T_eff_C,
            duration_min=duration_min,
            pressure_mtorr=p_eval,
            atmosphere_kind=eff_atm,
            containment_kind=cont_name,
            op_probs=stage1_pred.operation_probabilities if stage1_pred else {},
            substrate_material=substrate_material,
        )
        return ProcessPhysicalRepresentation(
            target=target, method_family=mf, raw_precursors=list(precursors),
            effective_precursors=list(precursors), conservation_recovered=False,
            balanced_ok=bal_ok, is_trivial_identity=is_trivial_identity,
            T_C=T_eff_C, duration_min=duration_min, pressure_mtorr=p_eval,
            atmosphere_kind=eff_atm, containment_kind=cont_name,
            steps=[n.operation for n in graph.nodes],
            cooling_mode="in_situ_cooldown",
            delta_G_eff_kJ_mol=dg, post_calcination_dG_kJ_mol=None,
            thermo_tier=phys["thermo_tier"], homologous_T_over_Tm=phys.get("homologous_T_over_Tm"),
            kinetics=kin_pvd,
            redox=pred_redox, volatility={"regime": cont_name, **plume},
            decomposition={"has_decomposing_precursors": False}, substrate_compatibility=sub_compat,
            process_observables={**plume, "pvd_conservation": pvd_cons, "source_compatibility": src_compat, "condition_domain": cond_dom, "thermo_basis": thermo_norm},
            physics_score=score, accepted=accepted, rejection_reasons=rejection_reasons,
            conservation_status=cons_status, conditionally_accepted=cond_acc,
            growth_feasible=bool(feas["growth_feasible"]), growth_feasibility=feas,
            temperature_recommendation=temp_rec, thermo_uncertainty=phys.get("thermo_uncertainty"),
            operating_domain_spec=domain_spec,
            normalized_phi=normalized_phi,
            hard_constraints_g=hard_g,
            score_weights=used_weights,
            process_graph=graph,
        )


def parse_els_safe(formula: str) -> set[str]:
    p, _ = try_parse(formula)
    return set(p.elements) if p else set()
