"""Multi-tier physical and thermodynamic verification of synthesis routes.

Strictly separates:
1. Finite-temperature reaction thermodynamics (ΔrG(T) from validated tables).
2. 0 K DFT phase-stability evidence (Ehull and ΔrH(0 K) from Materials Project).
3. Equilibrium volatility and loss bounds.
4. Redox stability.
5. Overall physical verification status and evidence tiers.

Screening thresholds (e.g. Ehull tolerances) are configurable heuristics,
NEVER treated as universal proofs of synthesis impossibility.
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pymatgen.core import Composition

from synthesis_planner.chem.formula import parse_formula, try_parse
from synthesis_planner.physics.thermodynamics.janaf import default_db
from synthesis_planner.physics.thermodynamics.mp_client import get_mp_client
from synthesis_planner.physics.thermodynamics.reactions import SpeciesSpec, reaction_gibbs

log = logging.getLogger(__name__)

GAS_SPECIES = frozenset({
    "O2", "CO2", "H2O", "N2", "NH3", "NO2", "SO2", "SO3", "H2S", "H2", "CO", "HCl", "Cl2", "HF"
})

# Configurable screening heuristics (not universal impossibility thresholds)
DEFAULT_EHULL_GROUND_STATE_TOL = 0.001      # eV/atom: exact on-hull numerical tolerance
DEFAULT_EHULL_NEAR_HULL_HEURISTIC = 0.030   # eV/atom: thermal fluctuation scale (kT ~ 26 meV at 300 K)
DEFAULT_EHULL_METASTABLE_HEURISTIC = 0.080  # eV/atom: empirical synthesis accessibility scale (Sun et al. 2016)

_CEA_SPECIES_CACHE: set[str] | None = None


def get_cea_species() -> set[str]:
    """Return cached set of uppercase species names present in NASA CEA database."""
    global _CEA_SPECIES_CACHE
    if _CEA_SPECIES_CACHE is None:
        cea_path = Path("data/processed/physics_reference/nasa_cea_species.parquet")
        if cea_path.exists():
            try:
                import pandas as pd
                df = pd.read_parquet(cea_path)
                _CEA_SPECIES_CACHE = set(df["species_name"].str.upper().tolist())
            except Exception as ex:
                log.warning("Failed to load NASA CEA parquet: %s", ex)
                _CEA_SPECIES_CACHE = set()
        else:
            _CEA_SPECIES_CACHE = set()
    return _CEA_SPECIES_CACHE


def is_species_in_cea(formula: str) -> bool:
    """Check if formula (or any of its condensed/gas states) exists in NASA CEA."""
    cea_set = get_cea_species()
    fu = formula.upper()
    return any(s == fu or s.startswith(fu + "(") for s in cea_set)


@dataclass
class RouteVerificationReport:
    target: str
    temperature_C: float
    temperature_K: float
    balanced_reaction: dict[str, dict[str, float]]
    atmosphere: dict[str, Any]
    
    # 1. Finite-temperature reaction thermodynamics
    finite_T_thermodynamics: dict[str, Any]
    
    # 2. 0 K DFT phase-stability evidence
    mp_0k_stability: dict[str, Any]
    
    # 3. Volatility
    volatility: dict[str, Any]
    
    # 4. Redox
    redox: dict[str, Any]
    
    # 5. Kinetics
    kinetics: dict[str, Any] = field(default_factory=dict)

    # 6. Overall synthesis verification status
    overall_verification: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "temperature_C": self.temperature_C,
            "temperature_K": self.temperature_K,
            "balanced_reaction": self.balanced_reaction,
            "atmosphere": self.atmosphere,
            "finite_T_thermodynamics": self.finite_T_thermodynamics,
            "mp_0k_stability": self.mp_0k_stability,
            "volatility": self.volatility,
            "redox": self.redox,
            "kinetics": self.kinetics,
            "overall_verification": self.overall_verification,
        }


def verify_route_physics(
    target: str,
    precursors: list[str],
    balanced_reaction: dict[str, dict[str, float]],
    T_C: float,
    duration_h: float = 10.0,
    atmosphere_kind: str = "air",
    containment_kind: str = "open_flow",
    existing_checks: dict[str, Any] | None = None,
    ehull_near_hull_heuristic: float = DEFAULT_EHULL_NEAR_HULL_HEURISTIC,
    ehull_metastable_heuristic: float = DEFAULT_EHULL_METASTABLE_HEURISTIC,
) -> RouteVerificationReport:
    """Rigorous multi-tier physical verification of a proposed synthesis route.
    
    Distinguishes:
    - 0 K ground-state stability (Ehull == 0) vs finite-T reaction thermodynamics (ΔrG(T) <= 0).
    - Stable at 0 K vs Near-hull metastable vs Metastable vs High-energy metastable.
    - Favorable finite-T reaction vs Unknown finite-T reaction vs Known thermodynamic disadvantage.
    
    Preserves UNKNOWN when data is missing. Never extrapolates beyond validated ranges.
    Screening thresholds are explicitly recorded as configurable heuristics.
    """
    T_K = T_C + 273.15
    reac = balanced_reaction.get("reactants", {})
    prod = balanced_reaction.get("products", {})

    # ------------------------------------------------------------------
    # 0. Chemical Pathway Plausibility Check
    # ------------------------------------------------------------------
    from synthesis_planner.chem.formula import check_reaction_pathway_plausibility
    plaus_ok, plaus_msg = check_reaction_pathway_plausibility(
        reac, prod, target, atmosphere_kind=atmosphere_kind, containment_kind=containment_kind
    )
    plausibility_fail = not plaus_ok
    plausibility_reason = plaus_msg if plausibility_fail else None
    
    # ------------------------------------------------------------------
    # 1. Finite-temperature Reaction Thermodynamics (NIST-JANAF & NASA CEA)
    # ------------------------------------------------------------------
    spec = lambda f: SpeciesSpec(f, "gas" if f in GAS_SPECIES and f != target else "condensed")
    coeff = {**{f: -c for f, c in reac.items()}, **prod}
    pp = {"O2": 0.2095} if atmosphere_kind == "air" else {}
    for g in coeff:
        if spec(g).phase == "gas" and g not in pp:
            pp[g] = 1.0

    r_janaf = reaction_gibbs(
        [spec(f) for f in reac],
        [spec(f) for f in prod],
        [T_K],
        gas_partial_pressures_bar=pp,
        coefficients=coeff,
        target=target,
    )
    
    all_reaction_species = list(dict.fromkeys(list(reac.keys()) + list(prod.keys())))
    janaf_missing_formulas = [re.sub(r"\((cond|g)\)$", "", m) for m in r_janaf.missing]
    janaf_covered = [f for f in all_reaction_species if f not in janaf_missing_formulas]
    cea_covered = [f for f in all_reaction_species if is_species_in_cea(f)]
    missing_all_sources = [f for f in all_reaction_species if f in janaf_missing_formulas and f not in cea_covered]

    sources_ft = sorted(list({p.get("source", "NIST-JANAF Thermochemical Tables") for p in r_janaf.provenance})) if r_janaf.provenance else ["NIST-JANAF Thermochemical Tables"]
    if cea_covered and "NASA CEA Chemical Equilibrium Database" not in sources_ft:
        sources_ft.append("NASA CEA Chemical Equilibrium Database")

    if r_janaf.status in ("ok", "partial") and r_janaf.dG_kJ and r_janaf.dG_kJ[0] is not None:
        dg_val = r_janaf.dG_kJ[0]
        if dg_val <= 0:
            status_ft = "favorable"
            verdict_ft = "pass"
        elif dg_val <= 10.0:
            status_ft = "marginal"
            verdict_ft = "warn"
        else:
            status_ft = "known_disadvantage"
            verdict_ft = "fail"
        summary_ft = f"ΔrG({T_C:.0f} °C) = {dg_val:.1f} kJ/mol target"
        missing_ft = []
    else:
        status_ft = "unknown"
        verdict_ft = "unknown"
        missing_ft = janaf_missing_formulas
        missing_summary_list = missing_all_sources if missing_all_sources else missing_ft
        summary_ft = f"missing tabulated ΔfG° for: {', '.join(missing_summary_list)}" if missing_summary_list else r_janaf.message
        dg_val = None

    # ------------------------------------------------------------------
    # 2. Materials Project 0 K DFT Phase Stability Evidence
    # ------------------------------------------------------------------
    mp = get_mp_client()
    target_entry = mp.get_entry(target)
    mp_rxn = mp.get_reaction_energy_0k(reac, prod)
    
    if target_entry:
        target_in_mp = True
        ehull = target_entry.get("energy_above_hull_eV_atom")
        is_stable_0k = target_entry.get("is_stable", False)
        mp_id = target_entry.get("material_id")
        spg = target_entry.get("spacegroup_symbol") or (target_entry.get("symmetry", {}).get("symbol") if isinstance(target_entry.get("symmetry"), dict) else None)
        crys = target_entry.get("crystal_system")
        
        dH_0k = mp_rxn.get("dH_rxn_0k_kJ") if mp_rxn.get("status") == "ok" else None
        missing_0k = mp_rxn.get("missing", [])
        
        # Calculate per-atom reaction energy
        try:
            t_comp = Composition(target)
            n_atoms_target = sum(t_comp.values())
            dH_0k_per_atom = (dH_0k / n_atoms_target) if dH_0k is not None else None
        except Exception:
            n_atoms_target = None
            dH_0k_per_atom = None
        
        # Explicit 0 K DFT ground-state classification
        if ehull is not None and ehull <= DEFAULT_EHULL_GROUND_STATE_TOL:
            dft_0k_classification = "stable"
            verdict_0k = "pass"
            summary_0k = f"Target is 0 K DFT ground state on convex hull (Ehull = {ehull:.4f} eV/atom)"
        elif ehull is not None and ehull <= ehull_near_hull_heuristic:
            dft_0k_classification = "near_hull_metastable"
            verdict_0k = "pass"
            summary_0k = f"Target is 0 K near-hull accessible metastable phase (Ehull = {ehull:.4f} eV/atom)"
        elif ehull is not None and ehull <= ehull_metastable_heuristic:
            dft_0k_classification = "metastable"
            verdict_0k = "warn"
            summary_0k = f"Target is 0 K metastable phase (Ehull = {ehull:.4f} eV/atom; heuristic warning)"
        elif ehull is not None:
            dft_0k_classification = "high_energy_metastable"
            verdict_0k = "warn"
            summary_0k = f"Target is high-energy 0 K metastable phase (Ehull = {ehull:.4f} eV/atom; heuristic warning)"
        else:
            dft_0k_classification = "unknown"
            verdict_0k = "unknown"
            summary_0k = "No Ehull data"

        # Check for severe 0 K reaction endothermicity (known thermodynamic disadvantage)
        # e.g., unassisted reduction releasing O2 without reducing agent in air (Ti7Al2O15)
        has_gas_prod = any(f in GAS_SPECIES for f in prod)
        has_o2_prod = "O2" in prod
        if dH_0k is not None and dH_0k > 150.0 and has_o2_prod:
            known_disadvantage_0k = True
            disadvantage_reason = (
                f"Severe 0 K reaction endothermicity (ΔrH = +{dH_0k:.1f} kJ/mol target) "
                f"requiring unassisted O2 gas evolution "
                f"without a reducing agent in {atmosphere_kind}."
            )
            # Update finite-T status to reflect known thermodynamic disadvantage
            if status_ft == "unknown":
                status_ft = "known_disadvantage"
                summary_ft += f" [Known 0 K thermodynamic disadvantage: ΔrH = +{dH_0k:.1f} kJ/mol]"
        elif dH_0k is not None and dH_0k > 50.0 and not has_gas_prod:
            known_disadvantage_0k = True
            disadvantage_reason = f"Endothermic solid-state reaction at 0 K DFT (ΔrH = +{dH_0k:.1f} kJ/mol) with no gas release."
            if status_ft == "unknown":
                status_ft = "known_disadvantage"
        else:
            known_disadvantage_0k = False
            disadvantage_reason = None

        if dH_0k is not None:
            summary_0k += f", ΔrH(0 K DFT) = {dH_0k:.1f} kJ/mol target"
            if dH_0k_per_atom is not None:
                summary_0k += f" ({dH_0k_per_atom:.1f} kJ/mol-atom)"
    else:
        target_in_mp = False
        dft_0k_classification = "unknown"
        verdict_0k = "unknown"
        ehull = None
        is_stable_0k = None
        mp_id = None
        spg = None
        crys = None
        dH_0k = None
        dH_0k_per_atom = None
        missing_0k = [target]
        known_disadvantage_0k = False
        disadvantage_reason = None
        summary_0k = "Target phase unindexed in Materials Project 0 K DFT database"

    finite_T_data = {
        "status": status_ft,
        "verdict": verdict_ft,
        "dG_kJ_mol_target": dg_val,
        "dG0_kJ_mol_target": r_janaf.dG0_kJ[0] if (r_janaf.dG0_kJ and r_janaf.dG0_kJ[0] is not None) else None,
        "log10_K": r_janaf.log10K[0] if (r_janaf.log10K and r_janaf.log10K[0] is not None) else None,
        "evaluated_temperature_C": T_C,
        "evaluated_temperature_K": T_K,
        "applicable_temperature_range": "298.15 K - 2000.00 K (NIST-JANAF) / 200 K - 6000 K (NASA CEA)",
        "species_coverage": {
            "janaf_covered": janaf_covered,
            "cea_covered": cea_covered,
            "missing_all_sources": missing_all_sources,
        },
        "missing_species": missing_all_sources,
        "janaf_missing_species": missing_ft,
        "data_sources": sources_ft,
        "summary": summary_ft,
        "assumptions": [
            "pure stoichiometric condensed phases (unit activity)",
            "ideal gas partial pressures",
            "no extrapolation beyond tabulated temperature bounds",
        ],
    }

    mp_0k_data = {
        "target_in_materials_project": target_in_mp,
        "classification": dft_0k_classification,
        "verdict": verdict_0k,
        "target_Ehull_eV_atom": round(ehull, 4) if ehull is not None else None,
        "target_is_stable_0k": is_stable_0k,
        "material_id": mp_id,
        "crystal_system": crys,
        "space_group": spg,
        "dH_rxn_0k_kJ_mol_target": dH_0k,
        "dH_rxn_0k_kJ_mol_atom": round(dH_0k_per_atom, 2) if dH_0k_per_atom is not None else None,
        "missing_species_0k": missing_0k,
        "known_thermodynamic_disadvantage": known_disadvantage_0k,
        "disadvantage_reason": disadvantage_reason,
        "provenance": "Materials Project 0 K DFT Ground State (PBE/PBE+U)",
        "summary": summary_0k,
        "scientific_role": "0 K convex hull stability evidence only; NOT finite-temperature ΔrG proof",
        "heuristic_screening_parameters": {
            "ground_state_tol_eV_atom": DEFAULT_EHULL_GROUND_STATE_TOL,
            "near_hull_heuristic_eV_atom": ehull_near_hull_heuristic,
            "metastable_warn_heuristic_eV_atom": ehull_metastable_heuristic,
            "note": "Configurable screening heuristics, not universal proofs of synthesis impossibility.",
        },
    }

    # ------------------------------------------------------------------
    # 3. Volatility Status
    # ------------------------------------------------------------------
    c_vol = (existing_checks or {}).get("volatility", {})
    vol_verdict = c_vol.get("verdict", "unknown")
    vol_summary = c_vol.get("summary", "volatility not evaluated")
    vol_data = {
        "verdict": vol_verdict,
        "summary": vol_summary,
        "details": c_vol.get("details", {}),
    }

    # ------------------------------------------------------------------
    # 4. Redox Status
    # ------------------------------------------------------------------
    c_redox = (existing_checks or {}).get("redox", {})
    redox_verdict = c_redox.get("verdict", "unknown")
    redox_summary = c_redox.get("summary", "redox not evaluated")
    redox_data = {
        "verdict": redox_verdict,
        "summary": redox_summary,
        "details": c_redox.get("details", {}),
    }

    # ------------------------------------------------------------------
    # 5. Solid-State Diffusion Kinetics & Tammann Boundary
    # ------------------------------------------------------------------
    from synthesis_planner.physics.kinetics.verification import verify_route_kinetics
    kin_report = verify_route_kinetics(
        target=target,
        precursors=precursors,
        T_C=T_C,
        duration_h=duration_h,
    )
    kin_data = kin_report.to_dict()
    kin_verdict = kin_report.verdict

    # ------------------------------------------------------------------
    # 6. Overall Physical Verification Status & Evidence Tier
    # ------------------------------------------------------------------
    has_hard_fail = any(v == "fail" for v in (verdict_ft, vol_verdict, redox_verdict)) or plausibility_fail
    has_disadvantage = known_disadvantage_0k or (status_ft == "known_disadvantage")
    all_pass = (status_ft == "favorable" and vol_verdict == "pass" and redox_verdict == "pass" and kin_verdict == "pass" and not has_disadvantage and not plausibility_fail)
    
    open_risks = []
    if plausibility_fail:
        open_risks.append(f"Chemical pathway plausibility violation: {plausibility_reason}")
    if kin_verdict == "fail":
        open_risks.append(f"Solid-state kinetics failure: {kin_report.summary}")
    elif kin_verdict == "warn":
        open_risks.append(f"Solid-state kinetics warning: {kin_report.summary}")
    if status_ft == "unknown":
        open_risks.append(f"Finite-T reaction thermodynamics unknown: missing tabulated ΔfG° for {missing_all_sources or missing_ft}")
    elif status_ft == "known_disadvantage":
        open_risks.append(f"Known thermodynamic disadvantage: {disadvantage_reason or summary_ft}")
    elif status_ft == "marginal":
        open_risks.append(f"Finite-T reaction slightly endothermic: {summary_ft}")
        
    if not target_in_mp:
        open_risks.append("Target phase unindexed in Materials Project 0 K DFT database (novel uncatalogued composition)")
    elif dft_0k_classification in ("metastable", "high_energy_metastable"):
        open_risks.append(f"Target is metastable at 0 K: Ehull = {ehull:.4f} eV/atom (heuristic warning)")

    if known_disadvantage_0k:
        open_risks.append(f"0 K DFT reaction endothermicity warning: {disadvantage_reason}")

    if vol_verdict == "unknown":
        open_risks.append("Volatility unquantified: high-temperature vapor species untabulated")
    elif vol_verdict == "warn":
        open_risks.append("Volatility warning: possible carrier gas loss or ampoule pressure")

    if redox_verdict == "unknown":
        open_risks.append("Redox unquantified: cation predominance data incomplete")
    elif redox_verdict == "warn":
        open_risks.append(f"Redox warning: {redox_summary}")

    if has_hard_fail:
        overall_status = "BLOCKED_PHYSICALLY_INADMISSIBLE"
    elif has_disadvantage:
        overall_status = "DISQUALIFIED_PHYSICAL_DISADVANTAGE"
    elif all_pass:
        overall_status = "FULLY_VERIFIED_PHYSICAL_PASS"
    else:
        overall_status = "ADMISSIBLE_REQUIRES_HUMAN_REVIEW"

    # Evidence Tiers strictly distinguish:
    # Tier 1: Proven finite-T reaction thermodynamics
    # Tier 2A: Materials Project 0 K ground state stable (on-hull)
    # Tier 2B: Materials Project 0 K metastable phase (catalogued in MP, near-hull or metastable)
    # Tier 3: Novel multinary composition uncatalogued in Materials Project
    if all_pass:
        confidence_tier = "Tier 1 (Tabulated Finite-T Reaction Thermodynamic Pass)"
    elif target_in_mp and dft_0k_classification == "stable" and not known_disadvantage_0k:
        confidence_tier = "Tier 2A (Materials Project 0 K Ground State Stable)"
    elif target_in_mp:
        confidence_tier = "Tier 2B (Materials Project 0 K Metastable Phase)"
    else:
        confidence_tier = "Tier 3 (Novel Phase Uncatalogued in Materials Project)"

    overall_data = {
        "status": overall_status,
        "confidence_tier": confidence_tier,
        "all_mandatory_checks_passed": all_pass,
        "known_thermodynamic_disadvantage": known_disadvantage_0k or (status_ft == "known_disadvantage"),
        "open_risks": open_risks,
    }

    return RouteVerificationReport(
        target=target,
        temperature_C=T_C,
        temperature_K=T_K,
        balanced_reaction=balanced_reaction,
        atmosphere={"kind": atmosphere_kind},
        finite_T_thermodynamics=finite_T_data,
        mp_0k_stability=mp_0k_data,
        volatility=vol_data,
        redox=redox_data,
        kinetics=kin_data,
        overall_verification=overall_data,
    )
