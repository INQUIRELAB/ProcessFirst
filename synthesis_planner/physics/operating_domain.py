"""Operating-Domain Enforcement, Open-System PVD Conservation Triage, and Growth Feasibility.

Enforces the scientifically defensible operating boundaries established for the frozen
Process-First architecture without silently bypassing physics gates or emitting
uncalibrated predictions:
  1. Out-of-domain abstention (Tier 4): unsupported solution/flux/CVT/quenching methods
     never silently fall back to `bulk_solid_state`.
  2. Open-system PVD/MBE conservation classification: strictly separates
     `quantitative_flux_conserved`, `source_available_flux_unconstrained` (conditional),
     and `unresolved_composition_feasibility` (rejected), without relaxing LP balance.
  3. ALD neural temperature suppression (`MAE = 317.4 C` hot bias) & curated
     `ald_precursor_properties.json` window resolution.
  4. Tier 3 exploratory-only handling (`molecular_beam_epitaxy` numeric T abstention) &
     calibrated conformal interval attachment (`q80` / `q90`).
  5. Post-clamping growth feasibility verification: clamping T to meet a substrate or
     equipment ceiling never falsely certifies growth feasibility.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from synthesis_planner.chem.formula import Composition, try_parse
from synthesis_planner.data.nomad_process_schema import NOMADMethodFamily

# Active trained in-domain NOMADMethodFamily values
SUPPORTED_IN_DOMAIN_METHODS: frozenset[str] = frozenset({
    NOMADMethodFamily.BULK_SOLID_STATE.value,
    NOMADMethodFamily.PULSED_LASER_DEPOSITION.value,
    NOMADMethodFamily.SPUTTER_DEPOSITION.value,
    NOMADMethodFamily.ATOMIC_LAYER_DEPOSITION.value,
    NOMADMethodFamily.MOLECULAR_BEAM_EPITAXY.value,
    NOMADMethodFamily.PHYSICAL_VAPOR_DEPOSITION_OTHER.value,
})

# Explicit Tier 4 out-of-domain synthesis regimes (solution, flux, transport, rapid quench, CVD)
OUT_OF_DOMAIN_METHODS: dict[str, str] = {
    "sol_gel": "Solution hydrolysis/condensation and gelation chemistry are outside the solid/vapor operating domain.",
    "hydrothermal": "Aqueous pressurized hydrothermal autoclaving and solubility equilibria are out of domain.",
    "solvothermal": "Non-aqueous solvothermal equilibria and solvent coordination are out of domain.",
    "coprecipitation": "Aqueous/solution precipitation equilibria (pH, Ksp) are out of domain.",
    "solution_preparation": "Wet-chemical solution synthesis is out of domain.",
    "flux": "Molten-flux solubility, liquidus phase relations, and slow crystal decanting are out of domain.",
    "molten_flux_growth": "Molten-flux solubility and crystal growth physics are out of domain.",
    "melt_or_flux_growth": "Melt/flux liquidus equilibria and crystal growth physics are out of domain.",
    "cvt": "Chemical vapor transport temperature-gradient mass transport is out of domain.",
    "chemical_vapor_transport": "Chemical vapor transport enthalpy-gradient equilibrium is out of domain.",
    "melt_quenching": "Rapid-quench cooling-rate glass/metastable formation kinetics are out of domain.",
    "quenching": "Critical cooling-rate quenching physics are out of domain.",
    "arc_or_induction_melting": "Arc/induction high-temperature liquidus melting is out of domain as a distinct process.",
    "chemical_vapor_deposition": "Thermal CVD boundary-layer gas-phase kinetics are not calibrated in the frozen model.",
    "mocvd": "MOCVD organometallic gas-phase decomposition kinetics are not calibrated in the frozen model.",
}

OUT_OF_DOMAIN_FORM_ALIASES: dict[str, str] = {
    "sol_gel": "sol_gel",
    "sol-gel": "sol_gel",
    "solution": "solution_preparation",
    "hydrothermal": "hydrothermal",
    "solvothermal": "solvothermal",
    "flux": "molten_flux_growth",
    "single_crystal_flux": "molten_flux_growth",
    "cvt": "chemical_vapor_transport",
    "vapor_transport": "chemical_vapor_transport",
    "quenched_glass": "melt_quenching",
    "glass_quench": "melt_quenching",
    "melt_quench": "melt_quenching",
    "arc_melted": "arc_or_induction_melting",
}

UNMAPPED_INDUSTRIAL_SUBSTRATES: frozenset[str] = frozenset({
    "eagle 2k",
    "eagle2000",
    "exg",
    "quartz",
    "fused silica",
    "corning",
})

ANION_FRAMEWORK_ELEMENTS: frozenset[str] = frozenset({"O", "S", "Se", "Te", "F", "Cl", "Br", "I", "N", "C", "H", "P"})
VOLATILE_ALLOWED_EXTRAS: frozenset[str] = frozenset({"O", "C", "H", "N", "S", "Cl", "F", "Br", "I"})
ADSORPTION_VOLATILE_ELEMENTS: frozenset[str] = frozenset({"S", "Se", "Te", "As", "P", "Sb", "I", "Br", "Cl", "F", "H"})

THERMO_BLOCK_THRESHOLD_KJ_PER_ATOM: float = 3.0
CLAMP_THERMO_THRESHOLD_KJ_PER_ATOM: float = 2.0

_DECOMPOSING_SALT_RE = re.compile(
    r"H\d+O|H9O5|H10SO9|H12\(NO6\)|H14SO11|\*H2O|CO3|NO3|\(NO6\)|SO4|SO5|S2O3|C2O4|\(C2O3\)|\(OH\)|\(HO\)|CH3COO|ClO[234]?|BrO[234]?|IO[234]?|BF4"
)
_MO_VAPOR_SOURCE_RE = re.compile(
    r"NMe2|NEt2|NiPr2|OiPr|OtBu|OEt|OMe|Cp|acac|tmhd|thd|hfac|tfac|dmamb|mmp|fod|cod|Me\d|Et\d|BH3|"
    r"TiCl4|TiF4|SiCl4|SiH4|WF6|AlCl3|TaCl5|NbCl5|HfCl4|ZrCl4|VOCl3|ReCl5|SnCl4|GeCl4|ZrCl2O"
)
_REACTIVE_CHAMBER_GAS_TOKENS: frozenset[str] = frozenset(
    {"o2", "o3", "o2 plasma", "h2o", "water", "nh3", "n2", "h2", "h2s", "ar", "o2/ar"}
)
_ALKALI_ALKALINE_METALS: frozenset[str] = frozenset({"Li", "Na", "K", "Rb", "Cs", "Ca", "Sr", "Ba"})
_PURE_NONMETALS: frozenset[str] = frozenset({"H", "C", "N", "O", "F", "S", "Cl", "Br", "I"})
_VOLATILE_HYDRIDE_BASES: frozenset[str] = frozenset({"B", "Al", "Ga", "Si", "Ge", "P", "As", "Sb"})

# Operating-domain tiering & split-conformal empirical calibration from operating_domain_uncertainty.json
METHOD_DOMAIN_SPEC: dict[str, dict[str, Any]] = {
    NOMADMethodFamily.BULK_SOLID_STATE.value: {
        "tier": "TIER_1_VERIFIED_RELIABLE",
        "temp_calibrated": True,
        "temp_range_C": [50.0, 2250.0],
        "pressure_mtorr_range": [1e-4, 1e7],
        "temp_conformal_q50_C": 132.74,
        "temp_conformal_q80_C": 277.65,
        "temp_conformal_q90_C": 398.627,
        "duration_factor_q50": 2.225,
        "duration_factor_q80": 5.678,
        "gpc_calibrated": False,
        "notes": "Calibrated split-conformal T (79.9% test cov @ q80; 90.8% @ q90).",
    },
    NOMADMethodFamily.PULSED_LASER_DEPOSITION.value: {
        "tier": "TIER_1_VERIFIED_RELIABLE",
        "temp_calibrated": True,
        "temp_range_C": [20.0, 1250.0],
        "pressure_mtorr_range": [1e-6, 2000.0],
        "temp_conformal_q50_C": 156.932,
        "temp_conformal_q80_C": 402.899,
        "temp_conformal_q90_C": 651.726,
        "duration_factor_q50": 1.457,
        "duration_factor_q80": 3.821,
        "gpc_calibrated": False,
        "notes": "Calibrated on held-out PLD test split (92.9% cov @ q80; 100% @ q90; -94.2 C bias).",
    },
    NOMADMethodFamily.SPUTTER_DEPOSITION.value: {
        "tier": "TIER_2_CONDITIONALLY_VALID",
        "temp_calibrated": True,
        "temp_range_C": [20.0, 950.0],
        "pressure_mtorr_range": [0.05, 500.0],
        "temp_conformal_q50_C": 150.0,
        "temp_conformal_q80_C": 253.301,
        "temp_conformal_q90_C": 319.115,
        "duration_factor_q50": 1.605,
        "duration_factor_q80": 2.438,
        "gpc_calibrated": False,
        "notes": "Conditional Tier 2: requires cation/flux triage, glow-discharge pressure [0.05, 500] mTorr & Q4 elemental-Tm guard.",
    },
    NOMADMethodFamily.ATOMIC_LAYER_DEPOSITION.value: {
        "tier": "TIER_2_CONDITIONALLY_VALID",
        "temp_calibrated": False,
        "temp_range_C": [40.0, 650.0],
        "pressure_mtorr_range": [1.0, 50000.0],
        "temp_suppression_reason": "Stage 1 neural predictor exhibits +309.1 C bias / 317.4 C MAE (+343.5 C test bias; 38.5% cov @ q80) on ALD and must not be recommended unconstrained.",
        "gpc_calibrated": True,
        "gpc_conformal_q50_A": 0.260,
        "gpc_conformal_q80_A": 0.516,
        "gpc_conformal_q90_A": 0.740,
        "notes": "Conditional Tier 2: requires curated ald_precursor_properties.json T window [40, 650] C & viscous pressure [1, 5e4] mTorr.",
    },
    NOMADMethodFamily.MOLECULAR_BEAM_EPITAXY.value: {
        "tier": "TIER_3_EXPLORATORY_ONLY",
        "temp_calibrated": False,
        "temp_range_C": [20.0, 1150.0],
        "pressure_mtorr_range": [1e-8, 1.0],
        "temp_suppression_reason": "Zero held-out numeric T/duration test calibration records (n_test = 0); qualitative source/oxidant chemistry only.",
        "gpc_calibrated": False,
        "notes": "Exploratory Tier 3: numeric T and duration are abstained; requires UHV ballistic regime <= 1.0 mTorr.",
    },
    NOMADMethodFamily.PHYSICAL_VAPOR_DEPOSITION_OTHER.value: {
        "tier": "TIER_3_EXPLORATORY_ONLY",
        "temp_calibrated": False,
        "temp_range_C": [20.0, 1200.0],
        "pressure_mtorr_range": [1e-6, 2000.0],
        "temp_suppression_reason": "Empirical held-out q80 coverage is 50% (n=4, T MAE 242.8 C); exploratory proposal only.",
        "gpc_calibrated": False,
        "notes": "Exploratory Tier 3: small calibration support and under-covered T intervals.",
    },
}


@dataclass
class DomainEligibilityDecision:
    eligible: bool
    tier: str
    status: str
    requested_method_or_form: str | None = None
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "eligible": self.eligible,
            "tier": self.tier,
            "status": self.status,
            "requested_method_or_form": self.requested_method_or_form,
            "reason": self.reason,
        }


def check_domain_eligibility(
    desired_product_form: str | None = None,
    override_method_family: str | None = None,
    allowed_methods: list[str] | tuple[str, ...] | set[str] | None = None,
) -> DomainEligibilityDecision:
    """Reject Tier 4 out-of-domain synthesis requests rather than silently falling back to ceramic."""
    form_key = (desired_product_form or "").strip().lower().replace(" ", "_")
    if form_key in OUT_OF_DOMAIN_FORM_ALIASES:
        mapped_ood = OUT_OF_DOMAIN_FORM_ALIASES[form_key]
        return DomainEligibilityDecision(
            eligible=False,
            tier="TIER_4_OUT_OF_DOMAIN",
            status="OUT_OF_DOMAIN_ABSTAINED",
            requested_method_or_form=desired_product_form,
            reason=OUT_OF_DOMAIN_METHODS[mapped_ood],
        )

    if override_method_family is not None:
        m_key = override_method_family.strip().lower().replace(" ", "_")
        if m_key in OUT_OF_DOMAIN_METHODS:
            return DomainEligibilityDecision(
                eligible=False,
                tier="TIER_4_OUT_OF_DOMAIN",
                status="OUT_OF_DOMAIN_ABSTAINED",
                requested_method_or_form=override_method_family,
                reason=OUT_OF_DOMAIN_METHODS[m_key],
            )
        if m_key not in SUPPORTED_IN_DOMAIN_METHODS:
            return DomainEligibilityDecision(
                eligible=False,
                tier="TIER_4_OUT_OF_DOMAIN",
                status="OUT_OF_DOMAIN_ABSTAINED",
                requested_method_or_form=override_method_family,
                reason=f"Method family '{override_method_family}' is outside the calibrated operating domain.",
            )

    if allowed_methods is not None:
        allowed_norm = [str(m).strip().lower().replace(" ", "_") for m in allowed_methods]
        in_domain = [m for m in allowed_norm if m in SUPPORTED_IN_DOMAIN_METHODS]
        ood_requested = [m for m in allowed_norm if m in OUT_OF_DOMAIN_METHODS]
        if not in_domain:
            if ood_requested:
                return DomainEligibilityDecision(
                    eligible=False,
                    tier="TIER_4_OUT_OF_DOMAIN",
                    status="OUT_OF_DOMAIN_ABSTAINED",
                    requested_method_or_form=", ".join(ood_requested),
                    reason=OUT_OF_DOMAIN_METHODS[ood_requested[0]],
                )
            return DomainEligibilityDecision(
                eligible=False,
                tier="TIER_4_OUT_OF_DOMAIN",
                status="NO_COMPATIBLE_EQUIPMENT",
                requested_method_or_form=", ".join(allowed_norm),
                reason="No supported in-domain equipment remains in allowed_methods.",
            )

    return DomainEligibilityDecision(eligible=True, tier="IN_DOMAIN_CANDIDATE", status="ELIGIBLE")


def parse_ald_temperature_range(raw: str | None) -> dict[str, Any] | None:
    """Parse AtomicLimits temperature_range strings (e.g. '75-250 C', 'Up to 325 C', '160 C')."""
    if not raw:
        return None
    s = str(raw).replace("\u00b0C", "C").replace("°C", "C").strip()
    opt_m = re.search(r"optimal\s+growth\s+at\s+(\d+(?:\.\d+)?)", s, re.I)
    opt_val = float(opt_m.group(1)) if opt_m else None

    rng_m = re.search(r"(\d+(?:\.\d+)?)\s*(?:C\s*)?(?:-|to)\s*(\d+(?:\.\d+)?)", s, re.I)
    if rng_m:
        lo, hi = float(rng_m.group(1)), float(rng_m.group(2))
        if lo > hi:
            lo, hi = hi, lo
        mid = opt_val if (opt_val is not None and lo <= opt_val <= hi) else 0.5 * (lo + hi)
        return {"min_T_C": lo, "max_T_C": hi, "recommended_T_C": round(mid, 1), "raw": raw}

    up_m = re.search(r"up\s+to\s+(\d+(?:\.\d+)?)", s, re.I)
    if up_m:
        hi = float(up_m.group(1))
        lo = min(100.0, 0.5 * hi)
        mid = min(250.0, 0.75 * hi)
        return {"min_T_C": lo, "max_T_C": hi, "recommended_T_C": round(mid, 1), "raw": raw}

    single_m = re.search(r"(\d+(?:\.\d+)?)\s*C", s, re.I)
    if single_m:
        val = float(single_m.group(1))
        return {"min_T_C": val, "max_T_C": val, "recommended_T_C": round(val, 1), "raw": raw}
    return None


def resolve_ald_temperature_window(
    stage1_T_C: float,
    matched_ald_records: list[dict[str, Any]],
    substrate_compat: dict[str, Any],
    max_temp_C: float | None = None,
) -> dict[str, Any]:
    """Enforce operating-domain rule: suppress biased Stage 1 ALD neural T (MAE 317.4 C)."""
    parsed_windows = []
    for rec in matched_ald_records:
        w = parse_ald_temperature_range(rec.get("temperature_range"))
        if w is not None:
            parsed_windows.append((rec.get("precursor", "unknown"), w))

    suppressed_neural = round(float(stage1_T_C), 1)
    if not parsed_windows:
        return {
            "status": "ABSTAINED_UNRELIABLE_NEURAL_ALD_TEMP",
            "abstained": True,
            "recommended_T_C": None,
            "recommended_T_range_C": None,
            "source": "abstained_no_curated_ald_window",
            "suppressed_neural_T_C": suppressed_neural,
            "suppression_reason": METHOD_DOMAIN_SPEC[NOMADMethodFamily.ATOMIC_LAYER_DEPOSITION.value]["temp_suppression_reason"],
        }

    lo = max(w["min_T_C"] for _, w in parsed_windows)
    hi = min(w["max_T_C"] for _, w in parsed_windows)
    if lo > hi:
        # Disjoint multi-precursor ALD windows -> use overlapping span union median conservatively flagged
        lo = min(w["min_T_C"] for _, w in parsed_windows)
        hi = max(w["max_T_C"] for _, w in parsed_windows)
    cap = max_temp_C
    sub_cap = substrate_compat.get("max_safe_T_C")
    eff_cap = min(x for x in (cap, sub_cap) if x is not None) if (cap is not None or sub_cap is not None) else None

    if eff_cap is not None and lo > eff_cap:
        return {
            "status": "ABSTAINED_ALD_WINDOW_EXCEEDS_TEMP_CEILING",
            "abstained": True,
            "recommended_T_C": None,
            "recommended_T_range_C": [round(lo, 1), round(hi, 1)],
            "source": "ald_precursor_properties.json",
            "suppressed_neural_T_C": suppressed_neural,
            "suppression_reason": f"Curated ALD window [{lo:.0f}, {hi:.0f}] C exceeds thermal ceiling {eff_cap:.0f} C.",
        }

    eff_hi = min(hi, eff_cap - 25.0) if (eff_cap is not None and hi > eff_cap) else hi
    eff_hi = max(lo, eff_hi)
    rec_vals = [w["recommended_T_C"] for _, w in parsed_windows if lo <= w["recommended_T_C"] <= eff_hi]
    rec_t = round(sum(rec_vals) / len(rec_vals), 1) if rec_vals else round(0.5 * (lo + eff_hi), 1)

    return {
        "status": "CURATED_ALD_WINDOW_OVERRIDE",
        "abstained": False,
        "recommended_T_C": rec_t,
        "recommended_T_range_C": [round(lo, 1), round(eff_hi, 1)],
        "source": "ald_precursor_properties.json",
        "matched_precursors": [p for p, _ in parsed_windows],
        "suppressed_neural_T_C": suppressed_neural,
        "suppression_reason": "Replaced Stage 1 neural ALD T (317.4 C MAE hot bias) with curated ALD precursor window.",
    }


def _active_chamber_supplied_elements(atmosphere_kind: str) -> set[str]:
    """Identify reactive non-metal elements actively supplied by the chamber gas environment."""
    atm = (atmosphere_kind or "").strip().lower()
    supplied: set[str] = set()
    if any(tok in atm for tok in ("oxygen", "air", "o2", "o3", "ozone", "h2o", "water")):
        supplied.add("O")
    if any(tok in atm for tok in ("nitrogen", "n2", "nh3")):
        supplied.add("N")
    if any(tok in atm for tok in ("h2s", "sulfide", "sulfur")):
        supplied.add("S")
    if any(tok in atm for tok in ("h2", "forming", "reduc", "nh3", "h2o")):
        supplied.add("H")
    return supplied


def _extract_el_fractions(formula: str, cations_only: bool = True) -> dict[str, float] | None:
    p, _ = try_parse(formula)
    if p is None:
        return None
    d = p.composition.get_el_amt_dict()
    if cations_only:
        sub = {k: float(v) for k, v in d.items() if k not in ANION_FRAMEWORK_ELEMENTS}
        if not sub:
            sub = {k: float(v) for k, v in d.items()}
    else:
        sub = {k: float(v) for k, v in d.items()}
    tot = sum(sub.values())
    if tot <= 0:
        return None
    return {k: v / tot for k, v in sub.items()}


def normalize_reaction_energy_basis(
    delta_G_kJ: float | None,
    target: str,
    T_K: float,
    reaction_scale_factor: float = 1.0,
) -> dict[str, Any]:
    """Express reaction free energy on a constant-scaling-invariant per-atom basis."""
    if delta_G_kJ is None:
        return {
            "basis": "kJ_per_mol_target_atoms",
            "n_target_atoms": None,
            "delta_G_kJ_per_mol_atom": None,
            "dimensionless_dG_per_atom_RT": None,
            "thermo_blocked": False,
        }
    p_t, _ = try_parse(target)
    n_atoms = float(p_t.composition.num_atoms) if p_t is not None else 1.0
    scale = max(float(reaction_scale_factor), 1e-9)
    denom = max(n_atoms * scale, 1.0)
    dg_per_atom = float(delta_G_kJ) / denom
    rt_kj = max(0.008314462618 * max(float(T_K), 298.15), 1e-6)
    return {
        "basis": "kJ_per_mol_target_atoms",
        "n_target_atoms": round(n_atoms, 4),
        "delta_G_kJ_per_mol_atom": round(dg_per_atom, 4),
        "dimensionless_dG_per_atom_RT": round(dg_per_atom / rt_kj, 4),
        "thermo_blocked": bool(dg_per_atom > THERMO_BLOCK_THRESHOLD_KJ_PER_ATOM),
    }


def _classify_single_source_chemistry(raw: str) -> tuple[str, set[str]]:
    """Classify a single precursor token via IUPAC ligands + stoichiometric composition chemistry."""
    s = str(raw).strip()
    is_mo_regex = bool(_MO_VAPOR_SOURCE_RE.search(s))
    is_salt_regex = bool(_DECOMPOSING_SALT_RE.search(s))
    p_parsed, _ = try_parse(s)
    els = set(p_parsed.elements) if p_parsed else set()
    el_amt = {k: float(v) for k, v in p_parsed.composition.get_el_amt_dict().items()} if p_parsed else {}

    n_C = el_amt.get("C", 0.0)
    n_H = el_amt.get("H", 0.0)
    n_O = el_amt.get("O", 0.0)
    n_N = el_amt.get("N", 0.0)
    n_S = el_amt.get("S", 0.0)
    n_F = el_amt.get("F", 0.0)
    n_B = el_amt.get("B", 0.0)
    has_metal = bool(els - _PURE_NONMETALS)

    # 1. Volatile metalorganics, alkoxides, beta-diketonates, carbonyls, volatile hydrides/halides
    is_folded_organometallic = (
        ("C" in els and "H" in els and n_C >= 3.0 and n_H >= 6.0)
        or (not has_metal and els <= _PURE_NONMETALS and "C" in els and "H" in els)
    )
    is_volatile_hydride = (
        ("H" in els)
        and ("O" not in els)
        and n_H >= 3.0
        and els <= (_VOLATILE_HYDRIDE_BASES | {"H", "N", "C", "F", "Cl", "Br"})
        and (n_B + el_amt.get("Si", 0.0) + el_amt.get("Ge", 0.0) + el_amt.get("Al", 0.0) >= 1.0)
    )
    if is_mo_regex or is_folded_organometallic or is_volatile_hydride:
        return "volatile_mo_or_hydride", els

    # 2. Hydrated, hydroxide, oxyanion, ammonium, amide, or fluoroborate decomposing salts
    is_ho_hydrate_or_hydroxide = ("H" in els and "O" in els)
    is_carbonate_oxalate_salt = ("C" in els and "O" in els and (has_metal or "H" in els) and (n_O / max(n_C, 1e-9)) >= 1.5 and n_O >= 2.0)
    is_nitrate_nitrite_salt = ("N" in els and "O" in els and (n_O / max(n_N, 1e-9)) >= 2.0 and n_O >= 2.0)
    is_sulfate_persulfate_salt = ("S" in els and "O" in els and (n_O / max(n_S, 1e-9)) >= 3.0)
    is_halate_perhalate_salt = (
        bool(els & {"Cl", "Br", "I"})
        and "O" in els
        and n_O >= 2.0
        and any((n_O / el_amt[h]) >= 2.0 for h in ("Cl", "Br", "I") if h in el_amt and el_amt[h] > 0)
    )
    is_ammonium_amide_salt = ("N" in els and "H" in els and "O" not in els)
    is_fluoroborate_salt = ("B" in els and "F" in els and n_F >= 4.0 and has_metal)

    if (
        is_salt_regex
        or is_ho_hydrate_or_hydroxide
        or is_carbonate_oxalate_salt
        or is_nitrate_nitrite_salt
        or is_sulfate_persulfate_salt
        or is_halate_perhalate_salt
        or is_ammonium_amide_salt
        or is_fluoroborate_salt
    ):
        return "decomposing_salt", els

    return "condensed_solid_or_metal", els


def classify_method_precursor_compatibility(
    precursors: list[str] | tuple[str, ...],
    method_family: str,
    atmosphere_kind: str = "air",
    pressure_mtorr: float | None = None,
) -> dict[str, Any]:
    """Enforce method-specific source compatibility across the full chemical precursor space."""
    mf = str(method_family)
    atm_low = (atmosphere_kind or "").strip().lower()
    source_profiles: list[dict[str, Any]] = []
    rejection_reasons: list[str] = []
    has_ald_volatile = False
    has_cation_source = False

    for raw in precursors:
        s = str(raw).strip()
        low = s.lower()
        if not s:
            continue
        if low in _REACTIVE_CHAMBER_GAS_TOKENS or low.endswith("plasma") or low.endswith("radical"):
            source_profiles.append({
                "precursor": s,
                "source_class": "reactive_chamber_gas_or_oxidant",
                "role": "direct_deposition_co_reactant",
                "compatible_with_method": not (mf == NOMADMethodFamily.PULSED_LASER_DEPOSITION.value and low in ("h2o", "water")),
            })
            if mf == NOMADMethodFamily.PULSED_LASER_DEPOSITION.value and low in ("h2o", "water"):
                rejection_reasons.append(f"INCOMPATIBLE_PRECURSOR_FOR_PLD({s}:water_vapor)")
            continue

        chem_kind, els = _classify_single_source_chemistry(s)
        if els - ANION_FRAMEWORK_ELEMENTS:
            has_cation_source = True

        if chem_kind == "volatile_mo_or_hydride":
            has_ald_volatile = True
            ok_vapor = mf in (
                NOMADMethodFamily.ATOMIC_LAYER_DEPOSITION.value,
                NOMADMethodFamily.MOLECULAR_BEAM_EPITAXY.value,
            )
            source_profiles.append({
                "precursor": s,
                "source_class": "volatile_metalorganic_or_covalent_halide",
                "role": "direct_vapor_chemisorption_source" if ok_vapor else "incompatible_volatile_source_for_solid_target_pvd",
                "compatible_with_method": ok_vapor,
            })
            if not ok_vapor and mf in (
                NOMADMethodFamily.PULSED_LASER_DEPOSITION.value,
                NOMADMethodFamily.SPUTTER_DEPOSITION.value,
                NOMADMethodFamily.PHYSICAL_VAPOR_DEPOSITION_OTHER.value,
            ):
                rejection_reasons.append(f"INCOMPATIBLE_VOLATILE_MO_FOR_SOLID_TARGET_PVD({s})")
        elif chem_kind == "decomposing_salt":
            ok_salt = (mf == NOMADMethodFamily.BULK_SOLID_STATE.value)
            source_profiles.append({
                "precursor": s,
                "source_class": "hydrated_or_thermally_labile_salt",
                "role": "solid_state_feedstock" if ok_salt else "target_fabrication_feedstock_only",
                "compatible_with_method": ok_salt,
            })
            if not ok_salt:
                rejection_reasons.append(f"INCOMPATIBLE_DECOMPOSING_SALT_FOR_DEPOSITION({s}:target_feedstock_only)")
        elif els and len(els) == 1 and els <= _ALKALI_ALKALINE_METALS:
            high_o2_pld = (
                mf == NOMADMethodFamily.PULSED_LASER_DEPOSITION.value
                and ("air" in atm_low or "oxygen" in atm_low or "o2" in atm_low)
                and (pressure_mtorr is None or float(pressure_mtorr) > 1000.0)
            )
            source_profiles.append({
                "precursor": s,
                "source_class": "reactive_alkali_alkaline_metal",
                "role": "direct_deposition_source" if not high_o2_pld else "incompatible_unpassivated_metal_high_pO2_pld",
                "compatible_with_method": not high_o2_pld,
            })
            if high_o2_pld:
                rejection_reasons.append(f"INCOMPATIBLE_UNPASSIVATED_METAL_HIGH_PO2_PLD({s})")
        else:
            ok_solid = (mf != NOMADMethodFamily.ATOMIC_LAYER_DEPOSITION.value)
            source_profiles.append({
                "precursor": s,
                "source_class": "condensed_ceramic_or_refractory_solid",
                "role": "direct_deposition_target_or_effusion_source" if ok_solid else "non_volatile_solid_insufficient_ald_vapor_pressure",
                "compatible_with_method": ok_solid,
            })

    if mf == NOMADMethodFamily.ATOMIC_LAYER_DEPOSITION.value and has_cation_source and not has_ald_volatile:
        rejection_reasons.append("INCOMPATIBLE_NON_VOLATILE_SOLID_FOR_ALD")

    return {
        "compatible": len(rejection_reasons) == 0,
        "method_family": mf,
        "rejection_reasons": rejection_reasons,
        "source_profiles": source_profiles,
    }


def evaluate_method_condition_domain(
    method_family: str,
    T_C: float | None,
    pressure_mtorr: float | None,
    atmosphere_kind: str = "air",
    temp_abstained: bool = False,
) -> dict[str, Any]:
    """Enforce final method-specific pressure and temperature condition-domain bounds."""
    mf = str(method_family)
    spec = METHOD_DOMAIN_SPEC.get(mf, {})
    t_rng = spec.get("temp_range_C")
    p_rng = spec.get("pressure_mtorr_range")
    violations: list[str] = []

    if pressure_mtorr is not None and p_rng is not None:
        p_val = float(pressure_mtorr)
        if p_val <= 0.0 or p_val < float(p_rng[0]) or p_val > float(p_rng[1]):
            violations.append(
                f"CONDITION_DOMAIN_VIOLATION:PRESSURE_OUT_OF_METHOD_ENVELOPE({mf}:{p_val:.4g}_mTorr_not_in_[{p_rng[0]:.4g},{p_rng[1]:.4g}])"
            )

    if (not temp_abstained) and T_C is not None and t_rng is not None:
        t_val = float(T_C)
        if t_val < float(t_rng[0]) or t_val > float(t_rng[1]):
            violations.append(
                f"CONDITION_DOMAIN_VIOLATION:TEMP_OUT_OF_METHOD_ENVELOPE({mf}:{t_val:.1f}C_not_in_[{t_rng[0]:.0f},{t_rng[1]:.0f}])"
            )

    return {
        "within_domain": len(violations) == 0,
        "method_family": mf,
        "temp_range_C": t_rng,
        "pressure_mtorr_range": p_rng,
        "violations": violations,
    }


def classify_open_system_pvd_conservation(
    target: str,
    expanded_precursors: list[str],
    lp_balanced_ok: bool,
    atmosphere_kind: str,
    method_family: str,
    source_fluxes: dict[str, float] | None = None,
    incorporation_efficiencies: dict[str, float] | None = None,
    adsorption_controlled: bool | None = None,
) -> dict[str, Any]:
    """Classify open-system PVD/MBE conservation strictly without weakening stoichiometric gating.

    Distinguishes:
      - missing flux specification vs explicit zero measured flux vs negative flux
      - incident arrival flux vs sticking-weighted incorporated composition
      - excess volatile chalcogen/pnictide/halide sources in adsorption-controlled growth
    """
    p_t, _ = try_parse(target)
    if p_t is None:
        return {
            "conservation_status": "unresolved_composition_feasibility",
            "accepted": False,
            "conditionally_accepted": False,
            "missing_cations": [],
            "unbacked_anions": [],
            "foreign_contaminants": [],
            "flux_verified": False,
            "rejection_reason": "UNPARSEABLE_TARGET_FORMULA",
            "note": "Target formula could not be chemically parsed.",
        }

    t_els = set(p_t.elements)
    t_cations = {e for e in t_els if e not in ANION_FRAMEWORK_ELEMENTS}
    t_anions = t_els & ANION_FRAMEWORK_ELEMENTS

    source_els_by_prec: list[tuple[str, set[str]]] = []
    all_source_els: set[str] = set()
    for prec in expanded_precursors:
        pp, _ = try_parse(prec)
        if pp is None:
            return {
                "conservation_status": "unresolved_composition_feasibility",
                "accepted": False,
                "conditionally_accepted": False,
                "missing_cations": [],
                "unbacked_anions": [],
                "foreign_contaminants": [prec],
                "flux_verified": False,
                "rejection_reason": "UNPARSEABLE_PVD_SOURCE",
                "note": f"Could not parse source formula '{prec}'.",
            }
        els = set(pp.elements)
        source_els_by_prec.append((prec, els))
        all_source_els.update(els)

    chamber_els = _active_chamber_supplied_elements(atmosphere_kind)
    missing_cations = sorted(t_cations - all_source_els)
    unbacked_anions = sorted(t_anions - (all_source_els | chamber_els))
    foreign_contaminants = sorted(all_source_els - (t_els | VOLATILE_ALLOWED_EXTRAS))

    if missing_cations or unbacked_anions or foreign_contaminants:
        reasons = []
        if missing_cations:
            reasons.append(f"MISSING_SOURCE_ELEMENTS({','.join(missing_cations)})")
        if unbacked_anions:
            reasons.append(f"UNBACKED_CHAMBER_ANIONS({','.join(unbacked_anions)})")
        if foreign_contaminants:
            reasons.append(f"FOREIGN_CONTAMINANT_ELEMENTS({','.join(foreign_contaminants)})")
        return {
            "conservation_status": "unresolved_composition_feasibility",
            "accepted": False,
            "conditionally_accepted": False,
            "missing_cations": missing_cations,
            "unbacked_anions": unbacked_anions,
            "foreign_contaminants": foreign_contaminants,
            "chamber_supplied_anions": sorted(chamber_els),
            "flux_verified": False,
            "rejection_reason": "; ".join(reasons),
            "note": "Open-system source/atmosphere elemental inventory cannot form the target composition.",
        }

    # Case 1: Explicit source arrival fluxes provided -> test incident vs incorporated composition
    # and distinguish missing keys, zero measured flux, & adsorption-controlled volatile excess.
    non_chamber_anions = t_anions - chamber_els
    tracked_els = (t_cations | non_chamber_anions) or t_els
    if source_fluxes is not None and tracked_els:
        incident_flux: dict[str, float] = {el: 0.0 for el in tracked_els}
        incorporated_flux: dict[str, float] = {el: 0.0 for el in tracked_els}
        missing_flux_els: set[str] = set()
        zero_flux_els: set[str] = set()
        neg_flux_els: set[str] = set()

        for raw_p, els in source_els_by_prec:
            tracked_p = els & tracked_els
            if not tracked_p:
                continue
            matched_key = None
            flux_val = None
            found_key = False
            for k, v in source_fluxes.items():
                pk, _ = try_parse(k)
                pk_els = set(pk.elements) if pk else set()
                if k == raw_p or (pk_els == els and k.lower() == raw_p.lower()):
                    found_key = True
                    matched_key = k
                    flux_val = None if v is None else float(v)
                    break
            if not found_key or flux_val is None:
                missing_flux_els.update(tracked_p)
                continue
            if flux_val < 0.0:
                neg_flux_els.update(tracked_p)
                continue
            if flux_val == 0.0:
                zero_flux_els.update(tracked_p)
                continue

            pp, _ = try_parse(raw_p)
            d_p = pp.composition.get_el_amt_dict() if pp else {}
            src_alpha = None
            if incorporation_efficiencies:
                for ak, av in incorporation_efficiencies.items():
                    if ak == raw_p or ak == matched_key or ak.lower() == raw_p.lower():
                        src_alpha = max(0.0, min(1.0, float(av)))
                        break
            for el in tracked_p:
                el_alpha = src_alpha
                if el_alpha is None and incorporation_efficiencies and el in incorporation_efficiencies:
                    el_alpha = max(0.0, min(1.0, float(incorporation_efficiencies[el])))
                alpha = 1.0 if el_alpha is None else el_alpha
                amt = flux_val * float(d_p.get(el, 0.0))
                incident_flux[el] += amt
                incorporated_flux[el] += amt * alpha

        if neg_flux_els:
            return {
                "conservation_status": "unresolved_composition_feasibility",
                "accepted": False,
                "conditionally_accepted": False,
                "missing_flux_elements": sorted(missing_flux_els),
                "measured_zero_flux_elements": sorted(zero_flux_els),
                "flux_verified": False,
                "rejection_reason": f"NEGATIVE_SOURCE_FLUX({','.join(sorted(neg_flux_els))})",
                "note": "Negative arrival flux is physically invalid.",
            }
        if zero_flux_els:
            return {
                "conservation_status": "unresolved_composition_feasibility",
                "accepted": False,
                "conditionally_accepted": False,
                "missing_cations": [el for el in sorted(zero_flux_els) if el in t_cations],
                "unbacked_anions": [el for el in sorted(zero_flux_els) if el in non_chamber_anions],
                "missing_flux_elements": sorted(missing_flux_els),
                "measured_zero_flux_elements": sorted(zero_flux_els),
                "foreign_contaminants": [],
                "flux_verified": False,
                "rejection_reason": f"INSUFFICIENT_SOURCE_FLUX_SPECIFICATION:ZERO_MEASURED_FLUX({','.join(sorted(zero_flux_els))})",
                "note": "Explicit zero measured flux confirms no atomic delivery from shuttered/inactive source.",
            }
        rem_missing = sorted(el for el in missing_flux_els if incident_flux[el] <= 0.0)
        tot_inc = sum(incorporated_flux.values())
        if tot_inc <= 0.0 or rem_missing:
            return {
                "conservation_status": "unresolved_composition_feasibility",
                "accepted": False,
                "conditionally_accepted": False,
                "missing_cations": [el for el in rem_missing if el in t_cations],
                "unbacked_anions": [el for el in rem_missing if el in non_chamber_anions],
                "missing_flux_elements": rem_missing,
                "measured_zero_flux_elements": [],
                "foreign_contaminants": [],
                "flux_verified": False,
                "rejection_reason": f"INSUFFICIENT_SOURCE_FLUX_SPECIFICATION:MISSING_FLUX({','.join(rem_missing)})",
                "note": "Provided source_fluxes omit required cation or non-chamber anion arrival flux.",
            }

        t_dict = p_t.composition.get_el_amt_dict()
        t_tracked_tot = sum(float(t_dict.get(el, 0.0)) for el in tracked_els)
        target_fracs = {el: float(t_dict.get(el, 0.0)) / max(t_tracked_tot, 1e-12) for el in tracked_els}
        tot_incident = sum(incident_flux.values())
        incident_fracs = {el: round(incident_flux[el] / max(tot_incident, 1e-12), 4) for el in tracked_els}
        inc_fracs = {el: incorporated_flux[el] / tot_inc for el in tracked_els}

        # Partition sticking-limited elements vs adsorption-controlled volatile excess species
        ads_on = (method_family == NOMADMethodFamily.MOLECULAR_BEAM_EPITAXY.value) if adsorption_controlled is None else bool(adsorption_controlled)
        volatile_ads_els = {el for el in non_chamber_anions if el in ADSORPTION_VOLATILE_ELEMENTS}
        if ads_on:
            volatile_ads_els |= (t_els & ADSORPTION_VOLATILE_ELEMENTS)
        lattice_els = sorted(tracked_els - volatile_ads_els) or sorted(t_cations)

        # 1. Sticking-limited cation / lattice ratios must match incorporated target ratios tightly
        tot_lat_t = sum(float(t_dict.get(el, 0.0)) for el in lattice_els)
        tot_lat_inc = sum(incorporated_flux[el] for el in lattice_els)
        lat_ok = True
        max_abs_err = 0.0
        if lattice_els and tot_lat_inc > 0 and tot_lat_t > 0:
            for el in lattice_els:
                t_f = float(t_dict.get(el, 0.0)) / tot_lat_t
                i_f = incorporated_flux[el] / tot_lat_inc
                abs_e = abs(i_f - t_f)
                rel_e = abs_e / max(t_f, 1e-9)
                max_abs_err = max(max_abs_err, abs_e)
                if abs_e > 0.05 or rel_e > 0.25:
                    lat_ok = False

        # 2. Check volatile species: deficit ALWAYS fails; controlled excess allowed when adsorption_controlled
        # (defaults True in MBE chalcogenide/pnictide/oxide growth, or explicitly enabled via adsorption_controlled / incorporation_efficiencies).
        excess_vol: dict[str, float] = {}
        vol_ok = True
        ref_scale = (tot_lat_inc / max(tot_lat_t, 1e-12)) if (lattice_els and tot_lat_t > 0) else (tot_inc / max(t_tracked_tot, 1e-12))
        for el in sorted(volatile_ads_els & tracked_els):
            req_amt = float(t_dict.get(el, 0.0)) * ref_scale
            sup_amt = incorporated_flux[el]
            ratio_v = sup_amt / max(req_amt, 1e-12)
            allow_excess = ads_on or (incorporation_efficiencies is not None)
            if ratio_v < 0.85 or (not allow_excess and ratio_v > 1.25):
                vol_ok = False
                max_abs_err = max(max_abs_err, abs(inc_fracs[el] - target_fracs.get(el, 0.0)))
            elif ratio_v > 1.25:
                if ratio_v <= 25.0:
                    excess_vol[el] = round(ratio_v, 3)
                else:
                    vol_ok = False
                    max_abs_err = max(max_abs_err, abs(inc_fracs[el] - target_fracs.get(el, 0.0)))

        # If all tracked elements are compared without excess volatile override, verify global stoichiometry
        if not volatile_ads_els:
            max_abs_err = max(abs(inc_fracs[el] - target_fracs.get(el, 0.0)) for el in tracked_els)
            max_rel_err = max(
                abs(inc_fracs[el] - target_fracs.get(el, 1e-9)) / max(target_fracs.get(el, 1e-9), 1e-9)
                for el in tracked_els
            )
            flux_ok = (max_abs_err <= 0.05) and (max_rel_err <= 0.25)
        else:
            flux_ok = lat_ok and vol_ok

        if flux_ok:
            cons_lbl = "adsorption_controlled_flux_conserved" if excess_vol else "quantitative_flux_conserved"
            return {
                "conservation_status": cons_lbl,
                "accepted": True,
                "conditionally_accepted": False,
                "missing_cations": [],
                "unbacked_anions": [],
                "missing_flux_elements": [],
                "measured_zero_flux_elements": [],
                "foreign_contaminants": [],
                "chamber_supplied_anions": sorted(chamber_els),
                "flux_verified": True,
                "adsorption_controlled": bool(excess_vol or ads_on),
                "excess_volatile_sources": excess_vol,
                "incident_flux_fractions": incident_fracs,
                "incorporated_composition_fractions": {el: round(inc_fracs[el], 4) for el in tracked_els},
                "flux_max_abs_fraction_err": round(max_abs_err, 4),
                "rejection_reason": None,
                "note": (
                    f"Adsorption-controlled growth verified: sticking-limited lattice ratios conserved with self-regulated volatile overpressure ({excess_vol})."
                    if excess_vol else
                    "Quantitative arrival flux & incorporated stoichiometry satisfy target ratios."
                ),
            }
        return {
            "conservation_status": "unresolved_composition_feasibility",
            "accepted": False,
            "conditionally_accepted": False,
            "missing_cations": [],
            "unbacked_anions": sorted(non_chamber_anions),
            "missing_flux_elements": [],
            "measured_zero_flux_elements": [],
            "foreign_contaminants": [],
            "chamber_supplied_anions": sorted(chamber_els),
            "flux_verified": False,
            "adsorption_controlled": ads_on,
            "incident_flux_fractions": incident_fracs,
            "incorporated_composition_fractions": {el: round(inc_fracs[el], 4) for el in tracked_els},
            "flux_max_abs_fraction_err": round(max_abs_err, 4),
            "rejection_reason": f"FLUX_STOICHIOMETRY_MISMATCH(max_abs_frac_err={max_abs_err:.3f})",
            "note": "Explicit source arrival/incorporated fluxes conflict with target stoichiometry or show volatile deficit.",
        }

    # Case 2: Single non-volatile target / single cation degree of freedom + closed LP stoichiometry
    cation_bearing_sources = [prec for prec, els in source_els_by_prec if (els & t_cations)]
    if lp_balanced_ok and len(cation_bearing_sources) <= 1:
        return {
            "conservation_status": "quantitative_flux_conserved",
            "accepted": True,
            "conditionally_accepted": False,
            "missing_cations": [],
            "unbacked_anions": [],
            "foreign_contaminants": [],
            "chamber_supplied_anions": sorted(chamber_els),
            "flux_verified": True,
            "rejection_reason": None,
            "note": "Single-target or single-cation-source stoichiometry closed without free inter-source flux degrees of freedom.",
        }

    # Anion budget verification when reactive chamber gas does not supply target anion X
    unbacked_deficits: list[str] = []
    if not lp_balanced_ok:
        # Check disjoint-cation stoichiometry anion delivery bound (cannot synthesize extra X from inert/vacuum)
        t_dict = p_t.composition.get_el_amt_dict()
        cat_to_sources: dict[str, list[tuple[str, dict[str, float]]]] = {c: [] for c in t_cations}
        for prec, els in source_els_by_prec:
            pp_s, _ = try_parse(prec)
            d_s = pp_s.composition.get_el_amt_dict() if pp_s else {}
            for c in els & t_cations:
                cat_to_sources[c].append((prec, d_s))
        if t_cations and all(len(v) == 1 for v in cat_to_sources.values()):
            # Unique source per cation determines exact source weights nu_s
            source_nu: dict[str, float] = {}
            source_dicts: dict[str, dict[str, float]] = {}
            consistent_multi = True
            for c, items in cat_to_sources.items():
                sname, sd = items[0]
                nu_req = float(t_dict.get(c, 0.0)) / max(float(sd.get(c, 0.0)), 1e-12)
                if sname in source_nu and abs(source_nu[sname] - nu_req) > 1e-4:
                    consistent_multi = False
                source_nu[sname] = max(source_nu.get(sname, 0.0), nu_req)
                source_dicts[sname] = sd
            if consistent_multi:
                for an in sorted(t_anions - chamber_els):
                    supplied_an = sum(source_nu[sn] * float(source_dicts[sn].get(an, 0.0)) for sn in source_nu)
                    if supplied_an + 1e-4 < float(t_dict.get(an, 0.0)):
                        unbacked_deficits.append(f"{an}({supplied_an:.2f}<{float(t_dict.get(an, 0.0)):.2f})")

    if unbacked_deficits:
        return {
            "conservation_status": "unresolved_composition_feasibility",
            "accepted": False,
            "conditionally_accepted": False,
            "missing_cations": [],
            "unbacked_anions": unbacked_deficits,
            "foreign_contaminants": [],
            "chamber_supplied_anions": sorted(chamber_els),
            "flux_verified": False,
            "rejection_reason": f"ANION_DEFICIT_WITHOUT_REACTIVE_GAS({','.join(unbacked_deficits)})",
            "note": "Sources contain insufficient anion inventory and chamber atmosphere supplies no reactive gas.",
        }

    # Case 3: Multi-source co-deposition or LP-unbalanced off-stoichiometric inventory without explicit fluxes
    return {
        "conservation_status": "source_available_flux_unconstrained",
        "accepted": False,
        "conditionally_accepted": True,
        "missing_cations": [],
        "unbacked_anions": [],
        "foreign_contaminants": [],
        "chamber_supplied_anions": sorted(chamber_els),
        "flux_verified": False,
        "n_cation_sources": len(cation_bearing_sources),
        "rejection_reason": "OPEN_SYSTEM_FLUX_UNCONSTRAINED",
        "note": (
            f"All target cations ({', '.join(sorted(t_cations))}) and anions are supplied by {len(cation_bearing_sources)} source(s)/chamber, "
            "but quantitative deposition flux/power ratios are unconstrained; conditional recommendation requires flux calibration."
        ),
    }


def evaluate_clamped_growth_feasibility(
    method_family: str,
    requested_T_C: float,
    effective_T_C: float,
    temperature_clamped: bool,
    substrate_compat: dict[str, Any],
    homologous_T_over_Tm: float | None = None,
    delta_G_eff_kJ_mol: float | None = None,
    kinetics_dict: dict[str, Any] | None = None,
    ald_window_info: dict[str, Any] | None = None,
    target: str | None = None,
) -> dict[str, Any]:
    """Verify explicitly whether post-clamping T_eff_C remains physically viable for crystal growth."""
    clamp_delta = max(0.0, float(requested_T_C) - float(effective_T_C))
    req_K = max(float(requested_T_C) + 273.15, 298.15)
    eff_K = max(float(effective_T_C) + 273.15, 298.15)

    # Check substrate ceiling mapping status first
    sub_name = str(substrate_compat.get("substrate") or "").strip().lower()
    sub_ceiling_status = "UNSPECIFIED"
    if substrate_compat.get("specified"):
        if substrate_compat.get("max_safe_T_C") is not None:
            sub_ceiling_status = "MAPPED_WITHIN_CEILING" if substrate_compat.get("compatible", True) else "EXCEEDS_MAPPED_CEILING"
        elif any(u in sub_name for u in UNMAPPED_INDUSTRIAL_SUBSTRATES):
            sub_ceiling_status = "UNMAPPED_INDUSTRIAL_SUBSTRATE"
        else:
            sub_ceiling_status = "UNMAPPED_CUSTOM_SUBSTRATE"

    if not temperature_clamped:
        return {
            "growth_feasible": True,
            "feasibility_status": "UNCLAMPED_FEASIBLE",
            "temperature_clamped": False,
            "clamp_delta_C": 0.0,
            "substrate_ceiling_status": sub_ceiling_status,
            "note": "Process temperature was not clamped by substrate or equipment ceilings.",
        }

    # Evaluate physical feasibility at clamped effective_T_C (scale-invariant dG per mol-atom check)
    reasons: list[str] = []
    if delta_G_eff_kJ_mol is not None and target is not None:
        dg_per_atom = float(normalize_reaction_energy_basis(delta_G_eff_kJ_mol, target, eff_K)["delta_G_kJ_per_mol_atom"] or 0.0)
        thermo_clamp_bad = dg_per_atom > CLAMP_THERMO_THRESHOLD_KJ_PER_ATOM
    else:
        thermo_clamp_bad = bool(delta_G_eff_kJ_mol is not None and delta_G_eff_kJ_mol > 10.0)
    if method_family == NOMADMethodFamily.BULK_SOLID_STATE.value:
        alpha = (kinetics_dict or {}).get("final_conversion_alpha")
        if clamp_delta >= 250.0 and ((homologous_T_over_Tm is not None and homologous_T_over_Tm < 0.45) or (alpha is not None and alpha < 0.05)):
            reasons.append(
                f"Equipment cap clamped T from {requested_T_C:.0f} C down to {effective_T_C:.0f} C (-{clamp_delta:.0f} C), dropping below solid-state diffusion threshold."
            )
        if thermo_clamp_bad and clamp_delta >= 150.0:
            reasons.append(f"Clamped T={effective_T_C:.0f} C leaves reaction endergonic (dG={delta_G_eff_kJ_mol:.1f} kJ/mol).")
    elif method_family == NOMADMethodFamily.ATOMIC_LAYER_DEPOSITION.value:
        if ald_window_info and ald_window_info.get("abstained"):
            reasons.append(str(ald_window_info.get("suppression_reason") or "Curated ALD window incompatible with thermal ceiling."))
        elif effective_T_C < 80.0:
            reasons.append(f"Clamped T={effective_T_C:.0f} C falls below thermally activated ALD surface-chemisorption onset.")
    else:
        # Thin-film PVD / MBE adatom surface mobility & phase formation check
        # Severe clamp delta (>250 C drop) or sub-mobility homologous regime (<0.25) renders crystalline growth non-viable
        if clamp_delta >= 250.0:
            reasons.append(
                f"Clamping T from {requested_T_C:.0f} C to {effective_T_C:.0f} C (-{clamp_delta:.0f} C) leaves insufficient thermal budget for crystalline film growth on '{substrate_compat.get('substrate')}'."
            )
        elif homologous_T_over_Tm is not None and homologous_T_over_Tm < 0.22 and (req_K / max(eff_K / homologous_T_over_Tm, 1.0)) >= 0.22:
            reasons.append(
                f"Clamped homologous temperature T_sub/Tm={homologous_T_over_Tm:.3f} drops below surface-adatom diffusion mobility (<0.22)."
            )
        if thermo_clamp_bad:
            reasons.append(f"Clamped T={effective_T_C:.0f} C leaves film reaction thermodynamically unfavorable (dG={delta_G_eff_kJ_mol:.1f} kJ/mol).")

    if reasons:
        return {
            "growth_feasible": False,
            "feasibility_status": "THERMALLY_INFEASIBLE_AFTER_CLAMP",
            "temperature_clamped": True,
            "clamp_delta_C": round(clamp_delta, 1),
            "substrate_ceiling_status": sub_ceiling_status,
            "note": " ".join(reasons),
        }

    return {
        "growth_feasible": True,
        "feasibility_status": "FEASIBLE_WITH_MILD_CLAMP_WARNING",
        "temperature_clamped": True,
        "clamp_delta_C": round(clamp_delta, 1),
        "substrate_ceiling_status": sub_ceiling_status,
        "note": f"Moderate temperature clamp (-{clamp_delta:.0f} C to {effective_T_C:.0f} C) preserves adatom/reaction feasibility with reduced thermal margin.",
    }
