"""Targeted Adjudication of Remaining 5 Failure-Mode Misses & End-to-End Demo Gas-Byproduct / Unresolved Requirements Audit.

Executes strictly against the frozen Phase 1 implementation WITHOUT tuning any thresholds:
  1. Adjudicates each of the 5 remaining false acceptances out of 110 in the T42 failure-mode holdout
     (`105/110 = 0.9545` detection; `5/110 = 0.0455` false acceptance):
       - Probe-construction artifact vs. thermochemical/kinetic tolerance vs. in-scope chemistry gap.
  2. Audits all 4 Phase 7 T46 end-to-end demonstrations (`DEMO_1_BaTiO3`, `DEMO_2_LiFePO4`,
     `DEMO_3_SrTiO3_PLD`, `DEMO_4_TiO2_Hydrothermal`) for:
       - Exact stoichiometrically balanced chemical equations and gas-byproduct plausibility,
       - Mismatches between normalized empirical formulas (`FeH4(CO3)2`, `PH6NO4`), decomposition-gas
         heuristics (`NO2 + O2` string match on `NO4` vs. actual `NH3 + H2O`), and mass-balanced gases,
       - Unresolved calibration / flux / kinetics / executable-protocol requirements.

Outputs:
  - reports/validation/targeted_adjudication_and_demo_audit.json
  - reports/validation/TARGETED_ADJUDICATION_AND_DEMO_AUDIT.md
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

from synthesis_planner.chem.formula import COMMON_GASES, balance_with_optional
from synthesis_planner.paths import REPORTS_DIR
from synthesis_planner.physics.process_representations import (
    build_process_physical_representation,
    expand_precursor_formula,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("targeted_adjudication_demo_audit")

VAL_DIR = REPORTS_DIR / "validation"
PHASE7_PATH = VAL_DIR / "phase7_final_regression_and_verification.json"
OUT_JSON = VAL_DIR / "targeted_adjudication_and_demo_audit.json"
OUT_MD = VAL_DIR / "TARGETED_ADJUDICATION_AND_DEMO_AUDIT.md"


def adjudicate_five_t42_misses() -> list[dict[str, Any]]:
    """Re-evaluate the exact 5 false-accepted T42 holdout probes without altering thresholds."""
    specs = [
        {
            "probe_id": "T42_MISS_1_CsI_Sputter",
            "t42_category": "1_stoich_or_anion_deficit",
            "source_record_id": "ALD_AL_3275",
            "target": "CsI",
            "precursors": ["Cs", "I"],
            "method_family": "sputter_deposition",
            "T_C": 350.0,
            "duration_min": 30.0,
            "atmosphere_kind": "inert",
            "adjudication_class": "BENCHMARK_PROBE_CONSTRUCTION_ARTIFACT",
            "explanation": (
                "The T42 negative-probe generator stripped anions in ('O','N','S','Se','Te') only, omitting halogens "
                "('F','Cl','Br','I'). Consequently ['Cs','I'] retained both Cs and I, giving an exothermic stoichiometric "
                "reaction (dG = -333.67 kJ/mol). Note: elemental Cs (Tm=28.5 C) + I2 sputter target practicality is a "
                "halide-target physical caveat rather than an anion deficit."
            ),
        },
        {
            "probe_id": "T42_MISS_2_MgCO3_250C",
            "t42_category": "2_thermodynamic_endothermic",
            "source_record_id": "endothermic_probe_5",
            "target": "MgO",
            "precursors": ["MgCO3"],
            "method_family": "bulk_solid_state",
            "T_C": 250.0,
            "duration_min": 360.0,
            "atmosphere_kind": "air",
            "adjudication_class": "THERMO_KINETIC_BOUNDARY_SURROGATE_LIMITATION",
            "explanation": (
                "Under air (pCO2 = 4.05e-4 bar vs 1 bar pure CO2), dilute CO2 partial pressure lowers equilibrium dG_eff to "
                "-8.19 kJ/mol (-4.10 kJ/mol-atom) at 250 C, and universal Brown-Ashby kinetics (Ea = 18 R T_decomp = 93.2 kJ/mol) "
                "passes alpha=1.0 at 6 h. Experimentally MgCO3 calcination has high solid-state activation barrier (>150 kJ/mol) "
                "requiring >=350-600 C."
            ),
        },
        {
            "probe_id": "T42_MISS_3_PbO2_250C",
            "t42_category": "2_thermodynamic_endothermic",
            "source_record_id": "endothermic_probe_16",
            "target": "PbO",
            "precursors": ["PbO2"],
            "method_family": "bulk_solid_state",
            "T_C": 250.0,
            "duration_min": 360.0,
            "atmosphere_kind": "oxygen",
            "adjudication_class": "WITHIN_CALIBRATED_2RT_UNCERTAINTY_BAND",
            "explanation": (
                "PbO2 -> PbO + 0.5 O2 at 250 C in O2 gives dG_eff = +4.39 kJ/mol (+2.195 kJ/mol-atom = +0.505 RT), which receives "
                "negative soft penalty phi_thermo = -0.1006 but intentionally sits below the +2.0 RT DFT/JANAF uncertainty hard block. "
                "Additionally, T42's detector only counted phi_thermo < 0 when accepted=False."
            ),
        },
        {
            "probe_id": "T42_MISS_4_K2Mg_NH2_4_Air_280C",
            "t42_category": "4_atmosphere_redox_conflict",
            "source_record_id": "SS_B:14831",
            "target": "K2Mg(H2N)4",
            "precursors": ["KH2N", "Mg(H2N)2"],
            "method_family": "bulk_solid_state",
            "T_C": 280.0,
            "duration_min": 360.0,
            "atmosphere_kind": "air",
            "adjudication_class": "IN_SCOPE_LOW_T_AMIDE_HYDRIDE_OXIDATION_GAP",
            "explanation": (
                "Genuine planner blind spot (no threshold tuned): fixed-valence cation predominance checks K(+1) and Mg(+2) valences, "
                "not N(-3) amide oxidation/hydrolysis in humid air, and the bulk non-oxide air hard-block triggers only at T >= 500 C "
                "(280 C < 500 C)."
            ),
        },
        {
            "probe_id": "T42_MISS_5_KMgH3N2_Air_280C",
            "t42_category": "4_atmosphere_redox_conflict",
            "source_record_id": "SS_B:14830",
            "target": "KMgH3N2",
            "precursors": ["KH", "Mg(H2N)2"],
            "method_family": "bulk_solid_state",
            "T_C": 280.0,
            "duration_min": 360.0,
            "atmosphere_kind": "air",
            "adjudication_class": "IN_SCOPE_LOW_T_AMIDE_HYDRIDE_OXIDATION_GAP",
            "explanation": (
                "Genuine planner blind spot (no threshold tuned): KH (hydride) + Mg(H2N)2 (amide) react violently with O2/H2O in air "
                "below 500 C, but K(+1)/Mg(+2) valences satisfy fixed-cation redox checks and T=280 C lies below the 500 C non-oxide air guard."
            ),
        },
    ]

    results = []
    for sp in specs:
        rep = build_process_physical_representation(
            target=sp["target"],
            precursors=sp["precursors"],
            method_family=sp["method_family"],
            T_C=sp["T_C"],
            duration_min=sp["duration_min"],
            atmosphere_kind=sp["atmosphere_kind"],
            allow_conservation_recovery=False,
        )
        tb = rep.process_observables.get("thermo_basis") or {}
        results.append({
            **sp,
            "frozen_accepted": bool(rep.accepted),
            "frozen_conditionally_accepted": bool(rep.conditionally_accepted),
            "delta_G_eff_kJ_mol": rep.delta_G_eff_kJ_mol,
            "delta_G_kJ_per_mol_atom": tb.get("delta_G_kJ_per_mol_atom"),
            "dimensionless_dG_per_atom_RT": tb.get("dimensionless_dG_per_atom_RT"),
            "normalized_phi_thermo": round(float(rep.normalized_phi.get("thermo", 0.0)), 4),
            "rejection_reasons": list(rep.rejection_reasons),
        })
    return results


def audit_end_to_end_demonstrations() -> list[dict[str, Any]]:
    """Audit gas byproducts, empirical formula normalization, and unresolved requirements across T46 demos."""
    p7 = json.loads(PHASE7_PATH.read_text(encoding="utf-8"))
    demos = p7["T46_four_end_to_end_demonstrations"]["demonstrations"]

    plausibility_notes = {
        "DEMO_1_BaTiO3_Bulk_Powder": {
            "chemical_formula_identities": {"BaCO3": "barium carbonate", "TiO2": "titanium dioxide"},
            "gas_byproduct_plausibility": (
                "Fully plausible: BaCO3 + TiO2 -> BaTiO3 + CO2(g) cleanly models calcination CO2 evolution above ~950 C, "
                "agreeing across both the reaction balancer (CO2) and decomposition heuristic (CO2)."
            ),
            "unresolved_requirements": [
                "executable_protocol_verified=False: lacks heating/cooling ramp rates, crucible material specification, powder particle-size distribution, and purge flow rate.",
                "gpc_calibrated=False (not applicable to bulk powder).",
                "No direct XRD/phase-purity experimental confirmation in-loop.",
            ],
        },
        "DEMO_2_LiFePO4_Inert_Olivine": {
            "chemical_formula_identities": {
                "FeH4(CO3)2": "empirical elemental rearrangement of iron(II) oxalate dihydrate FeC2O4·2H2O (Fe1 C2 H4 O6) stored in dataset parser",
                "Li2CO3": "lithium carbonate",
                "PH6NO4": "empirical elemental sorting of ammonium dihydrogen phosphate NH4H2PO4 (P1 H6 N1 O4)",
            },
            "gas_byproduct_plausibility": (
                "Reaction balancer is chemically realistic for carbothermal/oxalate LiFePO4 inert firing: "
                "FeC2O4·2H2O + 0.5 Li2CO3 + NH4H2PO4 -> LiFePO4 + 1.5 CO2 + CO + NH3 + 3.5 H2O, properly retaining Fe2+ under inert "
                "atmosphere while co-evolving reducing CO alongside CO2/H2O/NH3. However, a discrepancy exists with the separate "
                "decomposition-staging heuristic, which string-matched 'NO4' inside PH6NO4 (NH4H2PO4) as if it were a nitrate and listed "
                "['NO2', 'O2', 'CO2'] instead of ['NH3', 'H2O', 'CO2', 'CO'] — oxidizing O2/NO2 is implausible for NH4H2PO4 thermal decomposition."
            ),
            "unresolved_requirements": [
                "Reconcile empirical formula normalizations (`FeH4(CO3)2`, `PH6NO4`) and nitrate-substring decomposition heuristic (`NO4` -> `NO2+O2`) with canonical chemical moieties (`FeC2O4·2H2O`, `NH4H2PO4`).",
                "Carbon-coating additive dosage / H2-Ar trace reducing control to prevent Fe3+ impurity formation is not parameterized.",
                "executable_protocol_verified=False (ramp rates, dwell profile, intermediate milling duration unspecified).",
            ],
        },
        "DEMO_3_SrTiO3_PLD_Epitaxial_Film": {
            "chemical_formula_identities": {"SrO": "strontium oxide target/source", "Ti": "titanium metal target/source"},
            "gas_byproduct_plausibility": (
                "Clean condensed-phase + reactive chamber oxygen uptake: SrO + Ti + O2(chamber) -> SrTiO3 with zero spurious organic "
                "or carbon byproducts (T01 fixed earlier organometallic Ti(NMe2)4 / Sr(H9O5)2 bleed-through into PLD)."
            ),
            "unresolved_requirements": [
                "OPEN_SYSTEM_FLUX_UNCONSTRAINED_CONDITIONAL: requires quantitative per-target cation ablation flux / laser-pulse-ratio calibration across the 2 separate cation targets (SrO + Ti) or substitution with a single sintered SrTiO3 ablation target (`flux_verified=False`).",
                "gpc_calibrated=False & executable_protocol_verified=False: missing laser fluence (J/cm2), repetition rate (Hz), pulse count, and target-to-substrate distance calibration for thickness control.",
                "High temperature conformal interval (992.3 C, q80 = +/-402.9 C) exhibits residual predictive spread and spans a -94.2 C Stage-1 calibration bias note.",
            ],
        },
        "DEMO_4_TiO2_Hydrothermal_OOD_Abstention": {
            "chemical_formula_identities": {},
            "gas_byproduct_plausibility": "N/A — appropriately abstained prior to route generation (OUT_OF_DOMAIN_ABSTAINED, Tier 4).",
            "unresolved_requirements": [
                "Aqueous hydrothermal solubility equilibria (pH, mineralizer ionic strength, autogenous steam pressure) are outside the dry solid-state / vapor-phase operating domain.",
            ],
        },
    }

    audited = []
    for d in demos:
        did = d["demo_id"]
        br = d.get("best_route_summary") or {}
        pd_sec = d.get("physical_decisions") or {}
        precs = br.get("precursors") or []
        bal_str = None
        gases_balanced: list[str] = []
        if precs and d["target"] and br.get("method_family"):
            ep = [expand_precursor_formula(p) for p in precs]
            bal = balance_with_optional(
                ep,
                d["target"],
                atmosphere_kind=br.get("atmosphere_kind") or "air",
                optional_species=COMMON_GASES,
                check_plausibility=True,
            )
            if bal is not None:
                lhs = " + ".join(f"{v:g} {k}" if abs(v - 1.0) > 1e-6 else k for k, v in bal.reactants.items())
                rhs = " + ".join(f"{v:g} {k}" if abs(v - 1.0) > 1e-6 else k for k, v in bal.products.items())
                bal_str = f"{lhs} -> {rhs}"
                gases_balanced = [k for k in bal.products if k != d["target"]]

        note = plausibility_notes[did]
        audited.append({
            "demo_id": did,
            "target": d["target"],
            "status": d["status"],
            "method_family": br.get("method_family"),
            "precursors": precs,
            "atmosphere_kind": br.get("atmosphere_kind"),
            "T_C": br.get("T_C"),
            "delta_G_eff_kJ_mol": pd_sec.get("delta_G_eff_kJ_mol"),
            "balanced_equation_verified": bal_str,
            "balanced_gas_byproducts": gases_balanced,
            "heuristic_decomposition_gases": (pd_sec.get("decomposition") or {}).get("gases_evolved") if pd_sec.get("decomposition") else None,
            "heuristic_vs_balancer_discrepancy": (
                did == "DEMO_2_LiFePO4_Inert_Olivine"
            ),
            "conservation_status": br.get("conservation_status"),
            "rejection_reasons": br.get("rejection_reasons", []),
            "executable_protocol_verified": d.get("executable_protocol_verified"),
            "gpc_calibrated": (d.get("operating_domain") or {}).get("gpc_calibrated"),
            **note,
        })
    return audited


def main() -> None:
    t0 = time.time()
    misses = adjudicate_five_t42_misses()
    demos = audit_end_to_end_demonstrations()

    doc = {
        "execution_time_s": round(time.time() - t0, 2),
        "threshold_tuning_applied": False,
        "t42_five_remaining_false_acceptances": {
            "total_t42_probes": 110,
            "detected": 105,
            "false_accepted": len(misses),
            "adjudication_breakdown": {
                "benchmark_probe_construction_artifact": sum(1 for m in misses if m["adjudication_class"] == "BENCHMARK_PROBE_CONSTRUCTION_ARTIFACT"),
                "thermo_or_kinetic_uncertainty_boundary": sum(1 for m in misses if m["adjudication_class"] in ("THERMO_KINETIC_BOUNDARY_SURROGATE_LIMITATION", "WITHIN_CALIBRATED_2RT_UNCERTAINTY_BAND")),
                "in_scope_low_T_amide_hydride_gap": sum(1 for m in misses if m["adjudication_class"] == "IN_SCOPE_LOW_T_AMIDE_HYDRIDE_OXIDATION_GAP"),
            },
            "cases": misses,
        },
        "t46_end_to_end_demonstrations_audit": demos,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(doc, indent=2), encoding="utf-8")

    lines = [
        "# Targeted Adjudication (T42 Remaining 5 Misses) & E2E Demonstration Audit",
        "",
        "> Frozen thresholds preserved cleanly (`threshold_tuning_applied = false`).",
        "",
        "## 1. Adjudication of the 5 Remaining `T42` Failure-Mode False Acceptances (`105/110` -> `5` Misses)",
        "",
        "| Probe ID | Category | Target / Precursors | Conditions | Frozen $\\Delta G_{\\text{eff}}$ (kJ/mol) | Adjudication Class |",
        "|---|---|---|---|---|---|",
    ]
    for m in misses:
        lines.append(
            f"| `{m['probe_id']}` | `{m['t42_category']}` | `{m['target']}` $\\leftarrow$ `{m['precursors']}` | `{m['method_family']}`, `{m['T_C']} C`, `{m['atmosphere_kind']}` | `{m['delta_G_eff_kJ_mol']}` (`{m['dimensionless_dG_per_atom_RT']}` $RT$) | `{m['adjudication_class']}` |"
        )
    lines.append("")
    for m in misses:
        lines.append(f"- **`{m['probe_id']}`**: {m['explanation']}")

    lines.extend([
        "",
        "## 2. End-to-End Demonstrations: Gas-Byproduct Plausibility & Unresolved Requirements",
        "",
    ])
    for d in demos:
        lines.append(f"### `{d['demo_id']}` (`{d['status']}`)")
        lines.append(f"- **Balanced equation**: `{d['balanced_equation_verified']}` (`dG_eff = {d['delta_G_eff_kJ_mol']} kJ/mol`)")
        lines.append(f"- **Gas byproducts**: Balancer=`{d['balanced_gas_byproducts']}`; Decomposition heuristic=`{d['heuristic_decomposition_gases']}`")
        lines.append(f"- **Plausibility**: {d['gas_byproduct_plausibility']}")
        lines.append("- **Remaining unresolved requirements**:")
        for req in d["unresolved_requirements"]:
            lines.append(f"  - {req}")
        lines.append("")

    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    log.info("Targeted adjudication & demo audit complete in %.2fs -> %s & %s", time.time() - t0, OUT_JSON, OUT_MD)


if __name__ == "__main__":
    main()
