# Phase 7 — Consolidated Before-versus-After Remediation Report (T41–T47)

> Frozen baseline manifest: [phase1_frozen_manifest.json](phase1_frozen_manifest.json)

## 1. Key Numerical Summary Across Phases 1–7

| Benchmark / Audit | Before Remediation | After Phase 1–7 Frozen | Source |
|---|---|---|---|
| **T41: N=30 Protocol Benchmark** (`best_route` balanced / accepted) | `29/30 (96.7%)` | `30/30 (100.0%)` | [phase7_final_regression_and_verification.json](phase7_final_regression_and_verification.json) |
| **T41: N=30 Containment / Cooling Agreement** | `0/8` / `6/16 (37.5%)` | `8/8 (100.0%)` / `13/16 (81.2%)` | `T41` |
| **T42: 110-Case Failure-Mode Holdout** | `97/110 (0.8818)` frozen -> `105/110 (0.9545)` intermediate | `105/110 (0.9545)` | `T42` |
| **T43: Fresh Frozen Pos/Neg Pair Suite** | — | `16/16` pairs (`32/32` cases) | [phase7_frozen_verification_suite.json](phase7_frozen_verification_suite.json) |
| **T44: Hard-Gate & Ranking Invariance** | — | `0/864` flips, `0` inversions | `T44` |
| **T45: Independent 5-Pillar Stoichiometry (Showcase / N=220)** | `17/18` (`DEMO_2 LiFePO4` blocked) | `18/18` / `169/220` | `T45` |
| **T45: Showcase / N=100 ($k=5$) Thin-Film Source Suitability** | `11/13 (84.62%)` / `97/100 (0.97)` | `13/13` (`1.0`) / `100/100` | `T45` |

## 2. Corrected Failures
- **CF1_LiFePO4_inert_gas_byproduct_conservation**: *Before*: DEMO_2_LiFePO4_Inert_Olivine blocked as GUARD_BLOCKED_UNBALANCED (five-pillar agreement 17/18). *After*: Status=RECOMMENDED, precursors=['FeH4(CO3)2', 'Li2CO3', 'PH6NO4'], five-pillar stoichiometry agreement=18/18.
- **CF2_SrTiO3_PLD_source_compatibility_and_method_override**: *Before*: DEMO_3_SrTiO3_PLD chose Sr(H9O5)2 + Ti(NMe2)4 at Stage 1 T=1275.8 C (MBE bleed-through); showcase thin-film suitability 11/13 (84.62%). *After*: Status=CONDITIONAL_RECOMMENDATION, precursors=['SrO', 'Ti'], T=992.3 C, showcase thin-film suitability=13/13.
- **CF3_18case_same_composition_compatibility**: *Before*: Pre-Phase 1 18-case showcase thin-film suitability 11/13 (84.62%); BaTiO3 PLD selected Ti(NMe2)4. *After*: Post-Phase 1 showcase thin-film suitability 13/13; N=100 thin-film k=5 suitability improved from 97/100 to 100/100.
- **CF4_110case_failure_mode_redox_and_flux_misses**: *Before*: Frozen 97/110 (88.18%, 13 misses) -> intermediate 105/110 (95.45%, 5 misses). *After*: Post-Phase 1 105/110 (0.9545).
- **CF5_thermodynamic_scale_invariance_and_analytical_checks**: *Before*: Endothermic blocking scaled with unnormalized reaction stoichiometric multiplier. *After*: T05 normalized per-mol-atom energy verified scale-invariant (Phase 1 LiFePO4/BaTiO3 checks=True, Phase 5 analytical invariants 6/6, T43 P16 passed=True).
- **CF6_HoAlC3_ab019_and_n30_100pct_admissibility**: *Before*: In N=30 (pre-Phase 1), Ho(AlC)3 (ab019) proposed [Al, Ho] and failed conservation (29/30 accepted); ab004/ab005/ab014/ab025 sealed ampoules had 0/8 containment agreement. *After*: Ho(AlC)3 (ab019) now returns RECOMMENDED with ['Al', 'C', 'Ho'] exact match; N=30 accepted routes reached 30/30 (100.0%) and containment reached 8/8 (100.0%).

## 3. Improved Outcomes
- **IO1_stratified_N220_admissibility** (Admissible route rate on Stratified_N220 (Phase 2 & Phase 6 T33/T34)): ProcessFirst D 0.9864 vs PrecursorFirst_Matched 0.4045 (+0.5818, p_holm=4.70e-38; DOI-cluster pub delta +0.5826, HTEM-collapsed pub delta +0.3684); D vs A (+0.2136, p_holm=8.53e-14); strict 0.6409 vs 0.4045.
- **IO2_temporal_N150_strict_admissibility** (Strict admissibility on Temporal_Disjoint_N150 (T33/T34)): ProcessFirst D 0.9533 vs PrecursorFirst_Matched 0.7267 (+0.2267, p_holm=2.83e-07; pub-weighted +0.234) and vs A 0.7267 (+0.2267, p_holm=8.15e-10).
- **IO3_30target_protocol_restoration** (N=30 protocol benchmark (T41)): Precursor top-1 exact 18/30 (60.0%) -> 19/30 (63.3%); Calcination binary agreement 9/30 (30.0%) -> 25/30 (83.3%); Containment 0/8 -> 8/8 (100.0%); Cooling 6/16 (37.5%) -> 13/16 (81.2%).
- **IO4_hard_gate_and_ranking_invariance** (Hard-gate flip rate & tier inversion violations (T44)): 0/864 flips; 0 tier inversions across 9 extreme/adversarial weight regimes.

## 4. Remaining Failures & Limitations
- **RF1_remaining_quench_raw_proposal_and_110_misses**: In T41 (N=30), quench cooling matches 0/3 and raw Stage 2 top-1 conservation is 27/30 (90.0%) (rescued by Stage 3 reranking to 30/30); 5/110 holdout failure probes remain false-accepted in T42, 3/220 Stratified_N220 routes remain blocked (Phase 3 T13), and 1/100 PVD k=5 route (TiOZnH with TiH28(C3O)4) remains unsuitable (T45).
- **RF2_ALD_DOI_masked_abstention_and_neural_bias**: After masking shared-DOI curated entries (T36/T37), 0/13 held-out AtomicLimits queries resolve a temperature window (100% numeric T abstention) and Stage-1 neural ALD MAE remains 348.5–397.0 C.
- **RF3_literature_impurity_discrimination**: Leakage-free 178-dim impurity classifier achieves ROC-AUC 0.6044 (vs leaky 0.7912); physics scores yield ROC-AUC 0.43–0.50 on Dataset B where 100% of records omit atmosphere.
- **RF4_janaf_redox_and_mp_hull_coverage_gaps**: Phase 5 T31/T32 shows 72% of JANAF non-gas transition-metal species lack high-T tables for predominance and 126/198 hull reference error points come from DFT calibration residual distribution (95% range wide asymmetric tail).

## 5. Newly Introduced Regressions & Trade-offs
- **NR1_expanded_beam_k32_exposes_hydrate_pvd_candidates**: In Phase 3 T18, expanding PVD search budget from k=5 (99/100) to k=32 dropped independent source suitability to 83/100 due to malformed/hydrate formulas (e.g. MoH8(NO2)2, MnH14(CO2)4) bypassing regex heuristic.
- **NR2_reranking_top1_exact_vs_admissibility_tradeoff**: In T33 Stratified_N220, ProcessFirst D yields lower top-1 precursor exact match than PrecursorFirst_Matched (0.5864 vs 0.6727, delta=-0.0864, p_holm=0.0132) and higher paired Temp MAE (206.72 vs 184.15 C, p_holm=0.00054) because physics reranking prefers stoichiometrically/thermodynamically admissible oxide/carbonate variants when literal ground-truth sets trigger penalties or abstain in thin films.
- **NR3_n30_op_recall_tradeoff_from_restored_specificity**: Restoring ampoule/decomposition specificity on N=30 (T41) improved binary calcination agreement from 9/30 (30.0%) to 25/30 (83.3%) and containment from 0/8 to 8/8, but reduced raw mixing recall (21/21 (100.0%) -> 17/21 (81.0%)) and calcination recall (9/9 (100.0%) -> 7/9 (77.8%)).
