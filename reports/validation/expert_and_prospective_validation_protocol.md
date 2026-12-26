# Blinded Expert Review Packet & Prospective Experimental Validation Protocol

> [!IMPORTANT]
> Every generated output below is a **`physically_screened_synthesis_route_proposal`** (`executable_protocol_verified = False`).
> Human domain-expert grading and benchtop laboratory synthesis/XRD characterization are **prospective external studies** not simulated computationally.

## 1. Blinded Route Proposals for Domain Expert Scoring (1–5 Likert Scale)

| ID | Target | Form / Method | Proposed Precursors | T (°C) [80% Conformal / Window] | Atmosphere / Containment | Ordered Process Graph | Status |
|---:|---|---|---|---|---|---|---|
| P1 | `BaTiO3` | bulk_solid_state | BaCO3, TiO2 | 1228.8 [951.1, 1506.4] | air / open_flow | `mechanical_mixing -> preliminary_calcination -> intermediate_regrind -> pellet_shaping -> high_temperature_reaction -> controlled_cooling` | `RECOMMENDED` |
| P2 | `SrTiO3` | molecular_beam_epitaxy | O3, SrO, Ti(NMe2)4 | Abstained | oxygen / mbe_uhv_chamber | `substrate_clean_and_load -> chamber_pumpdown_to_base_pressure -> substrate_degas_and_thermal_ramp -> molecular_beam_epitaxy_deposition -> in_situ_cooldown` | `EXPLORATORY_PROPOSAL_ONLY` |
| P3 | `ZnO` | sputter_deposition | ZnO | 534.4 [281.1, 787.7] | oxygen / pvd_vacuum_chamber | `substrate_clean_and_load -> chamber_pumpdown_to_base_pressure -> substrate_degas_and_thermal_ramp -> target_pre_sputter_conditioning -> sputter_deposition_deposition -> post_deposition_anneal -> in_situ_cooldown` | `RECOMMENDED` |
| P4 | `TiO2` | atomic_layer_deposition | O2 plasma, TiCl4 | 160.0 [160.0, 160.0] | vacuum / ald_reactor | `substrate_clean_and_load -> reactor_pumpdown_and_purge -> ald_self_limiting_pulsed_cycles -> post_deposition_anneal -> chamber_cooldown` | `RECOMMENDED` |
| P5 | `LiCoO2` | bulk_solid_state | Co3O4, Li2CO3 | 822.8 [545.2, 1100.5] | air / open_flow | `mechanical_mixing -> preliminary_calcination -> intermediate_regrind -> high_temperature_reaction -> controlled_cooling` | `RECOMMENDED` |
| P6 | `Ho(AlC)3` | bulk_solid_state | Al, C, Ho | 1153.9 [876.2, 1431.5] | inert / open_flow | `mechanical_mixing -> high_temperature_reaction -> controlled_cooling` | `RECOMMENDED` |
| P7 | `Cu0.38Ga0.22In0.40Se2` | sputter_deposition | Cu2Se, Ga2Se3, In2Se3 | 617.7 [364.4, 871.0] | inert / pvd_vacuum_chamber | `substrate_clean_and_load -> chamber_pumpdown_to_base_pressure -> substrate_degas_and_thermal_ramp -> target_pre_sputter_conditioning -> sputter_deposition_deposition -> post_deposition_anneal -> in_situ_cooldown` | `GUARD_BLOCKED_UNBALANCED` |
| P8 | `La0.7Sr0.3MnO3` | bulk_solid_state | La2O3, MnO2, SrCO3 | 1234.1 [956.4, 1511.7] | air / open_flow | `mechanical_mixing -> preliminary_calcination -> intermediate_regrind -> pellet_shaping -> high_temperature_reaction -> controlled_cooling` | `RECOMMENDED` |

## 2. Prospective Benchtop Validation Protocol
1. **Tier-1 Bulk Solid-State Verification**: Synthesize 4 unseen-system solid-state targets (`Ba/Sr` titanates, manganites, non-oxide carbides) following the ordered DAG calcination + regrind + reaction ramps; verify phase purity via powder XRD Rietveld refinement (`>=95 wt%` target phase).
2. **Tier-2 Thin-Film Calibration Verification**: Verify 3 PVD/ALD proposals (`ZnO`, `TiO2` ALD on glass, `SrTiO3` PLD) with flux/QCM or spectroscopic ellipsometry (`GPC` within `±0.516 Å` $q_{80}$ bound) and glazing-incidence XRD.
3. **Negative / Boundary Verification**: Confirm predicted rejection cases (`PMMA` refractory oxides, reducing atmosphere high-valence cobaltates) fail crystallinity or phase purity as predicted.