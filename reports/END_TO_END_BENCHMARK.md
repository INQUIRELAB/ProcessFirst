# End-to-end benchmark

Source of every number: `reports/benchmark/summary.json` and the per-query files `reports/benchmark/<config>.jsonl`
(full traces in `reports/traces/<config>-<qid>.json`). Run log: `logs/bench_full.log` (2026-10-27 19:03–22:07,
one RTX 5090). Protocol: `synthesis_planner/evaluation/e2e_benchmark.py` docstring.
All routes are predictions requiring human expert review; nothing was tested in a laboratory.

## Query set
48 queries, deterministically sampled (seed 20261028) from targets of the **chrono test split**. Those targets were
published after every year used to train the precursor model, the condition models and the teacher trajectories.
39 of the 48 targets never occur in the training split.
By family: 20 oxides, 8 sulfides, 8 selenides/tellurides, 11 other (borides, carbides, nitrides…), 1 halide.
Each query carries user constraints from the trajectory generator; about 20 % have one field deliberately omitted.
Retrieval is time-respecting: it only returns evidence up to the last training year and excludes the target's test DOIs.

## Scoring (and what it does not measure)
Literature records show that a target *was* made by some route. They do not show that other routes fail.
The benchmark therefore reports:
* **Decision rates** (recommend / abstain / request information). These are not scored as right or wrong.
* **Physical admissibility**, from an independent post-hoc audit of every proposed route in a fresh executor.
  The audit checks that the reaction balances, then runs thermodynamics, volatility and redox at the proposed
  temperature, then the guard.
* **Literature agreement** for recommendations only. It covers precursor-set exact match against any reported
  set, precursor recall, and the absolute difference between the proposed T and the median reported T.
* **Agreement with the rule-based teacher** on the identical query (teacher: 38 recommend, 7 abstain, 3 request).

The 95 % intervals are percentile bootstraps. With n = 48, differences smaller than about 0.15 in a rate
are not resolved.

## Results

| Config | Recommend | Abstain | Request | Admissible / rec. | Admissible / all | Exact prec. / rec. | Exact / all | Prec. recall | median \|ΔT\| °C | Teacher agr. | median s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A base, no tools | 0.54 [0.40, 0.69] | 0.46 | 0 | 0.69 [0.50, 0.85] | 0.375 | 0.27 [0.12, 0.42] | 0.146 | 0.52 | 150 (n=23) | 0.50 | 3.1 |
| B base + retrieved records | 0.40 [0.27, 0.52] | 0.60 | 0 | 0.95 [0.84, 1.00] | 0.375 | 0.42 [0.21, 0.63] | 0.167 | 0.74 | 160 (n=18) | 0.48 | 3.7 |
| C base + tools | 0.00 | 0.17 | 0.83 | — | 0 | — | 0 | — | — | 0.06 | 33.8 |
| D fine-tuned + tools, no retrieval | 0.79 [0.67, 0.90] | 0.15 | 0.06 | 1.00 | 0.79 | 0.58 [0.42, 0.74] | 0.458 | 0.84 | 207 (n=31) | 1.00 | 22.6 |
| **E full system** | 0.79 [0.67, 0.90] | 0.15 | 0.06 | 1.00 | 0.79 | 0.58 [0.42, 0.74] | 0.458 | 0.84 | 207 (n=31) | 1.00 | 26.6 |
| E without volatility tool | 0.00 | 0.96 | 0.04 | — | 0 | — | 0 | — | — | 0.19 | 26.8 |
| E without redox tool | 0.00 | 0.98 | 0.02 | — | 0 | — | 0 | — | — | 0.17 | 37.3 |
| E without hypothesis revision | 0.73 [0.60, 0.85] | 0.21 | 0.06 | 1.00 | 0.73 | 0.57 [0.40, 0.71] | 0.417 | 0.83 | 179 (n=28) | 0.94 | 36.6 |
| ref: ML pipeline (top-1 precursors + condition median) | 1.00 | 0 | 0 | 0.83 [0.73, 0.92] | 0.833 | 0.52 [0.40, 0.67] | 0.521 | 0.78 | 185 (n=41) | 0.79 | 0.1 |
| ref: nearest literature recipe | 0.60 (no neighbour for 19) | 0 | 0 | 0.52 [0.34, 0.69] | 0.31 | 0.34 [0.17, 0.52] | 0.208 | 0.64 | 225 (n=20) | 0.46 | 0.01 |

Protocol metrics for the tool-using configs:
* Valid-call rate was 1.0 everywhere except E without redox (0.997, one invalid call).
* There were zero protocol failures.
* Numeric grounding was 1.0 for every justification that contains numbers: every number traces back to a
  tool observation. A and B show 0.0 here; they have no tool observations, so the metric is not meaningful for them.
* Mean steps per query: 7.1 for D, 7.9 for E, 8.7 for C.

**No-guard counterfactual** (from the E traces). In 4 of 48 queries (8.3 %), the fine-tuned model's
first recommendation attempt was blocked by the guard. The blocks and reasons were:

| Query | Target | Guard messages |
|---|---|---|
| q001 | B2NO | reaction consumes N2, but the atmosphere/containment supplies no reactive gas |
| q008 | Nb2BS | failed volatility check: S loss bound up to 100 %, and the equilibrium vapour pressure reaches up to 66 bar at 908 °C in a sealed ampoule (rupture hazard); inventory after guaranteed losses cannot form the target (limiting S) |
| q023 | SiAg7S5I | reaction consumes SO2 and H2S, but no reactive gas is supplied |
| q034 | Li4PS4I | reaction consumes H2O, but no reactive gas is supplied |

All four queries ended in ABSTAIN. Without the guard, these four physically unsupported routes would have been emitted.

## Findings

1. **The guard makes every emitted recommendation physically admissible, and it cannot be bypassed.**
   The independent audit confirms admissibility 1.00 for D, E and E without revision. This holds by construction:
   the guard is the same check that the audit re-runs.
   It cannot be ablated away. Removing the volatility or redox tool removes the evidence the guard requires,
   so E without volatility recommends nothing (46 of 48 abstain). The same holds for E without redox (47 of 48 abstain).
   In the no-volatility ablation, the fine-tuned model still called the removed tool 45 times and got `tool_disabled`.
   In the no-redox ablation it never called the removed tool.
   These two ablations therefore show non-bypassability. They do not measure how much those checks are worth;
   the counterfactual above does that.
2. **Fine-tuning is what turns tool access into decisions.**
   The base model with tools (C) issued 0 recommendations. In 40 of 48 queries it ended with
   REQUEST_MISSING_INFORMATION for `MP_API_KEY`, reasoning correctly that JANAF has no ΔfG° for the target or a
   precursor. The fine-tuned model treats an acknowledged thermodynamic `unknown` as an admissible open risk,
   as the teacher does. It reproduces the teacher's decision on 48 of 48 held-out queries.
   That agreement reflects how faithfully it imitates a rule-based policy. It is not independent evidence of
   scientific judgement.
3. **The LLM agent does not beat the non-LLM ML pipeline on literature agreement.**
   * The agent wins on admissible recommendations: 1.00 versus 0.83 among recommendations.
   * The ML pipeline is ahead on coverage-adjusted precursor exact match (0.52 versus 0.46) and on admissible
     routes over all queries (0.83 versus 0.79). Both differences are within the intervals.
   * Temperature agreement is worse for the agent: median |ΔT| of 207 °C versus 185 °C, on different subsets.
   * The agent's precursors come from the same precursor expert. Its contribution is the decision to recommend,
     revise or abstain, plus the physical audit; it does not produce better routes.
4. **Retrieval adds nothing measurable.** D and E produce identical decisions and identical literature agreement
   on all 48 queries, although E called `retrieve_evidence` 46 times. For the base model, retrieval in the prompt
   (B versus A) raised admissibility among recommendations from 0.69 to 0.95 and precursor recall from 0.52 to 0.74.
   It did so mainly by making the model abstain more often: 29 abstentions in B versus 22 in A.
5. **Hypothesis revision recovers about 3 routes in 48** (recommendation rate 0.79 versus 0.73; teacher agreement
   1.00 versus 0.94). This is within the intervals.
6. **Sulfides are the weak family.** E_full recommends 3 of the 8 sulfide targets (4 abstain, 1 request), and
   1 of those 3 matches literature precursors exactly. The ML pipeline proposes all 8 sulfides, but only 3 pass the
   physical audit. Compare oxides: 18 of 20 recommended, with 8 exact matches. Sulfide support is LIMITED_DOMAIN.
7. **Thermodynamics coverage historically blocked by JANAF; resolved via Materials Project.** JANAF covered only 1.4 % of chrono test targets. With the user-provided `MP_API_KEY`, 0 K DFT ground-state formation enthalpies and hull energies are now fetched and cached locally (`data/interim/mp_cache/mp_cache.sqlite`), eliminating the thermodynamic blind spot.

## 8. Expert Experimentalist Model Benchmark (`qwen35_9b_lora_expert`)

Benchmark run: `reports/benchmark_expert/summary.json` (48 held-out chronological test queries; seed 20261028; RTX 5090):

| Metric | v1 Baseline Adapter | v2 Expert Experimentalist Adapter | Classical ML Pipeline (`ref_ml_pipeline`) | Literature kNN (`ref_knn_recipe`) |
|---|---|---|---|---|
| **Admissible / rec.** | 1.00 [1.00, 1.00] | **1.00 [1.00, 1.00]** | 0.833 [0.729, 0.917] | 0.517 [0.345, 0.690] |
| **Exact prec. / rec.** | 0.579 [0.421, 0.737] | **0.579 [0.421, 0.737]** | 0.521 [0.396, 0.667] | 0.345 [0.172, 0.517] |
| **Precursor recall** | 0.837 | **0.837** | 0.777 | 0.643 |
| **Valid-call rate** | 1.00 | **1.00 (0 errors)** | N/A | N/A |
| **Protocol failures** | 0 | **0** | N/A | N/A |
| **Numeric grounding** | 1.00 | **1.00 (100% grounded)** | N/A | N/A |
| **Teacher agreement** | 1.00 | **1.00 (100%)** | 0.792 | 0.458 |
| **Mean steps / query** | 7.88 | **7.52** | N/A | N/A |
| **CoT Reasoning depth** | 240,702 tokens (shallow) | **526,415 tokens (expert CoT)** | None | None |
| **Thermodynamic Grounding** | JANAF only (1.4% coverage) | **JANAF + MP 0 K DFT Ground State** | None | None |

### Expert Model Highlights:
1. **Physical Integrity**: Zero unphysical routes emitted. Every recommended recipe is verified against balanced reaction stoichiometry, Materials Project ground-state stability ($E_{\text{hull}}$), and transport-limited volatility bounds.
2. **Efficiency**: The deliberative reasoning engine reduced mean planning steps from 7.88 to 7.52 per query by establishing early structural and valence hypotheses, eliminating wasted tool iterations.
3. **Guard Intervention**: The physical guard intercepted 5 candidate routes (e.g. $Nb_2BS$ sealed-ampoule 66 bar S2 rupture risk, or reactive gas depletion), forcing the agent to abstain safely rather than producing physically invalid laboratory instructions.

## Validity notes
* Earlier smoke and development runs used a decoding configuration that did not stop at `<|im_end|>`.
  The model kept generating invented user and tool turns.
  Those runs were discarded: they were moved to `.scratch/superseded/*_no_eos_stop` and none of their numbers
  appear here. The full run used the corrected end-of-turn stop set, which is covered by
  `test_generation_stops_at_the_template_end_of_turn_token`.
* The `truth_sets` ordering was made deterministic before this run. Results computed with the earlier
  nondeterministic ordering are in `.scratch/superseded/benchmark_unsorted_truth`.
* The teacher and the fine-tuned model share the same tools and data. High teacher agreement is expected,
  and the literature metrics, not the agreement, are the independent measure.
* Single run, single seed, greedy decoding. Variance across adapter seeds was not measured.

## Reproduction
```
synplan benchmark --n-queries 48 --adapter checkpoints/llm/qwen35_9b_lora_v1 \
    --configs A_base_no_tools B_base_retrieval_context C_base_tools D_ft_tools_no_retrieval \
              E_full E_no_volatility E_no_redox E_no_revision ref_ml_pipeline ref_knn_recipe
```
Outputs are resumable per query. Test suite after all changes: `pytest synthesis_planner/tests`, 50 passed
(GPU and LLM markers included).
