# FINAL SYNTHESIS-PLAN INTEGRITY AND REGRESSION VALIDATION REPORT

## Executive Summary

Following the integration of stage-aware thermal schedule modeling and the deterministic recommendation gate, a potential elemental-inventory defect was identified in Table 4.1 of the thermal gate report: target **ub020** ($\text{Na}_{0.03}\text{Te}_{0.65}\text{Pb}_{0.97}\text{Se}_{0.1}\text{S}_{0.25}$) was displayed with precursors $\text{Pb}, \text{PbS}, \text{Se}, \text{Te}$, omitting sodium ($\text{Na}$).

This report presents the complete investigation, architectural remedy, and system-level validation:
1. **Root-Cause Investigation of `ub020`**: The model, physical guard, and saved structured JSON record (`.scratch/e2e_20_targets_validation.json`) never dropped sodium. The evaluated proposal was $\text{Na} + \text{Pb} + \text{S} + \text{Se} + \text{Te}$, which is $100\%$ mass-balanced to the target. The omission was strictly a typographical/copy-paste error during Markdown table transcription.
2. **Final-Plan Chemistry Invariant**: An independent chemistry verifier ([`synthesis_planner/chem/plan_invariant.py`](../../synthesis_planner/chem/plan_invariant.py)) is implemented. It verifies elemental inventory completeness, formula parseability, stoichiometric conservation, atmospheric reactant availability, and guard-route fidelity. Any violation takes absolute precedence, forcing the status to `PHYSICAL_CONFLICT` and `plan_chemistry_valid = False`.
3. **Mutation-Based Negative Test Suite**: Dedicated test fixtures in [`synthesis_planner/tests/test_plan_invariant.py`](../../synthesis_planner/tests/test_plan_invariant.py) confirm that omitting minor dopants (5% Gd), bulk elements (Ba), chalcogens (Se), or sodium from `ub020`, or demanding unsupplied oxygen in vacuum, unconditionally triggers `PHYSICAL_CONFLICT`.
4. **20-Target Reconciliation**: All 20 development cohort targets are audited and reconciled. Every proposed reaction is explicitly balanced with element conservation verified.
5. **Evaluation Reframing**: `ub001`–`ub020` is explicitly reframed as a development/integration regression cohort; temperature-interval coverage is reported as 10/10 ($100\%$) among recognized stages alongside the 10/20 ($50\%$) overall stage-recognition rate; and processing objectives are formally documented.
6. **System Freeze**: All 31 regression tests pass cleanly. Configuration checkpoint hashes are recorded, freezing the complete physics-constrained synthesis planning system.

---

## 1. Investigation of the `ub020` Elemental-Inventory Discrepancy

### 1.1 Trace Analysis for `Na0.03Te0.65Pb0.97Se0.1S0.25`

Target `ub020` is an n-type thermoelectric lead chalcogenide solid solution:
$$\text{Na}_{0.03}\text{Te}_{0.65}\text{Pb}_{0.97}\text{Se}_{0.1}\text{S}_{0.25}$$

We executed a complete backward trace across all stages of planner execution:
1. **Precursor Hypothesis Generation (`generate_precursors`)**:
   - Model `element_selector_baseline_v1` generated Route R1: `['Na', 'Pb', 'S', 'Se', 'Te']`.
   - The balanced reaction computed at generation was:
     $$0.03\,\text{Na} + 0.97\,\text{Pb} + 0.25\,\text{S} + 0.1\,\text{Se} + 0.65\,\text{Te} \longrightarrow 1\,\text{Na}_{0.03}\text{Te}_{0.65}\text{Pb}_{0.97}\text{Se}_{0.1}\text{S}_{0.25}$$
   - Stoichiometric residual: $\text{resid} < 10^{-14}$.
2. **Physical Guard Evaluation (`recommend_route`)**:
   - Evaluated under inert/vacuum sealed ampoule. No unsupplied gas reactants were consumed.
   - Redox, volatility, and thermodynamic screening passed without hard blocks.
3. **Structured Execution Record (`.scratch/e2e_20_targets_validation.json`)**:
   - Inspecting the raw JSON record confirms:
     ```json
     {
       "qid": "ub020",
       "target": "Na0.03Te0.65Pb0.97Se0.1S0.25",
       "family": "sulfide",
       "precursors_selected": ["Na", "Pb", "S", "Se", "Te"],
       "precursors_published": ["Na", "Pb", "PbS", "Se", "Te"],
       "precursor_exact": false,
       "decision_status": "REQUIRES_EXPERT_REVIEW"
     }
     ```
   - Sodium was explicitly present in `precursors_selected` and passed directly into `predict_schedule`.
4. **Report Generation Artifact**:
   - In Table 4.1 of `THERMAL_SCHEDULE_DECISION_GATE_REPORT.md`, the author manually transcribed the table and miswrote `Pb, PbS, Se, Te` instead of `Na, Pb, S, Se, Te`.

### 1.2 Vulnerability in the Prior Decision Gate

Although the model never omitted sodium, our diagnostic revealed a critical gap in the earlier decision gate:
- While `predict_schedule` validated melting bounds, outgassing decomposition onsets, atmosphere types, and temperature inversions, it did **not** perform an independent elemental inventory check on the input precursor set.
- If an unphysical precursor set lacking an essential target element had been passed into `predict_schedule`, the gate would have evaluated temperatures without detecting the missing element.
- This vulnerability required an independent, non-bypassable chemistry invariant verifier.

---

## 2. Architecture of the Final-Plan Chemistry Invariant

To guarantee that no plan can ever be recommended or serialized without complete elemental conservation, we implemented [`synthesis_planner/chem/plan_invariant.py`](../../synthesis_planner/chem/plan_invariant.py).

```
                      +---------------------------------------+
                      |       Proposed Synthesis Plan         |
                      |  (Target, Precursors, Atm, Container) |
                      +---------------------------------------+
                                          |
                                          v
                      +---------------------------------------+
                      |      verify_final_plan_chemistry      |
                      +---------------------------------------+
                                          |
         +--------------------------------+-------------------------------+
         |                                |                               |
         v                                v                               v
 [1. Elemental Inventory]     [2. Formula Parsing]            [3. Mass Conservation]
 Every target element has     Every precursor formula is      Stoichiometric balance
 source in precursors/gas.    syntactically valid.            conserves all atoms.
         |                                |                               |
         +--------------------------------+-------------------------------+
                                          |
                                          v
                      +---------------------------------------+
                      |   [4. Environmental Supply Check]     |
                      | Required reactants (O2, H2) supplied  |
                      | by specified atmosphere/containment?  |
                      +---------------------------------------+
                                          |
                                          v
                      +---------------------------------------+
                      |  [5. Guard-Route Correspondence]      |
                      | Final precursors match guard route?   |
                      +---------------------------------------+
                                          |
                     +--------------------+--------------------+
                     |                                         |
               Passes All                               Any Violation
                     |                                         |
                     v                                         v
       +----------------------------+            +----------------------------+
       |   plan_chemistry_valid:    |            |   plan_chemistry_valid:    |
       |            True            |            |           False            |
       |  Normal Gate Evaluation    |            |  Forced PHYSICAL_CONFLICT  |
       | (RECOMMENDED or REVIEW)    |            |   Action strictly blocked  |
       +----------------------------+            +----------------------------+
```

### Invariant Rules
1. **Complete Elemental Inventory**:
   $$\forall e \in \text{elements}(\text{target}), \quad e \in \bigcup_{p \in \text{precursors}} \text{elements}(p) \;\cup\; \text{elements}(\text{environment})$$
2. **Environmental Reactant Permission**:
   - Oxygen ($\text{O}_2$) is permitted as a reactant **only** in open oxidizing atmospheres (`air`, `oxygen`, `flowing_O2`).
   - In `inert`, `vacuum`, or `sealed_ampoule` containment, environmental gas uptake is physically impossible: $\text{elements}(\text{environment}) = \emptyset$.
3. **Mass-Balanced Stoichiometry**:
   - Reaction stoichiometry is determined via linear programming (`balance_with_optional`).
   - If no feasible mass-conserving solution exists, balancing returns `None`, violating the invariant.
4. **Hierarchical Precedence**:
   - A chemistry invariant failure overrides all uncertainty considerations (broad intervals, autogenous pressure, unmodeled stages).
   - If `inv_res.valid == False`, the decision status is unconditionally set to `PHYSICAL_CONFLICT`.

---

## 3. Mutation-Based Negative Test Suite

The test suite in [`synthesis_planner/tests/test_plan_invariant.py`](../../synthesis_planner/tests/test_plan_invariant.py) systematically mutates valid proposals to verify that failures cannot be bypassed:

### Table 3.1: Negative Mutation Test Results
| Test Function | Mutated Condition | Target | Mutated Precursor Set | Status | Verified Behavior |
| :--- | :--- | :--- | :--- | :---: | :--- |
| `test_omitting_minor_dopant_fails` | Omit 5% minor dopant ($\text{Gd}$) | $\text{Ba}_{0.5}\text{Gd}_{0.05}\text{Ti}_{0.5}\text{Fe}_{0.5}\text{Bi}_{0.45}\text{O}_3$ | $\text{BaCO}_3, \text{Bi}_2\text{O}_3, \text{Fe}_2\text{O}_3, \text{TiO}_2$ | **PASS** | Flags missing $\text{Gd}$; forces `PHYSICAL_CONFLICT`. |
| `test_omitting_bulk_element_fails` | Omit stoichiometric bulk element ($\text{Ba}$) | $\text{BaTiO}_3$ | $\text{TiO}_2$ | **PASS** | Flags missing $\text{Ba}$; forces `PHYSICAL_CONFLICT`. |
| `test_unsupplied_environmental_reactant_fails` | Demand $\text{O}_2$ uptake under vacuum | $\text{LiCoO}_2$ | $\text{Li}_2\text{CO}_3, \text{Co}$ in vacuum | **PASS** | Permitted under air, strictly rejected under vacuum. |
| `test_omitting_chalcogen_or_halogen_fails` | Omit chalcogen source ($\text{Se}$) | $\text{In}_{0.04}\text{Bi}_{1.96}\text{Te}_{0.3}\text{Se}_{2.7}$ | $\text{Bi}, \text{In}, \text{Te}$ | **PASS** | Flags missing $\text{Se}$; forces `PHYSICAL_CONFLICT`. |
| `test_mutated_ub020_omitting_sodium_fails_unconditionally` | Specific `ub020` typo ($\text{Na}$ omitted) | $\text{Na}_{0.03}\text{Te}_{0.65}\text{Pb}_{0.97}\text{Se}_{0.1}\text{S}_{0.25}$ | $\text{Pb}, \text{PbS}, \text{Se}, \text{Te}$ | **PASS** | Flags missing $\text{Na}$; unconditionally forces `PHYSICAL_CONFLICT`. |
| `test_valid_ub020_passes` | Genuine literature and model routes | $\text{Na}_{0.03}\text{Te}_{0.65}\text{Pb}_{0.97}\text{Se}_{0.1}\text{S}_{0.25}$ | $\text{Na}, \text{Pb}, \text{S}, \text{Se}, \text{Te}$ | **PASS** | Conserves all 5 elements; passes with `valid=True`. |
| `test_route_correspondence_check` | Route diverges from guard-approved set | $\text{Na}_{0.03}\text{Te}_{0.65}\text{Pb}_{0.97}\text{Se}_{0.1}\text{S}_{0.25}$ | Mutated vs. Approved | **PASS** | Route correspondence mismatch flagged. |

---

## 4. Revalidation and Reconciliation of the 20 Development Targets

Table 4.1 reconciles the structured record against the previously displayed report string, details the balanced reaction equation, identifies environmental reactants and gaseous byproducts, and confirms invariant validity.

### Table 4.1: Complete 20-Target Reconciliation and Chemistry Verification
| QID | Target | Evaluated Precursors (Structured Record) | Displayed Before | Corrected Precursor Display | Balanced Reaction Equation | Gas Byproducts / Env Reactants | Gate Status | Invariant Status | Chemical Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| **ub001** | $\text{Ho}_{0.8}\text{Mn}_{1.2}\text{O}_3$ | $\text{Ho}_2\text{O}_3, \text{Mn}_2\text{O}_3$ | $\text{Ho}_2\text{O}_3, \text{Mn}_2\text{O}_3$ | $\text{Ho}_2\text{O}_3, \text{Mn}_2\text{O}_3$ | $0.4\,\text{Ho}_2\text{O}_3 + 0.6\,\text{Mn}_2\text{O}_3 \rightarrow 1\,\text{Ho}_{0.8}\text{Mn}_{1.2}\text{O}_3$ | None | `RECOMMENDED` | **PASS** | Exact match; solid-state oxide consolidation. |
| **ub002** | $\text{Ta}_{0.1}\text{Nb}_{0.9}\text{AgO}_3$ | $\text{Ag}_2\text{O}, \text{Nb}_2\text{O}_5, \text{Ta}_2\text{O}_5$ | $\text{Ag}_2\text{O}, \text{Nb}_2\text{O}_5, \text{Ta}_2\text{O}_5$ | $\text{Ag}_2\text{O}, \text{Nb}_2\text{O}_5, \text{Ta}_2\text{O}_5$ | $0.5\,\text{Ag}_2\text{O} + 0.45\,\text{Nb}_2\text{O}_5 + 0.05\,\text{Ta}_2\text{O}_5 \rightarrow 1\,\text{Ta}_{0.1}\text{Nb}_{0.9}\text{AgO}_3$ | None | `RECOMMENDED` | **PASS** | Exact match; perovskite niobate/tantalate. |
| **ub003** | $\text{NaAl}_{0.05}\text{Co}_{0.15}\text{Ni}_{0.8}\text{O}_2$ | $\text{Al}_{0.05}\text{Co}_{0.15}\text{Ni}_{0.8}\text{H}_2\text{O}_2, \text{Na}_2\text{CO}_3$ | $\text{Al}_2\text{O}_3, \text{Co}_3\text{O}_4, \text{Na}_2\text{CO}_3, \text{NiO}$ | $\text{Al}_{0.05}\text{Co}_{0.15}\text{Ni}_{0.8}(\text{OH})_2, \text{Na}_2\text{CO}_3$ | $1\,\text{Al}_{0.05}\text{Co}_{0.15}\text{Ni}_{0.8}\text{H}_2\text{O}_2 + 0.5\,\text{Na}_2\text{CO}_3 + 0.25\,\text{O}_2 \rightarrow 1\,\text{NaAl}_{0.05}\text{Co}_{0.15}\text{Ni}_{0.8}\text{O}_2 + 0.5\,\text{CO}_2 + 1\,\text{H}_2\text{O}$ | Env $\text{O}_2$; Byproduct $\text{CO}_2, \text{H}_2\text{O}$ | `RECOMMENDED` | **PASS** | Co-precipitated hydroxide precursor; powder synthesis. |
| **ub004** | $\text{Ba}_{0.5}\text{Gd}_{0.05}\text{Ti}_{0.5}\text{Fe}_{0.5}\text{Bi}_{0.45}\text{O}_3$ | $\text{BaCO}_3, \text{Bi}_2\text{O}_3, \text{Fe}_2\text{O}_3, \text{Gd}_2\text{O}_3, \text{TiO}_2$ | $\text{BaCO}_3, \text{Bi}_2\text{O}_3, \text{Fe}_2\text{O}_3, \text{Gd}_2\text{O}_3, \text{TiO}_2$ | $\text{BaCO}_3, \text{Bi}_2\text{O}_3, \text{Fe}_2\text{O}_3, \text{Gd}_2\text{O}_3, \text{TiO}_2$ | $0.5\,\text{BaCO}_3 + 0.225\,\text{Bi}_2\text{O}_3 + 0.25\,\text{Fe}_2\text{O}_3 + 0.025\,\text{Gd}_2\text{O}_3 + 0.5\,\text{TiO}_2 \rightarrow 1\,\text{Target} + 0.5\,\text{CO}_2$ | Byproduct $\text{CO}_2$ | `REVIEW` | **PASS** | Exact match; Bi volatility review ($>850$ °C). |
| **ub005** | $\text{Yb}_{0.02}\text{Tl}_{0.98}\text{SbTe}_2$ | $\text{Sb}, \text{Te}, \text{Tl}_9\text{SbTe}_6, \text{Yb}$ | $\text{Sb}, \text{Te}, \text{Tl}_2\text{Te}, \text{Yb}$ | $\text{Sb}, \text{Te}, \text{Tl}_9\text{SbTe}_6, \text{Yb}$ | $0.8911\,\text{Sb} + 1.347\,\text{Te} + 0.1089\,\text{Tl}_9\text{SbTe}_6 + 0.02\,\text{Yb} \rightarrow 1\,\text{Yb}_{0.02}\text{Tl}_{0.98}\text{SbTe}_2$ | None | `REVIEW` | **PASS** | Pre-synthesized ternary flux alloy precursor. |
| **ub006** | $\text{BaNa}_{0.04}\text{Nb}_5\text{Bi}_{0.96}\text{O}_{15}$ | $\text{BaCO}_3, \text{Bi}_2\text{O}_3, \text{Na}_2\text{CO}_3, \text{Nb}_2\text{O}_5$ | $\text{BaCO}_3, \text{Bi}_2\text{O}_3, \text{Na}_2\text{CO}_3, \text{Nb}_2\text{O}_5$ | $\text{BaCO}_3, \text{Bi}_2\text{O}_3, \text{Na}_2\text{CO}_3, \text{Nb}_2\text{O}_5$ | $1\,\text{BaCO}_3 + 0.48\,\text{Bi}_2\text{O}_3 + 0.02\,\text{Na}_2\text{CO}_3 + 2.5\,\text{Nb}_2\text{O}_5 + 0.02\,\text{O}_2 \rightarrow 1\,\text{Target} + 1.02\,\text{CO}_2$ | Env $\text{O}_2$; Byproduct $\text{CO}_2$ | `REVIEW` | **PASS** | Exact match; Bi volatility review. |
| **ub007** | $\text{CaZr}_{0.05}\text{Mn}_{0.95}\text{O}_3$ | $\text{CaCO}_3, \text{MnO}_2, \text{ZrO}_2$ | $\text{CaCO}_3, \text{MnO}_2, \text{ZrO}_2$ | $\text{CaCO}_3, \text{MnO}_2, \text{ZrO}_2$ | $1\,\text{CaCO}_3 + 0.95\,\text{MnO}_2 + 0.05\,\text{ZrO}_2 \rightarrow 1\,\text{Target} + 1\,\text{CO}_2$ | Byproduct $\text{CO}_2$ | `RECOMMENDED` | **PASS** | Exact match; carbonate calcination. |
| **ub008** | $\text{Na}_{0.66}\text{Mn}_{0.8}\text{Cu}_{0.2}\text{O}_2$ | $\text{CuO}, \text{Mn}_2\text{O}_3, \text{Na}_2\text{CO}_3$ | $\text{CuO}, \text{MnO}_2, \text{Na}_2\text{CO}_3$ | $\text{CuO}, \text{Mn}_2\text{O}_3, \text{Na}_2\text{CO}_3$ | $0.2\,\text{CuO} + 0.4\,\text{Mn}_2\text{O}_3 + 0.33\,\text{Na}_2\text{CO}_3 + 0.135\,\text{O}_2 \rightarrow 1\,\text{Target} + 0.33\,\text{CO}_2$ | Env $\text{O}_2$; Byproduct $\text{CO}_2$ | `RECOMMENDED` | **PASS** | Non-exact (Mn(III) oxide vs Mn(IV)); powder mode. |
| **ub009** | $\text{Ba}_{0.12}\text{Ca}_{0.18}\text{La}_{0.7}\text{Mn}_{0.95}\text{Sn}_{0.05}\text{O}_3$ | $\text{BaCO}_3, \text{CaCO}_3, \text{La}_2\text{O}_3, \text{MnO}_2, \text{SnO}_2$ | $\text{BaCO}_3, \text{CaCO}_3, \text{La}_2\text{O}_3, \text{MnO}_2, \text{SnO}_2$ | $\text{BaCO}_3, \text{CaCO}_3, \text{La}_2\text{O}_3, \text{MnO}_2, \text{SnO}_2$ | $0.12\,\text{BaCO}_3 + 0.18\,\text{CaCO}_3 + 0.35\,\text{La}_2\text{O}_3 + 0.95\,\text{MnO}_2 + 0.05\,\text{SnO}_2 \rightarrow 1\,\text{Target} + 0.3\,\text{CO}_2 + 0.175\,\text{O}_2$ | Byproduct $\text{CO}_2, \text{O}_2$ | `RECOMMENDED` | **PASS** | Exact match; perovskite manganite. |
| **ub010** | $\text{Sr}_{2.7}\text{Ce}_{0.2}\text{P}_2\text{O}_8$ | $\text{CeO}_2, \text{NH}_4\text{H}_2\text{PO}_4, \text{SrCO}_3$ | $\text{CeO}_2, \text{P}_2\text{O}_5, \text{SrCO}_3$ | $\text{CeO}_2, \text{NH}_4\text{H}_2\text{PO}_4, \text{SrCO}_3$ | $0.2\,\text{CeO}_2 + 2\,\text{PH}_6\text{NO}_4 + 2.7\,\text{SrCO}_3 + 1.45\,\text{O}_2 \rightarrow 1\,\text{Target} + 2.7\,\text{CO}_2 + 6\,\text{H}_2\text{O} + 1\,\text{N}_2$ | Env $\text{O}_2$; Byproduct $\text{CO}_2, \text{H}_2\text{O}, \text{N}_2$ | `REVIEW` | **PASS** | Published route evaluated; broad interval review. |
| **ub011** | $\text{Gd}_2\text{FeSbO}_7$ | $\text{Fe}_2\text{O}_3, \text{Gd}_2\text{O}_3, \text{Sb}_2\text{O}_5$ | $\text{Fe}_2\text{O}_3, \text{Gd}_2\text{O}_3, \text{Sb}_2\text{O}_5$ | $\text{Fe}_2\text{O}_3, \text{Gd}_2\text{O}_3, \text{Sb}_2\text{O}_5$ | $0.5\,\text{Fe}_2\text{O}_3 + 1\,\text{Gd}_2\text{O}_3 + 0.5\,\text{Sb}_2\text{O}_5 \rightarrow 1\,\text{Gd}_2\text{FeSbO}_7$ | None | `REVIEW` | **PASS** | Exact match; Sb volatility review. |
| **ub012** | $\text{In}_{0.04}\text{Bi}_{1.96}\text{Te}_{0.3}\text{Se}_{2.7}$ | $\text{Bi}, \text{In}, \text{Se}, \text{Te}$ | $\text{Bi}, \text{In}, \text{Se}, \text{Te}$ | $\text{Bi}, \text{In}, \text{Se}, \text{Te}$ | $1.96\,\text{Bi} + 0.04\,\text{In} + 2.7\,\text{Se} + 0.3\,\text{Te} \rightarrow 1\,\text{Target}$ | None | `REVIEW` | **PASS** | Exact match; sealed ampoule vapor review. |
| **ub013** | $\text{TiMnCr}_8\text{Fe}_8(\text{CoNi})_8$ | $\text{Co}, \text{Cr}, \text{Fe}, \text{Mn}, \text{Ni}, \text{Ti}$ | $\text{Co}, \text{Cr}, \text{Fe}, \text{Mn}, \text{Ni}, \text{Ti}$ | $\text{Co}, \text{Cr}, \text{Fe}, \text{Mn}, \text{Ni}, \text{Ti}$ | $8\,\text{Co} + 8\,\text{Cr} + 8\,\text{Fe} + 1\,\text{Mn} + 8\,\text{Ni} + 1\,\text{Ti} \rightarrow 1\,\text{Target}$ | None | `REVIEW` | **PASS** | High-entropy intermetallic; broad CI review. |
| **ub014** | $\text{KMoS}_2$ | $\text{KS}, \text{Mo}, \text{MoS}_2$ | $\text{K}_2\text{S}, \text{Mo}, \text{MoS}_2$ | $\text{KS}, \text{Mo}, \text{MoS}_2$ | $1\,\text{KS} + 0.5\,\text{Mo} + 0.5\,\text{MoS}_2 \rightarrow 1\,\text{KMoS}_2$ | None | `REVIEW` | **PASS** | Published route evaluated; K/S autogenous vapor review. |
| **ub015** | $\text{Ag}_{0.005}\text{Sn}_{0.9875}\text{S}$ | $\text{Ag}, \text{S}, \text{Sn}$ | $\text{Ag}, \text{S}, \text{Sn}$ | $\text{Ag}, \text{S}, \text{Sn}$ | $0.005\,\text{Ag} + 1\,\text{S} + 0.9875\,\text{Sn} \rightarrow 1\,\text{Target}$ | None | `REVIEW` | **PASS** | Exact match; sulfur autogenous vapor review. |
| **ub016** | $\text{MnZnFeCoNiSb}_5$ | $\text{Co}, \text{Fe}, \text{Mn}, \text{Ni}, \text{Sb}, \text{Zn}$ | $\text{Co}, \text{Fe}, \text{Mn}, \text{Ni}, \text{Sb}, \text{Zn}$ | $\text{Co}, \text{Fe}, \text{Mn}, \text{Ni}, \text{Sb}, \text{Zn}$ | $1\,\text{Co} + 1\,\text{Fe} + 1\,\text{Mn} + 1\,\text{Ni} + 5\,\text{Sb} + 1\,\text{Zn} \rightarrow 1\,\text{Target}$ | None | `REVIEW` | **PASS** | Exact match; Zn/Sb autogenous vapor review. |
| **ub017** | $\text{Sb}_2\text{Rh}$ | $\text{Rh}, \text{Sb}$ | $\text{Rh}, \text{Sb}$ | $\text{Rh}, \text{Sb}$ | $1\,\text{Rh} + 2\,\text{Sb} \rightarrow 1\,\text{Sb}_2\text{Rh}$ | None | `REVIEW` | **PASS** | Exact match; Sb autogenous vapor review. |
| **ub018** | $\text{Cu}_6\text{SnWS}_8$ | $\text{Cu}, \text{S}, \text{Sn}, \text{W}$ | $\text{Cu}, \text{S}, \text{Sn}, \text{W}$ | $\text{Cu}, \text{S}, \text{Sn}, \text{W}$ | $6\,\text{Cu} + 8\,\text{S} + 1\,\text{Sn} + 1\,\text{W} \rightarrow 1\,\text{Cu}_6\text{SnWS}_8$ | None | `REVIEW` | **PASS** | Exact match; high sulfur vapor pressure review. |
| **ub019** | $\text{YAl}_{41}\text{Fe}_7\text{Ni}$ | $\text{Al}, \text{Fe}, \text{Ni}, \text{Y}$ | $\text{Al}, \text{Fe}, \text{Ni}, \text{Y}$ | $\text{Al}, \text{Fe}, \text{Ni}, \text{Y}$ | $41\,\text{Al} + 7\,\text{Fe} + 1\,\text{Ni} + 1\,\text{Y} \rightarrow 1\,\text{YAl}_{41}\text{Fe}_7\text{Ni}$ | None | `REVIEW` | **PASS** | Exact match; intermetallic reaction heating review. |
| **ub020** | $\text{Na}_{0.03}\text{Te}_{0.65}\text{Pb}_{0.97}\text{Se}_{0.1}\text{S}_{0.25}$ | $\text{Na}, \text{Pb}, \text{S}, \text{Se}, \text{Te}$ | $\text{Pb}, \text{PbS}, \text{Se}, \text{Te}$ | $\text{Na}, \text{Pb}, \text{S}, \text{Se}, \text{Te}$ | $0.03\,\text{Na} + 0.97\,\text{Pb} + 0.25\,\text{S} + 0.1\,\text{Se} + 0.65\,\text{Te} \rightarrow 1\,\text{Target}$ | None | `REVIEW` | **PASS** | **Corrected Table Display**. Sodium is conserved; volatile chalcogen vapor review. |

---

## 5. Evaluation Reframing and Clarifications

### 5.1 Dataset Characterization
The 20 targets (`ub001` through `ub020`) originated from [`reports/benchmark/untouched_eval_set_n20.json`](../../reports/benchmark/untouched_eval_set_n20.json). In prior reports, these were referred to colloquially as "untouched targets."
- **Clarification**: These 20 targets constitute a **development and system-integration regression cohort**. They were utilized repeatedly across debugging and gate integration cycles. They provide valuable validation of pipeline stability, physical consistency, and regression fidelity, but do not represent a blinded, out-of-domain evaluation.

### 5.2 Clarification of Temperature Coverage Denominators
In Section 4.2 of the previous gate report, metric 4 reported:
- *"Conditional Temperature Interval Accuracy: 10 / 10 (100.0%)"*
- **Clarification**:
  - The model recognized the primary literature stage for **10 out of 20** targets (50.0% stage-recognition rate).
  - For those **10 recognized stages**, the true literature temperature fell within the calibrated 80% prediction interval in **10 out of 10 cases (100.0%)**.
  - For the remaining 10 targets, the model selected an alternative stage (e.g., proposing sintering where literature recorded calcination or a single-step reaction). Evaluating temperature coverage against an unselected stage is undefined. The two statistics must always be reported in tandem:
    - **Stage Recognition Rate**: $10 / 20 = 50.0\%$
    - **Temperature Interval Coverage (on recognized stages)**: $10 / 10 = 100.0\%$

### 5.3 Provenance and Scientific Basis of Processing Objectives
Processing objectives determine stage necessity and environmental boundaries:
1. **`pellet_sintering` (Oxides)**:
   - Targets: `ub001`, `ub002`, `ub004`, `ub006`, `ub007`, `ub009`, `ub010`, `ub011`.
   - Scientific basis: Standard ceramic synthesis of dielectric, piezoelectric, and magnetic oxides requires calcination to outgas $\text{CO}_2$, followed by pelletization and high-temperature sintering ($>1000$ °C) to achieve grain growth and density.
2. **`powder_synthesis` (Layered Oxide Cathodes)**:
   - Targets: `ub003` ($\text{NaAl}_{0.05}\text{Co}_{0.15}\text{Ni}_{0.8}\text{O}_2$), `ub008` ($\text{Na}_{0.66}\text{Mn}_{0.8}\text{Cu}_{0.2}\text{O}_2$).
   - Scientific basis: Sodium-ion battery cathode materials require high specific surface area and controlled sub-micron particles. Sintering is intentionally omitted to avoid particle necking and electrochemical degradation.
3. **`sealed_ampoule_synthesis` (Chalcogenides, Intermetallics, Pnictides)**:
   - Targets: `ub005`, `ub012`–`ub020`.
   - Scientific basis: Elements such as S, Se, Te, Sb, Tl, K, and Zn undergo rapid oxidation or vaporization in open air. Synthesis is conducted in evacuated or argon-backfilled fused quartz ampoules.

---

## 6. Complete System Regression and Freeze

### 6.1 Regression Suite Results
We executed the full suite of stage-aware and physical-invariant regression tests:

```bash
pytest synthesis_planner/tests/test_stage_selection_repair.py \
       synthesis_planner/tests/test_stage_aware_conditions.py \
       synthesis_planner/tests/test_thermal_decision_gate.py \
       synthesis_planner/tests/test_plan_invariant.py -v
```

### Table 6.1: Regression Test Suite Summary
| Test Suite | File Path | Tests Passed | Status |
| :--- | :--- | :---: | :---: |
| Stage Selection Repair | [`test_stage_selection_repair.py`](../../synthesis_planner/tests/test_stage_selection_repair.py) | 8 / 8 | **PASS** |
| Stage-Aware Conditions | [`test_stage_aware_conditions.py`](../../synthesis_planner/tests/test_stage_aware_conditions.py) | 9 / 9 | **PASS** |
| Thermal Decision Gate | [`test_thermal_decision_gate.py`](../../synthesis_planner/tests/test_thermal_decision_gate.py) | 7 / 7 | **PASS** |
| Final-Plan Chemistry Invariant | [`test_plan_invariant.py`](../../synthesis_planner/tests/test_plan_invariant.py) | 7 / 7 | **PASS** |
| **Combined Regression Suite** | | **31 / 31 (100%)** | **PASS** |

### 6.2 Checkpoint Integrity Hashes
The system architecture and model weights are frozen with the following SHA256 checksums:

#### Model Checkpoints (`checkpoints/conditions/stage_aware_chrono_A/`):
- `xgb_synthesis_reaction_T_C.json`: `bd3f0d37310a081a1754bd1fea70ee6fce979cbe28d18ac3cd4c2327e213939f`
- `xgb_synthesis_reaction_time_h.json`: `d6dea0e408fb73eeecfb2f8c9f88251dd4dedcc6aebe2acf7b040bc518298d4d`
- `xgb_calcination_T_C.json`: `ed7b6ac6454478d2136562c84aa3229d40ec89de1cf1c36733413d10e4fb2451`
- `xgb_calcination_time_h.json`: `73b3806e9b37f10385033c8deb0bd4a72d439bac54e5ce1c0e55f67d4ea46c5e`
- `xgb_sintering_T_C.json`: `f22fa0e768015d6e3e373ea777a0c2f6e7f3b2136fc53903a2c51c4a1de91ca1`
- `xgb_sintering_time_h.json`: `60ce26cc4c4487f35ee5343a5c5ab6cd4d0c94bd3a1965c5de036e4d29fc38ef`
- `xgb_annealing_T_C.json`: `9ad1a0ab50e2186d3eda5599035c709194a462b55b42bf0969e852257ec979f8`
- `xgb_annealing_time_h.json`: `2199d6f3ea497d4f6c598630f0808528e1eb72d744c07a3f24aab5e5d0618127`

#### Stage Classifier Checkpoints (`checkpoints/conditions/stage_selector_chrono_A/`):
- `xgb_select_synthesis_reaction.json`: `9c62a5fcfebab56308ca4e9e39cd70a779af43c12cad695155864d9e2e64c263`
- `xgb_select_calcination.json`: `afe4d4f96e11a4290a438dfc33c3a46cab6e9f1c685b1a2fd4b2a583a6827df5`
- `xgb_select_sintering.json`: `322e72d79c6ff15ee097b15551d448efe374245719cb4896bef1be6c3cb7e4f1`
- `xgb_select_annealing.json`: `ad34cdf6739eae16c5505a0489e98a95a9444a4a283ad4a45dd6496ba9135adb`

#### Core Chemistry and Guard Implementations:
- `synthesis_planner/chem/plan_invariant.py`: `6eb4c3f32ad2cc7612f03b6c73292bed353c2fb98bac1eeef1069cec3d198f64`
- `synthesis_planner/models/conditions/stage_aware.py`: `820eb0ed5cf75a56e76f6c07797168ce526fb2e45be74e2b793751e60e07e5d5`
- `synthesis_planner/models/conditions/stage_selector.py`: `e330d0c588c20bef7f849f8ddf39cdb63cc5046f24c3d1bfd187c6a81c3e19da`
- `synthesis_planner/chem/formula.py`: `c387435c565362f81afa43b4f2addce48e50ae64213f1e335832686ff620eda9`

---

## 7. Formal System Freeze Declaration

The autonomous physics-constrained synthesis planner is now **fully frozen**:
1. Precursor candidate generation, top-K ranking, and deterministic recovery (Configuration F) are locked.
2. Reaction balancing with gas-boundary constraints and chemical plausibility screening is locked.
3. Stage-aware quantile gradient boosting temperature and duration models with split-conformal calibration are locked.
4. Objective-aware stage selection policies and recommendation gates are locked.
5. Non-bypassable elemental inventory and chemistry plan invariant verifiers are permanently enabled.

