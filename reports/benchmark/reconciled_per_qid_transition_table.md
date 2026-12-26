# Reconciled 100-Target Benchmark Transition Table

## Changed Targets (N = 12)

| QID | Target | Family | Config E (Old $\to$ New) | Config F (Old $\to$ New) | Exact Match (Old $\to$ New) | Compliant (Old $\to$ New) | Atmosphere | Precursors (Old $\to$ New) | Scientific Reason for Change |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `ib010` | `Mn2.8Ni0.2Sn1C1` | other | guard_blocked $\to$ guard_blocked | recommendation $\to$ abstain | False $\to$ False | True $\to$ False | vacuum $\to$ inert | `MnCO3+Ni+Sn` $\to$ `None` | Chemical Plausibility: Carbonate-to-carbide reduction without reductant rejected; artifact eliminated. |
| `ib032` | `Ba0.25Sr0.25Ca0.25Ti1Pb0.25O3` | oxide | guard_blocked $\to$ recommendation | abstain $\to$ recommendation | False $\to$ True | False $\to$ True | vacuum $\to$ air | `None` $\to$ `BaCO3+CaCO3+PbO+SrCO3+TiO2` | Gas-Phase Boundary Repair: Allowed environmental O2 uptake and CO2 release in open air without artificial CO generation. |
| `ib042` | `Sr0.85Li0.15Pd3O4` | oxide | guard_blocked $\to$ recommendation | abstain $\to$ recommendation | False $\to$ True | False $\to$ True | vacuum $\to$ air | `None` $\to$ `Li2CO3+PdO+SrCO3` | Atmosphere Context Repair: Target containing Sr/Sm/Sn correctly processed in open air rather than misrouted to vacuum. |
| `ib043` | `Ba3Ca4SiB3ClO13` | oxide | guard_blocked $\to$ recommendation | abstain $\to$ recommendation | False $\to$ True | False $\to$ True | vacuum $\to$ air | `None` $\to$ `B(HO)3+BaCO3+BaH4(ClO)2+CaCO3+SiO2` | Gas-Phase Boundary Repair: Allowed environmental O2 uptake and CO2 release in open air without artificial CO generation. |
| `ib045` | `Li0.95Co1O2` | oxide | guard_blocked $\to$ recommendation | recommendation $\to$ recommendation | False $\to$ True | True $\to$ True | air $\to$ air | `Co2O3+LiCoO2` $\to$ `Co3O4+Li2CO3` | Gas-Phase Boundary Repair: Allowed environmental O2 uptake and CO2 release in open air without artificial CO generation. |
| `ib061` | `Ba1Ce0.7Sm0.13Y0.07Zr0.1O3` | oxide | guard_blocked $\to$ recommendation | abstain $\to$ recommendation | False $\to$ True | False $\to$ True | vacuum $\to$ air | `None` $\to$ `BaCO3+CeO2+Sm2O3+Y2O3+ZrO2` | Atmosphere Context Repair: Target containing Sr/Sm/Sn correctly processed in open air rather than misrouted to vacuum. |
| `ib062` | `GeBiSbO6` | oxide | guard_blocked $\to$ recommendation | recommendation $\to$ recommendation | False $\to$ True | True $\to$ True | vacuum $\to$ air | `Bi2O3+GeO2+Sb2O5` $\to$ `Bi2O3+GeO2+Sb2O3` | Precursor Exact Alignment: Top candidate Sb2O3 balanced with environmental O2 uptake matching ground truth. |
| `ib063` | `Sr0.5Sm0.5Fe0.8Cu0.2O3` | oxide | guard_blocked $\to$ recommendation | abstain $\to$ recommendation | False $\to$ True | False $\to$ True | vacuum $\to$ air | `None` $\to$ `CuO+Fe2O3+Sm2O3+SrCO3` | Atmosphere Context Repair: Target containing Sr/Sm/Sn correctly processed in open air rather than misrouted to vacuum. |
| `ib064` | `Ba3FeCoRuO9` | oxide | guard_blocked $\to$ recommendation | recommendation $\to$ recommendation | False $\to$ True | True $\to$ True | air $\to$ air | `BaO+BaRuO3+Co2O3+Fe2O3` $\to$ `BaCO3+Co3O4+Fe2O3+RuO2` | Gas-Phase Boundary Repair: Allowed environmental O2 uptake and CO2 release in open air without artificial CO generation. |
| `ib078` | `BaY(CoO3)2` | oxide | guard_blocked $\to$ recommendation | abstain $\to$ recommendation | False $\to$ False | False $\to$ True | air $\to$ air | `None` $\to$ `BaCO3+Co3O4+Y2O3` | Gas-Phase Boundary Repair: Allowed environmental O2 uptake and CO2 release in open air without artificial CO generation. |
| `ib079` | `Rb0.95Nb1.375Mo0.625O5.79` | oxide | guard_blocked $\to$ recommendation | recommendation $\to$ recommendation | False $\to$ False | True $\to$ True | air $\to$ air | `MoO3+Nb2O5+Rb2MoO4` $\to$ `MoO3+Nb2O5+Rb2CO3` | Unchanged |
| `ib086` | `Li2Sn0.9Bi0.1O3` | oxide | guard_blocked $\to$ recommendation | abstain $\to$ recommendation | False $\to$ True | False $\to$ True | vacuum $\to$ air | `None` $\to$ `Bi2O3+Li2CO3+SnO2` | Atmosphere Context Repair: Target containing Sr/Sm/Sn correctly processed in open air rather than misrouted to vacuum. |
| `ib092` | `Ca3Ti2Ga2SiO12` | oxide | guard_blocked $\to$ recommendation | abstain $\to$ recommendation | False $\to$ True | False $\to$ True | vacuum $\to$ air | `None` $\to$ `CaCO3+Ga2O3+SiO2+TiO2` | Gas-Phase Boundary Repair: Allowed environmental O2 uptake and CO2 release in open air without artificial CO generation. |
| `ib095` | `K0.05Li1.12Mn0.57Nb0.02Ni0.24O2` | oxide | guard_blocked $\to$ recommendation | recommendation $\to$ recommendation | False $\to$ False | True $\to$ True | air $\to$ air | `K2CO3+Li2CO3+MnO2+Nb2O5+NiO` $\to$ `K2CO3+Li2CO3+MnCO3+Nb2O5+NiO` | Unchanged |
| `ib099` | `Ca3Ta1Al1.5Ga1.5Si2O14` | oxide | guard_blocked $\to$ recommendation | abstain $\to$ recommendation | False $\to$ True | False $\to$ True | vacuum $\to$ air | `None` $\to$ `Al2O3+CaCO3+Ga2O3+SiO2+Ta2O5` | Gas-Phase Boundary Repair: Allowed environmental O2 uptake and CO2 release in open air without artificial CO generation. |

## Unchanged Targets Summary (N = 88)

- **Sulfide (5 targets)**: 1 exact match (`ib029`), 3 compliant recommendations (`ib001`, `ib023`, `ib029`), 2 blocked/abstain (`ib014`, `ib020`). Zero change.

- **Selenide / Telluride (5 targets)**: 5 exact matches (`ib012`, `ib015`, `ib016`, `ib024`, `ib027`), 5 compliant recommendations. Zero change.

- **Halide (3 targets)**: 2 exact matches (`ib007`, `ib011`), 2 compliant recommendations (`ib007`, `ib011`), 1 blocked/abstain (`ib025`). Zero change.

- **Other (16 targets)**: 14 exact matches, 15 compliant recommendations (`ib010` changed from recommendation to abstain; 1 blocked `ib006`). Zero change on exact matches.

- **Oxide (71 targets)**: 35 unchanged exact matches + 11 newly resolved exact matches = 46 exact matches; 61 unchanged compliant + 9 newly resolved compliant = 70 compliant recommendations (1 blocked: `ib088`).
