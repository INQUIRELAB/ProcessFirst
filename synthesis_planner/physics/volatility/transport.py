"""Rigorous upper bounds on volatile-species loss, coupling equilibrium vapour pressure to transport.

Three distinct quantities are kept separate:
1. thermodynamic volatility  - equilibrium partial pressures p_i (from ``potentials.predominance``);
2. kinetically limited transfer - bounded rates computed here;
3. measured net mass loss      - only from experiment; never produced by this module.

Bounds implemented (all SI internally)
--------------------------------------
* Vacuum / free evaporation, Hertz-Knudsen-Langmuir:
      J_i = α_i (p_i,eq − p_i,∞) sqrt(M_i / (2π R T))      [kg m⁻² s⁻¹]
  With α ≤ 1 and p_∞ ≥ 0, α = 1, p_∞ = 0 gives an upper bound. α is material-specific and
  generally unknown; the module never assumes a value < 1.
* Flowing carrier gas, saturated-outlet bound (mass balance on the gas stream):
      ṅ_i ≤ ṅ_carrier · p_i / (P − Σ p_vap)
  The carrier cannot leave more than saturated at the hot-zone equilibrium pressure.
* Sealed isothermal ampoule: the vapour inventory at equilibrium,
      n_i = p_i V / (R T)
  after which net loss from the condensed phase stops (no cold-spot transport assumed; a cold
  spot would make this a lower bound on transport, flagged in assumptions).
* Optional stagnant-film diffusion (only if the user supplies D_i and film thickness δ):
      J_i = D_i M_i p_i / (R T δ)   (dilute-species Fick's law)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from synthesis_planner.chem.formula import parse_formula
from synthesis_planner.physics.thermodynamics.janaf import R

BAR_TO_PA = 1.0e5
SCCM_TO_MOL_S = 101325.0 * 1e-6 / (R * 273.15) / 60.0  # standard conditions 273.15 K, 1 atm


def molar_mass_kg(formula: str) -> float:
    return float(parse_formula(formula).composition.weight) / 1000.0


@dataclass
class LossBound:
    regime: str
    species_rates_mol_s: dict[str, float] = field(default_factory=dict)
    element_rate_mol_s: float = 0.0
    element_loss_mol: float | None = None
    element_loss_fraction: float | None = None
    is_upper_bound: bool = True
    assumptions: list[str] = field(default_factory=list)
    equations: list[str] = field(default_factory=list)
    inputs: dict = field(default_factory=dict)


def hkl_vacuum_bound(vapour_bar: dict[str, float], element: str, T: float, area_m2: float,
                     duration_s: float, element_inventory_mol: float | None = None) -> LossBound:
    if area_m2 <= 0 or duration_s < 0 or T <= 0:
        raise ValueError("area must be > 0, duration >= 0, T > 0")
    rates = {}
    el_rate = 0.0
    for sp, p in vapour_bar.items():
        M = molar_mass_kg(sp)
        J = p * BAR_TO_PA * math.sqrt(M / (2 * math.pi * R * T))  # kg m^-2 s^-1
        n_dot = J * area_m2 / M
        rates[sp] = n_dot
        el_rate += n_dot * parse_formula(sp).composition.get_el_amt_dict().get(element, 0.0)
    out = LossBound("vacuum_HKL", rates, el_rate, el_rate * duration_s,
                    assumptions=["evaporation coefficient α = 1 (upper bound)", "no back-flux (p_∞ = 0)",
                                 "isothermal surface at T", "geometric area = evaporating area"],
                    equations=["J_i = α (p_i,eq − p_i,∞) sqrt(M_i/(2πRT))"],
                    inputs={"T_K": T, "area_m2": area_m2, "duration_s": duration_s})
    if element_inventory_mol:
        out.element_loss_fraction = min(1.0, out.element_loss_mol / element_inventory_mol)
    return out


def carrier_gas_bound(vapour_bar: dict[str, float], element: str, total_pressure_bar: float, flow_sccm: float,
                      duration_s: float, element_inventory_mol: float | None = None) -> LossBound:
    if flow_sccm <= 0 or total_pressure_bar <= 0:
        raise ValueError("flow and total pressure must be positive")
    p_vap = sum(vapour_bar.values())
    if p_vap >= total_pressure_bar:
        raise ValueError("equilibrium vapour pressure exceeds total pressure: boiling/sublimation regime; "
                         "the saturated-carrier bound is not applicable")
    n_carrier = flow_sccm * SCCM_TO_MOL_S
    rates = {sp: n_carrier * p / (total_pressure_bar - p_vap) for sp, p in vapour_bar.items()}
    el_rate = sum(r * parse_formula(sp).composition.get_el_amt_dict().get(element, 0.0) for sp, r in rates.items())
    out = LossBound("flowing_gas_saturated_outlet", rates, el_rate, el_rate * duration_s,
                    assumptions=["outlet gas at most saturated at hot-zone equilibrium pressure",
                                 "sccm referenced to 273.15 K, 1 atm", "vapour species dilute in carrier"],
                    equations=["ṅ_i ≤ ṅ_carrier · p_i/(P − Σp_vap)"],
                    inputs={"total_pressure_bar": total_pressure_bar, "flow_sccm": flow_sccm, "duration_s": duration_s})
    if element_inventory_mol:
        out.element_loss_fraction = min(1.0, out.element_loss_mol / element_inventory_mol)
    return out


def sealed_ampoule_inventory(vapour_bar: dict[str, float], element: str, T: float, volume_m3: float,
                             element_inventory_mol: float | None = None) -> LossBound:
    if volume_m3 <= 0:
        raise ValueError("ampoule volume must be positive")
    n = {sp: p * BAR_TO_PA * volume_m3 / (R * T) for sp, p in vapour_bar.items()}
    el = sum(v * parse_formula(sp).composition.get_el_amt_dict().get(element, 0.0) for sp, v in n.items())
    out = LossBound("sealed_ampoule_equilibrium_vapour", {k: float("nan") for k in n}, 0.0, el,
                    assumptions=["isothermal ampoule at T (no cold spot)", "ideal gas headspace",
                                 "condensed phase activity unchanged by vapour loss"],
                    equations=["n_i = p_i V/(RT)"], inputs={"T_K": T, "volume_m3": volume_m3})
    out.species_rates_mol_s = {}
    out.inputs["vapour_moles"] = n
    out.is_upper_bound = False  # exact equilibrium inventory under stated assumptions
    if element_inventory_mol:
        out.element_loss_fraction = min(1.0, el / element_inventory_mol)
    return out


def stagnant_film_rate(vapour_bar: dict[str, float], element: str, T: float, area_m2: float, D_m2_s: float,
                       film_m: float, duration_s: float, element_inventory_mol: float | None = None) -> LossBound:
    if D_m2_s <= 0 or film_m <= 0:
        raise ValueError("diffusivity and film thickness must be positive (user-supplied)")
    rates = {sp: D_m2_s * p * BAR_TO_PA / (R * T * film_m) * area_m2 for sp, p in vapour_bar.items()}
    el_rate = sum(r * parse_formula(sp).composition.get_el_amt_dict().get(element, 0.0) for sp, r in rates.items())
    out = LossBound("stagnant_film_diffusion", rates, el_rate, el_rate * duration_s, is_upper_bound=False,
                    assumptions=["dilute vapour species", "zero concentration at film edge", "user-supplied D and δ"],
                    equations=["J_i = D_i p_i /(R T δ)  [mol m⁻² s⁻¹]"],
                    inputs={"D_m2_s": D_m2_s, "film_m": film_m, "area_m2": area_m2})
    if element_inventory_mol:
        out.element_loss_fraction = min(1.0, out.element_loss_mol / element_inventory_mol)
    return out
