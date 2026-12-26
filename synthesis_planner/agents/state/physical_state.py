"""Shared physical state passed between experts.

Every expert reads from and writes to this state through validated methods. Units are fixed:
amounts in mol, temperature in K internally (inputs in °C are converted at the tool boundary),
pressure in bar, time in s. Mass-changing updates (e.g. volatile loss) go through
``apply_element_loss`` which enforces non-negativity and records provenance.
"""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from synthesis_planner.chem.formula import parse_formula

AIR_O2_FRACTION = 0.2095  # dry air, mole fraction (standard composition)


class Atmosphere(BaseModel):
    kind: Literal["air", "oxygen", "inert", "vacuum", "reducing_H2", "sulfidizing_H2S", "sulfur_vapour", "custom"]
    total_pressure_bar: float = Field(1.0, gt=0)
    pO2_bar: float | None = Field(None, gt=0, description="explicit O2 partial pressure (inert/vacuum/custom)")
    pO2_bar_range: tuple[float, float] | None = Field(None, description="explicit assumed bounds when pO2 is not known")
    H2O_to_H2_ratio: float | None = Field(None, gt=0)
    H2S_to_H2_ratio: float | None = Field(None, gt=0)
    pS2_bar: float | None = Field(None, gt=0)
    custom_partial_pressures_bar: dict[str, float] | None = None

    @model_validator(mode="after")
    def _check_range(self):
        if self.pO2_bar_range is not None:
            lo, hi = self.pO2_bar_range
            if not (0 < lo <= hi):
                raise ValueError("pO2_bar_range must satisfy 0 < lo <= hi")
        return self

    def gas_potential_specs(self) -> tuple[list[dict[str, float]], list[str], list[str]]:
        """Return (list of fixed-gas specs to evaluate, assumptions, missing information).

        Several specs are returned when the user supplied a range (bounded assessment).
        """
        P = self.total_pressure_bar
        assumptions: list[str] = []
        missing: list[str] = []
        specs: list[dict[str, float]] = []
        if self.kind == "air":
            specs = [{"O2": AIR_O2_FRACTION * P}]
            assumptions.append(f"dry air, x(O2) = {AIR_O2_FRACTION}")
        elif self.kind == "oxygen":
            specs = [{"O2": P}]
        elif self.kind in ("inert", "vacuum"):
            if self.pO2_bar is not None:
                specs = [{"O2": self.pO2_bar}]
            elif self.pO2_bar_range is not None:
                specs = [{"O2": self.pO2_bar_range[0]}, {"O2": self.pO2_bar_range[1]}]
                assumptions.append(f"residual pO2 bounded in {self.pO2_bar_range} bar (user/planner-declared)")
            else:
                missing.append("residual pO2 (or an explicit pO2 range) for the inert/vacuum atmosphere")
        elif self.kind == "reducing_H2":
            if self.H2O_to_H2_ratio is None:
                missing.append("H2O/H2 ratio (dew point) of the reducing gas")
            else:
                r = self.H2O_to_H2_ratio
                specs = [{"H2": P / (1 + r), "H2O": P * r / (1 + r)}]
        elif self.kind == "sulfidizing_H2S":
            if self.H2S_to_H2_ratio is None:
                missing.append("H2S/H2 ratio of the sulfidizing gas")
            else:
                r = self.H2S_to_H2_ratio
                specs = [{"H2": P / (1 + r), "H2S": P * r / (1 + r)}]
        elif self.kind == "sulfur_vapour":
            if self.pS2_bar is None:
                missing.append("S2 partial pressure of the sulfur-vapour atmosphere")
            else:
                specs = [{"S2": self.pS2_bar}]
        elif self.kind == "custom":
            if not self.custom_partial_pressures_bar:
                missing.append("custom partial pressures")
            else:
                specs = [dict(self.custom_partial_pressures_bar)]
        return specs, assumptions, missing

    def supplied_reactant_gases(self) -> frozenset[str]:
        """Gas species deliberately supplied by this atmosphere, i.e. available as reactants in an
        open system. Residual impurities (pO2 of an inert gas or vacuum) set potentials but are not
        a reagent supply."""
        return {
            "air": frozenset({"O2"}),
            "oxygen": frozenset({"O2"}),
            "reducing_H2": frozenset({"H2", "H2O"}),
            "sulfidizing_H2S": frozenset({"H2", "H2S"}),
            "sulfur_vapour": frozenset({"S2"}),
            "custom": frozenset(self.custom_partial_pressures_bar or ()),
        }.get(self.kind, frozenset())


class Containment(BaseModel):
    kind: Literal["open_flow", "static_open", "sealed_ampoule", "vacuum_open"]
    flow_sccm: float | None = Field(None, gt=0)
    ampoule_volume_cm3: float | None = Field(None, gt=0)
    exposed_area_cm2: float | None = Field(None, gt=0)


class ThermalStep(BaseModel):
    T_C: float = Field(..., ge=-273.15)
    duration_h: float = Field(..., ge=0)
    ramp_C_per_min: float | None = Field(None, gt=0)

    @property
    def T_K(self) -> float:
        return self.T_C + 273.15


class PhaseAmount(BaseModel):
    formula: str
    moles: float = Field(..., ge=0)
    phase: Literal["condensed", "gas"] = "condensed"
    source: str = "input"

    @field_validator("formula")
    @classmethod
    def _parse(cls, v):
        parse_formula(v)
        return v


class ProvenanceEntry(BaseModel):
    step: int
    expert: str
    action: str
    detail: dict = Field(default_factory=dict)


class PhysicalState(BaseModel):
    target: str
    precursors: list[PhaseAmount] = Field(default_factory=list)
    atmosphere: Atmosphere | None = None
    containment: Containment | None = None
    thermal_history: list[ThermalStep] = Field(default_factory=list)
    element_inventory_mol: dict[str, float] = Field(default_factory=dict)
    phases: list[PhaseAmount] = Field(default_factory=list)
    gas_species_bar: dict[str, float] = Field(default_factory=dict)
    reaction_extent: float | None = Field(None, ge=0, le=1)
    element_losses_mol: dict[str, float] = Field(default_factory=dict)
    uncertainties: dict[str, str] = Field(default_factory=dict)
    provenance: list[ProvenanceEntry] = Field(default_factory=list)

    @field_validator("target")
    @classmethod
    def _target(cls, v):
        parse_formula(v)
        return v

    def initialise_inventory(self) -> None:
        inv: dict[str, float] = {}
        for p in self.precursors:
            for el, amt in parse_formula(p.formula).composition.get_el_amt_dict().items():
                inv[el] = inv.get(el, 0.0) + amt * p.moles
        self.element_inventory_mol = inv
        self.phases = [p.model_copy() for p in self.precursors]

    def apply_element_loss(self, element: str, moles: float, step: int, expert: str, reason: str) -> float:
        """Remove ``moles`` of ``element`` (capped at the inventory); returns the amount actually removed."""
        if moles < 0 or not math.isfinite(moles):
            raise ValueError(f"invalid loss {moles}")
        have = self.element_inventory_mol.get(element, 0.0)
        removed = min(have, moles)
        self.element_inventory_mol[element] = have - removed
        self.element_losses_mol[element] = self.element_losses_mol.get(element, 0.0) + removed
        self.provenance.append(ProvenanceEntry(step=step, expert=expert, action="element_loss",
                                               detail={"element": element, "requested_mol": moles,
                                                       "removed_mol": removed, "reason": reason}))
        return removed

    def target_stoichiometry_supported(self) -> dict:
        """Can the current inventory still form the target? Returns limiting element analysis."""
        comp = parse_formula(self.target).composition.get_el_amt_dict()
        ratios = {el: self.element_inventory_mol.get(el, 0.0) / amt for el, amt in comp.items()}
        missing = [el for el, r in ratios.items() if r <= 0]
        limiting = min(ratios, key=ratios.get) if ratios else None
        return {"max_target_mol": min(ratios.values()) if ratios else 0.0, "limiting_element": limiting,
                "missing_elements": missing, "per_element_ratio": ratios}

    def validate_physical(self) -> list[str]:
        problems = []
        for el, n in self.element_inventory_mol.items():
            if n < -1e-12:
                problems.append(f"negative inventory for {el}: {n}")
        if self.reaction_extent is not None and not (0 <= self.reaction_extent <= 1):
            problems.append("reaction extent outside [0, 1]")
        for s in self.thermal_history:
            if s.T_K <= 0:
                problems.append("non-positive absolute temperature")
        return problems
