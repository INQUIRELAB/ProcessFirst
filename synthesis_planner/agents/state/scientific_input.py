"""Structured Scientific Input Contract for Context-Conditioned Synthesis Planning.

Provides a rigorous materials-science specification for synthesis requests:
- Explicit distinction between target formula, physical phase, polymorph, and crystal structure.
- Distinguishes heating phase (e.g. cubic perovskite at 1350 °C) from desired final phase after cooling (e.g. tetragonal at 25 °C).
- Tracking of precursor identities, initial states, lab inventory availability, and grain sizes.
- Detailed synthesis environment (atmosphere, partial pressures, containment, gas flow, venting).
- Realistic laboratory equipment boundaries and thermal/crucible limits.
- Distinction between HARD_CONSTRAINT, PREFERENCE, and OPTIMIZATION_VARIABLE.
- Field-level provenance tracking: USER_SPECIFIED, EXPERIMENTALLY_SOURCED, PREDICTED, ASSUMED, UNKNOWN.
- Full multistep processing stages: calcination, reaction, sintering, annealing, cooling, characterization.
- Prohibits silent chemical inference of physical equipment or experimental context.
- Strict phase matching rules for thermodynamic evaluation.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, model_validator


class PlanningMode(str, Enum):
    """User-selectable planning mode separating independent prediction from reproduction."""
    MODE_A_PHYSICS_ONLY = "MODE_A_PHYSICS_ONLY"
    MODE_B_PHYSICS_PLUS_MECHANISM_TRANSFER = "MODE_B_PHYSICS_PLUS_MECHANISM_TRANSFER"
    MODE_C_LITERATURE_ASSISTED_REPRODUCTION = "MODE_C_LITERATURE_ASSISTED_REPRODUCTION"


class ConstraintType(str, Enum):
    """Categorizes how the planner must treat an input parameter."""
    HARD_CONSTRAINT = "HARD_CONSTRAINT"              # Inviolable constraint; planner must fail/block if unsatisfied
    PREFERENCE = "PREFERENCE"                        # Soft researcher preference; may be adapted with scientific justification
    OPTIMIZATION_VARIABLE = "OPTIMIZATION_VARIABLE"  # Unspecified variable to be predicted or optimized by the planner


class ProvenanceSource(str, Enum):
    """Field-level provenance indicator."""
    USER_SPECIFIED = "USER_SPECIFIED"
    EXPERIMENTALLY_SOURCED = "EXPERIMENTALLY_SOURCED"
    PREDICTED = "PREDICTED"
    ASSUMED = "ASSUMED"
    UNKNOWN = "UNKNOWN"


class PhysicalPhase(str, Enum):
    """Macroscopic and crystallographic phase state."""
    CONDENSED_SOLID = "condensed_solid"
    POLYCRYSTALLINE_CERAMIC = "polycrystalline_ceramic"
    SINGLE_CRYSTAL = "single_crystal"
    THIN_FILM = "thin_film"
    NANOPOWDER = "nanopowder"
    MELT_LIQUID = "melt_liquid"
    GAS_VAPOR = "gas_vapor"
    UNKNOWN = "unknown"


class ProductForm(str, Enum):
    """Macroscopic product architecture or morphology."""
    POWDER = "powder"
    DENSE_PELLET = "dense_pellet"
    PELLET = "pellet"
    THIN_FILM = "thin_film"
    COATING = "coating"
    SINGLE_CRYSTAL = "single_crystal"
    NANOMATERIAL = "nanomaterial"
    POROUS_BODY = "porous_body"
    FIBER = "fiber"
    UNSPECIFIED = "unspecified"


class SynthesisMethodFamily(str, Enum):
    """Broad technological family for materials synthesis."""
    CONVENTIONAL_SOLID_STATE = "conventional_solid_state"
    MECHANOCHEMICAL = "mechanochemical"
    SOLUTION_PRECIPITATION = "solution_precipitation"
    SOL_GEL = "sol_gel"
    HYDROTHERMAL_SOLVOTHERMAL = "hydrothermal_solvothermal"
    THIN_FILM_DEPOSITION = "thin_film_deposition"
    VAPOR_PHASE_TRANSPORT = "vapor_phase_transport"
    FLUX_GROWTH = "flux_growth"
    UNKNOWN = "unknown"


class SynthesisMethod(str, Enum):
    """Primary synthesis methodology (legacy & granular)."""
    SOLID_STATE_CERAMIC = "solid_state_ceramic"
    FLUX_GROWTH = "flux_growth"
    SEALED_TUBE_VAPOR_TRANSPORT = "sealed_tube_vapor_transport"
    SOL_GEL = "sol_gel"
    HYDROTHERMAL = "hydrothermal"
    MECHANICAL_ALLOYING = "mechanical_alloying"
    ARC_MELTING = "arc_melting"
    THIN_FILM_DEPOSITION = "thin_film_deposition"
    UNKNOWN = "unknown"


class ContainmentKind(str, Enum):
    """Atmospheric containment configuration."""
    OPEN_FLOW = "open_flow"
    SEALED_AMPOULE = "sealed_ampoule"
    VACUUM_OPEN = "vacuum_open"
    STATIC_OPEN = "static_open"
    CLOSED_CRUCIBLE_SACRIFICIAL_BED = "closed_crucible_sacrificial_bed"
    AUTOCLAVE_HYDROTHERMAL = "autoclave_hydrothermal"
    HOT_PRESS = "hot_press"
    UNKNOWN = "unknown"


class AtmosphereKind(str, Enum):
    """Gaseous reaction atmosphere."""
    AIR = "air"
    OXYGEN = "oxygen"
    INERT_ARGON = "inert_argon"
    INERT_NITROGEN = "inert_nitrogen"
    REDUCING_H2_AR = "reducing_H2_Ar"
    VACUUM = "vacuum"
    SULFIDIZING_H2S = "sulfidizing_H2S"
    CUSTOM = "custom"
    UNKNOWN = "unknown"


class ProcessingStageKind(str, Enum):
    """Individual thermal or physical processing stage."""
    CALCINATION = "calcination"                  # Precursor decarbonation/outgassing (loose powder)
    SYNTHESIS_REACTION = "synthesis_reaction"    # Primary intermediate/solid-state reaction
    SINTERING = "sintering"                      # High-temperature densification (compacted pellet)
    ANNEALING = "annealing"                      # Homogenization or defect equilibrium tuning
    COOLING = "cooling"                          # Controlled cooling profile (furnace cool vs quench)
    CHARACTERIZATION = "characterization"        # Quality check (XRD phase purity, density)


class ProcessingStage(BaseModel):
    """A single discrete processing stage in the synthesis program."""
    stage_name: str
    stage_kind: ProcessingStageKind
    temperature_C: Optional[float] = None
    duration_h: Optional[float] = None
    heating_rate_C_min: Optional[float] = None
    cooling_rate_C_min: Optional[float] = None
    atmosphere: Optional[AtmosphereKind] = None
    containment: Optional[ContainmentKind] = None
    purpose: str = ""
    is_predicted: bool = True
    provenance: ProvenanceSource = ProvenanceSource.PREDICTED


class PrecursorInput(BaseModel):
    """Specification of an initial reactant precursor."""
    formula: str
    phase: str = "condensed"
    polymorph: Optional[str] = None
    purity_percent: Optional[float] = None
    particle_radius_um: Optional[float] = None
    in_lab_inventory: bool = True               # True if currently on shelf in lab
    allowed_as_substitute: bool = True          # True if planner may substitute with alternatives
    provenance: ProvenanceSource = ProvenanceSource.USER_SPECIFIED
    constraint_type: ConstraintType = ConstraintType.PREFERENCE


class TargetSpecification(BaseModel):
    """Exact target identity and desired materials characteristics."""
    formula: str
    desired_phase: PhysicalPhase = PhysicalPhase.CONDENSED_SOLID
    crystal_structure: Optional[str] = None      # e.g., "perovskite", "spinel", "layered"
    space_group: Optional[str] = None            # e.g., "Pm-3m", "Fd-3m", "P4mm"
    polymorph_name: Optional[str] = None         # e.g., "rutile", "anatase", "tetragonal", "cubic"
    heating_phase: Optional[str] = None          # High-temperature phase during dwell (e.g., cubic perovskite)
    cooling_final_phase: Optional[str] = None    # Room-temperature phase after cooling (e.g., tetragonal ferroelectric)
    product_form: ProductForm = ProductForm.UNSPECIFIED
    morphology: Optional[str] = None             # e.g. "thin_film_absorber", "dense_grain_boundary", "nanopowder"
    characterization_temperature_C: Optional[float] = None
    target_properties: Dict[str, Any] = Field(default_factory=dict) # e.g. {"dielectric_constant": 1500}
    synthesis_objective: str = "phase_pure_polycrystalline"         # e.g. "powder_synthesis", "dense_sintered_pellet", "thin_film_deposition"
    provenance: ProvenanceSource = ProvenanceSource.USER_SPECIFIED
    constraint_type: ConstraintType = ConstraintType.HARD_CONSTRAINT

    @property
    def is_product_form_specified(self) -> bool:
        """Returns True if user explicitly specified a product form (prohibiting unverified bulk assumptions)."""
        return self.product_form != ProductForm.UNSPECIFIED


class EnvironmentSpecification(BaseModel):
    """Atmospheric and containment context of synthesis."""
    atmosphere: AtmosphereKind = AtmosphereKind.AIR
    containment: ContainmentKind = ContainmentKind.OPEN_FLOW
    total_pressure_bar: float = 1.0
    partial_pressures_bar: Dict[str, float] = Field(default_factory=dict)
    flow_rate_sccm: Optional[float] = None
    ampoule_volume_cm3: Optional[float] = None
    venting_capable_of_toxic_effluent: bool = True  # True if furnace exhaust safely scrubs NOx, SOx, H2S
    atmosphere_constraint: ConstraintType = ConstraintType.PREFERENCE
    containment_constraint: ConstraintType = ConstraintType.PREFERENCE
    provenance: ProvenanceSource = ProvenanceSource.USER_SPECIFIED

    @model_validator(mode="after")
    def populate_defaults_from_kind(self) -> EnvironmentSpecification:
        if self.atmosphere == AtmosphereKind.AIR and not self.partial_pressures_bar:
            self.partial_pressures_bar = {"O2": 0.2095, "N2": 0.7808, "Ar": 0.0093}
        elif self.atmosphere == AtmosphereKind.OXYGEN and not self.partial_pressures_bar:
            self.partial_pressures_bar = {"O2": self.total_pressure_bar}
        elif self.atmosphere in (AtmosphereKind.INERT_ARGON, AtmosphereKind.INERT_NITROGEN) and not self.partial_pressures_bar:
            gas = "Ar" if self.atmosphere == AtmosphereKind.INERT_ARGON else "N2"
            self.partial_pressures_bar = {gas: self.total_pressure_bar, "O2": 1e-6}
        elif self.atmosphere == AtmosphereKind.VACUUM and not self.partial_pressures_bar:
            self.partial_pressures_bar = {"residual": 1e-5}
        return self


class EquipmentLimits(BaseModel):
    """Laboratory equipment operating limits."""
    furnace_type: Optional[str] = None           # "tube_furnace", "muffle_box", "induction", "arc_melter"
    max_temperature_C: float = 1600.0
    min_temperature_C: float = 25.0
    max_heating_rate_C_min: Optional[float] = 20.0
    max_cooling_rate_C_min: Optional[float] = 30.0
    crucible_materials_available: List[str] = Field(default_factory=lambda: ["alumina", "platinum", "quartz", "zirconia", "graphite"])
    max_pressure_bar: float = 1.0
    allows_reactive_gases: bool = True
    allows_vacuum: bool = True
    available_methods: List[SynthesisMethodFamily] = Field(default_factory=list)
    available_equipment: List[str] = Field(default_factory=list)
    constraint_type: ConstraintType = ConstraintType.HARD_CONSTRAINT
    provenance: ProvenanceSource = ProvenanceSource.ASSUMED


class KineticSpecification(BaseModel):
    """Kinetic parameters, powder preparation, and transport modifiers."""
    milling_method: Optional[str] = None         # "planetary_ball_mill", "hand_agate_mortar"
    milling_duration_h: Optional[float] = None
    milling_rpm: Optional[float] = None
    average_particle_radius_um: Optional[float] = 1.0
    flux_compound: Optional[str] = None          # e.g., "NaCl-KCl", "Bi2O3", "Li2SO4"
    flux_ratio_wt_percent: Optional[float] = None
    intermediate_regrinds: int = 0
    D0_m2_s: Optional[float] = None
    Ea_kJ_mol: Optional[float] = None
    constraint_type: ConstraintType = ConstraintType.PREFERENCE
    provenance: ProvenanceSource = ProvenanceSource.ASSUMED


class ThermalProgramSpecification(BaseModel):
    """Prescribed or predicted thermal profile."""
    mode: str = "TO_BE_PREDICTED"                # "PRESCRIBED" or "TO_BE_PREDICTED"
    primary_temperature_C: Optional[float] = None
    soak_duration_h: Optional[float] = None
    stages: List[ProcessingStage] = Field(default_factory=list)
    cooling_method: str = "furnace_cool"         # "furnace_cool", "air_quench", "ice_water_quench"
    cooling_rate_C_min: Optional[float] = 5.0
    exceeds_equipment_limit: bool = False
    unconstrained_primary_temperature_C: Optional[float] = None
    provenance: ProvenanceSource = ProvenanceSource.PREDICTED


class ScientificSynthesisContract(BaseModel):
    """Unified, strongly typed input contract for context-conditioned synthesis planning."""
    query_id: str
    target: TargetSpecification
    synthesis_method: SynthesisMethod = SynthesisMethod.SOLID_STATE_CERAMIC
    planning_mode: PlanningMode = PlanningMode.MODE_B_PHYSICS_PLUS_MECHANISM_TRANSFER
    precursors: List[PrecursorInput] = Field(default_factory=list)
    environment: EnvironmentSpecification = Field(default_factory=EnvironmentSpecification)
    equipment: EquipmentLimits = Field(default_factory=EquipmentLimits)
    kinetics: KineticSpecification = Field(default_factory=KineticSpecification)
    thermal_program: ThermalProgramSpecification = Field(default_factory=ThermalProgramSpecification)
    literature_doi: Optional[str] = None
    excluded_dois: List[str] = Field(default_factory=list)
    provenance_ledger: Dict[str, ProvenanceSource] = Field(default_factory=dict)
    unspecified_variables: List[str] = Field(default_factory=lambda: ["primary_temperature_C", "soak_duration_h", "stages"])

    def is_hard_constraint(self, field_path: str) -> bool:
        """Check if an input field is marked as an inviolable HARD_CONSTRAINT."""
        if field_path == "target.formula" or field_path == "target":
            return self.target.constraint_type == ConstraintType.HARD_CONSTRAINT
        elif field_path.startswith("precursors"):
            return any(p.constraint_type == ConstraintType.HARD_CONSTRAINT for p in self.precursors)
        elif field_path == "equipment.max_temperature_C" or field_path.startswith("equipment"):
            return self.equipment.constraint_type == ConstraintType.HARD_CONSTRAINT
        elif field_path == "environment.atmosphere":
            return self.environment.atmosphere_constraint == ConstraintType.HARD_CONSTRAINT
        elif field_path == "environment.containment":
            return self.environment.containment_constraint == ConstraintType.HARD_CONSTRAINT
        return False

    def field_provenance(self, field_path: str) -> ProvenanceSource:
        return self.provenance_ledger.get(field_path, ProvenanceSource.UNKNOWN)

    def record_provenance(self, field_path: str, prov: ProvenanceSource) -> None:
        self.provenance_ledger[field_path] = prov

    @property
    def product_form(self) -> ProductForm:
        return self.target.product_form

    def is_product_form_specified(self) -> bool:
        """Indicates whether product form was explicitly set (preventing silent powder inference)."""
        return self.target.is_product_form_specified

    def get_effective_product_form(self) -> Tuple[ProductForm, str]:
        """Returns the product form along with transparent qualification of any default assumptions."""
        if self.target.is_product_form_specified:
            return self.target.product_form, f"User-specified product architecture: {self.target.product_form.value}."
        return (
            ProductForm.POWDER,
            "ASSUMPTION: Product form unspecified by user; provisionally evaluated as polycrystalline powder. "
            "Researcher should clarify target architecture (e.g., thin film vs sintered pellet vs powder).",
        )

    def check_method_compatibility(self, method: Union[SynthesisMethodFamily, str]) -> Tuple[bool, str]:
        """Check compatibility between synthesis method and target product form/equipment limits."""
        try:
            m_fam = SynthesisMethodFamily(method) if isinstance(method, str) else method
        except ValueError:
            m_fam = SynthesisMethodFamily.UNKNOWN

        pform = self.target.product_form

        # Rule 1: Thin film cannot be synthesized via bulk powder ceramic routes without downstream deposition
        if pform in (ProductForm.THIN_FILM, ProductForm.COATING):
            if m_fam in (SynthesisMethodFamily.CONVENTIONAL_SOLID_STATE, SynthesisMethodFamily.MECHANOCHEMICAL):
                return False, (
                    f"Method '{m_fam.value}' produces bulk powder/pellets, incompatible with requested "
                    f"product form '{pform.value}' unless specified as precursor target fabrication."
                )

        # Rule 2: Single crystal requires growth techniques
        if pform == ProductForm.SINGLE_CRYSTAL:
            if m_fam not in (SynthesisMethodFamily.FLUX_GROWTH, SynthesisMethodFamily.VAPOR_PHASE_TRANSPORT):
                return False, f"Single crystal product form requires flux or vapor transport; incompatible with {m_fam.value}."

        # Rule 3: Equipment limit checks
        if self.equipment.available_methods and m_fam not in self.equipment.available_methods:
            return False, (
                f"Synthesis method '{m_fam.value}' is not within available laboratory techniques "
                f"({[m.value for m in self.equipment.available_methods]})."
            )

        return True, "Compatible"

    def get_hard_constraints(self) -> Dict[str, Any]:
        """Collect all user-defined hard constraints."""
        hard: Dict[str, Any] = {"target": self.target.formula}
        if self.target.desired_phase:
            hard["desired_phase"] = self.target.desired_phase.value
        if self.equipment.constraint_type == ConstraintType.HARD_CONSTRAINT:
            hard["equipment_max_T_C"] = self.equipment.max_temperature_C
        if self.environment.atmosphere_constraint == ConstraintType.HARD_CONSTRAINT:
            hard["atmosphere"] = self.environment.atmosphere.value
        if self.environment.containment_constraint == ConstraintType.HARD_CONSTRAINT:
            hard["containment"] = self.environment.containment.value
        hard_precursors = [p.formula for p in self.precursors if p.constraint_type == ConstraintType.HARD_CONSTRAINT]
        if hard_precursors:
            hard["precursors_fixed"] = hard_precursors
        return hard

    def get_optimization_variables(self) -> List[str]:
        """List variables intended for prediction / optimization by the planner."""
        vars_to_optimize = list(self.unspecified_variables)
        if self.thermal_program.mode == "TO_BE_PREDICTED":
            if "primary_temperature_C" not in vars_to_optimize:
                vars_to_optimize.append("primary_temperature_C")
            if "soak_duration_h" not in vars_to_optimize:
                vars_to_optimize.append("soak_duration_h")
            if "stages" not in vars_to_optimize:
                vars_to_optimize.append("stages")
        if not self.precursors:
            if "precursors" not in vars_to_optimize:
                vars_to_optimize.append("precursors")
        return vars_to_optimize

    def to_legacy_user_query(self) -> Any:
        """Convert this contract to a legacy UserQuery object for backward compatibility."""
        from synthesis_planner.agents.state.physical_state import Atmosphere, Containment
        from synthesis_planner.agents.state.planner_state import UserQuery

        atm_str = self.environment.atmosphere.value
        if "inert" in atm_str:
            legacy_atm_kind = "inert"
        elif "reducing" in atm_str:
            legacy_atm_kind = "reducing_H2"
        elif "sulfidizing" in atm_str:
            legacy_atm_kind = "sulfidizing_H2S"
        elif atm_str in ("air", "oxygen", "vacuum"):
            legacy_atm_kind = atm_str
        else:
            legacy_atm_kind = "air"

        atm = Atmosphere(
            kind=legacy_atm_kind,
            total_pressure_bar=self.environment.total_pressure_bar,
            partial_pressures_bar=self.environment.partial_pressures_bar,
        )
        cont = Containment(kind=self.environment.containment.value)

        avail = [p.formula for p in self.precursors if p.in_lab_inventory] or None

        return UserQuery(
            target=self.target.formula,
            atmosphere=atm,
            containment=cont,
            atmosphere_provenance=self.environment.provenance.value.lower(),
            max_T_C=self.equipment.max_temperature_C,
            available_precursors=avail,
            notes=f"Objective: {self.target.synthesis_objective}; Method: {self.synthesis_method.value}",
        )

    @classmethod
    def from_legacy_user_query(cls, query: Any, query_id: str = "query") -> ScientificSynthesisContract:
        """Build a contract from a legacy UserQuery object."""
        target_formula = getattr(query, "target", "")
        atm_kind = AtmosphereKind.AIR
        cont_kind = ContainmentKind.OPEN_FLOW
        partial_p = {}
        total_p = 1.0

        if getattr(query, "atmosphere", None) is not None:
            raw_atm = query.atmosphere.kind.lower()
            if raw_atm == "air":
                atm_kind = AtmosphereKind.AIR
            elif raw_atm in ("oxygen", "o2"):
                atm_kind = AtmosphereKind.OXYGEN
            elif "inert" in raw_atm or "ar" in raw_atm:
                atm_kind = AtmosphereKind.INERT_ARGON
            elif "vacuum" in raw_atm:
                atm_kind = AtmosphereKind.VACUUM
            elif "h2" in raw_atm or "reducing" in raw_atm:
                atm_kind = AtmosphereKind.REDUCING_H2_AR
            total_p = getattr(query.atmosphere, "total_pressure_bar", 1.0)
            partial_p = getattr(query.atmosphere, "partial_pressures_bar", {})

        if getattr(query, "containment", None) is not None:
            raw_cont = query.containment.kind.lower()
            if raw_cont in ("sealed_ampoule", "ampoule", "sealed"):
                cont_kind = ContainmentKind.SEALED_AMPOULE
            elif raw_cont in ("vacuum_open", "vacuum"):
                cont_kind = ContainmentKind.VACUUM_OPEN
            else:
                cont_kind = ContainmentKind.OPEN_FLOW

        precs = []
        if getattr(query, "available_precursors", None):
            for p in query.available_precursors:
                precs.append(PrecursorInput(formula=p, in_lab_inventory=True, provenance=ProvenanceSource.USER_SPECIFIED))

        max_t = getattr(query, "max_T_C", None) or 1600.0

        # Parse potential product form from query or notes
        notes_str = (getattr(query, "notes", "") or "").lower()
        pform = ProductForm.UNSPECIFIED
        if hasattr(query, "product_form") and getattr(query, "product_form"):
            try:
                pform = ProductForm(getattr(query, "product_form"))
            except ValueError:
                pform = ProductForm.UNSPECIFIED
        elif "thin_film" in notes_str or "thin film" in notes_str:
            pform = ProductForm.THIN_FILM
        elif "pellet" in notes_str or "sinter" in notes_str:
            pform = ProductForm.DENSE_PELLET
        elif "powder" in notes_str:
            pform = ProductForm.POWDER
        elif "single_crystal" in notes_str or "single crystal" in notes_str:
            pform = ProductForm.SINGLE_CRYSTAL

        contract = cls(
            query_id=query_id,
            target=TargetSpecification(
                formula=target_formula,
                product_form=pform,
                provenance=ProvenanceSource.USER_SPECIFIED if pform != ProductForm.UNSPECIFIED else ProvenanceSource.ASSUMED,
            ),
            precursors=precs,
            environment=EnvironmentSpecification(
                atmosphere=atm_kind,
                containment=cont_kind,
                total_pressure_bar=total_p,
                partial_pressures_bar=partial_p,
                provenance=ProvenanceSource.USER_SPECIFIED if getattr(query, "atmosphere", None) else ProvenanceSource.ASSUMED,
            ),
            equipment=EquipmentLimits(max_temperature_C=max_t, provenance=ProvenanceSource.USER_SPECIFIED if getattr(query, "max_T_C", None) else ProvenanceSource.ASSUMED),
        )
        return contract
