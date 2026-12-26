"""Ordered & Parameterized Synthesis Process Graph Representation.

Replaces unordered Stage 1 sigmoid flags with a directed acyclic graph (DAG)
of execution steps carrying explicit:
  - Sequential ordering & upstream step dependencies (`depends_on`, `edges`)
  - Repeated thermal cycles (e.g., calcination -> intermediate regrind -> sinter)
  - Heating and cooling ramp rates (`ramp_rate_C_per_min`) & hold durations
  - Intermediate material states (`input_material_state` -> `output_material_state`)
  - Equipment-specific steps (`equipment`, reactor pressure, containment, atmosphere)

Explicitly classifies every emitted graph as a
`"physically_screened_synthesis_route_proposal"` (`executable_protocol_verified=False`)
until reactor-level execution parameters are calibrated.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from synthesis_planner.data.nomad_process_schema import NOMADMethodFamily


@dataclass
class ProcessStepNode:
    step_id: str
    stage_order: int
    operation: str
    depends_on: list[str]
    equipment: str
    target_temperature_C: float | None
    ramp_rate_C_per_min: float | None
    hold_duration_min: float | None
    atmosphere_kind: str
    pressure_mtorr: float | None
    containment_kind: str
    input_material_state: str
    output_material_state: str
    parameter_source: str
    parameters: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "stage_order": self.stage_order,
            "operation": self.operation,
            "depends_on": list(self.depends_on),
            "equipment": self.equipment,
            "target_temperature_C": round(self.target_temperature_C, 1) if self.target_temperature_C is not None else None,
            "ramp_rate_C_per_min": round(self.ramp_rate_C_per_min, 2) if self.ramp_rate_C_per_min is not None else None,
            "hold_duration_min": round(self.hold_duration_min, 1) if self.hold_duration_min is not None else None,
            "atmosphere_kind": self.atmosphere_kind,
            "pressure_mtorr": round(self.pressure_mtorr, 4) if self.pressure_mtorr is not None else None,
            "containment_kind": self.containment_kind,
            "input_material_state": self.input_material_state,
            "output_material_state": self.output_material_state,
            "parameter_source": self.parameter_source,
            "parameters": self.parameters,
        }


@dataclass
class ProcessProtocolGraph:
    target: str
    method_family: str
    nodes: list[ProcessStepNode]
    edges: list[dict[str, str]]
    n_thermal_cycles: int
    dag_valid: bool
    artifact_classification: str = "physically_screened_synthesis_route_proposal"
    executable_protocol_verified: bool = False
    missing_for_autonomous_execution: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "method_family": self.method_family,
            "artifact_classification": self.artifact_classification,
            "executable_protocol_verified": self.executable_protocol_verified,
            "dag_valid": self.dag_valid,
            "n_steps": len(self.nodes),
            "n_thermal_cycles": self.n_thermal_cycles,
            "ordered_operations": [n.operation for n in self.nodes],
            "intermediate_states": [n.output_material_state for n in self.nodes],
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": list(self.edges),
            "missing_for_autonomous_execution": list(self.missing_for_autonomous_execution),
        }


def validate_process_dag(nodes: list[ProcessStepNode]) -> tuple[bool, list[dict[str, str]]]:
    """Verify strict topological acyclicity and build edge list."""
    seen: set[str] = set()
    edges: list[dict[str, str]] = []
    for idx, node in enumerate(nodes, start=1):
        if node.stage_order != idx:
            return False, edges
        for dep in node.depends_on:
            if dep not in seen:
                return False, edges
            edges.append({"source": dep, "target": node.step_id, "relation": "precedes"})
        seen.add(node.step_id)
    return bool(nodes), edges


def build_process_protocol_graph(
    target: str,
    method_family: str,
    effective_precursors: list[str],
    T_eff_C: float | None,
    duration_min: float,
    pressure_mtorr: float | None,
    atmosphere_kind: str,
    containment_kind: str,
    op_probs: dict[str, float] | None = None,
    pre_heat_T_C: float | None = None,
    decomposition_info: dict[str, Any] | None = None,
    volatility_info: dict[str, Any] | None = None,
    cooling_mode: str | None = None,
    substrate_material: str | None = None,
    growth_per_cycle_A: float | None = None,
    has_decomposing_precursors: bool = False,
) -> ProcessProtocolGraph:
    """Construct a causal, ordered, and parameterized process DAG from physical + Stage 1 signals."""
    op_probs = op_probs or {}
    dec = decomposition_info or {}
    vol = volatility_info or {}
    nodes: list[ProcessStepNode] = []
    prev_ids: list[str] = []
    cur_state = f"weighed_precursors({', '.join(effective_precursors)})"

    def _add(
        operation: str,
        equipment: str,
        temp_c: float | None,
        ramp: float | None,
        hold: float | None,
        atm: str,
        p_mt: float | None,
        cont: str,
        out_state: str,
        source: str,
        params: dict[str, Any] | None = None,
        deps: list[str] | None = None,
    ) -> str:
        nonlocal cur_state, prev_ids
        sid = f"s{len(nodes) + 1}_{operation}"
        use_deps = list(deps) if deps is not None else list(prev_ids)
        nodes.append(
            ProcessStepNode(
                step_id=sid,
                stage_order=len(nodes) + 1,
                operation=operation,
                depends_on=use_deps,
                equipment=equipment,
                target_temperature_C=temp_c,
                ramp_rate_C_per_min=ramp,
                hold_duration_min=hold,
                atmosphere_kind=atm,
                pressure_mtorr=p_mt,
                containment_kind=cont,
                input_material_state=cur_state,
                output_material_state=out_state,
                parameter_source=source,
                parameters=params or {},
            )
        )
        cur_state = out_state
        prev_ids = [sid]
        return sid

    mf = method_family
    if mf == NOMADMethodFamily.BULK_SOLID_STATE.value:
        needs_ampoule = containment_kind == "sealed_ampoule"
        furnace_eq = "evacuated_sealed_quartz_ampoule_furnace" if needs_ampoule else "high_temperature_tube_or_box_furnace"

        # 1. Mixing / homogenization (neural Stage 1 + physical safety defaults)
        if op_probs.get("solution_mixing", 0.0) >= 0.5:
            _add(
                "solution_mixing", "magnetic_stirrer_hotplate", 60.0, 2.0, 120.0,
                "air" if atmosphere_kind == "air" else atmosphere_kind, pressure_mtorr, containment_kind,
                "wet_homogenized_slurry_or_sol", "neural_stage1_sigmoid+template",
            )
            _add(
                "drying", "drying_oven", 110.0, 3.0, 240.0,
                atmosphere_kind, pressure_mtorr, containment_kind,
                "dried_mixed_precursor_powder", "physical_dependency(solution_mixing->drying)",
            )
        elif op_probs.get("mechanical_mixing", 0.55) >= 0.55 and not needs_ampoule:
            _add(
                "mechanical_mixing", "planetary_ball_mill_or_agate_mortar", 25.0, None, 120.0,
                atmosphere_kind, pressure_mtorr, containment_kind,
                "milled_homogenized_powder_mixture", "neural_stage1_sigmoid+solid_state_rule",
            )
        else:
            _add(
                "dry_blending_and_loading", "glovebox_or_agate_mortar", 25.0, None, 30.0,
                "inert" if needs_ampoule else atmosphere_kind, pressure_mtorr, containment_kind,
                "blended_reactant_charge", "containment_dependency",
            )

        # 2. Optional preliminary thermal processing (ampoule pre-soak OR decomposition calcination)
        n_thermal = 1
        if needs_ampoule and vol.get("stage_advice"):
            soak_t = float(vol.get("pre_reaction_soak_T_C") or min((T_eff_C or 700.0) * 0.65, 550.0))
            _add(
                "pre_reaction_soak", furnace_eq, soak_t, 2.0, 360.0,
                atmosphere_kind, pressure_mtorr, containment_kind,
                "reacted_non_volatile_chalcogenide_or_halide_intermediate", "volatility_containment_physics",
                params={"volatile_species": vol.get("volatile_precursors", [])},
            )
            n_thermal += 1

        requires_calc = bool(dec.get("requires_calcination_stage") or (has_decomposing_precursors and len(effective_precursors) >= 2))
        if requires_calc:
            calc_t = float(dec.get("calcination_temperature_C") or pre_heat_T_C or min((T_eff_C or 900.0) * 0.78, 850.0))
            if T_eff_C is not None:
                calc_t = min(calc_t, T_eff_C)
            _add(
                "preliminary_calcination", "alumina_crucible_calcination_furnace", calc_t, 5.0, 240.0,
                atmosphere_kind, pressure_mtorr, "open_flow",
                "decomposed_reactive_oxide_intermediate", "precursor_decomposition_thermodynamics",
                params={"decomposing_precursors": dec.get("decomposing_precursors", [])},
            )
            n_thermal += 1
            # Re-grinding after calcination is physically required to break necks before pressing
            _add(
                "intermediate_regrind", "agate_mortar_or_ball_mill", 25.0, None, 45.0,
                atmosphere_kind, pressure_mtorr, "open_flow",
                "reground_calcined_intermediate_powder", "physical_dependency(calcination->regrind)",
            )

        if op_probs.get("shaping_pellet", 0.0) >= 0.5 and not needs_ampoule:
            _add(
                "pellet_shaping", "uniaxial_hydraulic_press", 25.0, None, 5.0,
                atmosphere_kind, pressure_mtorr, containment_kind,
                "compacted_green_pellet", "neural_stage1_sigmoid",
                params={"typical_pressure_MPa": 100.0},
            )

        # 3. Primary high-temperature solid-state reaction firing
        heat_ramp = 2.0 if needs_ampoule else 5.0
        _add(
            "high_temperature_reaction", furnace_eq, T_eff_C, heat_ramp, max(float(duration_min), 60.0),
            atmosphere_kind, pressure_mtorr, containment_kind,
            f"high_temperature_reacted_{target}", "stage1_regression+substrate_ceiling",
        )

        # 4. Cooling stage with polymorph-aware cooling rate
        c_mode = cooling_mode or ("furnace_cool" if op_probs.get("cooling_stage", 0.4) >= 0.35 else "standard_cool")
        c_ramp = 150.0 if "quench" in c_mode.lower() else (2.0 if "furnace" in c_mode.lower() else 5.0)
        _add(
            "controlled_cooling",
            "quench_bath_or_air_drop" if "quench" in c_mode.lower() else furnace_eq,
            25.0, c_ramp, 60.0 if "quench" not in c_mode.lower() else 2.0,
            atmosphere_kind, pressure_mtorr, containment_kind,
            f"room_temperature_{target}_product", "polymorph_cooling_physics",
            params={"cooling_mode": c_mode},
        )
        missing = [
            "particle_size_and_milling_media_mass_ratio",
            "crucible_liner_reactivity_verification",
            "exact_heating_hold_dwell_optimization_via_in_situ_XRD",
        ]

    elif mf == NOMADMethodFamily.ATOMIC_LAYER_DEPOSITION.value:
        sub_label = substrate_material or "target_substrate"
        _add(
            "substrate_clean_and_load", "wet_clean_and_load_lock", 25.0, None, 15.0,
            "air", 760000.0, "load_lock",
            f"cleaned_{sub_label}_loaded", "thin_film_substrate_protocol",
        )
        _add(
            "reactor_pumpdown_and_purge", "ald_reactor", 100.0, 5.0, 20.0,
            "inert", pressure_mtorr or 1000.0, "ald_reactor",
            f"purged_{sub_label}_under_carrier_gas", "ald_operating_domain",
        )
        n_thermal = 1
        _add(
            "ald_self_limiting_pulsed_cycles", "ald_reactor", T_eff_C, 5.0, max(float(duration_min), 10.0),
            atmosphere_kind, pressure_mtorr or 1000.0, "ald_reactor",
            f"as_deposited_{target}_film", "curated_ald_window_or_operating_domain",
            params={
                "precursors": effective_precursors,
                "expected_gpc_A": growth_per_cycle_A,
                "substeps": ["precursor_A_pulse", "N2_or_Ar_purge", "coreactant_B_pulse", "N2_or_Ar_purge"],
            },
        )
        if op_probs.get("pre_calcination", 0.0) >= 0.5:
            anneal_t = min(float(T_eff_C + 200.0) if T_eff_C else 450.0, 600.0)
            _add(
                "post_deposition_anneal", "rta_or_tube_annealer", anneal_t, 20.0, 15.0,
                atmosphere_kind, pressure_mtorr or 1000.0, "ald_reactor",
                f"annealed_{target}_film", "neural_stage1_sigmoid",
            )
            n_thermal += 1
        _add(
            "chamber_cooldown", "ald_reactor", 25.0, 5.0, 30.0,
            "inert", pressure_mtorr or 1000.0, "ald_reactor",
            f"room_temperature_{target}_thin_film", "chamber_safety_cooldown",
        )
        missing = [
            "precursor_bubbler_source_temperatures_and_vapor_pressure_dosing",
            "pulse_and_purge_saturation_time_validation",
            "plasma_power_and_gas_flow_sccm_calibration" if any("plasma" in p.lower() for p in effective_precursors) else "half_reaction_saturation_curve",
        ]

    else:
        # PLD / Sputter / PVD-other / MBE
        is_mbe = mf == NOMADMethodFamily.MOLECULAR_BEAM_EPITAXY.value
        eq = "uhv_mbe_chamber" if is_mbe else ("pld_laser_ablation_chamber" if mf == NOMADMethodFamily.PULSED_LASER_DEPOSITION.value else "magnetron_sputtering_chamber")
        cont = "mbe_uhv_chamber" if is_mbe else "pvd_vacuum_chamber"
        sub_label = substrate_material or "target_substrate"
        base_p = 1e-7 if is_mbe else 1e-3

        _add(
            "substrate_clean_and_load", "ultrasonic_clean_and_load_lock", 25.0, None, 20.0,
            "air", 760000.0, "load_lock",
            f"cleaned_{sub_label}", "thin_film_substrate_protocol",
        )
        _add(
            "chamber_pumpdown_to_base_pressure", eq, 25.0, None, 45.0,
            "vacuum", base_p, cont,
            f"evacuated_{sub_label}_at_base_pressure", "vacuum_equipment_step",
        )
        n_thermal = 1
        _add(
            "substrate_degas_and_thermal_ramp", eq, T_eff_C, 15.0, 15.0,
            atmosphere_kind, pressure_mtorr, cont,
            f"thermally_stabilized_{sub_label}", "stage1_temperature+substrate_limit",
        )
        if mf == NOMADMethodFamily.SPUTTER_DEPOSITION.value:
            _add(
                "target_pre_sputter_conditioning", eq, T_eff_C, None, 5.0,
                atmosphere_kind, pressure_mtorr, cont,
                "shutter_closed_cleaned_sputter_targets", "sputter_equipment_step",
            )
        _add(
            f"{mf}_deposition", eq, T_eff_C, 0.0, max(float(duration_min), 5.0),
            atmosphere_kind, pressure_mtorr, cont,
            f"as_grown_{target}_film", "stage1_conditions+flux_or_target_selection",
            params={"sources": effective_precursors},
        )
        if op_probs.get("pre_calcination", 0.0) >= 0.55 and T_eff_C is not None:
            _add(
                "post_deposition_anneal", eq, min(T_eff_C + 50.0, 900.0), 10.0, 30.0,
                atmosphere_kind, pressure_mtorr, cont,
                f"crystalline_annealed_{target}_film", "neural_stage1_sigmoid",
            )
            n_thermal += 1
        _add(
            "in_situ_cooldown", eq, 25.0, 10.0, 45.0,
            atmosphere_kind, pressure_mtorr, cont,
            f"room_temperature_{target}_film", "chamber_safety_cooldown",
        )
        missing = [
            "calibrated_quartz_crystal_microbalance_or_rheed_flux_rate" if mf != NOMADMethodFamily.PULSED_LASER_DEPOSITION.value else "laser_fluence_J_cm2_and_repetition_rate_Hz",
            "target_to_substrate_working_distance_verification",
            "in_situ_xrd_or_rheed_crystallinity_confirmation",
        ]

    dag_ok, edges = validate_process_dag(nodes)
    return ProcessProtocolGraph(
        target=target,
        method_family=mf,
        nodes=nodes,
        edges=edges,
        n_thermal_cycles=n_thermal,
        dag_valid=dag_ok,
        artifact_classification="physically_screened_synthesis_route_proposal",
        executable_protocol_verified=False,
        missing_for_autonomous_execution=missing,
    )
