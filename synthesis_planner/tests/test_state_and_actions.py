import json

import pytest
from pydantic import ValidationError

from synthesis_planner.agents.planner.loop import parse_tool_calls
from synthesis_planner.agents.schemas.actions import (INPUT_MODELS, Action, GeneratePrecursorsInput,
                                                      ReviseHypothesisInput, tool_schemas)
from synthesis_planner.agents.state.physical_state import Atmosphere, PhaseAmount, PhysicalState


def test_every_action_has_schema_and_serialises():
    assert set(INPUT_MODELS) == set(Action)
    json.dumps(tool_schemas())


def test_schema_rejects_invalid_formula_and_extra_fields():
    with pytest.raises(ValidationError):
        GeneratePrecursorsInput(target="NotAFormula!!")
    with pytest.raises(ValidationError):
        GeneratePrecursorsInput.model_validate({"target": "ZnS", "bogus": 1})
    assert ReviseHypothesisInput(route_id="R1", reason="sulfur loss", new_precursors=["Cu2S"]).new_precursors == ["Cu2S"]


def test_element_loss_is_capped_and_recorded():
    st = PhysicalState(target="ZnS", precursors=[PhaseAmount(formula="Zn", moles=1), PhaseAmount(formula="S", moles=1)])
    st.initialise_inventory()
    removed = st.apply_element_loss("S", 5.0, step=1, expert="volatility", reason="test")
    assert removed == pytest.approx(1.0)
    assert st.element_inventory_mol["S"] == 0.0
    s = st.target_stoichiometry_supported()
    assert s["missing_elements"] == ["S"] and s["max_target_mol"] == 0.0
    with pytest.raises(ValueError):
        st.apply_element_loss("Zn", -1.0, 2, "x", "negative")


def test_inert_atmosphere_without_po2_reports_missing():
    specs, _, missing = Atmosphere(kind="inert").gas_potential_specs()
    assert specs == [] and missing
    specs, _, _ = Atmosphere(kind="inert", pO2_bar_range=(1e-6, 1e-4)).gas_potential_specs()
    assert len(specs) == 2


def test_parse_qwen_xml_tool_call():
    text = ("Checking volatility.\n<tool_call>\n<function=evaluate_volatility>\n<parameter=route_id>\nR1\n</parameter>\n"
            "<parameter=T_C>\n850\n</parameter>\n<parameter=duration_h>\n12\n</parameter>\n</function>\n</tool_call>")
    content, calls = parse_tool_calls(text)
    assert content == "Checking volatility."
    assert calls == [{"name": "evaluate_volatility", "arguments": {"route_id": "R1", "T_C": 850, "duration_h": 12}}]


def test_parse_json_tool_call_and_garbage():
    _, calls = parse_tool_calls('<tool_call>{"name": "abstain", "arguments": {"reason": "insufficient data here"}}</tool_call>')
    assert calls[0]["name"] == "abstain"
    _, calls = parse_tool_calls("<tool_call>not a call</tool_call>")
    assert calls[0]["name"] == "__unparseable__"
