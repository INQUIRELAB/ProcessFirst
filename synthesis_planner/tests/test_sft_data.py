import pytest

from synthesis_planner.agents.schemas.actions import tool_schemas
from synthesis_planner.models.llm.backend import pinned_revision
from synthesis_planner.training.sft_data import IGNORE_INDEX, build_example

pytestmark = pytest.mark.llm

REPO = "Qwen/Qwen3.5-9B"


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer

    rev = pinned_revision(REPO)
    if rev is None:
        pytest.skip("model manifest missing")
    return AutoTokenizer.from_pretrained(REPO, revision=rev)


def _call(name, args):
    return [{"type": "function", "function": {"name": name, "arguments": args}}]


def test_labels_cover_exactly_the_assistant_turns(tok):
    msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "Plan ZnS."},
            {"role": "assistant", "content": "Propose precursors.",
             "tool_calls": _call("generate_precursors", {"target": "ZnS", "k": 5})},
            {"role": "tool", "content": '{"status": "ok"}'},
            {"role": "assistant", "content": "Abstain.", "tool_calls": _call("abstain", {"reason": "test"})}]
    ex = build_example(tok, "t", msgs, tool_schemas())
    labelled = tok.decode([t for t, l in zip(ex.input_ids, ex.labels) if l != IGNORE_INDEX])
    assert "Propose precursors." in labelled and "Abstain." in labelled
    assert "generate_precursors" in labelled and labelled.count("<|im_end|>") == 2
    assert "Plan ZnS." not in labelled and '"status": "ok"' not in labelled
    assert "<|im_start|>" not in labelled


def test_generation_stops_at_the_template_end_of_turn_token(tok):
    from transformers import AutoConfig

    from synthesis_planner.models.llm.backend import end_of_turn_ids

    cfg = AutoConfig.from_pretrained(REPO, revision=pinned_revision(REPO))
    model_eos = getattr(getattr(cfg, "text_config", cfg), "eos_token_id")
    ids = end_of_turn_ids(tok, model_eos)
    rendered = tok.apply_chat_template([{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}],
                                       tokenize=False)
    turn_end = rendered.split("y", 1)[1].strip()[:len("<|im_end|>")]
    assert tok.convert_tokens_to_ids(turn_end) in ids
    assert model_eos in ids
