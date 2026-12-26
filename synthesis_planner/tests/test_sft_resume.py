import math

import pytest
import torch

pytestmark = pytest.mark.gpu


def _tiny_peft_model():
    from peft import LoraConfig, get_peft_model
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=4)
    model = LlamaForCausalLM(cfg).cuda()
    return get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"]))


def _step(model, opt, sched):
    ids = torch.randint(0, 64, (1, 12), device="cuda")
    model(input_ids=ids, labels=ids).loss.backward()
    opt.step()
    sched.step()
    opt.zero_grad(set_to_none=True)


def test_resume_restores_adapter_optimizer_and_progress(tmp_path):
    from transformers import get_cosine_schedule_with_warmup

    from synthesis_planner.training.sft_lora import SFTConfig, _load_resume, _new_progress, _save_resume

    cfg = SFTConfig(run_name="tiny")
    m1 = _tiny_peft_model()
    p1 = [p for p in m1.parameters() if p.requires_grad]
    o1 = torch.optim.AdamW(p1, lr=1e-2)
    s1 = get_cosine_schedule_with_warmup(o1, 1, 10)
    for _ in range(3):
        _step(m1, o1, s1)
    prog = _new_progress(cfg) | {"step": 3, "group_start": 24, "train_sum": 1.5, "train_n": 7,
                                 "history": {"val_loss_base": 0.5, "epochs": []}}
    path = tmp_path / "resume.pt"
    _save_resume(path, m1, o1, s1, prog)

    m2 = _tiny_peft_model()
    p2 = [p for p in m2.parameters() if p.requires_grad]
    o2 = torch.optim.AdamW(p2, lr=1e-2)
    s2 = get_cosine_schedule_with_warmup(o2, 1, 10)
    got = _load_resume(path, cfg, m2, o2, s2)
    assert got["step"] == 3 and got["group_start"] == 24 and got["resumed_at_steps"] == [3]
    assert math.isinf(got["best"])
    for a, b in zip(p1, p2):
        torch.testing.assert_close(a, b)
    assert s2.last_epoch == s1.last_epoch
    torch.manual_seed(1)
    _step(m1, o1, s1)
    torch.manual_seed(1)
    _step(m2, o2, s2)
    for a, b in zip(p1, p2):
        torch.testing.assert_close(a, b)

    with pytest.raises(RuntimeError, match="different configuration"):
        _load_resume(path, SFTConfig(run_name="other"), m2, o2, s2)
