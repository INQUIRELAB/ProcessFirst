"""LoRA supervised fine-tuning of the planner LLM on teacher trajectories (CUDA only).

* Data: ``training/sft_data.py`` (official chat template, assistant-only loss, prefix-verified).
* Loss: token-level cross-entropy over assistant tokens, normalised by the number of label tokens
  in each accumulation group. Logits are computed only at labelled positions (the 248k-entry
  vocabulary makes full-sequence logits the dominant memory cost).
* Model selection: best validation loss over epochs; the adapter is saved with its config.
* Reload check: after training the base model is reloaded with the saved adapter and the
  validation loss on a fixed subset must reproduce the in-training value (relative 1e-2,
  bf16 nondeterminism); otherwise the run is marked as failed.
* Resumability: every ``RESUME_EVERY_STEPS`` optimizer steps and at each epoch end the adapter,
  optimizer, scheduler, RNG states and data position are written atomically to ``resume.pt``;
  rerunning the same configuration continues from there (restarts are listed in the report).

Outputs: checkpoints/llm/<run_name>/ (adapter + training_config.json),
reports/ml/sft_<run_name>.json, logs as JSON lines on stdout.
"""

from __future__ import annotations

import gc
import json
import logging
import math
import os
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F

from synthesis_planner.hardware import require_cuda
from synthesis_planner.models.llm.backend import pinned_revision
from synthesis_planner.paths import CHECKPOINT_DIR, PROCESSED_DIR, REPORTS_DIR
from synthesis_planner.training.sft_data import IGNORE_INDEX, SFTExample, load_examples

log = logging.getLogger(__name__)

RESUME_EVERY_STEPS = 10
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj",
                "gate_proj", "up_proj", "down_proj"]


@dataclass
class SFTConfig:
    run_name: str = "qwen35_9b_planner_lora"
    repo_id: str = "Qwen/Qwen3.5-9B"
    load_in_4bit: bool = False
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: list[str] = field(default_factory=lambda: list(LORA_TARGETS))
    lr: float = 1e-4
    weight_decay: float = 0.0
    warmup_frac: float = 0.05
    epochs: int = 2
    grad_accum: int = 8
    # bf16 LoRA peak memory is ~0.79 GB per 1k tokens (reports/ml/sft_memory_probe.json): 16k tokens
    # reserve 31.1 GB of the 34 GB RTX 5090; 20k exceed it (a CUDA driver error under WSL, not an OOM).
    max_tokens: int = 16384
    seed: int = 20261027
    reload_check_examples: int = 8
    reload_rel_tol: float = 1e-2


def _load_model(cfg: SFTConfig, revision: str):
    from transformers import AutoModelForCausalLM

    kwargs: dict = {"dtype": torch.bfloat16, "device_map": {"": 0}}
    if cfg.load_in_4bit:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    return AutoModelForCausalLM.from_pretrained(cfg.repo_id, revision=revision, **kwargs)


def _causal_lm(model):
    """The underlying *ForCausalLM module, whether or not it is wrapped by PEFT."""
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def _example_loss_sum(model, ex: SFTExample, device) -> tuple[torch.Tensor, int]:
    """Summed next-token cross-entropy over labelled positions, computing logits only there."""
    lm = _causal_lm(model)
    ids = torch.tensor([ex.input_ids], device=device)
    labels = torch.tensor(ex.labels[1:], device=device)
    hidden = lm.model(input_ids=ids).last_hidden_state[0, :-1]
    sel = labels != IGNORE_INDEX
    logits = lm.lm_head(hidden[sel]).float()
    return F.cross_entropy(logits, labels[sel], reduction="sum"), int(sel.sum())


@torch.no_grad()
def evaluate(model, examples: list[SFTExample], device) -> float:
    model.eval()
    total, n = 0.0, 0
    for ex in examples:
        s, k = _example_loss_sum(model, ex, device)
        total += float(s)
        n += k
    return total / max(n, 1)


def train(cfg: SFTConfig) -> dict:
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

    device = require_cuda()
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    revision = pinned_revision(cfg.repo_id)
    if revision is None:
        raise FileNotFoundError(f"No model manifest for {cfg.repo_id}; download the model first.")
    tok = AutoTokenizer.from_pretrained(cfg.repo_id, revision=revision)
    traj_dir = PROCESSED_DIR / "trajectories"
    train_ex, train_stats = load_examples(tok, traj_dir / "train.jsonl", cfg.max_tokens)
    val_ex, val_stats = load_examples(tok, traj_dir / "val.jsonl", cfg.max_tokens)
    log.info("train %s", {k: v for k, v in train_stats.items() if k != "format_errors"})
    log.info("val %s", {k: v for k, v in val_stats.items() if k != "format_errors"})
    if not train_ex or not val_ex:
        raise RuntimeError(f"No usable SFT examples (train {train_stats}, val {val_stats})")

    model = _load_model(cfg, revision)
    if cfg.load_in_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
        target_modules=cfg.target_modules, task_type="CAUSAL_LM"))
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    log.info("trainable params %.2fM / %.2fB", n_trainable / 1e6, n_total / 1e9)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps_per_epoch = math.ceil(len(train_ex) / cfg.grad_accum)
    total_steps = steps_per_epoch * cfg.epochs
    sched = get_cosine_schedule_with_warmup(opt, max(1, int(cfg.warmup_frac * total_steps)), total_steps)

    out_dir = CHECKPOINT_DIR / "llm" / cfg.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    check_subset = val_ex[: cfg.reload_check_examples]
    resume_path = out_dir / "resume.pt"
    prog = _load_resume(resume_path, cfg, model, opt, sched)
    if prog["history"] is None:
        prog["history"] = {"val_loss_base": evaluate(model, val_ex, device), "epochs": []}
        log.info("val loss before training %.4f", prog["history"]["val_loss_base"])
    t0 = time.time() - prog["elapsed_s"]
    for epoch in range(prog["epoch"], cfg.epochs):
        model.train()
        order = list(range(len(train_ex)))
        random.Random(cfg.seed + epoch).shuffle(order)
        for g in range(prog["group_start"], len(order), cfg.grad_accum):
            group = [train_ex[i] for i in order[g:g + cfg.grad_accum]]
            n_group = sum(e.n_label_tokens for e in group)
            for ex in group:
                s, k = _example_loss_sum(model, ex, device)
                (s / n_group).backward()
                prog["train_sum"] += float(s.detach())
                prog["train_n"] += k
            grad_norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
            if not math.isfinite(grad_norm):
                raise FloatingPointError(f"non-finite gradient norm at step {prog['step']}")
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            prog["step"] += 1
            prog["group_start"] = g + cfg.grad_accum
            if prog["step"] % RESUME_EVERY_STEPS == 0 or prog["step"] == total_steps:
                print(json.dumps({"epoch": epoch, "step": prog["step"], "of": total_steps,
                                  "train_loss": prog["train_sum"] / prog["train_n"], "grad_norm": grad_norm,
                                  "lr": sched.get_last_lr()[0], "elapsed_s": round(time.time() - t0, 1)}), flush=True)
                prog["elapsed_s"] = time.time() - t0
                _save_resume(resume_path, model, opt, sched, prog)
        val_loss = evaluate(model, val_ex, device)
        rec = {"epoch": epoch, "train_loss": prog["train_sum"] / prog["train_n"], "val_loss": val_loss}
        prog["history"]["epochs"].append(rec)
        print(json.dumps(rec), flush=True)
        if val_loss < prog["best"]:
            prog["best"] = val_loss
            model.save_pretrained(out_dir)
            prog["best_subset_loss"] = evaluate(model, check_subset, device)
        prog.update(epoch=epoch + 1, group_start=0, train_sum=0.0, train_n=0, elapsed_s=time.time() - t0)
        _save_resume(resume_path, model, opt, sched, prog)
    train_seconds = time.time() - t0
    history, best, best_subset_loss = prog["history"], prog["best"], prog["best_subset_loss"]
    (out_dir / "training_config.json").write_text(
        json.dumps(asdict(cfg) | {"revision": revision}, indent=2), encoding="utf-8")

    del model, opt, sched, params
    gc.collect()
    torch.cuda.empty_cache()
    reload = _reload_check(cfg, revision, out_dir, check_subset, best_subset_loss, device)

    report = {"config": asdict(cfg), "revision": revision, "adapter_dir": str(out_dir),
              "provenance": "trained on SYNTHETIC_TEACHER_POLICY_WITH_REAL_TOOL_OBSERVATIONS trajectories",
              "data": {"train": train_stats, "val": val_stats},
              "trainable_params": n_trainable, "total_params": n_total,
              "history": history, "best_val_loss": best, "train_seconds": train_seconds,
              "resumed_at_steps": prog["resumed_at_steps"],
              "reload_check": reload, "status": "TRAINED" if reload["passed"] else "FAILED_VALIDATION"}
    d = REPORTS_DIR / "ml"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"sft_{cfg.run_name}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    resume_path.unlink()
    return report


def _new_progress(cfg: SFTConfig) -> dict:
    return {"config": json.dumps(asdict(cfg), sort_keys=True), "epoch": 0, "group_start": 0, "step": 0,
            "train_sum": 0.0, "train_n": 0, "history": None, "best": math.inf, "best_subset_loss": None,
            "elapsed_s": 0.0, "resumed_at_steps": []}


def _save_resume(path: Path, model, opt, sched, prog: dict) -> None:
    """Atomically write everything needed to continue training after an interruption."""
    from peft import get_peft_model_state_dict

    tmp = path.with_suffix(".tmp")
    torch.save({"adapter": get_peft_model_state_dict(model), "opt": opt.state_dict(), "sched": sched.state_dict(),
                "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all(),
                "progress": json.dumps(prog)}, tmp)
    os.replace(tmp, path)


def _load_resume(path: Path, cfg: SFTConfig, model, opt, sched) -> dict:
    """Restore a previous interrupted run of the same configuration, or start fresh."""
    from peft import set_peft_model_state_dict

    fresh = _new_progress(cfg)
    if not path.exists():
        return fresh
    state = torch.load(path, map_location="cpu", weights_only=True)
    prog = json.loads(state["progress"])
    if prog["config"] != fresh["config"]:
        raise RuntimeError(f"{path} belongs to a different configuration; delete it to start this run from scratch")
    result = set_peft_model_state_dict(model, state["adapter"])
    if result.unexpected_keys:
        raise RuntimeError(f"resume adapter has unexpected keys: {result.unexpected_keys[:5]}")
    opt.load_state_dict(state["opt"])
    sched.load_state_dict(state["sched"])
    torch.set_rng_state(state["torch_rng"])
    torch.cuda.set_rng_state_all(state["cuda_rng"])
    prog["best"] = float(prog["best"])
    prog["resumed_at_steps"].append(prog["step"])
    log.info("resumed %s at epoch %d, step %d", path, prog["epoch"], prog["step"])
    return prog


def _reload_check(cfg: SFTConfig, revision: str, adapter_dir, subset, expected: float, device) -> dict:
    from peft import PeftModel

    model = PeftModel.from_pretrained(_load_model(cfg, revision), adapter_dir)
    got = evaluate(model, subset, device)
    rel = abs(got - expected) / max(abs(expected), 1e-12)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return {"expected_val_loss_subset": expected, "reloaded_val_loss_subset": got, "relative_difference": rel,
            "tolerance": cfg.reload_rel_tol, "passed": rel <= cfg.reload_rel_tol}


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default=SFTConfig.run_name)
    ap.add_argument("--epochs", type=int, default=SFTConfig.epochs)
    ap.add_argument("--load-in-4bit", action="store_true")
    a = ap.parse_args()
    rep = train(SFTConfig(run_name=a.run_name, epochs=a.epochs, load_in_4bit=a.load_in_4bit))
    print(json.dumps({k: rep[k] for k in ("best_val_loss", "reload_check", "status")}, indent=2))
