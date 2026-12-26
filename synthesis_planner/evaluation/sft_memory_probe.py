"""Peak GPU memory of one LoRA SFT forward/backward pass versus sequence length.

Uses the exact training setup of ``training/sft_lora.py`` (bf16 base, same LoRA targets, gradient
checkpointing, logits only at labelled positions) on synthetic token sequences with a realistic
labelled fraction, so that ``SFTConfig.max_tokens`` can be chosen from measurements.

Output: reports/ml/sft_memory_probe.json
"""

from __future__ import annotations

import json
import logging

import torch

from synthesis_planner.hardware import require_cuda
from synthesis_planner.models.llm.backend import pinned_revision
from synthesis_planner.paths import REPORTS_DIR
from synthesis_planner.training.sft_data import IGNORE_INDEX, SFTExample
from synthesis_planner.training.sft_lora import SFTConfig, _example_loss_sum, _load_model

log = logging.getLogger(__name__)
LABEL_FRACTION = 0.065  # 245,131 label tokens / 3,770,146 tokens in the training set


def run(lengths=(12288, 14336, 16384, 18432)) -> dict:
    from peft import LoraConfig, get_peft_model

    device = require_cuda()
    cfg = SFTConfig()
    model = _load_model(cfg, pinned_revision(cfg.repo_id))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
                                             target_modules=cfg.target_modules, task_type="CAUSAL_LM"))
    model.train()
    total = torch.cuda.get_device_properties(device).total_memory
    g = torch.Generator().manual_seed(0)
    rows = []
    out = {"device_total_gb": total / 1e9, "label_fraction": LABEL_FRACTION, "rows": rows}
    p = REPORTS_DIR / "ml" / "sft_memory_probe.json"
    for n in lengths:
        ids = torch.randint(1000, 200000, (n,), generator=g).tolist()
        n_lab = int(n * LABEL_FRACTION)
        labels = [IGNORE_INDEX] * (n - n_lab) + ids[n - n_lab:]
        ex = SFTExample("probe", ids, labels)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            s, _ = _example_loss_sum(model, ex, device)
            s.backward()
            peak = torch.cuda.max_memory_allocated()
            reserved = torch.cuda.max_memory_reserved()
            rows.append({"tokens": n, "peak_allocated_gb": peak / 1e9, "peak_reserved_gb": reserved / 1e9,
                         "fraction_of_device": reserved / total, "status": "ok"})
        except torch.OutOfMemoryError as exc:
            rows.append({"tokens": n, "status": "out_of_memory", "message": str(exc)[:200]})
        model.zero_grad(set_to_none=True)
        log.info("%s", rows[-1])
        # written after every length: under WSL, exceeding device memory can abort the process with a
        # CUDA driver error instead of raising OutOfMemoryError
        p.write_text(json.dumps(out, indent=2), encoding="utf-8")
        if rows[-1]["status"] != "ok":
            break
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    print(json.dumps(run(), indent=2))
