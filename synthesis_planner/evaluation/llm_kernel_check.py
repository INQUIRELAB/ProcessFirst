"""Decode throughput and output equality of the Qwen3.5 backend with and without hub kernels.

Runs a fixed set of planner-style prompts greedily under both settings (one model load each) and
reports tokens/s and whether the generated token sequences are identical. Greedy decoding with
different (but numerically valid) kernels can diverge after near-ties, so the first divergence
position is reported rather than assumed away.

Output: reports/ml/llm_kernel_check.json
"""

from __future__ import annotations

import gc
import json
import logging

import torch

from synthesis_planner.agents.planner.loop import SYSTEM_PROMPT
from synthesis_planner.agents.schemas.actions import tool_schemas
from synthesis_planner.models.llm.backend import LLMConfig, TransformersLLM
from synthesis_planner.paths import REPORTS_DIR

log = logging.getLogger(__name__)
PROMPTS = [
    "Plan a solid-state synthesis route.\n" + json.dumps(
        {"target": t, "atmosphere": {"kind": a}, "containment": {"kind": "open_flow", "flow_sccm": 100.0},
         "sample_mass_g": 1.0})
    for t, a in (("BaTiO3", "air"), ("Li6PS5Cl", "inert"), ("LiFePO4", "reducing_H2"))
]
MAX_NEW = 256


def _run(use_hub_kernels: bool) -> dict:
    llm = TransformersLLM(LLMConfig(use_hub_kernels=use_hub_kernels, max_new_tokens=MAX_NEW))
    tools = tool_schemas()
    llm.generate([{"role": "user", "content": "Say OK."}], max_new_tokens=8)  # one-time kernel JIT / load
    outs = []
    for p in PROMPTS:
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": p}]
        rec = llm.generate(msgs, tools)
        ids = llm.tokenizer(rec.text, add_special_tokens=False)["input_ids"]
        outs.append({"prompt_tokens": rec.prompt_tokens, "completion_tokens": rec.completion_tokens,
                     "seconds": rec.seconds, "tok_per_s": rec.completion_tokens / rec.seconds, "ids": ids,
                     "text": rec.text})
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    return {"use_hub_kernels": use_hub_kernels, "runs": outs}


def _first_divergence(a: list[int], b: list[int]) -> int | None:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def run() -> dict:
    ref, fast = _run(False), _run(True)
    cmp = []
    for r, f in zip(ref["runs"], fast["runs"]):
        cmp.append({"prompt_tokens": r["prompt_tokens"], "tok_per_s_reference": r["tok_per_s"],
                    "tok_per_s_hub_kernels": f["tok_per_s"], "speedup": f["tok_per_s"] / r["tok_per_s"],
                    "identical": r["ids"] == f["ids"], "first_divergence_token": _first_divergence(r["ids"], f["ids"]),
                    "n_tokens": [len(r["ids"]), len(f["ids"])]})
    report = {"max_new_tokens": MAX_NEW, "comparisons": cmp,
              "all_identical": all(c["identical"] for c in cmp),
              "texts": {"reference": [r["text"] for r in ref["runs"]], "hub_kernels": [f["text"] for f in fast["runs"]]}}
    out = REPORTS_DIR / "ml" / "llm_kernel_check.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    rep = run()
    print(json.dumps({k: v for k, v in rep.items() if k != "texts"}, indent=2))
