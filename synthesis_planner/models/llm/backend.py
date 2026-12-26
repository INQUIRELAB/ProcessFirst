"""Central LLM inference backend (Hugging Face Transformers, CUDA-only).

Loads the official Qwen3.5 post-trained checkpoint, uses its own chat template (including
native tool-call formatting) and optionally a trained LoRA adapter. No scripted fallback
exists: if the model cannot be loaded, construction raises.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch

from synthesis_planner.hardware import require_cuda
from synthesis_planner.paths import MANIFEST_DIR

log = logging.getLogger(__name__)


@dataclass
class GenerationRecord:
    prompt_tokens: int
    completion_tokens: int
    seconds: float
    text: str


@dataclass
class LLMConfig:
    repo_id: str = "Qwen/Qwen3.5-9B"
    revision: str | None = None  # defaults to the revision pinned in the model manifest
    adapter_path: str | None = None
    load_in_4bit: bool = False
    max_new_tokens: int = 768
    temperature: float = 0.0
    repetition_penalty: float = 1.15
    enable_thinking: bool = False
    # Prebuilt CUDA kernels from the Hugging Face kernel hub (e.g. causal-conv1d) instead of the
    # PyTorch reference path; only enabled after evaluation/llm_kernel_check.py shows equal outputs.
    use_hub_kernels: bool = False
    extra: dict = field(default_factory=dict)


def end_of_turn_ids(tokenizer, model_eos: int | list[int] | None) -> list[int]:
    """Token ids that must stop generation: the chat template's end-of-turn token plus the model's EOS.

    Qwen3.5 ships no generation_config.json; the model config's EOS is <|endoftext|>, while the chat
    template closes every assistant turn with <|im_end|> (the tokenizer's EOS). Stopping only on the
    former lets the model run past its turn and invent the following user/tool turns.
    """
    ids = {tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")}
    ids |= set(model_eos if isinstance(model_eos, list) else [model_eos])
    ids.discard(None)
    if tokenizer.unk_token_id is not None:
        ids.discard(tokenizer.unk_token_id)
    if not ids:
        raise ValueError("no end-of-turn token could be determined for this tokenizer/model")
    return sorted(ids)


def pinned_revision(repo_id: str) -> str | None:
    p = MANIFEST_DIR / f"model_{repo_id.replace('/', '__')}.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))["revision"]
    return None


class TransformersLLM:
    """Thin, explicit wrapper around a causal LM with chat-template tool support."""

    def __init__(self, cfg: LLMConfig):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.cfg = cfg
        self.device = require_cuda()
        revision = cfg.revision or pinned_revision(cfg.repo_id)
        if revision is None:
            raise FileNotFoundError(
                f"No model manifest for {cfg.repo_id}; run `synplan llm download {cfg.repo_id}` first.")
        self.revision = revision
        t0 = time.time()
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.repo_id, revision=revision)
        kwargs: dict = {"dtype": torch.bfloat16, "device_map": {"": 0}}
        if cfg.use_hub_kernels:
            kwargs["use_kernels"] = True
        if cfg.load_in_4bit:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
        self.model = AutoModelForCausalLM.from_pretrained(cfg.repo_id, revision=revision, **kwargs)
        if cfg.adapter_path:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, cfg.adapter_path)
        self.model.eval()
        self.stop_ids = end_of_turn_ids(self.tokenizer, self.model.generation_config.eos_token_id)
        n_params = sum(p.numel() for p in self.model.parameters())
        self.load_seconds = time.time() - t0
        log.info("Loaded %s@%s (%.2fB params) in %.1fs", cfg.repo_id, revision[:8], n_params / 1e9, self.load_seconds)
        self.n_params = n_params
        self.history: list[GenerationRecord] = []

    def attach_adapter(self, adapter_path: str) -> None:
        """Load a LoRA adapter onto the already-loaded base model (avoids a second 9B load)."""
        from peft import PeftModel

        if self.cfg.adapter_path is not None:
            raise RuntimeError(f"an adapter is already attached: {self.cfg.adapter_path}")
        self.model = PeftModel.from_pretrained(self.model, adapter_path)
        self.model.eval()
        self.cfg.adapter_path = adapter_path
        log.info("Attached adapter %s", adapter_path)

    def render(self, messages: list[dict], tools: list[dict] | None = None) -> str:
        return self.tokenizer.apply_chat_template(
            messages, tools=tools, tokenize=False, add_generation_prompt=True,
            enable_thinking=self.cfg.enable_thinking)

    @torch.inference_mode()
    def generate(self, messages: list[dict], tools: list[dict] | None = None,
                 max_new_tokens: int | None = None) -> GenerationRecord:
        prompt = self.render(messages, tools)
        enc = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        gen_kwargs = {"max_new_tokens": max_new_tokens or self.cfg.max_new_tokens, "eos_token_id": self.stop_ids,
                      "pad_token_id": self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
                      "repetition_penalty": self.cfg.repetition_penalty}
        if self.cfg.temperature > 0:
            gen_kwargs.update(do_sample=True, temperature=self.cfg.temperature, top_p=0.95)
        else:
            gen_kwargs.update(do_sample=False)
        t0 = time.time()
        out = self.model.generate(**enc, **gen_kwargs)
        new = out[0, enc["input_ids"].shape[1]:]
        text = self.tokenizer.decode(new, skip_special_tokens=True)
        rec = GenerationRecord(int(enc["input_ids"].shape[1]), int(new.shape[0]), time.time() - t0, text)
        self.history.append(rec)
        return rec


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    llm = TransformersLLM(LLMConfig())
    tools = [{"type": "function", "function": {
        "name": "evaluate_thermodynamics", "description": "Compute reaction Gibbs energy from tabulated data.",
        "parameters": {"type": "object", "properties": {"reaction": {"type": "string"}}, "required": ["reaction"]}}}]
    msgs = [{"role": "user", "content": "I want to make ZnS by reacting ZnO with H2S at 800 K. "
             "Call the appropriate tool."}]
    for i in range(3):  # first call includes one-time kernel JIT compilation
        r = llm.generate(msgs, tools=tools, max_new_tokens=200)
        print(json.dumps({"run": i, "prompt_tokens": r.prompt_tokens, "completion_tokens": r.completion_tokens,
                          "seconds": round(r.seconds, 2), "tok_per_s": round(r.completion_tokens / r.seconds, 1)}))
    r = llm.generate([{"role": "user", "content": "In two sentences, what limits solid-state synthesis of sulfides?"}],
                     max_new_tokens=200)
    print(json.dumps({"run": "free-text", "completion_tokens": r.completion_tokens,
                      "tok_per_s": round(r.completion_tokens / r.seconds, 1)}))
    print(r.text)
