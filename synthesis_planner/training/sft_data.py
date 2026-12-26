"""Tokenised SFT examples from planner trajectories, rendered with the model's own chat template.

One sequence per trajectory; the loss covers exactly the assistant turns (rationale + native tool
call + end-of-turn token). This is equivalent to one example per assistant turn only if the
template renders history identically to a fresh generation, i.e. the generation prompt for turn i
is a prefix of the full conversation at both the string and the token level. ``build_example``
verifies this for every turn and raises ``SFTFormatError`` otherwise; such trajectories are
dropped and counted, never patched.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from synthesis_planner.agents.schemas.actions import tool_schemas

IGNORE_INDEX = -100
END_OF_TURN = "<|im_end|>"


class SFTFormatError(ValueError):
    pass


@dataclass
class SFTExample:
    traj_id: str
    input_ids: list[int]
    labels: list[int]

    @property
    def n_tokens(self) -> int:
        return len(self.input_ids)

    @property
    def n_label_tokens(self) -> int:
        return sum(1 for x in self.labels if x != IGNORE_INDEX)


def _render(tok, messages: list[dict], tools: list[dict], generation_prompt: bool) -> str:
    return tok.apply_chat_template(messages, tools=tools, tokenize=False,
                                   add_generation_prompt=generation_prompt, enable_thinking=False)


def build_example(tok, traj_id: str, messages: list[dict], tools: list[dict]) -> SFTExample:
    full = _render(tok, messages, tools, False)
    enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = enc["input_ids"], enc["offset_mapping"]
    labels = [IGNORE_INDEX] * len(ids)
    n_turns = 0
    for i, m in enumerate(messages):
        if m["role"] != "assistant":
            continue
        prompt = _render(tok, messages[:i], tools, True)
        upto = _render(tok, messages[: i + 1], tools, False)
        if not (full.startswith(prompt) and full.startswith(upto)):
            raise SFTFormatError(f"{traj_id}: turn {i} history is not rendered as a prefix of the conversation")
        end = upto.rindex(END_OF_TURN) + len(END_OF_TURN)
        if end <= len(prompt):
            raise SFTFormatError(f"{traj_id}: empty completion at turn {i}")
        prompt_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        if ids[: len(prompt_ids)] != prompt_ids:
            raise SFTFormatError(f"{traj_id}: token boundary mismatch at the start of turn {i}")
        span = [j for j, (s, e) in enumerate(offsets) if s >= len(prompt) and e <= end and e > s]
        if not span or span != list(range(span[0], span[-1] + 1)):
            raise SFTFormatError(f"{traj_id}: non-contiguous completion tokens at turn {i}")
        completion_ids = tok(full[len(prompt):end], add_special_tokens=False)["input_ids"]
        if [ids[j] for j in span] != completion_ids:
            raise SFTFormatError(f"{traj_id}: completion tokenisation differs in context at turn {i}")
        for j in span:
            labels[j] = ids[j]
        n_turns += 1
    if n_turns == 0:
        raise SFTFormatError(f"{traj_id}: no assistant turns")
    return SFTExample(traj_id, list(ids), labels)


def load_examples(tok, path: Path, max_tokens: int) -> tuple[list[SFTExample], dict]:
    """Returns examples and statistics (dropped trajectories are counted by reason)."""
    tools = tool_schemas()
    out, stats = [], {"trajectories": 0, "dropped_format": 0, "dropped_too_long": 0, "format_errors": []}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            stats["trajectories"] += 1
            try:
                ex = build_example(tok, rec["id"], rec["messages"], tools)
            except SFTFormatError as exc:
                stats["dropped_format"] += 1
                stats["format_errors"].append(str(exc))
                continue
            if ex.n_tokens > max_tokens:
                stats["dropped_too_long"] += 1
                continue
            out.append(ex)
    lens = sorted(e.n_tokens for e in out)
    stats.update(kept=len(out), label_tokens=sum(e.n_label_tokens for e in out),
                 tokens=sum(lens), max_len=lens[-1] if lens else 0,
                 median_len=lens[len(lens) // 2] if lens else 0)
    stats["format_errors"] = stats["format_errors"][:20]
    return out, stats
