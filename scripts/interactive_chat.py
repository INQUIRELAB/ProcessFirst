"""Interactive chat interface with the fine-tuned Expert Materials Synthesis LLM.

Supports two modes:
  1. chat: Free-form conversational discussion with the expert chemist (crystal chemistry,
           precursor pre-calcination, crucible compatibility, sintering physics, troubleshooting).
  2. plan: Full agentic planner with tools, Materials Project 0 K DFT, NIST-JANAF thermodynamics,
           volatility bounds, redox predominance, and programmatic safety guards.

Usage:
  # Interactive conversation:
  wsl ~/bin/synrun python scripts/interactive_chat.py --mode chat

  # Interactive full agent planner:
  wsl ~/bin/synrun python scripts/interactive_chat.py --mode plan

  # One-shot query:
  wsl ~/bin/synrun python scripts/interactive_chat.py --mode chat --prompt "Why must La2O3 be pre-calcined before synthesis?"
"""

from __future__ import annotations

import argparse
import sys
from synthesis_planner.models.llm.backend import LLMConfig, TransformersLLM
from synthesis_planner.agents.planner.loop import Planner, SYSTEM_PROMPT
from synthesis_planner.agents.state.planner_state import UserQuery
from synthesis_planner.agents.state.physical_state import Atmosphere, Containment

EXPERT_CHAT_SYSTEM_PROMPT = """You are an expert experimental solid-state materials chemist and crystallographer.
You have deep domain knowledge of:
1. Crystal chemistry, space groups, and formal oxidation state balancing across perovskites, spinels, pyrochlores, kesterites, MAX phases, and layered materials.
2. Precursor reactivity, thermal decomposition pathways (e.g. endothermic decarbonation of carbonates, dehydration of hydroxides/nitrates).
3. Practical laboratory protocols: pre-calcination of hygroscopic rare-earth oxides (La2O3, Y2O3 at 900–1000 °C) before stoichiometric weighing; volatile cation compensation (Li, Bi, Pb, S, Se).
4. Refractory containment: dense sintered α-alumina (≥ 99.8%) vs platinum vs fused silica ampoules (flame-sealed under vacuum < 10^-4 bar).
5. Sintering physics: Tammann temperatures, Wagner parabolic diffusion barrier layers, intermediate regrinding, and pelletization (100–150 MPa).
Provide rigorous, practical, and scientifically sound explanations."""


def run_chat_loop(llm: TransformersLLM, single_prompt: str | None = None) -> None:
    print("\n" + "=" * 70)
    print(" EXPERT MATERIALS SYNTHESIS LLM — CONVERSATIONAL MODE")
    print(" (Type 'exit' or 'quit' to end)")
    print("=" * 70 + "\n")

    messages = [{"role": "system", "content": EXPERT_CHAT_SYSTEM_PROMPT}]

    if single_prompt:
        messages.append({"role": "user", "content": single_prompt})
        print(f"User: {single_prompt}\n")
        print("Expert LLM: ", end="", flush=True)
        gen = llm.generate(messages, max_new_tokens=1024)
        print(gen.text.strip())
        print(f"\n[Generated {gen.completion_tokens} tokens in {gen.seconds:.2f}s]\n")
        return

    while True:
        try:
            user_input = input("User > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit", "q"):
            print("Goodbye.")
            break

        messages.append({"role": "user", "content": user_input})
        print("\nExpert LLM: ", end="", flush=True)
        gen = llm.generate(messages, max_new_tokens=1024)
        reply = gen.text.strip()
        print(reply)
        print(f"\n[{gen.completion_tokens} tokens, {gen.seconds:.2f}s]\n")
        messages.append({"role": "assistant", "content": reply})


def run_plan_loop(llm: TransformersLLM, target: str | None = None) -> None:
    print("\n" + "=" * 70)
    print(" EXPERT MATERIALS SYNTHESIS LLM — FULL AGENT PLANNER MODE")
    print(" (Orchestrates Materials Project 0 K DFT, JANAF, Volatility & Redox Tools)")
    print("=" * 70 + "\n")

    planner = Planner(llm=llm, max_steps=12)

    def plan_target(formula: str) -> None:
        print(f"\n>>> Planning Solid-State Synthesis for Target: {formula} <<<\n")
        q = UserQuery(
            target=formula,
            atmosphere=Atmosphere(kind="air"),
            containment=Containment(kind="crucible"),
            sample_mass_g=2.0,
        )
        res = planner.run(q)
        print(f"\nOutcome: {res.outcome.upper()}")
        print(f"Steps: {res.steps} | Guard blocks: {res.n_guard_blocks} | Time: {res.seconds:.1f}s")
        if res.terminal:
            print("\nFinal Decision / Terminal Action:")
            for k, v in res.terminal.items():
                print(f"  {k}: {v}")
        if res.trace_path:
            print(f"\nFull execution trace saved to: {res.trace_path}")

    if target:
        plan_target(target)
        return

    while True:
        try:
            formula = input("Enter target formula (e.g. La0.8Sr0.2MnO3, BaTiO3, or 'exit') > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if not formula:
            continue
        if formula.lower() in ("exit", "quit", "q"):
            print("Goodbye.")
            break
        plan_target(formula)


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive Chat with the Expert Synthesis LLM")
    parser.add_argument("--mode", choices=["chat", "plan"], default="chat",
                        help="Mode: 'chat' for free dialogue, 'plan' for autonomous agent planning with tools")
    parser.add_argument("--prompt", type=str, default=None,
                        help="One-shot prompt for chat mode")
    parser.add_argument("--target", type=str, default=None,
                        help="One-shot chemical formula for plan mode")
    parser.add_argument("--adapter", type=str, default="checkpoints/llm/qwen35_9b_lora_expert",
                        help="Path to trained LoRA adapter")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3.5-9B",
                        help="Base model repo ID")
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="Sampling temperature (0.0 for deterministic greedy)")

    args = parser.parse_args()

    print(f"Loading {args.model} with adapter {args.adapter} on GPU...")
    cfg = LLMConfig(
        repo_id=args.model,
        adapter_path=args.adapter,
        temperature=args.temperature,
        max_new_tokens=768,
    )
    llm = TransformersLLM(cfg)
    print("Model loaded successfully.")

    if args.mode == "chat":
        run_chat_loop(llm, single_prompt=args.prompt)
    else:
        run_plan_loop(llm, target=args.target)


if __name__ == "__main__":
    main()

