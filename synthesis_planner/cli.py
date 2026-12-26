"""Command-line entry point: ``synplan <command> [args]``.

Pipeline stages are thin aliases for the modules' own ``__main__`` entry points (arguments are
forwarded unchanged), so each stage has exactly one implementation. ``env`` and ``plan`` are native.

    synplan env                                  # hardware / CUDA audit
    synplan stages                               # list stage aliases
    synplan acquire [keys...]                    # datasets (credentials from environment only)
    synplan train-precursors --splits chrono     # ...any stage, args forwarded
    synplan plan --query query.json [--adapter checkpoints/llm/<run>]
"""

from __future__ import annotations

import argparse
import json
import logging
import runpy
import sys

STAGES: dict[str, tuple[str, str]] = {
    "acquire": ("synthesis_planner.data.acquire", "download datasets A/B/C/E/F with checksums"),
    "publication-years": ("synthesis_planner.data.publication_meta", "resolve DOI publication years"),
    "preprocess": ("synthesis_planner.data.preprocess", "normalise and quality-flag records"),
    "splits": ("synthesis_planner.data.splits", "build leakage-aware splits"),
    "llm-download": ("synthesis_planner.models.llm.download", "download and verify the planner LLM"),
    "train-precursors": ("synthesis_planner.training.precursor_pipeline", "precursor recommender + baselines"),
    "train-conditions": ("synthesis_planner.training.conditions_pipeline", "condition experts + baselines"),
    "train-impurity": ("synthesis_planner.training.impurity_pipeline", "impurity-risk classifier"),
    "build-trajectories": ("synthesis_planner.training.trajectories", "teacher trajectories for SFT"),
    "train-sft": ("synthesis_planner.training.sft_lora", "LoRA fine-tuning of the planner LLM"),
    "validate-thermo": ("synthesis_planner.evaluation.thermo_validation", "thermodynamics verification"),
    "validate-pde": ("synthesis_planner.evaluation.pde_verification", "conventional PDE solver verification"),
    "validate-pinn": ("synthesis_planner.evaluation.pinn_verification", "PINN training + verification"),
    "eval-retrieval": ("synthesis_planner.evaluation.retrieval_eval", "retrieval evaluation"),
    "llm-kernel-check": ("synthesis_planner.evaluation.llm_kernel_check", "LLM decode speed/equality with hub kernels"),
    "benchmark": ("synthesis_planner.evaluation.e2e_benchmark", "end-to-end baselines A-E, ablations, references"),
}


def _run_module(module: str, args: list[str]) -> int:
    sys.argv = [module, *args]
    try:
        runpy.run_module(module, run_name="__main__", alter_sys=True)
    except SystemExit as exc:  # argparse --help / errors inside the stage
        return int(exc.code or 0)
    return 0


def _cmd_env(_args: argparse.Namespace) -> int:
    from synthesis_planner.hardware import inspect_hardware

    print(json.dumps(inspect_hardware().to_dict(), indent=2))
    return 0


def _cmd_stages(_args: argparse.Namespace) -> int:
    width = max(map(len, STAGES))
    for name, (module, desc) in STAGES.items():
        print(f"{name:<{width}}  {desc}  [{module}]")
    return 0


def _cmd_plan(args: argparse.Namespace) -> int:
    from synthesis_planner.agents.planner.loop import Planner
    from synthesis_planner.agents.state.planner_state import UserQuery
    from synthesis_planner.agents.tools.resources import Resources
    from synthesis_planner.models.llm.backend import LLMConfig, TransformersLLM

    with open(args.query, encoding="utf-8") as fh:
        query = UserQuery.model_validate(json.load(fh))
    llm = TransformersLLM(LLMConfig(repo_id=args.model, adapter_path=args.adapter, load_in_4bit=args.load_in_4bit))
    planner = Planner(llm, Resources(), max_steps=args.max_steps,
                      config_label="fine_tuned" if args.adapter else "base")
    res = planner.run(query)
    print(json.dumps({"run_id": res.run_id, "outcome": res.outcome, "steps": res.steps,
                      "invalid_calls": res.n_invalid_calls, "guard_blocks": res.n_guard_blocks,
                      "terminal": res.terminal, "trace": res.trace_path}, indent=2, default=str))
    return 0


def app(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    if argv and argv[0] in STAGES:
        return _run_module(STAGES[argv[0]][0], argv[1:])

    ap = argparse.ArgumentParser(prog="synplan", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("env", help="hardware / CUDA audit").set_defaults(fn=_cmd_env)
    sub.add_parser("stages", help="list pipeline stage aliases").set_defaults(fn=_cmd_stages)
    p = sub.add_parser("plan", help="plan a route for one query (prediction for human review)")
    p.add_argument("--query", required=True, help="JSON file validated against UserQuery")
    p.add_argument("--model", default="Qwen/Qwen3.5-9B")
    p.add_argument("--adapter", default=None, help="LoRA adapter directory")
    p.add_argument("--load-in-4bit", action="store_true")
    p.add_argument("--max-steps", type=int, default=30)
    p.set_defaults(fn=_cmd_plan)
    for name, (_, desc) in STAGES.items():
        sub.add_parser(name, help=desc, add_help=False)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(app())
