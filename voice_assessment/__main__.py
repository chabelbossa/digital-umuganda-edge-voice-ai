"""Command-line entry points for the assessment."""

import argparse
from pathlib import Path

from .app import serve
from .benchmark import measure
from .inputs import freeze, freeze_llm
from .runtime import MAX_TOKENS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    inputs = commands.add_parser("freeze", help="Freeze the reviewed evaluation inputs.")
    inputs.add_argument("clips", type=Path)
    inputs.add_argument("prompts", type=Path)
    inputs.add_argument("output", type=Path)
    inputs.add_argument("--prompt-reviewer", help="Optional Kinyarwanda prompt reviewer.")

    llm_inputs = commands.add_parser("freeze-llm", help="Freeze the independent LLM evaluation.")
    llm_inputs.add_argument("prompts", type=Path)
    llm_inputs.add_argument("output", type=Path)

    benchmark = commands.add_parser("benchmark", help="Measure standalone model inference.")
    benchmark.add_argument("stage", choices=("asr", "llm"))
    benchmark.add_argument("variant", choices=("baseline", "optimized"))
    benchmark.add_argument("manifest", type=Path)
    benchmark.add_argument("model", type=Path)
    benchmark.add_argument("output", type=Path)
    benchmark.add_argument("--gpu-layers", type=int, default=0)
    benchmark.add_argument("--continue-from", type=Path, help="Reuse complete prompts from an interrupted LLM run.")

    app = commands.add_parser("serve", help="Run the loopback-only voice app.")
    app.add_argument("variant", choices=("baseline", "optimized"))
    app.add_argument("asr", type=Path)
    app.add_argument("llm", type=Path)
    app.add_argument("output", type=Path)
    app.add_argument("--port", default=8765, type=int)
    app.add_argument("--gpu-layers", default=0, type=int)

    for model_command in (benchmark, app):
        runtimes = model_command.add_mutually_exclusive_group()
        runtimes.add_argument("--native-python", type=Path)
        runtimes.add_argument("--mlx-python", type=Path)
        model_command.add_argument("--cpu-memory-mib", type=int, default=8192)
        model_command.add_argument("--max-tokens", type=int, default=MAX_TOKENS)

    args = parser.parse_args()
    if args.command == "freeze":
        freeze(args.clips, args.prompts, args.prompt_reviewer, args.output)
    elif args.command == "freeze-llm":
        freeze_llm(args.prompts, args.output)
    elif args.command == "benchmark":
        measure(args.stage, args.variant, args.manifest, args.model, args.output, args.gpu_layers,
                args.native_python, args.cpu_memory_mib, args.max_tokens,
                mlx_python=args.mlx_python, continue_from=args.continue_from)
    else:
        serve(args.asr, args.llm, args.variant, args.output, args.port, args.gpu_layers,
              args.native_python, args.cpu_memory_mib, args.max_tokens, mlx_python=args.mlx_python)


if __name__ == "__main__":
    main()
