"""Convert the approved Gemma source to BF16 GGUF, then quantize it locally."""

from pathlib import Path
from shutil import disk_usage
import argparse
import json
import subprocess
import sys

from tools.stage_models import SPEC
from voice_assessment.inputs import digest
from voice_assessment.benchmark import write_json


def transform(source: Path, converter: Path, output: Path) -> None:
    expected = json.loads(SPEC.read_text(encoding="utf-8"))["llm"]
    original = source.resolve(strict=True) / expected["artifact"]
    if original.stat().st_size != expected["bytes"] or digest(original) != expected["sha256"]:
        raise ValueError("The supplied weights did not match the pinned Gemma checkpoint.")
    if disk_usage(output.parent).free < original.stat().st_size:
        raise ValueError("The output filesystem has less space than the unquantized source weights.")
    output.mkdir(parents=True, exist_ok=False)
    baseline = output / "gemma-bf16.gguf"
    smaller = output / "gemma-q4_0.gguf"
    commands = [
        [sys.executable, str(converter.resolve(strict=True)), str(source.resolve()),
         "--outtype", "bf16", "--outfile", str(baseline)],
        ["llama-quantize", str(baseline), str(smaller), "Q4_0"],
    ]
    write_json(output / "commands.json", commands)
    with (output / "transform.log").open("xb") as log:
        for command in commands:
            subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
    bf16_bytes, q4_bytes = baseline.stat().st_size, smaller.stat().st_size
    if not 0 < q4_bytes < bf16_bytes:
        raise ValueError("The artifacts do not demonstrate a size reduction.")
    write_json(output / "transformation.json", {
        "source": expected,
        "baseline": {"path": baseline.name, "precision": "BF16", "model_bytes": bf16_bytes,
                     "sha256": digest(baseline)},
        "optimized": {"path": smaller.name, "precision": "Q4_0", "model_bytes": q4_bytes,
                      "sha256": digest(smaller)},
        "reduction_percent": (1 - q4_bytes / bf16_bytes) * 100,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("converter", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    transform(args.source, args.converter, args.output)
