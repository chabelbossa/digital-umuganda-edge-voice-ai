"""Reduce the supplied ASR checkpoint precision while retaining its architecture."""

import argparse
import json
from pathlib import Path

from tools.stage_models import SPEC, verify
from voice_assessment.benchmark import write_json
from voice_assessment.inputs import digest
from voice_assessment.runtime import Mbaza


def save_half_precision(source: Path, destination: Path) -> dict:
    source_model = Mbaza(source).model
    source_dtypes = sorted({str(t.dtype) for t in source_model.parameters() if t.is_floating_point()})
    source_model.half()
    source_model.save_to(str(destination))
    restored = Mbaza(destination).model
    inference_dtypes = sorted({str(t.dtype) for t in restored.parameters() if t.is_floating_point()})
    original_size = source.stat().st_size
    reduced_size = destination.stat().st_size
    if not 0 < reduced_size < original_size:
        raise ValueError("FP16 export did not reduce the size of this checkpoint.")
    return {
        "source_dtypes": source_dtypes,
        "stored_parameter_precision": "float16",
        "restored_inference_dtypes": inference_dtypes,
        "baseline": {"model_bytes": original_size, "sha256": digest(source)},
        "optimized": {"path": destination.name, "model_bytes": reduced_size, "sha256": digest(destination)},
        "reduction_percent": (1 - reduced_size / original_size) * 100,
    }


def transform(source: Path, output: Path) -> None:
    baseline = json.loads(SPEC.read_text(encoding="utf-8"))["asr"]
    verify(source, baseline)
    output.mkdir(parents=True, exist_ok=False)
    evidence = save_half_precision(source, output / "mbaza-fp16.nemo")
    write_json(output / "transformation.json", {"source": baseline, **evidence})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    transform(args.source, args.output)
