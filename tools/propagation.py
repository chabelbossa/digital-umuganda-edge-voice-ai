"""Compare the LLM outputs for an observed ASR error and its reference."""

from pathlib import Path
import argparse
import json

from voice_assessment.benchmark import write_json
from voice_assessment.metrics import word_errors, words
from voice_assessment.runtime import MAX_TOKENS, open_gemma


def demonstrate(asr_results: Path, checkpoint: Path, output: Path, perturbation: str | None,
                gpu_layers: int, native_python: Path | None = None, cpu_memory_mib: int = 8192,
                max_tokens: int = MAX_TOKENS, *, mlx_python: Path | None = None,
                input_id: str | None = None, question: str | None = None) -> None:
    rows = [json.loads(line) for line in asr_results.read_text(encoding="utf-8").splitlines()]
    measured = [row for row in rows if row["phase"] == "measured" and "output" in row]
    if not measured:
        raise ValueError("Provide the real measured ASR output log.")
    if input_id is not None:
        selected = [row for row in measured if row["input_id"] == input_id]
        if not selected:
            raise ValueError(f"No measured ASR output for {input_id}.")
    else:
        selected = measured
    errors = [row for row in selected if word_errors(row["reference"], row["output"]).total]
    if errors:
        case = next((row for row in errors if row["output"].strip()), errors[0])
        actual = case["output"]
        origin = "measured_asr_error"
    elif perturbation and all(not word_errors(row["reference"], row["output"]).total for row in measured):
        case = selected[0]
        if not word_errors(case["reference"], perturbation).total:
            raise ValueError("The perturbation needs to change at least one normalized word.")
        actual, origin = perturbation, "illustration_using_perturbed_transcript"
    else:
        raise ValueError("No error in the selected ASR output. A synthetic perturbation is reserved for a run with zero measured errors.")
    if not actual.strip():
        raise ValueError("This ASR error produced an empty transcript. The app stops before generation.")

    reference_prompt, prediction_prompt = case["reference"], actual
    if question:
        reference_prompt = f"Ibyavuzwe: {' '.join(words(reference_prompt))}\nIkibazo: {question}"
        prediction_prompt = f"Ibyavuzwe: {' '.join(words(prediction_prompt))}\nIkibazo: {question}"
    output.mkdir(parents=True, exist_ok=False)
    with open_gemma(checkpoint, output / "gemma-runtime.log", gpu_layers, native_python,
                    cpu_memory_mib, max_tokens, mlx_python=mlx_python) as model:
        write_json(output / "comparison.json", {
            "origin": origin, "input_id": case["input_id"],
            "reference": case["reference"], "actual_or_perturbed": actual,
            "prompt_to_reference": reference_prompt,
            "prompt_to_actual_or_perturbed": prediction_prompt,
            "response_to_reference": model.generate(reference_prompt).response,
            "response_to_actual_or_perturbed": model.generate(prediction_prompt).response,
        })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asr_results", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--perturbation")
    parser.add_argument("--input-id", help="Select an evaluated clip whose transcription error to examine.")
    parser.add_argument("--question", help="Ask the same follow-up about each text after WER normalization.")
    parser.add_argument("--gpu-layers", type=int, default=0)
    runtimes = parser.add_mutually_exclusive_group()
    runtimes.add_argument("--native-python", type=Path)
    runtimes.add_argument("--mlx-python", type=Path)
    parser.add_argument("--cpu-memory-mib", type=int, default=8192)
    parser.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    args = parser.parse_args()
    demonstrate(args.asr_results, args.checkpoint, args.output, args.perturbation,
                args.gpu_layers, args.native_python, args.cpu_memory_mib, args.max_tokens,
                mlx_python=args.mlx_python, input_id=args.input_id, question=args.question)
