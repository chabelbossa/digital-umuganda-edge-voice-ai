"""Run independent model measurements and preserve every timed observation."""

from collections import defaultdict
from contextlib import nullcontext
from dataclasses import asdict
from hashlib import sha256
from importlib import metadata
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
import csv
import json
import os
import platform
import subprocess

from .audio import prepare_wav
from .inputs import digest, load_frozen
from .metrics import Errors, real_time_factor, word_errors
from .runtime import CONTEXT_SIZE, MAX_TOKENS, SYSTEM_PROMPT, Mbaza, open_gemma, timed

SCORE_FIELDS = ["input_id", "repetition", "relevance", "instruction_following",
                "language_comprehensibility", "reasons", "unsupported_claims_and_check"]


def write_json(path: Path, value: object) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def environment() -> dict:
    import psutil

    versions = {}
    for name in ("nemo-toolkit", "torch", "torchaudio", "psutil"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return {
        "platform": platform.platform(), "architecture": platform.machine(),
        "python": platform.python_version(), "cpu": platform.processor(),
        "logical_cpus": os.cpu_count(), "memory_bytes": psutil.virtual_memory().total,
        "packages": versions,
    }


def summarize(stage: str, rows: list[dict]) -> dict:
    measured = defaultdict(list)
    for row in rows:
        if row["phase"] == "measured":
            measured[row["input_id"]].append(row)
    if not measured or any(len(group) != 3 for group in measured.values()):
        raise ValueError("Expected three measured runs per input.")
    all_measured = [row for group in measured.values() for row in group]
    times = [median(row["duration_seconds"] for row in group) for group in measured.values()]
    peaks = [row["peak_rss_bytes"] for row in all_measured if row["peak_rss_bytes"] is not None]
    result = {
        "measured_runs": len(all_measured),
        "median_inference_seconds": median(times),
        "peak_rss_bytes": max(peaks, default=None),
        "memory_sample_coverage": len(peaks),
        "unstable_output_ids": [
            key for key, group in measured.items() if len({row["output"] for row in group}) > 1
        ],
        "per_input_median_seconds": dict(zip(measured, times)),
    }
    if stage == "asr":
        corpus = Errors()
        for group in measured.values():
            first = group[0]
            corpus += word_errors(first["reference"], first["output"])
        result.update(
            errors=asdict(corpus), wer=corpus.wer,
            rtf=real_time_factor(times, [group[0]["audio_seconds"] for group in measured.values()]),
            quality_sample="first measured transcript per input with other outputs preserved",
        )
    else:
        result["median_generated_tokens_per_wall_second"] = median(
            median(row["generated_tokens"] / row["duration_seconds"] for row in group)
            for group in measured.values()
        )
    return result


def model_evidence(model: Path) -> dict:
    artifacts = sorted(model.glob("model*.safetensors")) if model.is_dir() else [model]
    if not artifacts:
        raise ValueError(f"No model weights found in {model}.")
    parts = [{"file": artifact.name, "bytes": artifact.stat().st_size, "sha256": digest(artifact)}
             for artifact in artifacts]
    evidence = {"model": str(model), "model_bytes": sum(part["bytes"] for part in parts)}
    if len(parts) == 1:
        evidence["model_sha256"] = parts[0]["sha256"]
    else:
        evidence["model_sha256"] = sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()
        evidence["model_parts"] = parts
    return evidence


def completed_prompt_groups(previous: Path, run: dict, cases: list[dict]) -> dict:
    prior = json.loads((previous / "configuration.json").read_text(encoding="utf-8"))
    checks = ("stage", "variant", "environment", "manifest_sha256", "model_sha256", "settings",
              "llm_runtime_version", "warmups_per_input", "measured_runs_per_input")
    for key in checks:
        if run[key] != prior[key]:
            raise ValueError(f"Cannot continue a run with different {key}.")
    prompts = {case["id"]: case for case in cases}
    saved = defaultdict(list)
    with (previous / "observations.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            case = prompts.get(row["input_id"])
            if case is None or row.get("prompt") != case["text"] or row.get("expected") != case["expected"]:
                raise ValueError("Prior rows do not match the frozen prompts.")
            if "output" in row:
                saved[row["input_id"]].append(row)
    sequence = [("warmup", 0), ("measured", 1), ("measured", 2), ("measured", 3)]
    return {name: rows for name, rows in saved.items()
            if [(row["phase"], row["repetition"]) for row in rows] == sequence}


def measure(stage: str, variant: str, manifest: Path, model: Path, output: Path,
            gpu_layers: int = 0, native_python: Path | None = None,
            cpu_memory_mib: int = 8192, max_tokens: int = MAX_TOKENS, *,
            mlx_python: Path | None = None, continue_from: Path | None = None) -> None:
    if stage != "llm" and (mlx_python is not None or continue_from is not None):
        raise ValueError("MLX and continuation apply to LLM runs.")
    frozen_hash = digest(manifest)
    frozen = load_frozen(manifest)
    if digest(manifest) != frozen_hash:
        raise ValueError("The manifest changed during validation.")
    cases = frozen["clips"] if stage == "asr" else frozen["prompts"]
    if (stage == "asr" and len(cases) < 10) or (stage == "llm" and len(cases) != 5):
        raise ValueError(f"This manifest lacks the required {stage.upper()} evaluation inputs.")
    model = model.resolve(strict=True)
    run = {
        "stage": stage, "variant": variant, "environment": environment(),
        "manifest_sha256": frozen_hash, **model_evidence(model),
        "inputs": len(cases), "warmups_per_input": 1, "measured_runs_per_input": 3,
        "memory_scope": "Process-tree RSS sampled every 25 ms. Shared pages can be counted more than once. GPU-only allocations may be absent.",
        "load_scope": "Fresh process, OS disk cache uncontrolled. ASR restores local weights after importing NeMo. LLM runs from process spawn to runtime readiness.",
    }
    if stage == "llm":
        run["settings"] = {
            "ctx_size": CONTEXT_SIZE, "gpu_layers": gpu_layers, "temperature": 0,
            "seed": 17, "max_tokens": max_tokens, "cache_prompt": False,
            "system_prompt": SYSTEM_PROMPT, "enable_thinking": False,
        }
        if mlx_python is not None or native_python is not None:
            if mlx_python is not None:
                run["settings"].update(backend="mlx-lm", device="metal")
                packages = ("mlx", "mlx-lm", "transformers")
            else:
                run["settings"].update(backend="transformers", cpu_memory_mib=cpu_memory_mib, threads=4)
                packages = ("torch", "transformers", "accelerate")
            run["llm_runtime_version"] = subprocess.check_output(
                [str(mlx_python or native_python), "-c",
                 "from importlib.metadata import version; import sys; print(', '.join(n+'=='+version(n) for n in sys.argv[1:]))",
                 *packages],
                text=True,
            ).strip()
            run["token_count_scope"] = "Generated token IDs after the input prefix; timing includes the local worker request."
        else:
            run["settings"]["backend"] = "llama.cpp"
            run["llm_runtime_version"] = subprocess.run(
                ["llama-server", "--version"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, check=True,
            ).stdout.strip()
            run["token_count_scope"] = "Server usage.completion_tokens; timing includes the local request."
    reused = {}
    if continue_from is not None:
        reused = completed_prompt_groups(continue_from, run, cases)
        run["continued_from"] = {"run": continue_from.name, "prompt_ids": list(reused),
                                 "original_load": json.loads((continue_from / "load.json").read_text())}
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "configuration.json", run)
    rows = []
    runtime = (
        nullcontext(Mbaza(model)) if stage == "asr" else
        open_gemma(model, output / "gemma-runtime.log", gpu_layers, native_python,
                   cpu_memory_mib, max_tokens, mlx_python=mlx_python)
    )
    with runtime as ready, TemporaryDirectory(prefix="assessment-audio-") as temp:
        write_json(output / "load.json", {"seconds": ready.load_seconds,
                                                   "device_map": getattr(ready, "device_map", None)})
        with (output / "observations.jsonl").open("x", encoding="utf-8", buffering=1) as raw:
            for index, case in enumerate(cases):
                if case["id"] in reused:
                    for saved in reused[case["id"]]:
                        raw.write(json.dumps(saved, ensure_ascii=False) + "\n")
                        rows.append(saved)
                    continue
                row = {"input_id": case["id"], "phase": "warmup", "repetition": 0}
                if stage == "asr":
                    audio = Path(temp) / f"audio-{index}.wav"
                    row["audio_seconds"] = prepare_wav(
                        (manifest.parent / case["audio_path"]).read_bytes(), audio
                    )
                    row["reference"] = case["transcript"]
                else:
                    row.update(prompt=case["text"], expected=case["expected"], task=case["task"])
                for repeat in range(4):
                    row = {**row, "repetition": repeat, "phase": "measured" if repeat else "warmup"}
                    try:
                        if stage == "asr":
                            result, seconds, peak = timed(lambda: ready.transcribe(audio))
                            details = {"output": result}
                        else:
                            result, seconds, peak = timed(lambda: ready.generate(case["text"]), ready.pid)
                            details = {"output": result.response, "generated_tokens": result.generated_tokens}
                            if result.mlx_peak_allocator_bytes is not None:
                                details["mlx_peak_allocator_bytes"] = result.mlx_peak_allocator_bytes
                    except Exception as error:
                        raw.write(json.dumps({**row, "error": str(error)}, ensure_ascii=False) + "\n")
                        raise
                    saved = {**row, **details, "duration_seconds": seconds, "peak_rss_bytes": peak}
                    raw.write(json.dumps(saved, ensure_ascii=False) + "\n")
                    rows.append(saved)
    summary = summarize(stage, rows)
    summary["load_seconds"] = ready.load_seconds
    write_json(output / "summary.json", summary)
    if stage == "llm":
        with (output / "quality.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, SCORE_FIELDS)
            writer.writeheader()
            writer.writerows({key: row[key] for key in ("input_id", "repetition")}
                             for row in rows if row["phase"] == "measured")
