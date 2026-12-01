"""Compare matched completed runs and separately recorded quality scores."""

from pathlib import Path
from statistics import mean
import argparse
import csv
import json

from voice_assessment.benchmark import SCORE_FIELDS, write_json


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def quality(run: Path) -> dict | None:
    with (run / "quality.csv").open(encoding="utf-8", newline="") as stream:
        ratings = list(csv.DictReader(stream))
    results = [
        json.loads(line) for line in (run / "observations.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    measured = {(r["input_id"], str(r["repetition"])): r for r in results if r["phase"] == "measured"}
    keys = {(r["input_id"], r["repetition"]) for r in ratings}
    if len(keys) != len(ratings) or keys != measured.keys():
        raise ValueError("Score sheet rows do not match the measured outputs.")
    scored = []
    for row in ratings:
        labels = SCORE_FIELDS[2:5]
        if any(not row[field].strip() for field in labels):
            return None
        scores = [int(row[field]) for field in labels]
        if any(score not in (0, 1, 2) for score in scores) or not row["reasons"].strip():
            raise ValueError("Give scores from 0 to 2 and explain them.")
        entry = measured[(row["input_id"], row["repetition"])]
        if entry["task"] == "question_answering" and not row["unsupported_claims_and_check"].strip():
            raise ValueError("Document the fact-check for each factual response.")
        scored.append(scores)
    return {label: mean(row[index] for row in scored) for index, label in enumerate(SCORE_FIELDS[2:5])}


def change(before, after) -> dict:
    return {
        "baseline": before, "optimized": after,
        "absolute_change": after - before if before is not None and after is not None else None,
        "percent_change": (after - before) / before * 100 if before and after is not None else None,
    }


def compare(baseline: Path, optimized: Path, *, allow_runtime_change: bool = False) -> dict:
    left_config = read_json(baseline / "configuration.json")
    right_config = read_json(optimized / "configuration.json")
    for key in ("stage", "manifest_sha256", "warmups_per_input", "measured_runs_per_input", "environment"):
        if left_config[key] != right_config[key]:
            raise ValueError(f"Cannot compare runs with differing {key}.")
    if left_config["variant"] != "baseline" or right_config["variant"] != "optimized":
        raise ValueError("Compare the baseline run with the optimized run.")
    left = read_json(baseline / "summary.json")
    right = read_json(optimized / "summary.json")
    result = {
        "stage": left_config["stage"], "manifest_sha256": left_config["manifest_sha256"],
        "model_bytes": change(left_config["model_bytes"], right_config["model_bytes"]),
    }
    for metric in ("load_seconds", "median_inference_seconds", "peak_rss_bytes"):
        result[metric] = change(left[metric], right[metric])
    if left_config["stage"] == "asr":
        for metric in ("wer", "rtf"):
            result[metric] = change(left[metric], right[metric])
    else:
        left_settings, right_settings = left_config["settings"], right_config["settings"]
        generation = ("ctx_size", "temperature", "seed", "max_tokens", "cache_prompt",
                      "system_prompt", "enable_thinking")
        if any(left_settings[key] != right_settings[key] for key in generation):
            raise ValueError("The two LLM runs used different generation settings.")
        left_version = left_config.get("llm_runtime_version", left_config.get("llama_server_version"))
        right_version = right_config.get("llm_runtime_version", right_config.get("llama_server_version"))
        if left_settings != right_settings or left_version != right_version:
            if not allow_runtime_change:
                raise ValueError("The LLM runtimes differ. Document the change and use --allow-runtime-change.")
            result["runtime_change"] = {"baseline": {"settings": left_settings, "version": left_version},
                                        "optimized": {"settings": right_settings, "version": right_version}}
        result["median_generated_tokens_per_wall_second"] = change(
            left["median_generated_tokens_per_wall_second"],
            right["median_generated_tokens_per_wall_second"],
        )
        before, after = quality(baseline), quality(optimized)
        result["quality"] = (
            {metric: change(before[metric], after[metric]) for metric in before}
            if before is not None and after is not None else None
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("optimized", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--allow-runtime-change", action="store_true")
    args = parser.parse_args()
    write_json(args.output, compare(args.baseline, args.optimized,
                                    allow_runtime_change=args.allow_runtime_change))
