"""Freeze reviewed clips, prompts, and source evidence before model inference."""

import csv
import hashlib
import json
from pathlib import Path

from .audio import validate_wav
from .metrics import words


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_prompts(prompts_file: Path) -> list[dict]:
    prompts = json.loads(prompts_file.read_text(encoding="utf-8"))
    if not isinstance(prompts, list) or len(prompts) != 5:
        raise ValueError("Provide exactly five Kinyarwanda prompts.")
    required = ("id", "task", "text", "expected")
    if any(
        not isinstance(item, dict) or not all(isinstance(item.get(key), str) and item[key].strip()
                                              for key in required)
        for item in prompts
    ):
        raise ValueError("Every prompt needs an ID, task, Kinyarwanda text and expected behavior.")
    if len({item["id"] for item in prompts}) != 5 or len({item["task"] for item in prompts}) < 3:
        raise ValueError("Use five different IDs and at least three tasks.")
    return prompts


def freeze_llm(prompts_file: Path, output: Path) -> None:
    prompts = read_prompts(prompts_file)
    with output.open("x", encoding="utf-8") as stream:
        json.dump({
            "scope": "llm_only",
            "prompt_file_sha256": digest(prompts_file),
            "clips": [],
            "prompts": prompts,
        }, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def freeze(clips_sheet: Path, prompts_file: Path, prompt_reviewer: str | None, output: Path) -> None:
    with clips_sheet.open(encoding="utf-8", newline="") as stream:
        candidates = list(csv.DictReader(stream))
    if len(candidates) < 10:
        raise ValueError("Provide at least ten verified WAV clips.")
    clips = []
    for candidate in candidates:
        if not all((candidate.get(key) or "").strip() for key in (
            "id", "audio_path", "transcript", "verified_by", "source_url", "permission"
        )):
            raise ValueError("Every clip needs a transcript, reviewer, source and permission.")
        if not words(candidate["transcript"]):
            raise ValueError(f"Empty reference after normalization: {candidate['id']}")
        audio = (clips_sheet.parent / candidate["audio_path"]).resolve(strict=True)
        duration = validate_wav(audio.read_bytes())
        clips.append({
            **candidate,
            "audio_path": str(audio.relative_to(output.parent.resolve())),
            "audio_sha256": digest(audio),
            "duration_seconds": duration,
        })
    if len({clip["id"] for clip in clips}) != len(clips):
        raise ValueError("Clip IDs must be unique.")
    if len({clip["audio_sha256"] for clip in clips}) != len(clips):
        raise ValueError("Provide distinct recordings.")
    total = sum(clip["duration_seconds"] for clip in clips)
    if not 120 <= total <= 180:
        raise ValueError(f"Assessment audio must total 120–180 seconds. Found {total:.2f}.")
    prompts = read_prompts(prompts_file)
    with output.open("x", encoding="utf-8") as stream:
        json.dump({"prompt_reviewer": prompt_reviewer, "clips": clips, "prompts": prompts},
                  stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def load_frozen(manifest: Path) -> dict:
    frozen = json.loads(manifest.read_text(encoding="utf-8"))
    for clip in frozen["clips"]:
        audio = manifest.parent / clip["audio_path"]
        if digest(audio) != clip["audio_sha256"]:
            raise ValueError(f"Audio changed after freeze: {clip['id']}")
    return frozen
