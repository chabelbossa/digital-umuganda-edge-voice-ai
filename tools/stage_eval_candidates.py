"""Collect fresh Kinyarwanda validation-split candidates for human transcript review."""

from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen
import csv
import hashlib
import json

from voice_assessment.audio import MAX_BYTES, AudioError, validate_wav

DATASET = "badrex/kinyarwanda-speech-500h"
REVISION = "2b965a5985fbc7fb5091d7eed24075b362bb18ab"
SOURCE = f"https://huggingface.co/datasets/{DATASET}/tree/{REVISION}"
OUTPUT = Path("evaluation/candidates")


def stage() -> None:
    query = urlencode({"dataset": DATASET, "config": "default", "split": "validation",
                       "offset": 250, "length": 48})
    with urlopen("https://datasets-server.huggingface.co/rows?" + query, timeout=20) as response:
        entries = json.load(response)["rows"]
    OUTPUT.mkdir(parents=True, exist_ok=False)
    seconds = 0.0
    rows = []
    for entry in entries:
        original = entry["row"]
        if not 5 <= original["audio_duration"] <= 18 or not original["transcription"].strip():
            continue
        asset_url = original["audio"][0]["src"]
        if f"/{REVISION}/" not in asset_url:
            raise ValueError("Dataset cache has changed revisions. Recheck the sample provenance.")
        with urlopen(asset_url, timeout=20) as response:
            audio = response.read(MAX_BYTES + 1)
        try:
            duration = validate_wav(audio)
        except AudioError:
            continue
        if seconds + duration > 180:
            continue
        filename = f"rw-validation-{entry['row_idx']:05d}.wav"
        (OUTPUT / filename).write_bytes(audio)
        rows.append({
            "id": filename.removesuffix(".wav"), "audio_path": filename, "transcript": "",
            "verified_by": "", "source_url": SOURCE, "permission": "",
            "publisher_transcript": original["transcription"], "dataset_row": entry["row_idx"],
            "source_audio_id": original["audio_id"], "domain": original["category"],
            "duration_seconds": round(duration, 6), "sha256": hashlib.sha256(audio).hexdigest(),
        })
        seconds += duration
        if len(rows) >= 10 and seconds >= 135:
            break
    if len(rows) < 10 or not 120 <= seconds <= 180:
        raise ValueError(f"Insufficient candidate coverage: {len(rows)} clips, {seconds:.1f} s.")
    with (OUTPUT / "review.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Staged {len(rows)} candidates totaling {seconds:.2f} s. Permission and transcript review pending.")


if __name__ == "__main__":
    stage()
