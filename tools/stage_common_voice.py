"""Stage the auditable Kinyarwanda evaluation subset from Common Voice 22.0."""

import argparse
import csv
import io
from pathlib import Path
import subprocess
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from voice_assessment.audio import AudioError, validate_wav


REVISION = "ae911de250fe9375d08e2daa2105b671d659d446"
REPOSITORY = "https://huggingface.co/datasets/fsicoli/common_voice_22_0"
DOWNLOAD = f"{REPOSITORY}/resolve/{REVISION}"
SOURCE = f"{REPOSITORY}/blob/{REVISION}/transcript/rw/test.tsv"
REVIEWERS = "Common Voice Kinyarwanda community validators (vote counts published, names withheld)"
LICENSE = "CC0 1.0 (https://creativecommons.org/publicdomain/zero/1.0/)"


def stage(output: Path) -> None:
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(f"{DOWNLOAD}/transcript/rw/test.tsv", timeout=45) as response:
        rows = csv.DictReader(io.TextIOWrapper(response, encoding="utf-8"), delimiter="\t")
        candidates = {row["path"]: row for row in rows if row["locale"] == "rw" and
                      int(row["up_votes"]) >= 2 and int(row["down_votes"]) == 0}
    with TemporaryDirectory(prefix="cv22-rw-", dir=output.parent) as temporary:
        staging = Path(temporary) / "selected"
        staging.mkdir()
        reviewed = []
        speakers = set()
        total = 0.0
        with urlopen(f"{DOWNLOAD}/audio/rw/test/rw_test_0.tar", timeout=45) as response:
            with tarfile.open(fileobj=response, mode="r|*") as archive:
                for member in archive:
                    name = Path(member.name).name
                    row = candidates.get(name)
                    if row is None or not member.isfile() or row["client_id"] in speakers:
                        continue
                    with archive.extractfile(member) as stream:
                        audio = stream.read()
                    wav = staging / (Path(name).stem + ".wav")
                    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "mp3", "-i", "pipe:0",
                                    "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav)],
                                   input=audio, check=True, timeout=20)
                    try:
                        duration = validate_wav(wav.read_bytes())
                    except AudioError:
                        wav.unlink()
                        continue
                    if not 6 <= duration <= 20:
                        wav.unlink()
                        continue
                    total += duration
                    speakers.add(row["client_id"])
                    reviewed.append({"id": wav.stem, "audio_path": wav.name, "transcript": row["sentence"],
                                     "verified_by": REVIEWERS, "source_url": SOURCE, "permission": LICENSE,
                                     "source_audio": name, "up_votes": row["up_votes"],
                                     "down_votes": row["down_votes"]})
                    if len(reviewed) >= 10 and total >= 145:
                        break
        if len(reviewed) < 10 or not 120 <= total <= 180:
            raise ValueError(f"The selected subset has {len(reviewed)} clips and {total:.2f} seconds.")
        with (staging / "review.csv").open("x", encoding="utf-8", newline="") as sheet:
            writer = csv.DictWriter(sheet, fieldnames=reviewed[0].keys())
            writer.writeheader()
            writer.writerows(reviewed)
        staging.rename(output)
        print(f"Staged {len(reviewed)} clips from distinct speaker IDs, {total:.2f} seconds.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    stage(parser.parse_args().output)
