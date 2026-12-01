"""Build an offline listening and review page from the staged candidates."""

import argparse
import csv
import json
from pathlib import Path
from urllib.parse import quote

from voice_assessment.inputs import digest


def make_review_page(sheet: Path, prompts_file: Path) -> Path:
    folder = sheet.parent.resolve()
    with sheet.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    prompts = json.loads(prompts_file.read_text(encoding="utf-8"))

    clips = []
    for row in rows:
        local = (folder / row["audio_path"]).resolve(strict=True)
        relative = local.relative_to(folder)
        if digest(local) != row["sha256"]:
            raise ValueError(f"Candidate audio changed after staging: {row['id']}")
        clips.append({
            **row,
            "play_url": quote(relative.as_posix()),
            "audio_path": (Path(folder.name) / relative).as_posix(),
        })

    template = Path(__file__).with_name("input_review.html").read_text(encoding="utf-8")
    payload = json.dumps({"clips": clips, "prompts": prompts}, ensure_ascii=False).replace("<", "\\u003c")
    destination = folder / "review.html"
    destination.write_text(template.replace("__ASSESSMENT_INPUTS__", payload), encoding="utf-8")
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sheet", type=Path)
    parser.add_argument("prompts", type=Path)
    args = parser.parse_args()
    print(make_review_page(args.sheet, args.prompts))
