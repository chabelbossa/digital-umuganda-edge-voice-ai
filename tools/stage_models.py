"""Acquire pinned source artifacts by authorized access before offline use."""

from pathlib import Path
from os import link
from shutil import copyfile, disk_usage
from tempfile import TemporaryDirectory
import argparse
import json

from voice_assessment.inputs import digest

SPEC = Path(__file__).resolve().parents[1] / "models.json"


def verify(artifact: Path, model: dict) -> None:
    if artifact.stat().st_size != model["bytes"] or digest(artifact) != model["sha256"]:
        raise ValueError("Model artifact does not match the pinned size and SHA-256.")


def import_checkpoint(kind: str, source: Path, destination: Path) -> None:
    model = json.loads(SPEC.read_text(encoding="utf-8"))[kind]
    verify(source, model)
    destination.mkdir(parents=True, exist_ok=True)
    artifact = destination / model["artifact"]
    if artifact.exists():
        verify(artifact, model)
    else:
        with TemporaryDirectory(prefix=".staging-", dir=destination) as temp:
            staged = Path(temp) / model["artifact"]
            copyfile(source, staged)
            verify(staged, model)
            link(staged, artifact)
    print(f"Verified and staged {model['repository']}@{model['revision']} at {artifact}.")


def stage(kind: str, destination: Path, *, metadata_only: bool = False) -> None:
    from huggingface_hub import HfApi, snapshot_download

    model = json.loads(SPEC.read_text(encoding="utf-8"))[kind]
    parent = destination.parent.resolve(strict=True)
    artifact = destination / model["artifact"]
    if not metadata_only and artifact.exists() and artifact.stat().st_size == model["bytes"] and digest(artifact) == model["sha256"]:
        print(f"Source artifact already verified at {artifact}. Checking snapshot metadata files.")
    elif not metadata_only and disk_usage(parent).free < model["bytes"]:
        raise SystemExit(f"Insufficient free storage for the {model['bytes']:,}-byte source artifact.")
    HfApi().auth_check(model["repository"])
    patterns = ["*.json", "*.jinja", "*.model"]
    if not metadata_only:
        patterns.append(model["artifact"])
    snapshot_download(
        repo_id=model["repository"], revision=model["revision"], local_dir=destination,
        allow_patterns=patterns,
    )
    if metadata_only:
        print(f"Staged metadata only for {model['repository']}@{model['revision']} in {destination}.")
        return
    verify(artifact, model)
    print(f"Verified {model['repository']}@{model['revision']} in {destination}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("asr", "llm"))
    parser.add_argument("destination", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--metadata-only", action="store_true", help="Fetch configuration and tokenizers without weights.")
    mode.add_argument("--from-file", type=Path, help="Verify and import an authorized download from disk.")
    args = parser.parse_args()
    if args.from_file:
        import_checkpoint(args.kind, args.from_file, args.destination)
    else:
        stage(args.kind, args.destination, metadata_only=args.metadata_only)
