"""Record whether this laptop can stage the linked assessment models."""

import argparse
import json
from pathlib import Path
from shutil import disk_usage, which

from tools.stage_models import SPEC
from voice_assessment.benchmark import environment


def access(repository: str) -> dict:
    from huggingface_hub import HfApi
    from huggingface_hub.utils import HfHubHTTPError

    try:
        HfApi().auth_check(repository)
    except HfHubHTTPError as error:
        return {"result": "denied", "http_status": error.response.status_code}
    except OSError:
        return {"result": "unavailable"}
    return {"result": "allowed"}


def preflight(root: Path, check_access: bool) -> dict:
    root = root.resolve(strict=True)
    free = disk_usage(root).free
    spec = json.loads(SPEC.read_text(encoding="utf-8"))
    models = {}
    for kind, model in spec.items():
        directory = "mbaza" if kind == "asr" else "gemma-source"
        local = root / "models" / directory / model["artifact"]
        present = local.is_file() and local.stat().st_size == model["bytes"]
        models[kind] = {
            "repository": model["repository"],
            "revision": model["revision"],
            "required_weight_bytes": model["bytes"],
            "local_file_matches_size": present,
            "room_to_stage_weights": present or free >= model["bytes"],
            "hub_access": access(model["repository"]) if check_access else {"result": "unchecked"},
        }
    return {
        "environment": environment(), "work_directory": str(root), "disk_free_bytes": free,
        "executables": {name: which(name) for name in ("ffmpeg", "llama-server", "llama-quantize")},
        "models": models,
        "scope": "Storage check covers the source weights. Conversion needs additional space. A staged file must also pass the checksum check.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--check-access", action="store_true", help="Contact Hugging Face during setup.")
    args = parser.parse_args()
    print(json.dumps(preflight(args.root, args.check_access), indent=2))
