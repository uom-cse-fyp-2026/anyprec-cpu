from __future__ import annotations

import os
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub.utils import validate_repo_id

ROOT = Path(__file__).resolve().parents[1]


def location(variable: str, default: str) -> Path:
    value = Path(os.environ.get(variable) or default).expanduser()
    return (ROOT / value).resolve()


@dataclass(frozen=True)
class Model:
    repo_id: str
    revision: str
    files: tuple[str, ...]
    weights: dict[str, str]
    cache: Path
    artifacts: Path
    prompt: str
    seed: int

    @property
    def filenames(self) -> tuple[str, ...]:
        return (*self.files, *self.weights)


def load(path: Path | None = None) -> Model:
    path = path or location("ANYPREC_CONFIG", "config/model.toml")
    with path.open("rb") as stream:
        data = tomllib.load(stream)
    validate_repo_id(data["repo_id"])
    if not re.fullmatch(r"[0-9a-f]{40}", data["revision"]):
        raise ValueError("revision must be a full lowercase Hub commit SHA")
    files, weights = data["files"], data["weights"]
    if not isinstance(files, list) or "config.json" not in files:
        raise ValueError("files must include config.json")
    if not isinstance(weights, dict) or not weights:
        raise ValueError("weights must contain safetensors filenames and SHA-256 digests")
    for name in (*files, *weights):
        if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", name):
            raise ValueError(f"Expected a filename at the root of the snapshot: {name!r}")
    for name, digest in weights.items():
        if not name.endswith(".safetensors") or not re.fullmatch(r"[a-f0-9]{64}", digest):
            raise ValueError(f"Invalid safetensors weight or SHA-256 digest: {name}")
    if len(set(files) | weights.keys()) != len(files) + len(weights):
        raise ValueError("Duplicate filenames in model configuration")
    prompt = data["prompt"]
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be nonempty")
    seed = int(os.environ.get("ANYPREC_SEED", data["seed"]))
    if not 0 <= seed < 2**32:
        raise ValueError("seed must be in [0, 2**32)")
    return Model(
        repo_id=data["repo_id"],
        revision=data["revision"],
        files=tuple(files),
        weights=weights,
        cache=location("ANYPREC_MODEL_DIR", "models"),
        artifacts=location("ANYPREC_ARTIFACT_DIR", "artifacts"),
        prompt=prompt,
        seed=seed,
    )
