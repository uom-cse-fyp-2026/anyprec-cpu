from __future__ import annotations

import hashlib
import logging
from pathlib import Path

from huggingface_hub import hf_hub_download, try_to_load_from_cache

from .config import Model

LOG = logging.getLogger(__name__)


def cached(model: Model, name: str) -> Path | None:
    hit = try_to_load_from_cache(
        model.repo_id, name, revision=model.revision, cache_dir=model.cache
    )
    if isinstance(hit, str):
        path = Path(hit)
        if path.is_file():
            return path
    return None


def missing_files(model: Model) -> list[str]:
    paths = {name: cached(model, name) for name in model.filenames}
    return [name for name, path in paths.items() if path is None or not path.stat().st_size]


def snapshot(model: Model) -> Path:
    """Check every required cache entry, including every configured weight shard."""
    missing = missing_files(model)
    if missing:
        raise FileNotFoundError(f"Run just download. Missing model files: {', '.join(missing)}")
    first = cached(model, "config.json")
    assert first is not None
    return first.parent


def valid(path: Path, expected_sha256: str | None) -> bool:
    if expected_sha256:
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        return actual == expected_sha256
    # The Linux Hub cache links small Git-tracked files to their Git blob IDs.
    blob = path.resolve()
    if path.is_symlink() and len(blob.name) == 40:
        content = blob.read_bytes()
        header = f"blob {len(content)}\0".encode()
        return hashlib.sha1(header + content, usedforsecurity=False).hexdigest() == blob.name
    return path.stat().st_size > 0


def download(model: Model) -> Path:
    for name in model.filenames:
        expected = model.weights.get(name)
        path = cached(model, name)
        if path is not None and valid(path, expected):
            continue
        LOG.info("fetch file=%s revision=%s", name, model.revision)
        path = Path(
            hf_hub_download(
                repo_id=model.repo_id,
                revision=model.revision,
                cache_dir=model.cache,
                filename=name,
                force_download=path is not None,
            )
        )
        if not valid(path, expected):
            raise ValueError(f"Invalid file {name}. Rerun just download to repair.")
    return snapshot(model)
