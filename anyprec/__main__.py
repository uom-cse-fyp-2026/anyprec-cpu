from __future__ import annotations

import argparse
import json
import logging
import platform
import sys
from importlib.metadata import version
from pathlib import Path

from .config import Model, load
from .model import download, missing_files, snapshot


def cpu_features(cpuinfo: Path = Path("/proc/cpuinfo")) -> list[str]:
    """Report the intersection when the VM exposes heterogeneous virtual CPUs."""
    if not cpuinfo.is_file():
        return []
    groups = []
    for line in cpuinfo.read_text().splitlines():
        key, _, value = line.partition(":")
        if key.strip().lower() in {"flags", "features"}:
            groups.append(set(value.split()))
    return sorted(set.intersection(*groups)) if groups else []


def info(model: Model) -> dict[str, object]:
    import torch

    packages = ("torch", "transformers", "huggingface-hub", "safetensors", "pytest", "ruff")
    missing = missing_files(model)
    return {
        "system": platform.platform(),
        "architecture": platform.machine(),
        "cpu_features": cpu_features(),
        "torch_cpu_capability": torch.backends.cpu.get_cpu_capability(),
        "torch_threads": torch.get_num_threads(),
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "packages": {name: version(name) for name in packages},
        "cpu_only_build": torch.version.cuda is None and torch.version.hip is None,
        "model": model.repo_id,
        "revision": model.revision,
        "model_cache": str(model.cache),
        "artifact_dir": str(model.artifacts),
        "all_model_files_present": not missing,
        "missing_files": missing,
        "seed": model.seed,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="NeuroMinds CPU model workflow")
    parser.add_argument("command", choices=("download", "info", "smoke"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    try:
        model = load()
        result: dict[str, object]
        if args.command == "download":
            result = {
                "model": model.repo_id,
                "revision": model.revision,
                "path": str(download(model)),
            }
        elif args.command == "info":
            result = info(model)
        else:
            from .smoke import run

            result = {"model": model.repo_id, "revision": model.revision, "seed": model.seed}
            result.update(run(snapshot(model), model.prompt, model.seed))
        print(json.dumps(result, indent=2))
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        logging.getLogger(__name__).error("command=%s error=%s", args.command, error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
