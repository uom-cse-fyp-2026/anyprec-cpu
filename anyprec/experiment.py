"""Coordinate native verification, quality comparisons and isolated timing workers."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from time import perf_counter

from transformers import AutoTokenizer

from .__main__ import info
from .checkpoint import PRECISIONS, find_parent, sha256
from .config import ROOT, load
from .infer import configure
from .measure import save
from .model import valid
from .native import kernel
from .validation import check_projection, evaluate, load_fp32, local_fp32, read_samples


def counters() -> list[str]:
    perf = shutil.which("perf")
    if not perf or os.environ.get("ANYPREC_PERF") == "0":
        return []
    default = "cycles,instructions,cache-references,cache-misses"
    events = os.environ.get("ANYPREC_EVENTS", default)
    command = [perf, "stat", "-x", ",", "-e", events]
    probe = subprocess.run([*command, "--", "true"], capture_output=True, text=True)
    if probe.returncode:
        print(f"Hardware counters unavailable: {probe.stderr.strip()}")
        return []
    return command


def run_benchmarks(output: Path, spec: dict) -> None:
    methods = [("fp32", 32)] if spec["fp32"] else []
    for bits in spec["widths"]:
        methods.extend((name, bits) for name in ("dense", "scalar", "sequential"))
    for backend, bits in methods:
        stem = f"{backend}-w{bits}"
        print(f"Starting {stem}", flush=True)
        command = [
            sys.executable,
            "-m",
            "anyprec.benchmark",
            str(output / f"{stem}.json"),
            backend,
            str(bits),
        ]
        if spec["perf"]:
            command = [*spec["perf"], "-o", str(output / f"{stem}.perf.csv"), "--", *command]
        subprocess.run(command, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("projection", "native-evaluate", "benchmark"))
    parser.add_argument("directory", nargs="?")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    threads = configure()
    start = perf_counter()
    explicit = args.directory or os.environ.get("ANYPREC_PARENT")
    try:
        parent = find_parent(explicit)
    except FileNotFoundError:
        if args.task == "projection" and not explicit:
            print("No saved parent. Skipping real projection check.")
            return
        raise
    verified = perf_counter() - start
    kernel()
    projections = check_projection(parent)
    print(f"Passed W3-W8 projection checks on {parent.directory}", flush=True)
    if args.task == "projection":
        return
    output = args.output
    if output is None:
        parser.error("Expected a run directory via --output")
    save(output / "projection.json", projections)
    cfg = load()
    base = local_fp32(parent)
    start = perf_counter()
    if base and any(not valid(base / name, digest) for name, digest in cfg.weights.items()):
        print("Local FP32 source failed SHA-256 verification. Skipping this baseline.")
        base = None
    base_verify_s = perf_counter() - start
    if not base:
        print("No verified original snapshot. Running standalone parent comparisons.")
    widths = [int(b) for b in os.environ.get("ANYPREC_BITS", "3,4,5,6,7,8").split(",")]
    if len(set(widths)) != len(widths) or not set(widths) <= set(PRECISIONS):
        parser.error("ANYPREC_BITS must contain distinct widths from 3 through 8")
    samples = parent.directory.parent / "samples.json"
    windows = []
    if args.task == "native-evaluate" or samples.exists() or os.environ.get("ANYPREC_SAMPLES"):
        windows = read_samples(parent)
    manifest = parent.directory / "parent.json"
    spec = {
        **info(cfg),
        "task": args.task,
        "parent": str(parent.directory),
        "manifest_sha256": sha256(manifest),
        "provenance": json.loads(manifest.read_text())["provenance"],
        "parent_verify_s": verified,
        "fp32": str(base) if base else None,
        "fp32_verify_s": base_verify_s if base else None,
        "threads": threads,
        "widths": widths,
        "uv_lock_sha256": sha256(ROOT / "uv.lock"),
        "native_sha256": sha256(ROOT / "build/libanyprec_cpu.so"),
        "source_sha256": {
            str(path.relative_to(ROOT)): sha256(path)
            for path in sorted((ROOT / "anyprec").glob("*.py"))
        },
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    }
    if args.task == "native-evaluate":
        save(output / "native.json", spec)
        original = load_fp32(base) if base else None
        for bits in widths:
            print(f"Checking W{bits} on {len(windows)} windows", flush=True)
            row = evaluate(parent, bits, windows, original)
            save(output / f"quality-w{bits}.json", row)
            print(json.dumps(row), flush=True)
            if not row["passed"]:
                raise ValueError(f"W{bits} exceeded the dense-reference tolerance")
        return
    if windows:
        prompt = windows[0][0].tolist()
    else:
        tokenizer = AutoTokenizer.from_pretrained(
            parent.directory, local_files_only=True, trust_remote_code=False
        )
        prompt = tokenizer.encode(cfg.prompt)
    spec.update(
        prompt_ids=prompt,
        repeats=int(os.environ.get("ANYPREC_REPEATS", 3)),
        decode_steps=int(os.environ.get("ANYPREC_DECODE", 128)),
        perf=counters(),
    )
    if not prompt or spec["repeats"] < 1 or spec["decode_steps"] < 1:
        parser.error("Expected a prompt, positive repeat count and positive decode length")
    save(output / "native.json", spec)
    run_benchmarks(output, spec)


if __name__ == "__main__":
    main()
