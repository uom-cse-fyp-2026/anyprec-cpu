"""Run a single method and precision per fresh Linux worker process."""

from __future__ import annotations

import json
import os
import resource
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from transformers import PreTrainedModel

from .checkpoint import Checkpoint, projection_layers, sha256
from .infer import configure
from .measure import save
from .native import kernel, set_precision
from .validation import FIRST, load_fp32


def resident_bytes() -> int:
    return int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")


@torch.inference_mode()
def generate(model: PreTrainedModel, prompt: torch.Tensor, steps: int) -> dict:
    start = perf_counter()
    out = model(prompt, use_cache=True, logits_to_keep=1)
    prefilled = perf_counter()
    token = out.logits[:, -1].argmax(-1, keepdim=True)
    first = perf_counter()
    generated = [token]
    times = []
    for _ in range(steps):
        before = perf_counter()
        out = model(
            token, past_key_values=out.past_key_values, use_cache=True, logits_to_keep=1
        )
        token = out.logits[:, -1].argmax(-1, keepdim=True)
        times.append((perf_counter() - before) * 1000)
        generated.append(token)
    return {
        "prefill_s": prefilled - start,
        "ttft_ms": (first - start) * 1000,
        "decode_ms": times,
        "generated_ids": torch.cat(generated, dim=1)[0].tolist(),
    }


@torch.inference_mode()
def operator_times(model: PreTrainedModel, tokens: int, repeats: int) -> dict:
    layer = projection_layers(model)[FIRST]
    times = {}
    for count in (1, tokens):
        x = torch.randn(count, layer.in_features, generator=torch.Generator().manual_seed(42))
        layer(x)
        observations = []
        for _ in range(repeats):
            start = perf_counter()
            layer(x)
            observations.append((perf_counter() - start) * 1000)
        times[f"{count}_tokens_ms"] = observations
    return times


def switching(model: PreTrainedModel, bits: int, repeats: int) -> dict:
    other = 8 if bits != 8 else 3
    timings = []
    for _ in range(repeats):
        start = perf_counter()
        set_precision(model, other)
        middle = perf_counter()
        set_precision(model, bits)
        end = perf_counter()
        timings.append([(middle - start) * 1000, (end - middle) * 1000])
    return {"via_bits": other, "out_and_back_ms": timings}


def measure(spec: dict, backend: str, bits: int) -> dict:
    threads = configure()
    prompt = torch.tensor([spec["prompt_ids"]], dtype=torch.long)
    repeats, steps = spec["repeats"], spec["decode_steps"]
    directory = Path(spec["parent"])
    if sha256(directory / "parent.json") != spec["manifest_sha256"]:
        raise ValueError("Parent changed after verification")
    start = perf_counter()
    if backend in {"scalar", "sequential"}:
        kernel()
    initialized = perf_counter()
    if backend == "fp32":
        model = load_fp32(Path(spec["fp32"]))
    else:
        # The coordinator has verified all files before starting the workers.
        model = Checkpoint.open(directory, verify=False).load_model(bits, backend=backend)
    loaded = perf_counter()
    after_load = resident_bytes()
    generate(model, prompt, min(8, steps))
    trials = [generate(model, prompt, steps) for _ in range(repeats)]
    after_trials = resident_bytes()
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    decode = np.array([t for trial in trials for t in trial["decode_ms"]])
    tokens = prompt.numel()
    return {
        "backend": backend,
        "bits": bits,
        "threads": threads,
        "kernel_init_s": initialized - start,
        "load_s": loaded - initialized,
        "rss_loaded_bytes": after_load,
        "rss_after_trials_bytes": after_trials,
        "peak_rss_bytes": peak,
        "prefill_tokens_s": repeats * tokens / sum(row["prefill_s"] for row in trials),
        "decode_tokens_s": float(1000 / decode.mean()),
        "ttft_ms_p50": float(np.median([t["ttft_ms"] for t in trials])),
        "decode_ms_p50": float(np.median(decode)),
        "decode_ms_p95": float(np.percentile(decode, 95)),
        "operator": {FIRST: operator_times(model, tokens, repeats)},
        "switch": switching(model, bits, repeats) if backend == "scalar" else None,
        "trials": trials,
    }


def main() -> None:
    output = Path(sys.argv[1])
    spec = json.loads((output.parent / "native.json").read_text())
    result = measure(spec, sys.argv[2], int(sys.argv[3]))
    save(output, result)
    print(json.dumps({k: v for k, v in result.items() if k != "trials"}), flush=True)


if __name__ == "__main__":
    main()
