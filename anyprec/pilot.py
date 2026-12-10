"""Full-decoder, CPU weight-only experiment. Launch on the VM with just pilot."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numba
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, set_seed

from .__main__ import info
from .config import ROOT, load
from .corpus import DATASET, REVISION, samples
from .measure import quality, timing
from .model import snapshot
from .quantizers import Parent, nested, symmetric

ORDER = (4, 8, 3, 5, 6, 7)
PROJECTIONS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)


def save(path: Path, data: object) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def calibrate(
    model: PreTrainedModel, layers: dict[str, torch.nn.Linear], windows: list[torch.Tensor]
) -> float:
    start = perf_counter()
    hooks = []
    for layer in layers.values():
        layer.weight.requires_grad_(True)
        hooks.append(layer.weight.register_hook(torch.square))
    try:
        for i, ids in enumerate(windows, 1):
            model(ids, labels=ids, use_cache=False).loss.backward()
            print(f"Calibration window {i}/{len(windows)}", flush=True)
    finally:
        for hook in hooks:
            hook.remove()
        model.requires_grad_(False)
    return perf_counter() - start


@torch.inference_mode()
def projection_preview(
    weight: torch.Tensor,
    parent: Parent,
    activations: list[torch.Tensor],
    output: Path,
    parent_fit_s: float,
) -> None:
    original = weight.numpy()
    x = torch.cat(activations)
    ref = x @ weight.T
    norm = torch.linalg.vector_norm(ref.flatten(1), dim=1).clamp_min(1e-12)
    rows = []
    for bits in ORDER:
        for method in ("nested", "symmetric-row", "symmetric-g32"):
            if method == "nested":
                fit_s = parent_fit_s
                dense = parent.dense(bits)
            else:
                group = 32 if method == "symmetric-g32" else original.shape[1]
                start = perf_counter()
                packed = symmetric(original, bits, group)
                fit_s = perf_counter() - start
                dense = packed.dense()
            delta = x @ torch.from_numpy(dense).T - ref
            errors = torch.linalg.vector_norm(delta.flatten(1), dim=1) / norm
            rows.append(
                {
                    "bits": bits,
                    "method": method,
                    "projection_fit_s": fit_s,
                    "p50_relative_l2": float(np.median(errors.numpy())),
                    "p95_relative_l2": float(np.percentile(errors.numpy(), 95)),
                }
            )
        save(output / "projection.json", rows)
    print("Saved matched layer-0 k_proj results at all six widths", flush=True)


def run(output: Path) -> None:
    cfg = load()
    directory = snapshot(cfg)
    if torch.version.cuda is not None or torch.version.hip is not None:
        raise RuntimeError("The pilot requires CPU-only PyTorch")
    available = len(os.sched_getaffinity(0))
    threads = int(os.environ.get("ANYPREC_THREADS", min(8, available)))
    if not 1 <= threads <= min(available, numba.config.NUMBA_NUM_THREADS):
        raise ValueError("ANYPREC_THREADS exceeds the available Torch/Numba CPU budget")
    torch.set_num_threads(threads)
    numba.set_num_threads(threads)
    set_seed(cfg.seed)
    length = int(os.environ.get("ANYPREC_WINDOW", 128))
    n_cal = int(os.environ.get("ANYPREC_CAL_WINDOWS", 16))
    n_eval = int(os.environ.get("ANYPREC_EVAL_WINDOWS", 32))
    if length < 16 or n_cal < 1 or n_eval < 0:
        raise ValueError("Require window length >= 16, calibration >= 1 and evaluation >= 0")
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    train, test = samples(tokenizer, cfg.cache, cfg.seed, length, n_cal, n_eval)
    save(
        output / "samples.json",
        {"calibration": [x.tolist()[0] for x in train], "test": [x.tolist()[0] for x in test]},
    )
    start = perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        directory,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        dtype=torch.float32,
        attn_implementation="eager",
    ).eval()
    load_s = perf_counter() - start
    model.requires_grad_(False)
    if model.config.model_type != "qwen3":
        raise ValueError("This experiment's projection map requires dense Qwen3")
    layers = {
        f"{i}.{name}": block.get_submodule(name)
        for i, block in enumerate(model.model.layers)
        for name in PROJECTIONS
    }
    original = {key: layer.weight for key, layer in layers.items()}
    meta = {
        **info(cfg),
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "uv_lock_sha256": hashlib.sha256((ROOT / "uv.lock").read_bytes()).hexdigest(),
        "pilot_packages": {
            p: version(p) for p in ("flash1dkmeans", "numba", "numpy", "pyarrow")
        },
        "dataset": DATASET,
        "dataset_revision": REVISION,
        "window_length": length,
        "calibration_windows": len(train),
        "test_windows": len(test),
        "target_matrices": len(layers),
        "model_load_s": load_s,
    }
    save(output / "manifest.json", meta)
    captured = []
    first = "0.self_attn.k_proj"

    def capture(module: torch.nn.Module, args: tuple[torch.Tensor, ...]) -> None:
        if len(captured) < 32:
            captured.append(args[0].detach().clone())

    hook = layers[first].register_forward_pre_hook(capture)
    try:
        base, reference = quality(model, test, None)
    finally:
        hook.remove()
    bench = test[:4]
    base["dense_cpu_timing"] = timing(model, bench, repeats=2)
    save(output / "fp32.json", base)
    print(f"FP32 perplexity {base['perplexity']:.3f}. Starting sensitivity.", flush=True)
    costs = {"calibration_s": calibrate(model, layers, train)}
    save(output / "parent-cost.json", costs)
    # Exclude cold Numba compilation from the parent generation measurement.
    warm = np.linspace(-1, 1, 512, dtype=np.float32).reshape(1, -1)
    start = perf_counter()
    nested(warm, np.ones_like(warm), cfg.seed)
    costs["jit_warmup_s"] = perf_counter() - start
    parents: dict[str, Parent] = {}
    parent_s = 0.0
    for key in (first, *(k for k in layers if k != first)):
        weight = original[key]
        if weight.grad is None or not torch.isfinite(weight.grad).all().item():
            raise RuntimeError(f"Missing or nonfinite calibration gradient for {key}")
        start = perf_counter()
        parents[key] = nested(weight.numpy(), weight.grad.numpy(), cfg.seed)
        fit_s = perf_counter() - start
        parent_s += fit_s
        weight.grad = None
        if key == first:
            projection_preview(weight, parents[key], captured, output, fit_s)
            captured.clear()
        if len(parents) % len(PROJECTIONS) == 0:
            print(f"Parent matrices {len(parents)}/{len(layers)}", flush=True)
    costs["seed_and_five_upscales_s"] = parent_s
    costs["resident_parent_bytes"] = sum(p.nbytes for p in parents.values())
    save(output / "parent-cost.json", costs)

    summary = []
    for bits in ORDER:
        for method in ("nested", "symmetric-row", "symmetric-g32"):
            quant_s = 0.0
            restore_s = 0.0
            size = 0
            for key, layer in layers.items():
                w = original[key].numpy()
                if method == "nested":
                    rep = parents[key]
                    size += rep.prefix_bytes(bits)
                    start = perf_counter()
                    dense = rep.dense(bits)
                else:
                    group = 32 if method == "symmetric-g32" else w.shape[1]
                    start = perf_counter()
                    packed = symmetric(w, bits, group)
                    quant_s += perf_counter() - start
                    size += packed.payload.nbytes + packed.scales.nbytes
                    start = perf_counter()
                    dense = packed.dense()
                values = torch.from_numpy(np.ascontiguousarray(dense, dtype=np.float32))
                layer.weight = torch.nn.Parameter(values, requires_grad=False)
                restore_s += perf_counter() - start
            scores, _ = quality(model, test, reference)
            times = timing(model, bench, repeats=2)
            row = {
                "bits": bits,
                "method": method,
                "perplexity": scores["perplexity"],
                "delta_perplexity": scores["delta_perplexity"],
                "agreement": scores["agreement"],
                "last_token_kl": scores["last_token_kl"],
                "weight_payload_bytes_at_width": size,
                "independent_quant_s": None if method == "nested" else quant_s,
                "shared_parent_total_s": (
                    costs["calibration_s"] + parent_s if method == "nested" else None
                ),
                "reconstruct_s": restore_s,
                "prefill_ms_p50": times["prefill_ms_p50"],
                "decode_ms_per_token_p50": times["decode_ms_per_token_p50"],
            }
            save(output / f"{method}-w{bits}.json", {**row, "quality": scores, "timing": times})
            summary.append(row)
            save(output / "summary.json", summary)
            print(json.dumps(row), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.output)


if __name__ == "__main__":
    main()
