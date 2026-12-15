"""VM checks against the v1 dense oracle on the original held-out token IDs."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, PreTrainedModel

from .checkpoint import PRECISIONS, Checkpoint, sha256
from .config import load
from .model import snapshot

FIRST = "0.self_attn.k_proj"


def read_samples(parent: Checkpoint) -> list[torch.Tensor]:
    provenance = json.loads((parent.directory / "parent.json").read_text())["provenance"]
    source = Path(os.environ.get("ANYPREC_SAMPLES") or parent.directory.parent / "samples.json")
    if not source.is_file():
        raise FileNotFoundError("Set ANYPREC_SAMPLES to this pilot's original samples.json")
    if sha256(source) != provenance.get("samples_sha256"):
        raise ValueError("samples.json differs from the parent provenance")
    rows = json.loads(source.read_text())["test"]
    if not rows or any(len(row) < 2 or any(type(t) is not int for t in row) for row in rows):
        raise ValueError("Expected nonempty held-out token windows")
    return [torch.tensor([row], dtype=torch.long) for row in rows]


def local_fp32(parent: Checkpoint) -> Path | None:
    cfg = load()
    provenance = json.loads((parent.directory / "parent.json").read_text())["provenance"]
    identity = provenance.get("base_model"), provenance.get("revision")
    if identity != (cfg.repo_id, cfg.revision):
        return None
    try:
        return snapshot(cfg)
    except FileNotFoundError:
        return None


def load_fp32(path: Path) -> PreTrainedModel:
    return AutoModelForCausalLM.from_pretrained(
        path,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        dtype=torch.float32,
        attn_implementation="eager",
    ).eval()


@torch.inference_mode()
def check_projection(parent: Checkpoint) -> list[dict]:
    """Exercise the actual first projection before constructing a full native model."""
    matrix = parent.matrices[FIRST]
    generator = torch.Generator().manual_seed(42)
    x = torch.randn(17, matrix.width, generator=generator)
    results = []
    for bits in PRECISIONS:
        dense = torch.from_numpy(matrix.dense(bits))
        for sequential in (False, True):
            op = matrix.linear(bits, sequential=sequential)
            for inputs in (x[:1], x):
                reference = inputs @ dense.T
                actual = op(inputs)
                error = torch.linalg.vector_norm(actual - reference)
                relative = float(error / torch.linalg.vector_norm(reference).clamp_min(1e-12))
                if not relative <= 2e-5:
                    raise ValueError(f"{FIRST} W{bits} relative L2 {relative} exceeds 2e-5")
                results.append(
                    {
                        "bits": bits,
                        "sequential": sequential,
                        "tokens": len(inputs),
                        "relative_l2": relative,
                    }
                )
    return results


def compare(logits: torch.Tensor, ref: torch.Tensor) -> dict:
    diff = logits - ref
    return {
        "squared_error": float(torch.linalg.vector_norm(diff, dtype=torch.float64)) ** 2,
        "reference_energy": float(torch.linalg.vector_norm(ref, dtype=torch.float64)) ** 2,
        "max_abs": float(diff.abs().max()),
        "matches": int((logits[:, :-1].argmax(-1) == ref[:, :-1].argmax(-1)).sum()),
    }


def summarize(rows: list[dict], targets: int) -> dict:
    return {
        "relative_l2": math.sqrt(
            sum(x["squared_error"] for x in rows)
            / max(1e-24, sum(x["reference_energy"] for x in rows))
        ),
        "max_abs": max(x["max_abs"] for x in rows),
        "agreement": sum(x["matches"] for x in rows) / targets,
    }


@torch.inference_mode()
def evaluate(
    parent: Checkpoint,
    bits: int,
    windows: list[torch.Tensor],
    fp32: PreTrainedModel | None,
) -> dict:
    models = {
        "dense": parent.load_model(bits),
        "scalar": parent.load_model(bits, backend="scalar"),
        "sequential": parent.load_model(bits, backend="sequential"),
    }
    if fp32 is not None:
        models["fp32"] = fp32
    targets = sum(ids.numel() - 1 for ids in windows)
    losses = {name: 0.0 for name in models}
    paired = []
    control = []
    baseline = {name: [] for name in models if name != "fp32"}
    for ids in windows:
        logits = {name: model(ids, use_cache=False).logits for name, model in models.items()}
        for name, scores in logits.items():
            losses[name] += float(
                torch.nn.functional.cross_entropy(scores[0, :-1], ids[0, 1:], reduction="sum")
            )
        paired.append(compare(logits["scalar"], logits["dense"]))
        control.append(compare(logits["sequential"], logits["dense"]))
        if fp32 is not None:
            for name, observations in baseline.items():
                observations.append(compare(logits[name], logits["fp32"]))
        del logits, scores
    ppl = {key: math.exp(loss / targets) for key, loss in losses.items()}
    errors = summarize(paired, targets)
    layout = summarize(control, targets)
    delta = {k: abs(ppl[k] / ppl["dense"] - 1) for k in ("scalar", "sequential")}
    comparisons = {
        f"{name}_vs_fp32": summarize(rows, targets) if rows else None
        for name, rows in baseline.items()
    }
    passed = all(row["relative_l2"] <= 5e-4 for row in (errors, layout))
    return {
        "bits": bits,
        "windows": len(windows),
        "targets": targets,
        "perplexity": ppl,
        "scalar_vs_dense": errors,
        "sequential_vs_dense": layout,
        **comparisons,
        "relative_ppl_error": delta,
        "passed": passed and all(d <= 1e-3 for d in delta.values()),
    }
