from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import torch
from transformers import PreTrainedModel


def save(path: Path, data: object) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


@dataclass
class Prediction:
    nll: float
    best: torch.Tensor
    last_logp: torch.Tensor


@torch.inference_mode()
def quality(
    model: PreTrainedModel, windows: list[torch.Tensor], reference: list[Prediction] | None
) -> tuple[dict, list[Prediction]]:
    predictions = []
    observations = []
    for i, ids in enumerate(windows):
        logits = model(ids, use_cache=False).logits[0]
        nll = torch.nn.functional.cross_entropy(logits[:-1], ids[0, 1:]).item()
        best = logits[:-1].argmax(-1)
        last = logits[-1].log_softmax(-1)
        row = {"nll": nll}
        if reference is None:
            predictions.append(Prediction(nll, best, last))
        else:
            ref = reference[i]
            row["agreement"] = (ref.best == best).float().mean().item()
            row["last_kl"] = (ref.last_logp.exp() * (ref.last_logp - last)).sum().item()
            row["delta_nll"] = nll - ref.nll
        observations.append(row)
    ppl = math.exp(mean(row["nll"] for row in observations))
    scores = {"perplexity": ppl, "windows": observations}
    if reference is not None:
        scores.update(
            delta_perplexity=ppl - math.exp(mean(ref.nll for ref in reference)),
            agreement=mean(row["agreement"] for row in observations),
            last_token_kl=mean(row["last_kl"] for row in observations),
        )
    return scores, predictions


@torch.inference_mode()
def timing(model: PreTrainedModel, windows: list[torch.Tensor], repeats: int) -> dict:
    """Batch-one timings on identical prefixes and teacher-forced cached decode tokens."""
    decode = 8
    records = []
    for repeat in range(-1, repeats):
        prompts = windows[:1] if repeat == -1 else windows
        for ids in prompts:
            prefix = ids.shape[1] - decode
            t0 = perf_counter()
            past = model(ids[:, :prefix], use_cache=True, logits_to_keep=1).past_key_values
            t1 = perf_counter()
            for i in range(prefix, ids.shape[1]):
                past = model(
                    ids[:, i : i + 1], past_key_values=past, use_cache=True, logits_to_keep=1
                ).past_key_values
            t2 = perf_counter()
            if repeat >= 0:
                records.append(((t1 - t0) * 1000, (t2 - t1) * 1000 / decode))
            del past
    values = np.array(records)
    return {
        "prefill_tokens": windows[0].shape[1] - decode,
        "decode_tokens": decode,
        "prefill_ms_p50": float(np.median(values[:, 0])),
        "prefill_ms_p95": float(np.percentile(values[:, 0], 95)),
        "decode_ms_per_token_p50": float(np.median(values[:, 1])),
        "decode_ms_per_token_p95": float(np.percentile(values[:, 1], 95)),
        "observations_ms": records,
    }
