"""Seeded WikiText samples and the exact token IDs used in the pilot."""

from __future__ import annotations

import random
from pathlib import Path

import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from transformers import PreTrainedTokenizerBase

DATASET = "Salesforce/wikitext"
REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"


def samples(
    tokenizer: PreTrainedTokenizerBase,
    cache: Path,
    seed: int,
    length: int,
    calibration: int,
    evaluation: int,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    rng = random.Random(seed)

    def column(filename: str):
        path = hf_hub_download(
            DATASET,
            f"wikitext-103-raw-v1/{filename}.parquet",
            repo_type="dataset",
            revision=REVISION,
            cache_dir=cache,
        )
        return pq.read_table(path, columns=["text"]).column("text")

    def encode(text: str) -> list[int]:
        return tokenizer.encode(text, add_special_tokens=False, verbose=False)

    train = column("train-00000-of-00002")
    selected = []
    # Bound memory while drawing distinct paragraphs across the training shard.
    visited: set[int] = set()
    while len(selected) < calibration and len(visited) < len(train):
        index = rng.randrange(len(train))
        if index in visited:
            continue
        visited.add(index)
        tokens = encode(train[index].as_py())
        if len(tokens) >= length:
            start = rng.randrange(len(tokens) - length + 1)
            selected.append(torch.tensor(tokens[start : start + length]).unsqueeze(0))
    if len(selected) != calibration:
        raise ValueError("Insufficient training paragraphs for the requested calibration")
    del train
    test = encode("\n\n".join(column("test-00000-of-00001").to_pylist()))
    blocks = len(test) // length
    if evaluation > blocks:
        raise ValueError(f"Requested {evaluation} windows, but test contains {blocks}")
    indices = sorted(rng.sample(range(blocks), evaluation)) if evaluation else range(blocks)
    held_out = [torch.tensor(test[i * length : (i + 1) * length]).unsqueeze(0) for i in indices]
    return selected, held_out
