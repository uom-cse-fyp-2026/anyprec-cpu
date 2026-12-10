"""Persistent CPU parent using the pinned SNU-ARC packed tensor layout."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.numpy import save_file as save_arrays
from safetensors.torch import save_file as save_tensors
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from .config import ROOT
from .quantizers import Parent, upstream_module

FORMAT = "anyprec-cpu/snu-w3-w8-v1"
PRECISIONS = range(3, 9)
PROJECTIONS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)


def projection_layers(model: PreTrainedModel) -> dict[str, torch.nn.Linear]:
    if model.config.model_type != "qwen3":
        raise ValueError("This checkpoint format targets dense Qwen3 decoder projections")
    return {
        f"{i}.{name}": block.get_submodule(name)
        for i, block in enumerate(model.model.layers)
        for name in PROJECTIONS
    }


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_bits(bits: int) -> None:
    if bits not in PRECISIONS:
        raise ValueError("Choose a precision from 3 through 8")


def unpack_prefix(words: np.ndarray) -> np.ndarray:
    """Undo upstream's warp permutation, then rebuild indices from leading planes."""
    bits, rows, word_count = words.shape
    check_bits(bits)
    if words.dtype != np.int32 or sys.byteorder != "little":
        raise ValueError("Expected little-endian signed int32 packed words")
    packed = np.ascontiguousarray(words).view(np.uint8).reshape(bits, rows, word_count * 4)
    # For each warp (or its tail), adjacent logical bytes were striped over
    # threads and the four bytes per thread were reversed by the upstream packer.
    offsets = np.arange(word_count * 4)
    for start in range(0, len(offsets), 128):
        group = offsets[start : start + 128].copy()
        offsets[start : start + len(group)] = group.reshape(-1, 4)[:, ::-1].T.ravel()
    indices = np.zeros((rows, word_count * 32), dtype=np.uint8)
    for plane in packed:
        indices <<= 1
        indices |= np.unpackbits(plane[:, offsets], axis=1, bitorder="big")
    return indices


@dataclass(frozen=True)
class PackedMatrix:
    path: Path
    rows: int
    width: int

    def dense(self, bits: int) -> np.ndarray:
        check_bits(bits)
        with safe_open(str(self.path), framework="np") as f:
            packed = f.get_slice("qweight")
            if packed.get_shape() != [8, self.rows, self.width // 32]:
                raise ValueError(f"Invalid qweight shape in {self.path}")
            indices = unpack_prefix(packed[:bits])
            table = f.get_tensor(f"lut{bits}")
            if table.dtype != np.float16 or table.shape != (self.rows, 2**bits):
                raise ValueError(f"Invalid W{bits} table in {self.path}")
            return np.take_along_axis(table, indices, axis=1).astype(np.float32)

    def prefix_bytes(self, bits: int) -> int:
        check_bits(bits)
        return self.rows * (self.width // 8 * bits + 2 * 2**bits)

    @property
    def nbytes(self) -> int:
        return self.rows * (self.width + sum(2 * 2**bits for bits in PRECISIONS))


def write_matrix(path: Path, parent: Parent) -> PackedMatrix:
    labels = parent.labels
    rows, width = labels.shape
    if sys.byteorder != "little" or labels.dtype != np.uint8:
        raise ValueError("Packing requires uint8 labels on a little-endian CPU")
    if min(rows, width) < 1 or width % 32:
        raise ValueError("Expected a nonempty matrix with K divisible by 32")
    if len(parent.tables) != len(PRECISIONS):
        raise ValueError("Expected six per-precision centroid tables")
    planes = np.empty((8, rows, width // 8), dtype=np.uint8)
    for plane, shift in enumerate(range(7, -1, -1)):
        planes[plane] = np.packbits((labels >> shift) & 1, axis=1, bitorder="big")
    words = upstream_module("pack")._permute_bitmaps_int32(planes)
    tensors = {"qweight": np.ascontiguousarray(words)}
    for bits, table in zip(PRECISIONS, parent.tables, strict=True):
        if table.dtype != np.float16 or table.shape != (rows, 2**bits):
            raise ValueError(f"Invalid W{bits} centroid table")
        tensors[f"lut{bits}"] = np.ascontiguousarray(table)
    save_arrays(tensors, str(path))
    # Check the actual persisted indices and tables before committing the model.
    with safe_open(str(path), framework="np") as f:
        if not np.array_equal(unpack_prefix(f.get_tensor("qweight")), labels):
            raise ValueError(f"Parent label round-trip failed in {path}")
        for bits, table in zip(PRECISIONS, parent.tables, strict=True):
            if not np.array_equal(f.get_tensor(f"lut{bits}"), table):
                raise ValueError(f"W{bits} centroid round-trip failed in {path}")
    return PackedMatrix(path, rows, width)


@dataclass
class Checkpoint:
    directory: Path
    matrices: dict[str, PackedMatrix]
    aliases: dict[str, str]

    @classmethod
    def open(cls, directory: Path) -> Checkpoint:
        path = directory / "parent.json"
        if not path.is_file():
            raise ValueError(f"No completed parent checkpoint in {directory}")
        spec = json.loads(path.read_text())
        if spec["format"] != FORMAT:
            raise ValueError(f"Unsupported parent format in {path}")
        files = spec["files"]
        actual = {p.name for p in directory.iterdir() if p.name != "parent.json"}
        if actual != set(files):
            raise ValueError(f"Checkpoint file inventory mismatch in {directory}")
        for name, digest in files.items():
            member = directory / name
            if member.is_symlink() or not member.is_file() or sha256(member) != digest:
                raise ValueError(f"Invalid checkpoint member: {name}")
        matrices = {}
        for key, (rows, width) in spec["shapes"].items():
            filename = f"{key}.safetensors"
            if filename not in files or rows < 1 or width < 1 or width % 32:
                raise ValueError(f"Invalid projection entry: {key}")
            matrices[key] = PackedMatrix(directory / filename, rows, width)
        if not matrices or not {"config.json", "remaining.safetensors"} <= files.keys():
            raise ValueError("Missing parent model state")
        return cls(directory, matrices, spec["aliases"])

    @torch.no_grad()
    def load_model(self, bits: int) -> PreTrainedModel:
        """Build a dense CPU model at one precision using only the checkpoint."""
        check_bits(bits)
        if torch.version.cuda is not None or torch.version.hip is not None:
            raise RuntimeError("Parent inference requires the project's CPU-only PyTorch build")
        config = AutoConfig.from_pretrained(
            self.directory, local_files_only=True, trust_remote_code=False
        )
        model = AutoModelForCausalLM.from_config(
            config, dtype=torch.float32, attn_implementation="eager", trust_remote_code=False
        ).cpu()
        layers = projection_layers(model)
        if layers.keys() != self.matrices.keys():
            raise ValueError("Checkpoint projections differ from the model configuration")
        targets = {f"model.layers.{key}.weight" for key in layers}
        state = model.state_dict()
        with safe_open(str(self.directory / "remaining.safetensors"), framework="pt") as f:
            if set(state) - targets != set(f.keys()) | self.aliases.keys():
                raise ValueError("Checkpoint does not cover the complete model state")
            for name in state.keys() - targets:
                value = f.get_tensor(self.aliases.get(name, name))
                if state[name].shape != value.shape:
                    raise ValueError(f"Invalid tensor shape for {name}")
                state[name].copy_(value)
        for key, layer in layers.items():
            dense = self.matrices[key].dense(bits)
            if tuple(layer.weight.shape) != dense.shape:
                raise ValueError(f"Invalid weight shape for {key}")
            layer.weight.copy_(torch.from_numpy(dense))
        model.tie_weights()
        if (self.directory / "generation_config.json").exists():
            model.generation_config = GenerationConfig.from_pretrained(
                self.directory, local_files_only=True
            )
        return model.eval()


def finish_checkpoint(
    staging: Path,
    destination: Path,
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    source: Path,
    provenance: dict,
) -> Checkpoint:
    layers = projection_layers(model)
    shapes = {key: list(layer.weight.shape) for key, layer in layers.items()}
    for key in layers:
        if not (staging / f"{key}.safetensors").is_file():
            raise ValueError(f"Missing parent projection: {key}")
    targets = {f"model.layers.{key}.weight" for key in layers}
    remaining = {}
    aliases = {}
    seen = {}
    for name, tensor in model.state_dict(keep_vars=True).items():
        if name in targets:
            continue
        if id(tensor) in seen:
            aliases[name] = seen[id(tensor)]
        else:
            seen[id(tensor)] = name
            remaining[name] = tensor.detach().cpu().contiguous()
    save_tensors(remaining, str(staging / "remaining.safetensors"))
    tokenizer.save_pretrained(staging)
    model.config.save_pretrained(staging)
    if model.generation_config is not None:
        model.generation_config.save_pretrained(staging)
    if (source / "LICENSE").is_file():
        shutil.copyfile(source / "LICENSE", staging / "LICENSE")
    manifest = {
        "format": FORMAT,
        "precisions": list(PRECISIONS),
        "shapes": shapes,
        "aliases": aliases,
        "provenance": provenance,
        "files": {p.name: sha256(p) for p in staging.iterdir()},
    }
    (staging / "parent.json").write_text(json.dumps(manifest, indent=2) + "\n")
    checked = Checkpoint.open(staging)
    staging.rename(destination)
    matrices = {
        key: PackedMatrix(destination / matrix.path.name, matrix.rows, matrix.width)
        for key, matrix in checked.matrices.items()
    }
    return Checkpoint(destination, matrices, checked.aliases)


def main() -> None:
    parser = argparse.ArgumentParser(description="Reload a packed parent and predict one token")
    parser.add_argument("bits", type=int, choices=PRECISIONS)
    parser.add_argument("directory", nargs="?")
    parser.add_argument("--prompt", default="The capital of France is")
    args = parser.parse_args()
    if args.directory:
        path = Path(args.directory)
    else:
        latest = ROOT / ".anyprec-run/latest"
        if not latest.is_file():
            parser.error("Pass a checkpoint directory or run just pilot first")
        path = Path(latest.read_text().strip()) / "parent"
    model = Checkpoint.open(path).load_model(args.bits)
    tokenizer = AutoTokenizer.from_pretrained(
        path, local_files_only=True, trust_remote_code=False
    )
    inputs = tokenizer(args.prompt, return_tensors="pt")
    with torch.inference_mode():
        logits = model(**inputs).logits[0, -1]
        if not torch.isfinite(logits).all().item():
            raise RuntimeError("Nonfinite checkpoint logits")
        token = int(logits.argmax())
    result = {"parent": str(path), "bits": args.bits, "token": token}
    result["text"] = tokenizer.decode([token])
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
