"""CPU weight representations used for the dense accuracy experiment."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from types import ModuleType

import numpy as np


@dataclass
class SymmetricWeights:
    payload: np.ndarray
    scales: np.ndarray
    width: int
    bits: int
    group: int

    def dense(self) -> np.ndarray:
        bits = np.unpackbits(self.payload, axis=1, bitorder="little")
        fields = bits[:, : self.width * self.bits].reshape(-1, self.width, self.bits)
        shifts = np.arange(self.bits, dtype=np.uint8)
        unsigned = np.bitwise_or.reduce(fields << shifts, axis=-1).astype(np.int16)
        sign = 1 << (self.bits - 1)
        signed = (unsigned ^ sign) - sign
        return signed * self.scales[:, np.arange(self.width) // self.group]


def symmetric(w: np.ndarray, bits: int, group: int) -> SymmetricWeights:
    """Prototype 00's FP32 scales and half-away rounding, extended to W3–W8."""
    rows, width = w.shape
    if not 3 <= bits <= 8 or group <= 0:
        raise ValueError("Expected 3–8 bits and a positive group size")
    padding = -width % group
    padded = np.pad(w, ((0, 0), (0, padding))) if padding else w
    blocks = padded.reshape(rows, -1, group)
    limit = (1 << (bits - 1)) - 1
    maxima = np.abs(blocks).max(axis=2)
    scales = (maxima.astype(np.float64) / limit).astype(np.float32)
    scales = np.maximum(scales, np.nextafter(np.float32(0), np.float32(1)))
    scales[maxima == 0] = 1
    norm = blocks.astype(np.float64) / scales[:, :, None]
    magnitude = np.abs(norm)
    integer = np.floor(magnitude)
    integer += magnitude - integer >= 0.5
    q = np.copysign(integer, norm).clip(-limit, limit).astype(np.int8)
    codes = q.reshape(rows, -1)[:, :width].view(np.uint8)
    fields = (codes[:, :, None] >> np.arange(bits, dtype=np.uint8)) & 1
    payload = np.packbits(fields.reshape(rows, -1), axis=1, bitorder="little")
    return SymmetricWeights(payload, scales, width, bits, group)


@dataclass
class Parent:
    labels: np.ndarray
    tables: tuple[np.ndarray, ...]

    def dense(self, bits: int) -> np.ndarray:
        indices = self.labels >> (8 - bits)
        return np.take_along_axis(self.tables[bits - 3], indices, axis=1).astype(np.float32)

    def prefix_bytes(self, bits: int) -> int:
        rows, width = self.labels.shape
        return rows * ((width + 7) // 8) * bits + self.tables[bits - 3].nbytes

    @property
    def nbytes(self) -> int:
        return self.labels.nbytes + sum(table.nbytes for table in self.tables)


def upstream_module(name: str) -> ModuleType:
    # Import the pinned standalone numerical module, bypassing the CUDA-facing
    # package initializer. Its normal import name also works with Numba's cache.
    directory = Path(__file__).resolve().parents[1] / "third_party/any-precision-llm"
    directory = directory / "any_precision/quantization"
    source = directory / f"{name}.py"
    if not source.is_file():
        raise FileNotFoundError("Initialize the upstream submodule with just build")
    sys.path.insert(0, str(directory))
    try:
        kernel = import_module(name)
    finally:
        sys.path.pop(0)
    if Path(kernel.__file__).resolve() != source:
        raise RuntimeError(f"Unexpected upstream module location for {name}")
    return kernel


def nested(w: np.ndarray, sensitivity: np.ndarray, seed: int) -> Parent:
    kernel = upstream_module("quantize")
    luts, labels = kernel._seed_and_upscale_layer([sensitivity], [w], 3, 8, 1, seed)
    tables = tuple(table[:, 0, :].astype(np.float16) for table in luts[0])
    if not all(np.isfinite(table).all() for table in tables):
        raise ValueError("Upstream returned a nonfinite centroid")
    return Parent(labels[0][:, 0, :].astype(np.uint8), tables)
