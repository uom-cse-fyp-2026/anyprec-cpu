"""Inference-only v1 projections. The native call borrows CPU storage synchronously."""

from __future__ import annotations

import ctypes
import sys
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from .config import ROOT


@cache
def kernel() -> ctypes.CDLL:
    path = ROOT / "build/libanyprec_cpu.so"
    if not path.is_file():
        raise RuntimeError("Missing CPU library. Run just native on the Linux host.")
    library = ctypes.CDLL(str(path))
    fn = library.anyprec_linear
    fn.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_size_t] * 3 + [ctypes.c_int] * 3
    fn.restype = ctypes.c_int
    return library


def check_bits(bits: int) -> None:
    if type(bits) is not int or not 3 <= bits <= 8:
        raise ValueError("Choose an integer precision from 3 through 8")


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
class Selection:
    bits: int
    codes: torch.Tensor
    lut: torch.Tensor


def sequential_codes(words: torch.Tensor) -> torch.Tensor:
    """Experimental fixed-width control. Only integer indices are rearranged."""
    bits, rows, nwords = words.shape
    data = np.empty((rows, nwords * 4 * bits), dtype=np.uint8)
    shifts = np.arange(bits, dtype=np.uint8)
    for i in range(0, rows, 32):
        ids = unpack_prefix(words[:, i : i + 32].numpy())
        fields = ((ids[..., None] >> shifts) & 1).reshape(len(ids), -1)
        data[i : i + len(ids)] = np.packbits(fields, axis=1, bitorder="little")
    return torch.from_numpy(data)


class AnyPrecisionLinear(torch.nn.Module):
    """A v1 mapping with a replaceable view, or a fixed-width sequential control."""

    def __init__(
        self, path: Path, rows: int, width: int, bits: int, *, sequential: bool = False
    ) -> None:
        super().__init__()
        if sys.byteorder != "little" or rows < 1 or width < 1 or width % 32:
            raise ValueError("Expected little-endian v1 geometry and width divisible by 32")
        self.in_features = width
        self.out_features = rows
        self.sequential = sequential
        self.register_parameter("bias", None)
        # Slice handles own the safetensors mapping. Creating a handle reads metadata only.
        with safe_open(str(path), framework="pt", device="cpu") as f:
            self._words = f.get_slice("qweight")
            if self._words.get_shape() != [8, rows, width // 32]:
                raise ValueError(f"Invalid qweight shape in {path}")
            self._tables = {b: f.get_slice(f"lut{b}") for b in range(3, 9)}
        self._active = self.select(bits)
        if sequential:
            self._words = None
            self._tables.clear()

    @property
    def bits(self) -> int:
        return self._active.bits

    def select(self, bits: int) -> Selection:
        check_bits(bits)
        if self._words is None:
            raise ValueError("The sequential benchmark control has fixed precision")
        words = self._words[:bits]
        lut = self._tables[bits][:]
        if words.dtype != torch.int32 or not words.is_contiguous():
            raise ValueError("Expected contiguous INT32 qweight")
        if (
            lut.dtype != torch.float16
            or lut.shape != (self.out_features, 1 << bits)
            or not lut.is_contiguous()
        ):
            raise ValueError(f"Invalid FP16 W{bits} centroid table")
        codes = sequential_codes(words) if self.sequential else words
        return Selection(bits, codes, lut)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            x.device.type != "cpu"
            or x.dtype != torch.float32
            or x.layout != torch.strided
            or not x.ndim
            or x.shape[-1] != self.in_features
        ):
            raise ValueError("Expected strided CPU FP32 inputs ending in in_features")
        if torch.is_grad_enabled() and x.requires_grad:
            raise RuntimeError("AnyPrecisionLinear is inference-only")
        x = x.resolve_neg().contiguous()
        y = x.new_empty((*x.shape[:-1], self.out_features))
        if x.numel() == 0:
            return y
        # Hold the complete selection alive across the GIL-releasing ctypes call.
        view = self._active
        status = kernel().anyprec_linear(
            x.data_ptr(),
            view.codes.data_ptr(),
            view.lut.data_ptr(),
            y.data_ptr(),
            x.numel() // self.in_features,
            self.out_features,
            self.in_features,
            view.bits,
            int(self.sequential),
            torch.get_num_threads(),
        )
        if status:
            raise ValueError("Invalid packed CPU kernel arguments")
        return y if self.bias is None else y + self.bias


def set_precision(
    model: torch.nn.Module,
    bits: int,
    *,
    layer: int | None = None,
    projection: str | None = None,
) -> None:
    """Call between forwards. Projection names are relative to the Qwen decoder block."""
    check_bits(bits)
    targets = []
    for name, module in model.named_modules():
        if not isinstance(module, AnyPrecisionLinear):
            continue
        index, _, key = name.removeprefix("model.layers.").partition(".")
        if layer is not None and index != str(layer):
            continue
        if projection is not None and projection != key:
            continue
        targets.append(module)
    if not targets:
        raise ValueError("No matching packed projection")
    # Validate every new view before changing any module.
    changes = [(m, m.select(bits)) for m in targets if m.bits != bits]
    for module, view in changes:
        module._active = view
