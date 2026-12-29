# SPDX-License-Identifier: Apache-2.0
"""Reads TinyASR language packs (`.tzf`, versions TZF3 to TZF7).

The format follows `Tensors::parse` in TinyASR's `src/model.rs` and `read_tzf` in its `train/model_io.py`
(Apache 2.0). A quantized tensor keeps its integer codes and its scales, so that a conversion stores the shipped
weights and does not quantize them again.
"""

from __future__ import annotations

import gzip
import math
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

FORMATS = ("TZF3", "TZF4", "TZF5", "TZF6", "TZF7")


@dataclass(frozen=True)
class Tensor:
    """A tensor of a pack: float32 values, or integer codes with one scale for each group of a row.

    A row is one index of the first dimension. The last group of a row can be shorter than the others.
    """

    shape: tuple[int, ...]
    values: np.ndarray | None = None
    codes: np.ndarray | None = None  # [rows, columns], int8
    scales: np.ndarray | None = None  # [rows, groups], float16 or float32
    bits: int = 32
    group: int = 0

    def dense(self) -> np.ndarray:
        if self.values is not None:
            return self.values
        columns = self.codes.shape[1]
        scales = np.repeat(self.scales.astype(np.float32), self.group, axis=1)[:, :columns]
        return (self.codes.astype(np.float32) * scales).reshape(self.shape)

    def blocks(self) -> tuple[np.ndarray, np.ndarray]:
        """The codes, and the scales for blocks of one size that divides the row, as Core ML needs them.

        A row of 144 columns in groups of 64, 64, and 16 becomes nine blocks of 16, with the scales repeated.
        """
        columns = self.codes.shape[1]
        if self.group >= columns:
            return self.codes, self.scales[:, :1]
        block = math.gcd(self.group, columns)
        return self.codes, np.repeat(self.scales, self.group // block, axis=1)[:, : columns // block]


@dataclass
class Pack:
    format: str
    settings: dict[str, int]
    text: dict[str, str]
    tensors: dict[str, Tensor]
    pieces: list[str] = field(repr=False)

    @property
    def architecture(self) -> str:
        return "zapformer" if self.text.get("arch") == "zapformer" or self.settings.get("arch") == 1 else "zipformer"

    @property
    def languages(self) -> list[str]:
        return [self.text[f"lang.{index}"] for index in range(self.settings["n_langs"])]

    def dense(self, name: str) -> np.ndarray:
        return self.tensors[name].dense()

    def stack_settings(self, name: str) -> list[int]:
        return [self.settings[f"{name}.{index}"] for index in range(self.settings["n_stacks"])]


class _Reader:
    def __init__(self, data: bytes):
        self.data, self.position = data, 0

    def take(self, count: int) -> bytes:
        if count < 0 or self.position + count > len(self.data):
            raise ValueError("The pack is truncated.")
        self.position += count
        return self.data[self.position - count : self.position]

    def number(self, kind: str) -> int:
        return struct.unpack("<" + kind, self.take(struct.calcsize("<" + kind)))[0]

    def string(self) -> str:
        return self.take(self.number("H")).decode()

    def align(self) -> None:
        self.take(-self.position % 4)

    def array(self, count: int, dtype: str) -> np.ndarray:
        self.align()
        return np.frombuffer(self.take(count * np.dtype(dtype).itemsize), dtype=dtype).copy()


def _tensor(reader: _Reader) -> Tensor:
    quantized = reader.number("B") == 1
    shape = tuple(reader.number("I") for _ in range(reader.number("B")))
    count = math.prod(shape)
    if not quantized:
        return Tensor(shape, values=reader.array(count, "<f4").reshape(shape))
    bits, group, half = reader.number("B"), reader.number("I"), reader.number("B")
    if bits not in (4, 8) or not shape or not count or group < 1:
        raise ValueError("The pack has a tensor of an unknown form.")
    rows, columns = shape[0], count // shape[0]
    padded = -(-columns // group) * group
    if bits == 8:
        codes = reader.array(rows * padded, "<i1")
    else:
        packed = reader.array((rows * padded + 1) // 2, "<u1")
        codes = (np.stack([packed & 15, packed >> 4], axis=1).reshape(-1)[: rows * padded].astype(np.int16) - 8).astype(
            np.int8
        )
    scales = reader.array(rows * padded // group, "<f2" if half else "<f4").reshape(rows, -1)
    return Tensor(shape, codes=codes.reshape(rows, padded)[:, :columns], scales=scales, bits=bits, group=group)


def read(path: Path) -> Pack:
    data = path.read_bytes()
    reader = _Reader(gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data)
    version = reader.take(4).decode("ascii", "replace")
    if version not in FORMATS:
        raise ValueError(f"{path} is not a TinyASR pack of a known version ({version!r}).")
    settings = {reader.string(): reader.number("i") for _ in range(reader.number("I"))}
    text = {reader.string(): reader.string() for _ in range(reader.number("I"))}
    tensors = {}
    for _ in range(reader.number("I")):
        name = reader.string()
        tensors[name] = _tensor(reader)
    pieces = [reader.string() for _ in range(reader.number("I"))]
    if reader.position != len(reader.data):
        raise ValueError(f"{path} has unexpected bytes after its tokens.")
    return Pack(version, settings, text, tensors, pieces)
