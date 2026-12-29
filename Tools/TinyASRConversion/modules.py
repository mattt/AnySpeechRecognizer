# SPDX-License-Identifier: Apache-2.0
"""The parts that the Zipformer and Zapformer encoders share."""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from pack import Pack, Tensor

# A score that the softmax turns into zero, also in float16.
MASKED = -30000.0


def subsampled(frames: int) -> int:
    """The number of 20 ms frames after the convolutions, from a number of 10 ms feature frames."""
    return (frames - 7) // 2


class Weight(nn.Module):
    """A weight of a pack, as a constant that the converter can find again by its values."""

    def __init__(self, tensor: Tensor, shape: tuple[int, ...] | None = None):
        super().__init__()
        self.register_buffer("value", torch.from_numpy(tensor.dense().reshape(shape or tensor.shape).copy()))

    def forward(self) -> torch.Tensor:
        return self.value


class Loader:
    """Makes modules from the tensors of a pack and records which tensors they read."""

    def __init__(self, pack: Pack):
        self.pack, self.used = pack, set()

    def array(self, name: str) -> np.ndarray:
        self.used.add(name)
        return self.pack.dense(name)

    def vector(self, name: str) -> torch.Tensor:
        return torch.from_numpy(self.array(name).reshape(-1).copy())

    def weight(self, name: str, shape: tuple[int, ...] | None = None) -> Weight:
        self.used.add(name)
        return Weight(self.pack.tensors[name], shape)

    def linear(self, name: str, *, bias: bool = True) -> Linear:
        rows, *columns = self.pack.tensors[name + ".weight"].shape
        weight = self.weight(name + ".weight", (rows, math.prod(columns)))
        return Linear(weight, self.vector(name + ".bias") if bias else None)


class Linear(nn.Module):
    def __init__(self, weight: Weight, bias: torch.Tensor | None):
        super().__init__()
        self.weight = weight
        self.register_buffer("bias", bias)

    def forward(self, x):
        return F.linear(x, self.weight(), self.bias)


class AttentionWeights(nn.Module):
    """Attention scores from queries, keys, and relative positions.

    `table` is [relative positions, heads * position], from the largest negative position to the largest positive one.
    """

    def __init__(self, project: Linear, heads: int, query: int, position: int, table: np.ndarray, scale: float = 1.0):
        super().__init__()
        self.heads, self.query, self.position, self.scale = heads, query, position, scale
        self.input = project
        table = table.reshape(len(table), heads, position).transpose(1, 2, 0)
        self.register_buffer("table", torch.from_numpy(table[None].astype(np.float32)))

    def forward(self, x, mask):
        length, heads = x.shape[1], self.heads
        width = heads * self.query
        q, k, p = torch.split(self.input(x), [width, width, heads * self.position], dim=-1)
        q = q.reshape(1, -1, heads, self.query).transpose(1, 2)
        if self.scale != 1:
            q = q * self.scale
        k = k.reshape(1, -1, heads, self.query).permute(0, 2, 3, 1)
        p = p.reshape(1, -1, heads, self.position).transpose(1, 2)
        center = self.table.shape[-1] // 2
        table = self.table[..., center - (length - 1) : center + length]
        # Row i of the product holds the relative positions -(length - 1) to length - 1, and the scores of row i need
        # those from -i. A column of padding and two changes of shape move each row by one more column.
        shifted = F.pad(torch.matmul(p, table), (1, 0)).reshape(1, heads, 2 * length, length)
        shifted = shifted[:, :, 1:].reshape(1, heads, length, 2 * length - 1)[..., :length]
        scores = torch.matmul(q, k) + shifted + mask
        return torch.softmax(scores, dim=-1)
