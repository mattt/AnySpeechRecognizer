# SPDX-License-Identifier: Apache-2.0
"""The full-context Zipformer encoder of TinyASR, for inference and export.

The computation follows `Embed`, `Layer`, `Stack`, and `Model::encode` in TinyASR's `src/model.rs` (Apache 2.0),
which is itself an implementation of icefall's Zipformer2 (Apache 2.0). It needs neither icefall nor k2.

The number of 20 ms frames of the input is a multiple of 16, and the input `valid` holds 1 for the frames of the
segment and 0 for the padding after them. Every operation that reads past the end of the segment is masked, or repeats
the last valid frame, so that the valid output frames are those of the segment alone, whatever the padding. The masks
come from `valid` with arithmetic on floating-point numbers only, which every compute unit can run.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from pack import Pack, Tensor

# A score that the softmax turns into zero, also in float16.
MASKED = -30000.0
# Tensors that the module changes before it uses them, so their codes do not remain.
FOLDED = (".linear_pos.weight", ".chunkwise_conv_scale", "lang_embed.weight")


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


def swoosh_l(x):
    return F.softplus(x - 4.0) - 0.08 * x - 0.035


def swoosh_r(x):
    return F.softplus(x - 1.0) - 0.08 * x - 0.3132617


class BiasNorm(nn.Module):
    def __init__(self, load: Loader, name: str):
        super().__init__()
        self.register_buffer("bias", load.vector(name + ".bias"))
        self.register_buffer("scale", torch.exp(load.vector(name + ".log_scale")))

    def forward(self, x):
        # The mean of squares stays in the range of float16: the activations are below about 100.
        mean_square = torch.mean((x - self.bias) ** 2, dim=-1, keepdim=True)
        return x * (self.scale * torch.rsqrt(mean_square))


class Bypass(nn.Module):
    def __init__(self, load: Loader, name: str):
        super().__init__()
        self.register_buffer("scale", load.vector(name + ".bypass_scale"))

    def forward(self, original, x):
        return original + (x - original) * self.scale


class Embed(nn.Module):
    """The convolutions, from 10 ms features to 20 ms frames."""

    def __init__(self, load: Loader):
        super().__init__()
        prefix = "encoder_embed."
        for index in (0, 4, 7):
            setattr(self, f"weight{index}", load.weight(f"{prefix}conv.{index}.weight"))
            self.register_buffer(f"bias{index}", load.vector(f"{prefix}conv.{index}.bias"))
        self.depthwise = load.weight(prefix + "convnext.depthwise_conv.weight")
        self.register_buffer("depthwise_bias", load.vector(prefix + "convnext.depthwise_conv.bias"))
        self.pointwise1 = load.linear(prefix + "convnext.pointwise_conv1")
        self.pointwise2 = load.linear(prefix + "convnext.pointwise_conv2")
        self.out = load.linear(prefix + "out")
        self.norm = BiasNorm(load, prefix + "out_norm")

    def forward(self, features, mask):
        x = features.unsqueeze(1)  # [B, 1, T, 80]
        x = swoosh_r(F.conv2d(x, self.weight0(), self.bias0, padding=(0, 1)))
        x = swoosh_r(F.conv2d(x, self.weight4(), self.bias4, stride=2))
        x = swoosh_r(F.conv2d(x, self.weight7(), self.bias7, stride=(1, 2)))
        x = x * mask.unsqueeze(1)
        y = F.conv2d(x, self.depthwise(), self.depthwise_bias, padding=3, groups=x.shape[1])
        y = self.pointwise2(swoosh_l(self.pointwise1(y.permute(0, 2, 3, 1))))
        x = x.permute(0, 2, 1, 3) + y.permute(0, 1, 3, 2)  # [B, T', 128, 19]
        return self.norm(self.out(x.flatten(2)))


class FeedForward(nn.Module):
    def __init__(self, load: Loader, name: str):
        super().__init__()
        self.input = load.linear(name + ".in_proj")
        self.output = load.linear(name + ".out_proj")

    def forward(self, x):
        return self.output(swoosh_l(self.input(x)))


def positional_encoding(length: int, size: int) -> np.ndarray:
    """CompactRelPositionalEncoding of the relative positions -(length - 1) to length - 1."""
    position = np.arange(-(length - 1), length, dtype=np.float64)
    compression = math.sqrt(size)
    compressed = compression * np.sign(position) * (np.log(np.abs(position) + compression) - math.log(compression))
    angle = np.arctan(compressed / (size / (2 * math.pi)))[:, None] * np.arange(1, size // 2 + 1)
    table = np.stack([np.cos(angle), np.sin(angle)], axis=-1).reshape(len(position), size)
    table[:, -1] = 1.0
    return table


class AttentionWeights(nn.Module):
    def __init__(self, load: Loader, name: str, heads: int, query: int, position: int, encoding: np.ndarray):
        super().__init__()
        self.heads, self.query, self.position = heads, query, position
        self.input = load.linear(name + ".in_proj")
        # The projections of the relative positions do not depend on the audio, so the table holds the result.
        table = encoding @ load.array(name + ".linear_pos.weight").astype(np.float64).T
        table = table.reshape(len(encoding), heads, position).transpose(1, 2, 0)
        self.register_buffer("table", torch.from_numpy(table[None].astype(np.float32)))

    def forward(self, x, mask):
        length, heads = x.shape[1], self.heads
        width = heads * self.query
        q, k, p = torch.split(self.input(x), [width, width, heads * self.position], dim=-1)
        q = q.reshape(1, -1, heads, self.query).transpose(1, 2)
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


class SelfAttention(nn.Module):
    def __init__(self, load: Loader, name: str, heads: int):
        super().__init__()
        self.heads = heads
        self.input = load.linear(name + ".in_proj")
        self.output = load.linear(name + ".out_proj")
        self.width = load.pack.tensors[name + ".in_proj.weight"].shape[0]

    def forward(self, x, weights):
        v = self.input(x).reshape(1, -1, self.heads, self.width // self.heads).transpose(1, 2)
        return self.output(torch.matmul(weights, v).transpose(1, 2).reshape(1, -1, self.width))


class NonlinearAttention(nn.Module):
    """It uses the attention weights of the first head only."""

    def __init__(self, load: Loader, name: str):
        super().__init__()
        self.input = load.linear(name + ".in_proj")
        self.output = load.linear(name + ".out_proj")
        self.width = load.pack.tensors[name + ".in_proj.weight"].shape[0] // 3

    def forward(self, x, weights):
        s, value, gate = torch.split(self.input(x), self.width, dim=-1)
        return self.output(torch.matmul(weights[:, 0], value * torch.tanh(s)) * gate)


class Convolution(nn.Module):
    def __init__(self, load: Loader, name: str, kernel: int):
        super().__init__()
        self.kernel = kernel
        self.input = load.linear(name + ".in_proj")
        self.output = load.linear(name + ".out_proj")
        prefix = name + ".depthwise_conv."
        for part in ("causal_conv", "chunkwise_conv"):
            weight = torch.from_numpy(load.array(prefix + part + ".weight").copy())
            self.register_buffer(part, weight.reshape(weight.shape[0], 1, -1))
            self.register_buffer(part + "_bias", load.vector(prefix + part + ".bias"))
        scale = load.array(prefix + "chunkwise_conv_scale").reshape(2, -1, kernel).transpose(0, 2, 1)
        # [2, kernel, channels] to filters that place the scales next to a one at the first or the last valid frame.
        for part, filters in (("start_scale", scale[0][::-1]), ("end_scale", scale[1][::-1])):
            self.register_buffer(part, torch.from_numpy(filters.T[:, None].copy()))

    def forward(self, x, edges):
        half = self.kernel // 2
        content, gate = torch.chunk(self.input(x), 2, dim=-1)
        x = content * torch.sigmoid(gate)
        x = x * edges.mask
        x = x.transpose(1, 2)
        causal = F.conv1d(F.pad(x, (half, 0)), self.causal_conv, self.causal_conv_bias, groups=x.shape[1])
        centered = F.conv1d(F.pad(x, (half, half)), self.chunkwise_conv, self.chunkwise_conv_bias, groups=x.shape[1])
        # The first and the last frames see less than a whole kernel, and learned scales correct them.
        start = F.conv1d(F.pad(edges.first, (self.kernel - 1, 0)), self.start_scale)
        end = F.conv1d(F.pad(edges.last, (0, self.kernel - 1)), self.end_scale)
        x = causal + centered * (1.0 + start + end)
        return self.output(swoosh_r(x.transpose(1, 2)))


class Edges:
    """The masks of one stack, from the valid frames [1, T] at its frame rate."""

    def __init__(self, valid):
        self.mask = valid.unsqueeze(-1)
        self.attention = ((1.0 - valid) * MASKED)[:, None, None]
        # A one at the first frame and at the last valid frame.
        self.first = (valid - F.pad(valid, (1, 0))[:, :-1] * valid).unsqueeze(1)
        self.last = (valid - F.pad(valid, (0, 1))[:, 1:]).unsqueeze(1)


class Layer(nn.Module):
    def __init__(self, load: Loader, name: str, heads: int, query: int, position: int, kernel: int, encoding):
        super().__init__()
        self.weights = AttentionWeights(load, name + ".self_attn_weights", heads, query, position, encoding)
        self.nonlinear = NonlinearAttention(load, name + ".nonlin_attention")
        for index in (1, 2, 3):
            setattr(self, f"feed_forward{index}", FeedForward(load, f"{name}.feed_forward{index}"))
        for index in (1, 2):
            setattr(self, f"attention{index}", SelfAttention(load, f"{name}.self_attn{index}", heads))
            setattr(self, f"convolution{index}", Convolution(load, f"{name}.conv_module{index}", kernel))
        self.norm = BiasNorm(load, name + ".norm")
        self.bypass = Bypass(load, name + ".bypass")
        self.bypass_middle = Bypass(load, name + ".bypass_mid")

    def forward(self, x, edges: Edges):
        original = x
        weights = self.weights(x, edges.attention)
        x = x + self.feed_forward1(x)
        x = x + self.nonlinear(x, weights)
        x = x + self.attention1(x, weights)
        x = x + self.convolution1(x, edges)
        x = x + self.feed_forward2(x)
        x = self.bypass_middle(original, x)
        x = x + self.attention2(x, weights)
        x = x + self.convolution2(x, edges)
        x = x + self.feed_forward3(x)
        return self.bypass(original, self.norm(x))


def downsample(x, weights, edges: Edges):
    """Weighted sums of groups of frames. The last valid frame fills the rest of the last group."""
    x = x * edges.mask + torch.matmul(edges.last, x) * (1.0 - edges.mask)
    x = x.reshape(1, -1, weights.shape[0], x.shape[-1])
    return torch.sum(x * weights[None, None, :, None], dim=2)


class Stack(nn.Module):
    def __init__(self, load: Loader, index: int, settings: dict[str, int], frames: int):
        super().__init__()
        self.factor, self.width = settings["downsampling_factor"], settings["encoder_dim"]
        name = f"encoder.encoders.{index}"
        inner = name if self.factor == 1 else name + ".encoder"
        encoding = positional_encoding(-(-frames // self.factor), load.pack.settings["pos_dim"])
        self.layers = nn.ModuleList(
            Layer(
                load,
                f"{inner}.layers.{layer}",
                settings["num_heads"],
                settings["query_head_dim"],
                settings["pos_head_dim"],
                settings["cnn_module_kernel"],
                encoding,
            )
            for layer in range(settings["num_encoder_layers"])
        )
        if self.factor > 1:
            self.register_buffer("weights", torch.softmax(load.vector(name + ".downsample.bias"), dim=0))
            self.combiner = Bypass(load, name + ".out_combiner")

    def forward(self, x, valid, edges):
        original = x
        if self.factor > 1:
            x = downsample(x, self.weights, edges)
            edges = Edges(valid[:, :: self.factor])
        for layer in self.layers:
            x = layer(x, edges)
        if self.factor == 1:
            return x
        x = x.unsqueeze(2).expand(1, -1, self.factor, self.width).reshape(1, -1, self.width)
        return self.combiner(original, x)


class Zipformer(nn.Module):
    """Features [1, 2 T' + 7, 80] to encoder frames [1, T' / 2, 512] at 25 Hz, for T' frames of 20 ms.

    `frames` is the longest T', for the table of relative positions.
    """

    SETTINGS = (
        "num_encoder_layers",
        "downsampling_factor",
        "num_heads",
        "encoder_dim",
        "query_head_dim",
        "pos_head_dim",
        "cnn_module_kernel",
    )

    def __init__(self, pack: Pack, frames: int):
        super().__init__()
        load = Loader(pack)
        self.embed = Embed(load)
        stacks = zip(*(pack.stack_settings(name) for name in self.SETTINGS))
        settings = [dict(zip(self.SETTINGS, values)) for values in stacks]
        self.stacks = nn.ModuleList(Stack(load, i, values, frames) for i, values in enumerate(settings))
        self.widths = [values["encoder_dim"] for values in settings]
        self.register_buffer("languages", torch.from_numpy(load.array("lang_embed.weight").copy()))
        self.register_buffer("weights", torch.softmax(load.vector("encoder.downsample_output.bias"), dim=0))
        self.used = load.used
        # The tables of relative positions hold these weights, and the caller adds the language vector.
        self.folded = {name for name in load.used if name.endswith(FOLDED)}

    def tables(self) -> list[np.ndarray]:
        """The projected relative positions of every layer."""
        return [layer.weights.table.numpy() for stack in self.stacks for layer in stack.layers]

    def forward(self, features, language, valid):
        """`language` is a vector to add, [1, 1, width], and `valid` is the mask of the frames, [1, T']."""
        edges = Edges(valid)
        x = self.embed(features, edges.mask) + language
        outputs = []
        for stack in self.stacks:
            width = x.shape[-1]
            if stack.width < width:
                x = x[..., : stack.width]
            elif stack.width > width:
                x = F.pad(x, (0, stack.width - width))
            x = stack(x, valid, edges)
            outputs.append(x)
        # The last stack, then the channels that only earlier, wider stacks have.
        parts, width = [outputs[-1]], self.widths[-1]
        for index in reversed(range(len(outputs) - 1)):
            if self.widths[index] > width:
                parts.append(outputs[index][..., width : self.widths[index]])
                width = self.widths[index]
        return downsample(torch.cat(parts, dim=-1), self.weights, edges)
