# SPDX-License-Identifier: Apache-2.0
"""The full-context Zapformer (v10) encoder of TinyASR, for inference and export.

The computation follows TinyASR's `src/zapformer.rs` (Apache 2.0). The convolutions and the running means are causal,
so only the attention and the first convolutions can read past the end of the segment, and masks hide the padding
from them. The reference fills the last group of frames with copies of the last frame, which the attention does read,
so a group is visible when its first frame is valid.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from modules import MASKED, AttentionWeights, Loader
from pack import Pack

FREQUENCIES = 64
# Sums over a whole segment are divided by this, so that they stay in the range of float16.
SUM_SCALE = 64.0
# Tensors that the module changes before it uses them, so their codes do not remain.
FOLDED = (".rel_pos.weight", "lang_embed.weight")


def swash(x):
    return 0.25 * F.softplus(4.0 * x - 1.0) - 0.08 * x - 0.07831542


class RmsNorm(nn.Module):
    def __init__(self, load: Loader, name: str):
        super().__init__()
        self.scale = float(load.vector(name + ".scale")[0])
        self.epsilon = max(float(load.vector(name + ".eps")[0]) ** 2, 1e-12)

    def forward(self, x):
        return x * (self.scale * torch.rsqrt(torch.mean(x**2, dim=-1, keepdim=True) + self.epsilon))


class CausalMean(nn.Module):
    """The mean of the frames up to each frame, with a weight for each channel."""

    def __init__(self, load: Loader, name: str, frames: int):
        super().__init__()
        self.register_buffer("weights", load.vector(name + ".weights"))
        counts = torch.arange(1, frames + 1, dtype=torch.float32)
        self.register_buffer("scale", (SUM_SCALE / counts)[None, :, None])

    def forward(self, x):
        return torch.cumsum(x / SUM_SCALE, dim=1) * self.scale[:, : x.shape[1]] * self.weights


class CausalNorm(nn.Module):
    """Divides by the root mean square of the frames up to each frame, after some frames of a learned level."""

    def __init__(self, load: Loader, name: str, frames: int):
        super().__init__()
        value = {key: float(load.vector(f"{name}.{key}")[0]) for key in ("scale", "offset", "ballast_rms")}
        ballast = 100.0 * abs(float(load.vector(name + ".ballast_frames")[0]))
        self.scale, self.offset = value["scale"], value["offset"]
        self.start = ballast * value["ballast_rms"] ** 2 / SUM_SCALE
        counts = ballast + torch.arange(1, frames + 1, dtype=torch.float32)
        self.register_buffer("counts", (counts / SUM_SCALE)[None, :, None])

    def forward(self, x):
        total = self.start + torch.cumsum(torch.mean(x**2, dim=-1, keepdim=True) / SUM_SCALE, dim=1)
        return x * (self.scale * torch.sqrt(self.counts[:, : x.shape[1]] / total) + self.offset)


class Embed(nn.Module):
    """The convolutions, from 10 ms features to 20 ms frames."""

    def __init__(self, load: Loader):
        super().__init__()
        prefix = "encoder_embed."
        for index in (0, 3, 5):
            setattr(self, f"weight{index}", load.weight(f"{prefix}conv.{index}.weight"))
            self.register_buffer(f"bias{index}", load.vector(f"{prefix}conv.{index}.bias"))
        self.depthwise = load.weight(prefix + "convnext.depthwise_conv.weight")
        self.register_buffer("depthwise_bias", load.vector(prefix + "convnext.depthwise_conv.bias"))
        self.pointwise1 = load.linear(prefix + "convnext.pointwise_conv1")
        self.pointwise2 = load.linear(prefix + "convnext.pointwise_conv2")
        self.out = load.linear(prefix + "out")

    def forward(self, features, mask):
        x = features.unsqueeze(1)  # [B, 1, T, 80]
        x = swash(F.conv2d(x, self.weight0(), self.bias0, padding=(0, 1)))
        x = swash(F.conv2d(x, self.weight3(), self.bias3, stride=2))
        x = swash(F.conv2d(x, self.weight5(), self.bias5, stride=(1, 2)))
        x = x * mask.unsqueeze(1)
        y = F.conv2d(x, self.depthwise(), self.depthwise_bias, padding=3, groups=x.shape[1])
        y = self.pointwise2(swash(self.pointwise1(y.permute(0, 2, 3, 1))))
        x = x.permute(0, 2, 1, 3) + y.permute(0, 1, 3, 2)  # [B, T', 128, 19]
        return self.out(x.flatten(2)) * 0.15


def frequency_basis(length: int) -> np.ndarray:
    """[2 length - 1, 128]: triangular bands of frequencies at the relative positions -(length - 1) to length - 1."""
    low = 0.001
    frequencies = np.linspace(math.log(low), math.log(1 + low), FREQUENCIES)
    frequencies = np.pi * (np.exp(frequencies) - low)
    frequencies[0] = 0
    steps = np.diff(frequencies)
    left, right = np.concatenate([steps[:1], steps]), np.concatenate([steps, steps[-1:]])
    distance = np.arange(1, length, dtype=np.float64)[:, None]

    def band(function):
        at = function(frequencies * distance)
        above = (at - function((frequencies - right) * distance)) / right
        below = (at - function((frequencies + left) * distance)) / left
        return (above + below) / distance**2 / (0.5 * (left + right))

    cosine, sine = band(np.cos), band(np.sin)
    center = np.concatenate([np.ones((1, FREQUENCIES)), np.zeros((1, FREQUENCIES))], axis=1)
    before = np.concatenate([cosine, -sine], axis=1)[::-1]
    return np.concatenate([before, center, np.concatenate([cosine, sine], axis=1)])


class FeedForward(nn.Module):
    def __init__(self, load: Loader, name: str):
        super().__init__()
        self.input = load.linear(name + ".in_proj")
        self.output = load.linear(name + ".out_proj")

    def forward(self, x):
        return self.output(F.silu(self.input(x)))


class SelfAttention(nn.Module):
    """The weights come from the layer's input, and the values from the output of its first feed-forward part."""

    def __init__(self, load: Loader, name: str, settings: dict[str, int], basis: np.ndarray, frames: int):
        super().__init__()
        self.heads, self.value = settings["num_heads"], settings["value_head_dim"]
        query, position = settings["query_head_dim"], settings["pos_head_dim"]
        self.norm = RmsNorm(load, name + ".in_norm")
        # The projections of the relative positions do not depend on the audio, so the table holds the result.
        weight = load.array(name + ".rel_pos.weight").reshape(self.heads * position, -1).astype(np.float64)
        project = load.linear(name + ".qkp_in_proj")
        self.weights = AttentionWeights(project, self.heads, query, position, basis @ weight.T, query**-0.5)
        self.input = load.linear(name + ".vg_in_proj")
        self.mean = CausalMean(load, name + ".weighted_mean", frames)
        self.output = load.linear(name + ".out_proj")

    def forward(self, original, x, mask):
        weights = self.weights(self.norm(original), mask)
        value, gate, out_gate = torch.split(self.input(x), self.heads * self.value, dim=-1)
        value = value * torch.sigmoid(gate)
        heads = value.reshape(1, -1, self.heads, self.value).transpose(1, 2)
        attended = torch.matmul(weights, heads).transpose(1, 2).reshape(1, -1, self.heads * self.value)
        return self.output((attended + self.mean(value)) * torch.sigmoid(out_gate))


class Convolution(nn.Module):
    def __init__(self, load: Loader, name: str, kernel: int, frames: int):
        super().__init__()
        self.kernel = kernel
        self.input = load.linear(name + ".in_proj")
        weight = torch.from_numpy(load.array(name + ".depthwise_conv.weight").copy())
        self.register_buffer("depthwise", weight.reshape(-1, 1, kernel))
        self.mean = CausalMean(load, name + ".weighted_mean", frames)
        self.output = load.linear(name + ".out_proj")

    def forward(self, x):
        content, gate = torch.chunk(self.input(3.0 * x), 2, dim=-1)
        causal = F.pad(content.transpose(1, 2), (self.kernel - 1, 0))
        causal = F.conv1d(causal, self.depthwise, groups=causal.shape[1]).transpose(1, 2)
        return self.output(F.silu((causal + self.mean(content)) * torch.sigmoid(gate)))


class Layer(nn.Module):
    def __init__(self, load: Loader, name: str, settings: dict[str, int], basis: np.ndarray, frames: int):
        super().__init__()
        self.feed_forward1 = FeedForward(load, name + ".feed_forward1")
        self.attention = SelfAttention(load, name + ".self_attn", settings, basis, frames)
        kernel = settings["cnn_module_kernel"]
        self.convolution = Convolution(load, name + ".conv_module", kernel, frames) if kernel else None
        self.feed_forward2 = FeedForward(load, name + ".feed_forward2") if kernel else None
        self.norm = CausalNorm(load, name + ".norm", frames)

    def forward(self, original, mask):
        x = original + self.feed_forward1(original)
        x = x + self.attention(original, x, mask)
        if self.convolution is not None:
            x = x + self.convolution(x)
            x = x + self.feed_forward2(x)
        return torch.clamp(self.norm(original + 0.25 * (x - original)), -5.0, 5.0)


class Stack(nn.Module):
    """Layers at a lower frame rate, whose frames are groups of input frames side by side."""

    def __init__(self, load: Loader, index: int, settings: dict[str, int], frames: int):
        super().__init__()
        self.factor = settings["downsampling_factor"]
        name = f"encoder.encoders.{index}"
        self.project = load.linear(name + ".proj", bias=False)
        self.input_scale = float(load.vector(name + ".input_scale")[0])
        self.scales = [float(value) for value in load.vector(name + ".residual_scales")]
        frames //= self.factor
        basis = frequency_basis(frames)
        self.layers = nn.ModuleList(
            Layer(load, f"{name}.layers.{layer}", settings, basis, frames)
            for layer in range(settings["num_encoder_layers"])
        )

    def forward(self, original, mask):
        width = original.shape[-1]
        x = self.project(original.reshape(1, -1, self.factor * width))
        total = self.scales[0] * x
        x = self.input_scale * x
        for layer, scale in zip(self.layers, self.scales[1:]):
            x = layer(x, mask[..., :: self.factor])
            total = total + scale * x
        return original + torch.matmul(total, self.project.weight()).reshape(1, -1, width)


class Zapformer(nn.Module):
    """Features [1, 2 T' + 7, 80] to encoder frames [1, T' / 2, 512] at 25 Hz, for T' frames of 20 ms.

    `frames` is T', which the running means and the table of relative positions need.
    """

    SETTINGS = (
        "num_encoder_layers",
        "downsampling_factor",
        "num_heads",
        "encoder_dim",
        "query_head_dim",
        "value_head_dim",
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
        self.group = max(values["downsampling_factor"] for values in settings)
        self.factor = pack.settings.get("output_downsampling_factor", 2)
        if self.factor != 2:
            raise ValueError(f"The output factor {self.factor} is not supported.")
        self.norm = RmsNorm(load, "encoder.out_norm")
        self.register_buffer("languages", torch.from_numpy(load.array("lang_embed.weight").copy()))
        self.used = load.used
        # The tables of relative positions hold these weights, and the caller adds the language vector.
        self.folded = {name for name in load.used if name.endswith(FOLDED)}

    def tables(self) -> list[np.ndarray]:
        """The projected relative positions of every layer."""
        return [layer.attention.weights.table.numpy() for stack in self.stacks for layer in stack.layers]

    def forward(self, features, language, valid):
        """`language` is a vector to add, [1, 1, width], and `valid` is the mask of the frames, [1, T']."""
        mask = valid.unsqueeze(-1)
        x = self.embed(features, mask) + language
        # The last valid frame fills the padding.
        last = (valid - F.pad(valid, (0, 1))[:, 1:]).unsqueeze(1)
        x = x * mask + torch.matmul(last, x) * (1.0 - mask)
        # A group is visible when its first frame is valid.
        groups = valid[:, :: self.group].unsqueeze(-1).expand(1, -1, self.group).reshape(1, -1)
        hidden = ((1.0 - groups) * MASKED)[:, None, None]
        for stack in self.stacks:
            x = stack(x, hidden)
        return self.norm(x.reshape(1, -1, self.factor * x.shape[-1]))
