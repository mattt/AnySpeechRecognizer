# SPDX-License-Identifier: Apache-2.0
"""Shared definitions for converting and verifying Cohere Transcribe 2 Core ML models.

The wrappers reimplement the forward passes of transformers' `CohereAsrV2ForConditionalGeneration`
(Apache License, Version 2.0) with the checkpoint's own modules, in a form that coremltools can trace:
an audio encoder for mel windows of 5, 15, or 35 seconds (35 seconds only with int8 weights),
a text decoder with its caches in Core ML states, and the two heads that time the words
for a transcript's classes and the blank.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

TOOL_DIR = Path(__file__).resolve().parent
# COHERE_BUILD_DIR moves checkpoints, outputs, and reports to another directory.
BUILD_DIR = Path(os.environ.get("COHERE_BUILD_DIR", TOOL_DIR / "build")).resolve()
DEFAULT_CACHE_DIR = BUILD_DIR / "cache"
REPORTS_DIR = BUILD_DIR / "reports"

SAMPLE_RATE = 16_000
MEL_BINS = 128
MEL_HOP_SAMPLES = 160
# Three stride-2 convolutions (kernel 3, padding 1) map L mel frames to ceil(L / 8) tokens.
SUBSAMPLING = 8
# The longest segment is the feature extractor's `max_audio_clip_s`, 35 seconds or 3,500 valid frames.
# Its centered transform gives one more frame, which is masked, as in the extractor's output.
MAX_FRAMES = 3_501
MAX_TOKENS = 438
# The encoder's window lengths for each weight format; the runtime runs each segment in the shortest window
# that holds it. On the GPU, the first prediction of each window unpacks int8 weights again, which took about
# 10 s for each window of 2.0, so int8 encoders have only the longest window.
WINDOW_SECONDS = {"float16": (5, 15, 35), "int8": (35,)}


def window_frames(weights: str) -> tuple[int, ...]:
    """The encoder's window lengths in mel frames, each with the extra masked frame."""
    return tuple(100 * seconds + 1 for seconds in WINDOW_SECONDS[weights])


# The decoder's context: the prompt and transcript, as the generation configuration limits them.
CONTEXT = 512
# The version of the tensor interface, which the runtime checks in the configuration file.
# Version 2 added the encoder's window lengths and the word aligner's `classes` input.
CONTRACT_VERSION = 2

LANGUAGES = {
    "ar": "Arabic", "de": "German", "el": "Greek", "en": "English", "es": "Spanish", "fr": "French",
    "it": "Italian", "ja": "Japanese", "ko": "Korean", "nl": "Dutch", "pl": "Polish", "pt": "Portuguese",
    "vi": "Vietnamese", "zh": "Chinese",
}  # fmt: skip
MODES = ("verbatim", "clean")

ENCODER_FILE = "AudioEncoder.mlmodelc"
DECODER_FILE = "TextDecoder.mlmodelc"
ALIGNMENT_FILE = "WordAligner.mlmodelc"
TOKENIZERS_FILE = "tokenizers.json"
CONFIG_FILE = "cohere_transcribe_config.json"
CONVERSION_FILE = "conversion.json"
MODEL_CARD_FILE = "README.md"
LICENSE_FILE = "LICENSE"
NOTICE_FILE = "NOTICE"
EVALUATION_DIR = TOOL_DIR / "evaluation"
# What the runtime loads.
MODEL_FILES = (ENCODER_FILE, DECODER_FILE, ALIGNMENT_FILE, TOKENIZERS_FILE, CONFIG_FILE)


@dataclass(frozen=True)
class Variant:
    name: str
    repo: str
    revision: str
    title: str
    upload_repo: str
    # The `CohereSpeechModel.Variant` member.
    swift_member: str
    # The encoder and decoder weights of the published conversion, `int8` or `float16`.
    weights: str

    def directory_name(self, weights: str) -> str:
        """The name of a conversion: the variant's, with a suffix for weights that are not published."""
        return self.name if weights == self.weights else f"{self.name}-{weights}"


VARIANTS = {
    variant.name: variant
    for variant in (
        Variant(
            name="2.0",
            repo="CohereLabs/cohere-transcribe-2.0",
            revision="48365bd792a8542f8a833ee468c261106a9dc80d",
            title="Cohere Transcribe 2",
            upload_repo="mattt/cohere-transcribe-2.0-coreml",
            swift_member="transcribe2",
            weights="int8",
        ),
        Variant(
            name="2.0-nano",
            repo="CohereLabs/cohere-transcribe-2.0-nano",
            revision="5c711e69110b7a9759876fe2e1ad4d831ab7bdc8",
            title="Cohere Transcribe 2 Nano",
            upload_repo="mattt/cohere-transcribe-2.0-nano-coreml",
            swift_member="transcribe2Nano",
            weights="float16",
        ),
    )
}

# The runtime's compute units, which a published verification uses.
DEFAULT_UNITS = {"encoder": "CPU_AND_GPU", "decoder": "CPU_ONLY", "aligner": "CPU_ONLY"}

LICENSE = "Apache-2.0"
LICENSE_URL = "https://www.apache.org/licenses/LICENSE-2.0"


def attribution(variant: Variant, weights: str) -> str:
    """The attribution of a conversion whose encoder and decoder weights are `int8` or `float16`."""
    stored = (
        "weights are stored in float16, and weights of large encoder and decoder layers are quantized to int8."
        if weights == "int8"
        else "and encoder and decoder weights are stored in float16."
    )
    return (
        f"{variant.title} by Cohere and Cohere Labs (https://huggingface.co/{variant.repo}), "
        f"licensed under the Apache License, Version 2.0 ({LICENSE_URL}). "
        "Converted to Core ML for AnySpeechRecognizer: the model is split into an audio encoder, "
        "a text decoder with a KV cache, and a word aligner, " + stored
    )


def snapshot(variant: Variant, cache_dir: Path) -> Path:
    from huggingface_hub import snapshot_download

    # Not the model card's images or the scales of an FP8 runtime.
    ignored = ["assets/*", "fp8_scales.safetensors"]
    return Path(
        snapshot_download(variant.repo, revision=variant.revision, cache_dir=str(cache_dir), ignore_patterns=ignored)
    )


def load_reference(path: Path, dtype: torch.dtype = torch.float32):
    """The transformers model, in float32 unless `dtype` selects another type, and its processor."""
    from transformers import AutoProcessor, CohereAsrV2ForConditionalGeneration

    processor = AutoProcessor.from_pretrained(str(path))
    model = CohereAsrV2ForConditionalGeneration.from_pretrained(str(path), dtype=dtype)
    model.eval()
    return model, processor


def samples(path: Path) -> list[dict[str, Any]]:
    """The checkpoint's test clips in 14 languages, with the outputs that Cohere expects."""
    return json.loads((path / "tests/samples.json").read_text())["samples"]


# The additive attention mask of a position that must not be attended to.
MASKED = -1e4


def token_count(frames: int) -> int:
    """The number of encoder tokens for a number of mel frames."""
    return -(-frames // SUBSAMPLING)


# Norms.


class RMSNorm(nn.Module):
    """The model's RMSNorm, scaled by each row's maximum magnitude first.

    Float16 cannot hold the squares of the residual streams, which reach about 900,
    nor the squares of the projected queries and keys, which are far below 1.
    After the scaling every square is at most 1 and the largest is 1.
    """

    def __init__(self, norm):
        super().__init__()
        self.weight = norm.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
        y = x / scale
        # The mean is at least 1 / width, so the lower limit only guards a row of zeros,
        # as the checkpoint's epsilon (2.4e-10) does.
        return self.weight * (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True).clamp(min=1e-4)))


def rotary_tables(rotary, config, length: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The cosines and sines of positions 0 to `length` - 1, computed in float32 by transformers."""
    rotary = type(rotary)(config=config).float()
    cos, sin = rotary(torch.zeros(1, dtype=torch.float32), torch.arange(length).unsqueeze(0))
    return cos[0].clone(), sin[0].clone()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


# Encoder.


class Encoder(nn.Module):
    """The audio encoder for up to `frames` mel frames, with the decoder's cross-attention inputs.

    Inputs: `mel` [1, 128, T], whose frames after the valid length must be zero, and `mel_length` [1],
    the number of valid frames. The forward pass reads T from the input's shape, so that one trace
    serves every window length up to `frames`.

    Outputs, with S = ceil(T / 8) tokens, of which ceil(mel_length / 8) are valid:
    - `cross_keys` and `cross_values` [L, 8, S, 128]: the keys and values of the cross-attention of each
      of the decoder's L layers.
    - `timestamp_states` and `boundary_states` [1, S, D]: the hidden states that the word timestamp head
      and the word boundary head read.
    """

    def __init__(self, model, frames: int):
        super().__init__()
        encoder = model.model.encoder
        config = encoder.config
        self.frames = frames
        self.tokens = token_count(frames)
        self.subsampler = encoder.subsampler
        self.layers = encoder.layers
        norms = ("norm_feed_forward1", "norm_self_att", "norm_conv", "norm_feed_forward2")
        self.norms = nn.ModuleList(
            nn.ModuleDict({name: RMSNorm(getattr(layer, name)) for name in norms}) for layer in encoder.layers
        )
        self.q_norms = nn.ModuleList(RMSNorm(layer.self_attn.q_norm) for layer in encoder.layers)
        self.k_norms = nn.ModuleList(RMSNorm(layer.self_attn.k_norm) for layer in encoder.layers)
        self.out_norm = RMSNorm(encoder.out_norm)
        self.heads = config.num_attention_heads
        self.head_dim = config.head_dim
        cos, sin = rotary_tables(encoder.rotary_emb, config, self.tokens)
        self.register_buffer("rope_cos", cos)
        self.register_buffer("rope_sin", sin)
        # The first mel frame that each position reads after each subsampling convolution.
        for stride in (1, 2, 4, 8):
            first = torch.arange(self.tokens * 8 // stride) * stride
            self.register_buffer(f"first_frame_{stride}", first.to(torch.int32))
        head = model.config.alignment_head_config
        self.timestamp_layer = head.word_timestamp_layer
        self.boundary_layer = head.word_boundary_layer
        self.projector = model.model.multi_modal_projector.linear
        self.cross = nn.ModuleList(layer.encoder_attn for layer in model.model.decoder.layers)
        self.cross_k_norms = nn.ModuleList(RMSNorm(attn.k_norm) for attn in self.cross)

    def forward(self, mel: torch.Tensor, mel_length: torch.Tensor):
        # Lengths come from the tensors' shapes, which the trace keeps symbolic.
        def valid(stride: int, count) -> torch.Tensor:
            return (getattr(self, f"first_frame_{stride}")[:count] < mel_length).to(mel.dtype)

        # The reference masks the padding after each convolution.
        x = (mel.transpose(1, 2) * valid(1, mel.shape[2]).reshape(1, -1, 1)).unsqueeze(1)
        stride = 1
        for layer in self.subsampler.layers:
            x = layer(x)
            if isinstance(layer, nn.Conv2d):
                if layer.stride != (1, 1):
                    stride *= 2
                x = x * valid(stride, x.shape[2]).reshape(1, 1, -1, 1)
        x = x.transpose(1, 2).flatten(2)
        x = self.subsampler.linear(x)

        count = x.shape[1]
        tokens = valid(8, count)
        mask = ((1 - tokens) * MASKED).reshape(1, 1, 1, -1)
        conv_mask = tokens.reshape(1, 1, -1)
        cos, sin = self.rope_cos[:count].to(x.dtype), self.rope_sin[:count].to(x.dtype)
        timestamp_states = boundary_states = x
        for index, layer in enumerate(self.layers):
            norms = self.norms[index]
            x = x + 0.5 * layer.feed_forward1(norms["norm_feed_forward1"](x))
            x = x + self.attention(index, norms["norm_self_att"](x), mask, cos, sin)
            x = x + self.convolution(layer.conv, norms["norm_conv"](x), conv_mask)
            x = x + 0.5 * layer.feed_forward2(norms["norm_feed_forward2"](x))
            if index == self.timestamp_layer:
                timestamp_states = x
            if index == self.boundary_layer:
                boundary_states = x
        x = self.projector(self.out_norm(x))
        keys, values = [], []
        for attn, k_norm in zip(self.cross, self.cross_k_norms):
            shape = (1, count, -1, attn.head_dim)
            keys.append(k_norm(attn.k_proj(x).reshape(shape)).transpose(1, 2))
            values.append(attn.v_proj(x).reshape(shape).transpose(1, 2))
        return torch.cat(keys), torch.cat(values), timestamp_states, boundary_states

    def attention(self, index: int, x, mask, cos, sin) -> torch.Tensor:
        attn = self.layers[index].self_attn

        def split(t):
            return t.reshape(1, x.shape[1], self.heads, self.head_dim)

        q = self.q_norms[index](split(attn.q_proj(x))).transpose(1, 2)
        k = self.k_norms[index](split(attn.k_proj(x))).transpose(1, 2)
        v = split(attn.v_proj(x)).transpose(1, 2)
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        weights = torch.softmax(torch.matmul(q, k.transpose(2, 3)) * (self.head_dim**-0.5) + mask, dim=-1)
        return attn.o_proj(torch.matmul(weights, v).transpose(1, 2).flatten(2))

    def convolution(self, conv, x, conv_mask) -> torch.Tensor:
        x = F.glu(conv.pointwise_conv1(x.transpose(1, 2)), dim=1) * conv_mask
        x = conv.pointwise_conv2(conv.activation(conv.norm(conv.depthwise_conv(x))))
        return x.transpose(1, 2)


# Decoder.


class Decoder(nn.Module):
    """The text decoder for a fixed block of tokens, with its caches in Core ML states.

    Inputs:
    - `input_ids` [1, B].
    - `position_ids` [B]: the cache position of each token, where the block writes its keys and values.
    - `causal_mask` [1, 1, B, C]: an additive mask over all C cache positions.
    - `cross_mask` [1, 1, 1, S]: an additive mask over the encoder's tokens.

    States of each layer: `key_cache_<n>` and `value_cache_<n>` [1, 4, C, 128] for self-attention, and
    `cross_key_<n>` and `cross_value_<n>` [1, 8, S, 128], which the caller writes once for each segment.
    Each step writes only its own positions of the self-attention caches, which must be consecutive.

    Output: `token_ids` [1, B], the greedy next token after each input position.
    """

    def __init__(self, model, context: int, tokens: int, block: int = 1):
        super().__init__()
        decoder = model.model.decoder
        config = decoder.config
        self.embed_tokens = decoder.embed_tokens
        self.layers = decoder.layers
        self.lm_head = model.proj_out
        names = ("input_layernorm", "post_attention_layernorm", "final_layernorm")
        self.norms = nn.ModuleList(
            nn.ModuleDict({name: RMSNorm(getattr(layer, name)) for name in names}) for layer in decoder.layers
        )
        self.q_norms = nn.ModuleList(RMSNorm(layer.self_attn.q_norm) for layer in decoder.layers)
        self.k_norms = nn.ModuleList(RMSNorm(layer.self_attn.k_norm) for layer in decoder.layers)
        self.cross_q_norms = nn.ModuleList(RMSNorm(layer.encoder_attn.q_norm) for layer in decoder.layers)
        self.norm = RMSNorm(decoder.norm)
        self.heads = config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.context = context
        self.tokens = tokens
        self.block = block
        for name, shape in self.state_shapes().items():
            self.register_buffer(name, torch.zeros(shape, dtype=torch.float16))
        cos, sin = rotary_tables(decoder.rotary_emb, config, context)
        self.register_buffer("rope_cos", cos)
        self.register_buffer("rope_sin", sin)

    def state_shapes(self) -> dict[str, tuple[int, ...]]:
        cache = (1, self.kv_heads, self.context, self.head_dim)
        cross = (1, self.heads, self.tokens, self.head_dim)
        shapes = {}
        for index in range(len(self.layers)):
            shapes |= {f"key_cache_{index}": cache, f"value_cache_{index}": cache}
            shapes |= {f"cross_key_{index}": cross, f"cross_value_{index}": cross}
        return shapes

    def example_inputs(self) -> tuple[torch.Tensor, ...]:
        return (
            torch.zeros(1, self.block, dtype=torch.int32),
            torch.arange(self.block, dtype=torch.int32),
            torch.zeros(1, 1, self.block, self.context),
            torch.zeros(1, 1, 1, self.tokens),
        )

    def forward(self, input_ids, position_ids, causal_mask, cross_mask):
        x = self.embed_tokens(input_ids)
        cos = self.rope_cos[position_ids].to(x.dtype)
        sin = self.rope_sin[position_ids].to(x.dtype)
        groups = self.heads // self.kv_heads
        scaling = self.head_dim**-0.5
        for index, layer in enumerate(self.layers):
            norms = self.norms[index]
            attn = layer.self_attn
            h = norms["input_layernorm"](x)
            q = self.q_norms[index](attn.q_proj(h).reshape(1, self.block, self.heads, self.head_dim)).transpose(1, 2)
            k = self.k_norms[index](attn.k_proj(h).reshape(1, self.block, self.kv_heads, self.head_dim)).transpose(1, 2)
            v = attn.v_proj(h).reshape(1, self.block, self.kv_heads, self.head_dim).transpose(1, 2)
            q = q * cos + rotate_half(q) * sin
            k = k * cos + rotate_half(k) * sin
            keys = self.update(f"key_cache_{index}", k, position_ids).repeat_interleave(groups, dim=1)
            values = self.update(f"value_cache_{index}", v, position_ids).repeat_interleave(groups, dim=1)
            weights = torch.softmax(torch.matmul(q, keys.transpose(2, 3)) * scaling + causal_mask, dim=-1)
            x = x + attn.o_proj(torch.matmul(weights, values).transpose(1, 2).reshape(1, self.block, -1))

            cross = layer.encoder_attn
            h = norms["post_attention_layernorm"](x)
            q = self.cross_q_norms[index](cross.q_proj(h).reshape(1, self.block, self.heads, self.head_dim))
            keys = getattr(self, f"cross_key_{index}").to(x.dtype)
            values = getattr(self, f"cross_value_{index}").to(x.dtype)
            scores = torch.matmul(q.transpose(1, 2), keys.transpose(2, 3)) * scaling + cross_mask
            out = torch.matmul(torch.softmax(scores, dim=-1), values)
            x = x + cross.o_proj(out.transpose(1, 2).reshape(1, self.block, -1))

            x = x + layer.mlp(norms["final_layernorm"](x))
        return torch.argmax(self.lm_head(self.norm(x)), dim=-1).to(torch.int32)

    def update(self, name: str, new, position_ids) -> torch.Tensor:
        """Writes the block's keys or values at their positions of a cache, in place, and returns the cache.

        Core ML writes the positions of the state in place too (`slice_update`). Rewriting the whole cache at each
        step, as an earlier version did, made a Nano decoder step on the CPU take 2.0 ms instead of 1.7 ms.
        """
        cache = getattr(self, name)
        start = position_ids[0]
        cache[:, :, start : start + self.block] = new.to(torch.float16)
        return cache.to(new.dtype)


# Word times.


class WordAligner(nn.Module):
    """The word timestamp (CTC) head, for some classes only, and the word boundary head.

    Inputs: the encoder's `timestamp_states` and `boundary_states` [1, S, D], its `mel` [1, 128, T], `mel_length` [1],
    and `classes` [K], the CTC classes to score: the transcript's distinct labels and the blank.
    Outputs: `class_logits` [S, K], the logits of those classes, and `boundary_logits` [T, 2], the logits of a word
    that starts and ends at each mel frame. Rows after the valid tokens and frames are not used.

    The aligner does not normalize the CTC logits. Every alignment path takes one class in each token, so the
    log-softmax adds the same amount to every path's score and does not change the best path.
    Scoring K classes instead of all 14,965 skips most of the head's work and output.
    """

    def __init__(self, model, frames: int):
        super().__init__()
        head = model.alignment_head
        self.ctc = head.word_timestamp_head[str(head.config.word_timestamp_layer)]
        self.projector = head.projector
        self.blocks = head.word_boundary_head.blocks
        self.classifier = head.word_boundary_head.classifier
        self.register_buffer("frame_index", torch.arange(frames, dtype=torch.int32))

    def forward(self, timestamp_states, boundary_states, mel, mel_length, classes):
        weight = self.ctc.weight.squeeze(-1)[classes]
        class_logits = F.linear(timestamp_states, weight, self.ctc.bias[classes])
        frames = mel.shape[2]
        mask = (self.frame_index[:frames] < mel_length).to(mel.dtype).reshape(1, 1, -1)
        x = self.projector.encoder_projection(boundary_states).unsqueeze(2) + self.projector.subframe_embeddings
        x = x.flatten(1, 2)[:, :frames].transpose(1, 2)
        x = x + self.projector.mel_projection(mel)
        for block in self.blocks:
            x = x + block.pointwise_conv(block.activation(block.conv(self.norm(block.norm, x, mask, mel_length))))
        return class_logits[0], self.classifier(x)[0].transpose(0, 1)

    @staticmethod
    def norm(norm, x, mask, length) -> torch.Tensor:
        """The masked group norm, which has one group, over the valid frames only."""
        count = length.to(x.dtype) * x.shape[1]
        mean = (x * mask).sum(dim=(1, 2), keepdim=True) / count
        variance = (((x - mean) * mask) ** 2).sum(dim=(1, 2), keepdim=True) / count
        x = (x - mean) * torch.rsqrt(variance + norm.eps)
        return (x * norm.weight.reshape(1, -1, 1) + norm.bias.reshape(1, -1, 1)) * mask


# Tokenizers.


def tokenizers(path: Path) -> dict[str, Any]:
    """The checkpoint's text and alignment tokenizers in the form that the Swift runtime reads.

    Both are BPE tokenizers with byte fallback and no pre-tokenizer, and share SentencePiece's precompiled map of
    normalized characters. `pieces` lists each token's string by ID, with empty strings for unused IDs; `merges`
    lists the left, right, and merged IDs of each merge, flattened, in rank order.
    The runtime implements the normalizers that this function checks.
    """
    text = json.loads((path / "tokenizer.json").read_text())
    alignment = json.loads((path / "alignment_tokenizer/tokenizer.json").read_text())

    def steps(tokenizer: dict) -> list:
        return tokenizer["normalizer"]["normalizers"]

    marker = [{"type": "Prepend", "prepend": "▁"}, {"type": "Replace", "pattern": {"String": " "}, "content": "▁"}]
    expected = [
        {"type": "Replace", "pattern": {"Regex": r"[\s\x{1C}-\x{1F}]+"}, "content": " "},
        {
            "type": "Replace",
            "pattern": {"Regex": r"(?<=[\p{Nd}\p{No}])\x{066B}(?=[\p{Nd}\p{No}])"},
            "content": ".",
        },
        {
            "type": "Replace",
            "pattern": {"Regex": r"[[\p{C}\p{P}\p{S}]&&[^.]]|\.(?![\p{Nd}\p{No}])|(?<![\p{Nd}\p{No}])\."},
            "content": "",
        },
        {"type": "Strip", "strip_left": True, "strip_right": True},
    ]
    charsmap = steps(text)[0]
    assert charsmap["type"] == "Precompiled"
    assert steps(text) == [charsmap, *marker]
    assert steps(alignment) == [*expected, charsmap, *marker]

    def compact(tokenizer: dict) -> dict[str, Any]:
        model = tokenizer["model"]
        assert model["type"] == "BPE" and model["byte_fallback"] and model["fuse_unk"] and not model["ignore_merges"]
        assert tokenizer["pre_tokenizer"] is None
        vocabulary = model["vocab"]
        pieces = [""] * (max(vocabulary.values()) + 1)
        for piece, index in vocabulary.items():
            pieces[index] = piece
        merges = [(vocabulary[a], vocabulary[b], vocabulary[a + b]) for a, b in model["merges"]]
        return {
            "pieces": pieces,
            "merges": [index for merge in merges for index in merge],
            "special": sorted(token["id"] for token in tokenizer["added_tokens"] if token["special"]),
            "unknown": vocabulary[model["unk_token"]],
        }

    return {
        "characters": charsmap["precompiled_charsmap"],
        "text": compact(text),
        "alignment": compact(alignment),
    }


# Records.


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        while chunk := file.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def tree_files(root: Path) -> list[dict[str, Any]]:
    """Every file under a directory with its size and SHA-256 digest, in path order."""
    files = []
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        relative = path.relative_to(root).as_posix()
        if relative == CONVERSION_FILE or relative.startswith("."):
            continue
        files.append({"path": relative, "size": path.stat().st_size, "sha256": sha256(path)})
    return files


def environment() -> dict[str, str]:
    import coremltools
    import transformers

    xcode = subprocess.run(["xcodebuild", "-version"], capture_output=True, text=True, check=True).stdout
    return {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "coremltools": coremltools.__version__,
        "numpy": np.__version__,
        "macos": platform.mac_ver()[0],
        "xcode": " ".join(xcode.split()),
    }


def check_contract(directory: Path, record: dict[str, Any] | None = None, weights: str | None = None) -> list[str]:
    """Problems with a conversion directory's tensor contract and encoder windows."""
    problems: list[str] = []
    expected_windows: list[int] | None = None

    if record is not None:
        conversion = record.get("conversion")
        if not isinstance(conversion, dict):
            problems.append(f"{CONVERSION_FILE} has no conversion metadata")
        else:
            recorded_weights = "int8" if conversion.get("quantization") else "float16"
            if weights is not None and recorded_weights != weights:
                problems.append(f"{CONVERSION_FILE} records {recorded_weights} weights, expected {weights}")
            expected_windows = list(window_frames(weights or recorded_weights))
            if (version := conversion.get("contract_version", 1)) != CONTRACT_VERSION:
                problems.append(f"{CONVERSION_FILE} has tensor contract {version}, expected {CONTRACT_VERSION}")
            if (windows := conversion.get("windows")) != expected_windows:
                problems.append(f"{CONVERSION_FILE} has windows {windows}, expected {expected_windows}")
    elif weights is not None:
        expected_windows = list(window_frames(weights))

    config_path = directory / CONFIG_FILE
    if not config_path.is_file():
        problems.append(f"missing {CONFIG_FILE}")
        return problems
    config = json.loads(config_path.read_text())
    if not isinstance(config, dict):
        problems.append(f"{CONFIG_FILE} is not a JSON object")
        return problems
    if (version := config.get("contract_version", 1)) != CONTRACT_VERSION:
        problems.append(f"{CONFIG_FILE} has tensor contract {version}, expected {CONTRACT_VERSION}")
    audio = config.get("audio")
    windows = audio.get("windows") if isinstance(audio, dict) else None
    if expected_windows is not None:
        if windows != expected_windows:
            problems.append(f"{CONFIG_FILE} has windows {windows}, expected {expected_windows}")
    else:
        valid_windows = [list(window_frames(kind)) for kind in WINDOW_SECONDS]
        if windows not in valid_windows:
            problems.append(f"{CONFIG_FILE} has windows {windows}, expected one of {valid_windows}")
    return problems


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
