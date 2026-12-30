# SPDX-License-Identifier: Apache-2.0
"""Writes the parts of a TinyASR pack that run in Swift: the token search, the end-of-turn head, the language
vectors, and Silero VAD.

`weights.safetensors` keeps the integer codes and scales of the pack, so nothing is quantized again.
`tinyasr_config.json` has the settings, the languages' writing rules, and the tokens.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper
from safetensors.numpy import save_file

from pack import Pack

CONTRACT_VERSION = 1
WEIGHTS = "weights.safetensors"
CONFIGURATION = "tinyasr_config.json"
PREFIXES = ("decoder.", "joiner.", "lang_embed.", "lang_dec.", "eou_head.")
# The 16 kHz branch of Silero VAD 6 and of version 5.
VOICE_DETECTOR_PREFIXES = ("16k/", "If_0_then_branch__Inline_0__")
VOICE_DETECTOR_TENSORS = (
    "stft.forward_basis_buffer",
    *(f"encoder.{index}.reparam_conv.{kind}" for index in range(4) for kind in ("weight", "bias")),
    *(f"decoder.rnn.{kind}_{gate}" for kind in ("weight", "bias") for gate in ("ih", "hh")),
    "decoder.decoder.2.weight",
    "decoder.decoder.2.bias",
)


def voice_detector(path: Path) -> dict[str, np.ndarray]:
    found: dict[str, np.ndarray] = {}

    def visit(graph) -> None:
        for tensor in graph.initializer:
            found[tensor.name] = numpy_helper.to_array(tensor)
        for node in graph.node:
            for attribute in node.attribute:
                if attribute.type == onnx.AttributeProto.GRAPH:
                    visit(attribute.g)
                elif attribute.type == onnx.AttributeProto.TENSOR and node.op_type == "Constant":
                    found[node.output[0]] = numpy_helper.to_array(attribute.t)

    visit(onnx.load(path).graph)
    for prefix in VOICE_DETECTOR_PREFIXES:
        if prefix + VOICE_DETECTOR_TENSORS[0] in found:
            return {f"vad.{name}": found[prefix + name].astype(np.float32) for name in VOICE_DETECTOR_TENSORS}
    raise ValueError(f"{path} is not Silero VAD version 5 or 6.")


def weights(pack: Pack, detector: Path) -> dict[str, np.ndarray]:
    tensors = voice_detector(detector)
    for name, tensor in pack.tensors.items():
        if not name.startswith(PREFIXES):
            continue
        if tensor.values is not None:
            tensors[name] = tensor.values.astype(np.float32)
        else:
            codes, scales = tensor.blocks()
            tensors[name] = codes.reshape(tensor.shape)
            tensors[f"{name}.scales"] = scales.astype(np.float32)
    return {name: np.ascontiguousarray(value) for name, value in tensors.items()}


def _language(pack: Pack, index: int) -> dict:
    prefix = f"lang.{index}"
    quotes = pack.text.get(f"{prefix}.quotes")
    units = "khmer" if pack.settings.get(f"{prefix}.syllables") else "word"
    return {
        "code": pack.text[prefix],
        "fullStop": pack.text.get(f"{prefix}.full_stop", ".")[0],
        "quotes": list(quotes[:2]) if quotes else None,
        "own": pack.text.get(f"{prefix}.own", ""),
        "units": pack.text.get(f"{prefix}.units", units),
        "ends": pack.text.get(f"{prefix}.ends", ""),
        "trim": pack.text.get(f"{prefix}.trim", ""),
    }


def configuration(pack: Pack, name: str, windows: list[int]) -> dict:
    start = float(pack.text.get("vad_on", 0.5))
    end = float(pack.text.get("vad_off", start * 0.7 if "vad_on" in pack.text else 0.35))
    second = pack.settings.get("dec_conv2_k", 0)
    return {
        "contractVersion": CONTRACT_VERSION,
        "pack": name,
        "windows": windows,
        "languages": [_language(pack, index) for index in range(pack.settings["n_langs"])],
        "tokens": pack.pieces,
        "sharedTokens": pack.settings["shared"],
        "languageTokens": pack.settings["lang_size"],
        "sharesFirstBlock": pack.settings.get("first_block_all", 1) != 0,
        "context": pack.settings["context"],
        "secondConvolution": second if second > 1 else 0,
        "speechStart": start,
        "speechEnd": end,
    }


def write(pack: Pack, name: str, windows: list[int], detector: Path, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    save_file(weights(pack, detector), directory / WEIGHTS)
    (directory / WEIGHTS).chmod(0o644)
    text = json.dumps(configuration(pack, name, windows), ensure_ascii=False, indent=1)
    (directory / CONFIGURATION).write_text(text + "\n", encoding="utf-8")
