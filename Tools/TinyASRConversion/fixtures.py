# SPDX-License-Identifier: Apache-2.0
"""Write features of a synthetic signal and token searches of small random packs as a Swift test fixture.

The Swift tests of the TinyASR runtime compute the same values from the same input.
Run from this directory:

    uv run python fixtures.py ../../Tests/AnySpeechRecognizerTests/TinyASR/TinyASRFixtures/reference.json
"""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import numpy as np
from safetensors.numpy import save

import features
from transducer import Transducer

SAMPLES = 8_037
FEATURE_BINS = tuple(range(0, features.BINS, 8))
VOCABULARY, SIZE, HIDDEN, ENCODER, JOINER, DURATIONS = 40, 16, 8, 12, 20, 4
FRAMES = 60


def signal() -> np.ndarray:
    """A tone whose pitch rises, with an offset that the features remove."""
    time = np.arange(SAMPLES) / features.SAMPLE_RATE
    return (0.4 * np.sin(2 * np.pi * (200 + 1500 * time) * time) + 0.05).astype(np.float32)


def configuration(**values) -> dict:
    languages = [
        {"code": code, "fullStop": ".", "quotes": None, "own": own, "units": "word", "ends": "", "trim": ""}
        for code, own in (("aa", "x"), ("bb", "y"))
    ]
    # Tokens 14 and 15 have a character that only one language writes.
    tokens = ["<blk>", *(f"t{index}" for index in range(1, VOCABULARY))]
    tokens[14], tokens[15] = "x", "y"
    return {
        "contractVersion": 1,
        "pack": "test",
        "windows": [16],
        "languages": languages,
        "tokens": tokens,
        "sharedTokens": 16,
        "languageTokens": 12,
        "sharesFirstBlock": False,
        "speechStart": 0.5,
        "speechEnd": 0.35,
        **values,
    }


def quantized(values: np.ndarray, groups: int) -> tuple[np.ndarray, np.ndarray]:
    blocks = values.reshape(len(values), groups, -1)
    scales = np.abs(blocks).max(axis=2, keepdims=True) / 127
    return np.round(blocks / scales).astype(np.int8).reshape(values.shape), scales[:, :, 0].astype(np.float32)


def tensors(random: np.random.Generator, context: int, second: int, durations: bool) -> dict[str, np.ndarray]:
    def normal(*shape, scale=1.0):
        return (random.standard_normal(shape) * scale).astype(np.float32)

    result = {
        "decoder.embedding.weight": normal(VOCABULARY, SIZE),
        "decoder.conv.weight": normal(SIZE, 4, context - second + 1 if second else context, scale=0.5),
        "joiner.encoder_proj.weight": normal(JOINER, ENCODER, scale=0.5),
        "joiner.encoder_proj.bias": normal(JOINER, scale=0.1),
        "joiner.decoder_proj.weight": normal(JOINER, SIZE, scale=0.3),
        "joiner.decoder_proj.bias": normal(JOINER, scale=0.1),
        "joiner.output_linear.weight": normal(VOCABULARY, JOINER),
        "joiner.output_linear.bias": np.concatenate([[3], normal(VOCABULARY - 1)]).astype(np.float32),
        "lang_dec.weight": normal(2, SIZE, scale=0.3),
    }
    if second:
        result |= {
            "decoder.conv2_dw.weight": normal(SIZE, 1, second),
            "decoder.conv2_dw.bias": normal(SIZE),
            "decoder.conv2_in.weight": normal(SIZE, SIZE, scale=0.5),
            "decoder.conv2_in.bias": normal(SIZE),
            "decoder.conv2_out.weight": normal(SIZE, SIZE // 2, scale=0.5),
            "decoder.conv2_gate.g": np.array([0.4], np.float32),
            "decoder.lstm.weight_ih_l0": normal(4 * HIDDEN, SIZE, scale=0.5),
            "decoder.lstm.weight_hh_l0": normal(4 * HIDDEN, HIDDEN, scale=0.5),
            "decoder.lstm.bias_ih_l0": normal(4 * HIDDEN),
            "decoder.lstm.bias_hh_l0": normal(4 * HIDDEN),
            "decoder.lstm_proj.weight": normal(SIZE, HIDDEN),
            "decoder.lstm_gate_m.g": np.array([0.7], np.float32),
        }
    if durations:
        result |= {
            "joiner.duration_linear.weight": normal(DURATIONS, JOINER),
            "joiner.duration_linear.bias": normal(DURATIONS),
        }
    return result


def search(seed: int, context: int, second: int, durations: bool) -> dict:
    random = np.random.default_rng(seed)
    dense = tensors(random, context, second, durations)
    stored = dict(dense)
    # One quantized tensor, with two groups in each row.
    name = "decoder.embedding.weight"
    codes, scales = quantized(dense[name], 2)
    stored |= {name: codes, f"{name}.scales": scales}
    dense[name] = (codes.reshape(VOCABULARY, 2, -1) * scales[:, :, None]).reshape(VOCABULARY, SIZE).astype(np.float32)
    settings = configuration(context=context, secondConvolution=second)
    encoded = random.standard_normal((FRAMES, ENCODER)).astype(np.float32)
    return {
        "configuration": settings,
        "weights": base64.b64encode(save(stored)).decode(),
        "encoded": [round(float(value), 6) for value in encoded.ravel()],
        "tokens": [
            Transducer(dense, settings, language).greedy(encoded.round(6).astype(np.float32)) for language in range(2)
        ],
    }


def main() -> None:
    log_mel = features.log_mel(signal())
    fixture = {
        "features": {
            "samples": SAMPLES,
            "frames": len(log_mel),
            "bins": FEATURE_BINS,
            "values": [[round(float(row[column]), 4) for column in FEATURE_BINS] for row in log_mel],
        },
        "searches": [
            search(1, context=2, second=0, durations=False),
            search(2, context=6, second=4, durations=False),
            search(3, context=6, second=4, durations=True),
        ],
    }
    for item in fixture["searches"]:
        print([len(tokens) for tokens in item["tokens"]], "tokens")
    Path(sys.argv[1]).write_text(json.dumps(fixture, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
