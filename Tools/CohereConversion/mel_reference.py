# SPDX-License-Identifier: Apache-2.0
"""Write the feature extractor's features, noise, and segments of synthetic signals as a Swift test fixture.

The Swift tests of `CohereRecognizer` generate the same signals and compare with these values.
Run from this directory:

    uv run python mel_reference.py ../../Tests/AnySpeechRecognizerTests/Cohere/Fixtures/audio.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

import cohere

# A length that is not a multiple of the hop or of the 16 values that PyTorch draws at once, and one that is.
MEL_SAMPLES = (16_517, 8_000)
MEL_BINS = tuple(range(0, cohere.MEL_BINS, 8))
# Lengths of two, three, and four segments.
SEGMENT_SECONDS = (41, 80, 117)


def noise(count: int) -> np.ndarray:
    """Noise from -0.5 to 0.5 from a 32-bit linear congruential generator."""
    state = 1
    values = np.zeros(count, dtype=np.float32)
    for index in range(count):
        state = (state * 1_664_525 + 1_013_904_223) % (1 << 32)
        values[index] = (state >> 16) / 65_536 - 0.5
    return values


def main() -> None:
    from transformers import AutoProcessor

    variant = cohere.VARIANTS["2.0-nano"]
    path = cohere.snapshot(variant, cohere.DEFAULT_CACHE_DIR)
    extractor = AutoProcessor.from_pretrained(str(path)).feature_extractor

    features = []
    for count in MEL_SAMPLES:
        out = extractor(noise(count), sampling_rate=cohere.SAMPLE_RATE, return_tensors="pt")
        valid = int(out["attention_mask"].sum())
        mel = out["input_features"][0].numpy()
        frames = sorted({0, 1, 2, valid // 2, valid - 2, valid - 1})
        generator = torch.Generator().manual_seed(count)
        dither = torch.randn(count, generator=generator).tolist()
        features.append(
            {
                "sampleCount": count,
                "frameCount": valid,
                "bins": MEL_BINS,
                "frames": frames,
                "values": [[float(f"{float(mel[f, b]):.6g}") for b in MEL_BINS] for f in frames],
                "firstNoise": dither[:20],
                "lastNoise": dither[-20:],
            }
        )

    segments = []
    for seconds in SEGMENT_SECONDS:
        chunks = extractor._split_audio_chunks_energy(torch.from_numpy(noise(seconds * cohere.SAMPLE_RATE)))
        segments.append({"seconds": seconds, "lengths": [len(chunk) for chunk in chunks]})

    destination = Path(sys.argv[1])
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps({"features": features, "segments": segments}) + "\n")
    print(f"Wrote {destination}: segments {segments}")


if __name__ == "__main__":
    main()
