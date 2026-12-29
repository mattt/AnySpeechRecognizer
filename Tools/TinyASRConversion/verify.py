# SPDX-License-Identifier: Apache-2.0
"""Verify a converted TinyASR pack against PyTorch in float32 and against TinyASR's Rust runtime.

Usage:
    uv run python verify.py --pack en-es-it-pt --runtime ~/src/tinyasr clip.flac=en clip2.flac=es
    uv run python verify.py --pack en-es-it-pt --units CPU_AND_GPU CPU_ONLY CPU_AND_NE clip.flac=en

For each clip, which must fit the longest window, the verifier checks:

1. Features: the NumPy features against the runtime's.
2. PyTorch: the encoder in float32, with the shipped weights, against the runtime in float32.
3. Core ML: the encoder in the shortest window that holds the clip, and with `--every-window` in every longer one,
   on each set of compute units, against PyTorch.
4. Tokens: the greedy search on each encoder output, against the search on the reference encoder output.

Without `--runtime`, PyTorch is the reference. The report goes to build/reports/verify-<pack>.json.
The exit status is 1 if an output is far from the reference. A difference in tokens is reported, not hidden.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import coremltools as ct
import numpy as np
import torch
from safetensors.numpy import load_file

import features
import pack as packs
import reference
import runtime
import tinyasr
from convert import function_name, make_encoder
from transducer import Transducer

UNITS = ["CPU_ONLY", "CPU_AND_GPU", "CPU_AND_NE", "ALL"]
# The largest relative error of an encoder output that is not a failure.
TOLERANCE = 0.05
# Silence after a clip, as the runtime adds it.
TAIL = 12_800


def relative_error(actual: np.ndarray, expected: np.ndarray) -> float:
    return float(np.sqrt(np.mean((actual - expected) ** 2) / np.mean(expected**2)))


def dense_tensors(directory: Path) -> dict[str, np.ndarray]:
    stored = load_file(directory / runtime.WEIGHTS)
    tensors = {}
    for name, value in stored.items():
        if name.endswith(".scales"):
            continue
        if value.dtype == np.int8:
            scales = stored[f"{name}.scales"]
            rows = value.reshape(len(value), -1).astype(np.float32)
            value = (rows * np.repeat(scales, rows.shape[1] // scales.shape[1], axis=1)).reshape(value.shape)
        tensors[name] = value
    return tensors


def inputs(log_mel: np.ndarray, language: np.ndarray, frames: int) -> dict[str, np.ndarray]:
    """The encoder's inputs for features [T, 80] in a window. The padding is zero."""
    padded = np.zeros((1, 2 * frames + 7, features.BINS), np.float32)
    count = min(len(log_mel), padded.shape[1])
    padded[0, :count] = log_mel[:count]
    valid = (np.arange(frames) < (len(log_mel) - 7) // 2).astype(np.float32)
    return {"features": padded, "language": language.reshape(1, 1, -1), "valid": valid[None]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--pack", choices=tinyasr.PACKS, required=True)
    parser.add_argument("--artifacts", type=Path, help="Default: build/<pack>.")
    parser.add_argument("--runtime", type=Path, help="A clone of the Rust runtime at its pinned revision.")
    parser.add_argument("--units", nargs="+", choices=UNITS, default=["CPU_AND_GPU", "CPU_ONLY"])
    parser.add_argument("--every-window", action="store_true")
    parser.add_argument("audio", nargs="+", type=reference.parse_audio, metavar="FILE=LANGUAGE")
    arguments = parser.parse_args()
    artifacts = arguments.artifacts or tinyasr.BUILD_DIRECTORY / arguments.pack
    record = json.loads((artifacts / tinyasr.CONVERSION).read_text())
    if record["files"] != tinyasr.tree_files(artifacts):
        print(f"error: {artifacts} does not match its {tinyasr.CONVERSION}", file=sys.stderr)
        return 1
    configuration = json.loads((artifacts / runtime.CONFIGURATION).read_text())
    codes = [language["code"] for language in configuration["languages"]]
    windows = configuration["windows"]
    tensors = dense_tensors(artifacts)
    clips = []
    for index, (path, language) in enumerate(arguments.audio):
        if language not in codes:
            parser.error(f"{path}: the pack has the languages {', '.join(codes)}")
        audio = np.concatenate([reference.load_audio(path), np.zeros(TAIL, np.float32)])
        clips.append((f"{index:03}-{path.stem}", language, audio))

    rust = {}
    work = tinyasr.BUILD_DIRECTORY / "reference-work" / arguments.pack
    if arguments.runtime:
        binary = reference.build(arguments.runtime.expanduser().resolve())
        rust = {result["id"]: result for result in reference.run(binary, "parts", arguments.pack, clips, work)}

    pack = packs.read(tinyasr.download(f"{arguments.pack}.tzf"))
    encoder = make_encoder(pack, max(windows))
    rows, prepared = {}, []
    for name, language, audio in clips:
        log_mel = features.log_mel(audio)
        valid = (len(log_mel) - 7) // 2
        if valid > max(windows):
            parser.error(f"{name} is longer than the longest window")
        search = Transducer(tensors, configuration, codes.index(language))
        values = inputs(log_mel, tensors["lang_embed.weight"][codes.index(language)], -(-valid // 16) * 16)
        with torch.no_grad():
            output = encoder(*(torch.from_numpy(value) for value in values.values()))[0].numpy()[: (valid + 1) // 2]
        row = {"language": language, "seconds": len(audio) / 16_000}
        expected = output
        if name in rust:
            expected = np.fromfile(work / f"{name}.encoded", np.float32).reshape(output.shape)
            theirs = np.fromfile(work / f"{name}.features", np.float32).reshape(log_mel.shape)
            row["features_max_difference"] = float(np.abs(theirs - log_mel).max())
            row["pytorch_error"] = relative_error(output, expected)
            row["pytorch_tokens"] = search.greedy(output) == rust[name]["greedy"]
            row["search_tokens"] = search.greedy(expected) == rust[name]["greedy"]
        rows[name] = row
        prepared.append((name, log_mel, values["language"], valid, output, search, search.greedy(expected)))

    failed = False
    summary = {}
    for units in arguments.units:
        models = {}
        results = []
        started = time.monotonic()
        for name, log_mel, language, valid, output, search, tokens in prepared:
            fitting = [frames for frames in windows if frames >= valid]
            for frames in fitting if arguments.every_window else fitting[:1]:
                if frames not in models:
                    models[frames] = ct.models.CompiledMLModel(
                        str(artifacts / tinyasr.ENCODER),
                        compute_units=getattr(ct.ComputeUnit, units),
                        function_name=function_name(frames),
                    )
                half = {k: v.astype(np.float16) for k, v in inputs(log_mel, language, frames).items()}
                predicted = models[frames].predict(half)["encoded"][0, : (valid + 1) // 2].astype(np.float32)
                error = relative_error(predicted, output)
                actual = search.greedy(predicted)
                result = {
                    "window": frames,
                    "error": error,
                    "same_tokens": [t[0] for t in actual] == [t[0] for t in tokens],
                    "same_frames": actual == tokens,
                }
                results.append(result)
                rows[name].setdefault(units, []).append(result)
        errors = [result["error"] for result in results]
        summary[units] = {
            "runs": len(results),
            "mean_error": float(np.mean(errors)),
            "max_error": float(np.max(errors)),
            "same_tokens": sum(result["same_tokens"] for result in results),
            "same_tokens_and_frames": sum(result["same_frames"] for result in results),
            "seconds": round(time.monotonic() - started, 1),
        }
        failed |= not max(errors) <= TOLERANCE
    if rust:
        summary["reference"] = {
            "clips": len(rows),
            "features_max_difference": max(row["features_max_difference"] for row in rows.values()),
            "pytorch_max_error": max(row["pytorch_error"] for row in rows.values()),
            "pytorch_same_tokens": sum(row["pytorch_tokens"] for row in rows.values()),
            "search_same_tokens": sum(row["search_tokens"] for row in rows.values()),
        }
        failed |= summary["reference"]["pytorch_max_error"] > 1e-3
    report = {"pack": arguments.pack, "tools": tinyasr.environment(), "summary": summary, "clips": rows}
    tinyasr.write_json(tinyasr.REPORTS_DIRECTORY / f"verify-{artifacts.name}.json", report)
    print(json.dumps(summary, indent=2))
    print("FAILED" if failed else "passed")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
