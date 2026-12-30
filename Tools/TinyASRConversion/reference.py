# SPDX-License-Identifier: Apache-2.0
"""Build and run TinyASR's Rust runtime as the reference for the conversion.

Usage:
    uv run python reference.py --runtime ~/src/tinyasr --pack en-es-it-pt clip.flac=en

`--runtime` is a clone of https://github.com/dkaraush/tinyasr at the revision in tinyasr.py. The script builds a copy
of its crate in `build/reference` with a small module that exposes the features, the encoder output, and the tokens.
It prints the words of each recording. verify.py uses the parts.

The runtime rounds the activations of its INT8 kernels. With `TINYASR_KERNEL=f32`, which this script sets unless
`--shipped-kernels` is given, it computes in float32, so that the difference to a conversion is the conversion's own.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import soundfile

import tinyasr

SOURCES = tinyasr.TOOL_DIRECTORY / "reference"
CRATE = tinyasr.BUILD_DIRECTORY / "reference"


def load_audio(path: Path) -> np.ndarray:
    audio, rate = soundfile.read(str(path), dtype="float32", always_2d=True)
    if rate != 16_000:
        raise SystemExit(f"error: {path} is not 16 kHz")
    return np.ascontiguousarray(audio.mean(axis=1))


def parse_audio(argument: str) -> tuple[Path, str]:
    path, separator, language = argument.rpartition("=")
    if not separator:
        raise argparse.ArgumentTypeError(f"{argument} has no language, such as clip.flac=en")
    return Path(path).expanduser(), language


def build(runtime: Path) -> Path:
    git = ["git", "-C", str(runtime), "rev-parse", "HEAD"]
    revision = subprocess.run(git, check=True, capture_output=True, text=True).stdout.strip()
    if revision != tinyasr.RUNTIME_REVISION:
        raise SystemExit(f"error: {runtime} is at {revision}, not at {tinyasr.RUNTIME_REVISION}")
    if CRATE.exists():
        shutil.rmtree(CRATE / "src", ignore_errors=True)
    shutil.copytree(runtime / "src", CRATE / "src")
    shutil.copy2(runtime / "Cargo.toml", CRATE / "Cargo.toml")
    shutil.copy2(runtime / "README.md", CRATE / "README.md")
    library = CRATE / "src/lib.rs"
    library.write_text(library.read_text().replace("\nmod session;", "\nmod oracle;\nmod session;", 1))
    shutil.copy2(SOURCES / "oracle.rs", CRATE / "src/oracle.rs")
    (CRATE / "src/bin").mkdir(exist_ok=True)
    shutil.copy2(SOURCES / "main.rs", CRATE / "src/bin/reference.rs")
    subprocess.run(["cargo", "build", "--release", "--bin", "reference"], cwd=CRATE, check=True)
    return CRATE / "target/release/reference"


def run(
    binary: Path, mode: str, pack: str, clips: list[tuple[str, str, np.ndarray]], work: Path, *, shipped: bool = False
) -> list[dict]:
    """The runtime's output for (identifier, language, samples), with its arrays in `work`."""
    work.mkdir(parents=True, exist_ok=True)
    lines = []
    for name, language, samples in clips:
        path = work / f"{name}.f32"
        samples.astype("<f4").tofile(path)
        lines.append(f"{name}\t{language}\t{path}")
    (work / "list.tsv").write_text("\n".join(lines) + "\n")
    models = [str(tinyasr.download(f"{pack}.tzf")), str(tinyasr.download("silero_vad.onnx"))]
    environment = {**os.environ, "TINYASR_KERNEL": "" if shipped else "f32"}
    command = [str(binary), mode, *models, str(work / "list.tsv"), str(work)]
    output = subprocess.run(command, check=True, capture_output=True, text=True, env=environment).stdout
    return [json.loads(line) for line in output.splitlines()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--pack", choices=tinyasr.PACKS, required=True)
    parser.add_argument("--shipped-kernels", action="store_true", help="Use the runtime's INT8 kernels.")
    parser.add_argument("audio", nargs="+", type=parse_audio, metavar="FILE=LANGUAGE")
    arguments = parser.parse_args()
    binary = build(arguments.runtime.expanduser().resolve())
    clips = [(f"{i}-{path.stem}", language, load_audio(path)) for i, (path, language) in enumerate(arguments.audio)]
    work = tinyasr.BUILD_DIRECTORY / "reference-work"
    for result in run(binary, "file", arguments.pack, clips, work, shipped=arguments.shipped_kernels):
        print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
