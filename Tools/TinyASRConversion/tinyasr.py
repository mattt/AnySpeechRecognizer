# SPDX-License-Identifier: Apache-2.0
"""The pinned sources, file names, and shared helpers of the TinyASR conversion."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import platform
from importlib.metadata import version
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download

REPOSITORY = "TelegramMessenger/TinyASR"
REVISION = "72d3693c9cebc8e41cdcf687e4d3c7f7dab0c92e"
RUNTIME_REPOSITORY = "https://github.com/dkaraush/tinyasr"
RUNTIME_REVISION = "ded454fb883c967cbb970a866170ada4b7f85fc9"
APP_REPOSITORY = "https://github.com/mattt/AnySpeechRecognizer"
PUBLISHED_REPOSITORY = "mattt/tinyasr-coreml"
LICENSE = "Apache-2.0"
LICENSE_URL = "https://www.apache.org/licenses/LICENSE-2.0"

PACKS = (
    *("am", "ar", "be", "bg-sr-hr-bs-sl-mk", "bn", "el", "en-es-it-pt", "en-fa", "en-km", "en-ru-uk", "fa", "fr-de"),
    *("gu-bn-pa-si-or-as", "he", "hi-mr-ur", "hu-fi-et", "id-ms", "ja", "ka-hy", "kk-ky", "ko", "ku", "lt-lv", "mn"),
    *("my", "nl-sv-no-da-is-af", "pl-cs-sk", "ro-sq", "ta-te-kn-ml", "tg", "th-lo", "tk", "tr-az", "tt-ba", "uz"),
    *("vi", "yue", "zh"),
)

ENCODER = "AudioEncoder.mlmodelc"
CONVERSION = "conversion.json"
MODEL_CARD = "README.md"
LICENSE_FILE = "LICENSE"
NOTICE_FILE = "NOTICE"

TOOL_DIRECTORY = Path(__file__).resolve().parent
BUILD_DIRECTORY = Path(os.environ.get("TINYASR_BUILD_DIR", TOOL_DIRECTORY / "build"))
CACHE_DIRECTORY = BUILD_DIRECTORY / "cache"
REPORTS_DIRECTORY = BUILD_DIRECTORY / "reports"

# The digest of each unpacked file of the pinned revision, and the languages of each pack.
SOURCES: dict[str, dict[str, Any]] = json.loads((TOOL_DIRECTORY / "sources.json").read_text())

# The lengths of the encoder's windows in frames of 20 ms. A length is a multiple of 16. 256 and 512 hold pieces of
# 5 and 10 seconds, 1088 holds the longest usual piece of 20 seconds with its silence, and 1536 holds the 30 seconds
# that the end-of-turn head can read.
WINDOWS = (256, 512, 1088, 1536)


def download(name: str, cache: Path = CACHE_DIRECTORY) -> Path:
    """The unpacked file `models/<name>.gz` of the pinned revision. Its digest is checked for every use."""
    destination = cache / name
    if not destination.exists():
        packed = hf_hub_download(REPOSITORY, f"models/{name}.gz", revision=REVISION, local_dir=cache / "download")
        partial = destination.with_suffix(".partial")
        partial.write_bytes(gzip.decompress(Path(packed).read_bytes()))
        partial.replace(destination)
        Path(packed).unlink()
    if (digest := sha256(destination)) != SOURCES[name]["sha256"]:
        raise SystemExit(f"error: {destination} has the digest {digest}, which is not the pinned one; delete the file")
    return destination


def attribution(pack: str) -> str:
    return (
        f"TinyASR language pack {pack} by its authors (https://huggingface.co/{REPOSITORY}), "
        f"licensed under the Apache License, Version 2.0 ({LICENSE_URL}). "
        "Converted to Core ML by AnySpeechRecognizer: the audio encoder is a Core ML model with the pack's INT4 "
        "weights, and the other weights are in a separate file. "
        "Includes the weights of Silero VAD by Silero Team (https://github.com/snakers4/silero-vad), "
        "licensed under the MIT License."
    )


def environment() -> dict[str, str]:
    names = ("coremltools", "torch", "numpy", "onnx", "safetensors")
    return {"python": platform.python_version(), "macos": platform.mac_ver()[0], **{n: version(n) for n in names}}


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def tree_files(directory: Path, excluded: tuple[str, ...] = (CONVERSION, MODEL_CARD)) -> list[dict[str, Any]]:
    """The path, size, and digest of every file, without the record and the card."""
    paths = sorted(path for path in directory.rglob("*") if path.is_file())
    entries = [(str(path.relative_to(directory)), path) for path in paths]
    return [
        {"path": name, "size": path.stat().st_size, "sha256": sha256(path)}
        for name, path in entries
        if name not in excluded
    ]


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
