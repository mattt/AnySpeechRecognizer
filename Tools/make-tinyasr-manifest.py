#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Print the built-in TinyASR model manifests as Swift source.

Usage:
    uv run Tools/make-tinyasr-manifest.py --revision <commit> en-es-it-pt bn \
        > Sources/AnySpeechRecognizer/TinyASR/TinyASRModelManifest+BuiltIn.swift

Then run `mise run format`,
because swift-format sets the final layout of the generated source.

Without arguments, the script prints a table with no manifests, so that every pack loads only
from a staged directory. The published repository has a folder for each pack, and each manifest
lists the files of one folder, so that an installation downloads one pack.
The sizes and digests come from the folder's conversion.json at the pinned commit,
and they must match the sizes, and the digests of Git LFS files, in the Hugging Face API.
The conversion must come from the digests in TinyASRConversion/sources.json,
and have the release windows and exactly the files of a pack, with its LICENSE and NOTICE.
The script never downloads model weights.
"""

import argparse
import json
import re
import sys
import urllib.request
from pathlib import Path

HUB = "https://huggingface.co"
REPOSITORY = "mattt/tinyasr-coreml"
SOURCE = "TelegramMessenger/TinyASR"
SOURCE_REVISION = "72d3693c9cebc8e41cdcf687e4d3c7f7dab0c92e"
# The files that the runtime reads; it must match `TinyASRConfiguration.supportedContractVersion`.
CONTRACT_VERSION = 1
WINDOWS = [256, 512, 1088, 1536]
ENCODER_FILES = [
    "analytics/coremldata.bin", "coremldata.bin", "metadata.json", "model.mil", "weights/weight.bin",
]
FILES = {f"AudioEncoder.mlmodelc/{name}" for name in ENCODER_FILES} | {
    "LICENSE", "NOTICE", "tinyasr_config.json", "weights.safetensors",
}
SOURCES = json.loads((Path(__file__).parent / "TinyASRConversion/sources.json").read_text())


def fetch(url):
    request = urllib.request.Request(url, headers={"User-Agent": "make-tinyasr-manifest"})
    with urllib.request.urlopen(request) as response:
        return response.read(), response.headers


def published(revision, pack):
    """The size and, for Git LFS files, the digest of each file in the pack's folder."""
    url = f"{HUB}/api/models/{REPOSITORY}/tree/{revision}/{pack}?recursive=true&expand=true"
    files = {}
    while url:
        body, headers = fetch(url)
        for entry in json.loads(body):
            if entry["type"] == "file":
                files[entry["path"]] = (entry["size"], (entry.get("lfs") or {}).get("oid"))
        match = re.search(r'<([^>]+)>;\s*rel="next"', headers.get("Link") or "")
        url = match.group(1) if match else None
    return files


def render(revision, pack):
    record = json.loads(fetch(f"{HUB}/{REPOSITORY}/resolve/{revision}/{pack}/conversion.json")[0])
    source = record["source"]
    if (record["pack"], source["repository"], source["revision"]) != (pack, SOURCE, SOURCE_REVISION):
        sys.exit(f"error: {pack} at {revision} is not a conversion of the pinned source")
    if record["conversion"]["contract_version"] != CONTRACT_VERSION:
        sys.exit(f"error: {pack} has another contract version than {CONTRACT_VERSION}")
    conversion = record["conversion"]
    pins = {name: SOURCES[name]["sha256"] for name in (f"{pack}.tzf", "silero_vad.onnx")}
    if source["sha256"] != pins or conversion["languages"] != SOURCES[f"{pack}.tzf"]["languages"]:
        sys.exit(f"error: {pack} was not converted from the pinned files")
    if conversion["weights"] != "shipped" or conversion["windows"] != WINDOWS:
        sys.exit(f"error: {pack} does not have the shipped weights and the release windows")
    if {entry["path"] for entry in record["files"]} != FILES:
        sys.exit(f"error: {pack} does not have exactly the files of a pack")
    present = published(revision, pack)
    lines = []
    for entry in record["files"]:
        path = f"{pack}/{entry['path']}"
        size, digest = present.get(path, (None, None))
        if size != entry["size"] or digest not in (None, entry["sha256"]):
            sys.exit(f"error: {path} does not match the pack's conversion.json")
        lines += [
            f'.init(path: "{path}",',
            f'size: {entry["size"]:_}, sha256: "{entry["sha256"]}"),',
        ]
    print(f"{pack}: {len(record['files'])} files", file=sys.stderr)
    return "\n".join([f'"{pack}": .init(pack: "{pack}", revision: "{revision}", files: [', *lines, "]),"])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--revision", help="The 40-character commit of the published repository.")
    parser.add_argument("packs", nargs="*", metavar="PACK")
    arguments = parser.parse_args()
    if arguments.packs and not re.fullmatch(r"[0-9a-f]{40}", arguments.revision or ""):
        parser.error("the revision must be a 40-character commit hash")
    entries = [render(arguments.revision, pack) for pack in sorted(set(arguments.packs))]
    options = ["--revision", arguments.revision, *sorted(set(arguments.packs))] if entries else []
    print("// Generated by Tools/make-tinyasr-manifest.py. Do not edit.")
    print("//", " ".join(["uv run Tools/make-tinyasr-manifest.py", *options]))
    print("\nextension TinyASRModelManifest {")
    print("    /// The manifests of the published conversions, by pack.")
    print("    /// Packs without a manifest load only from a staged directory.")
    print("    static let builtIn: [String: TinyASRModelManifest] = [", end="")
    print("\n".join(["", *entries, "]"]) if entries else ":]")
    print("}")


if __name__ == "__main__":
    main()
