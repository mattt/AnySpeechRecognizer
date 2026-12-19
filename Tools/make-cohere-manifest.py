#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Print the built-in Cohere Transcribe model manifests as Swift source.

Usage:
    uv run Tools/make-cohere-manifest.py 2.0-nano@<revision> \
        > Sources/AnySpeechRecognizer/Cohere/CohereModelManifest+BuiltIn.swift

Then run `mise run format`,
because swift-format sets the final layout of the generated source.

Without arguments, the script prints a table with no manifests, so that every variant loads only
from a staged directory. Each argument pins one variant's published repository to a 40-character
commit; omit `@<revision>` to resolve the repository's current `main` commit.
The manifest lists the compiled models, the tokenizers, the configuration, and the license
and notice files, which must match the repository's conversion.json,
and the conversion must have the tensor contract that the runtime reads.
The script reads sizes and SHA-256 digests of Git LFS files from the Hugging Face API.
It downloads only small non-LFS files to hash them and refuses files over 8 MiB,
so it never downloads model weights.
"""

import argparse
import hashlib
import json
import re
import sys
import urllib.parse
import urllib.request

HUB = "https://huggingface.co"
NON_LFS_LIMIT = 8 * 1024 * 1024
COMPONENTS = {
    "encoder": "AudioEncoder.mlmodelc",
    "decoder": "TextDecoder.mlmodelc",
    "aligner": "WordAligner.mlmodelc",
    "tokenizers": "tokenizers.json",
    "configuration": "cohere_transcribe_config.json",
}
LICENSE_FILES = ("LICENSE", "NOTICE")
# The tensor interface that the runtime reads; it must match `CohereConfiguration.contractVersion`.
CONTRACT_VERSION = 2
PRESETS = {
    "2.0": {
        "case": "transcribe2",
        "identifier": "cohere-transcribe-2.0",
        "repository": "mattt/cohere-transcribe-2.0-coreml",
        "title": "Cohere Transcribe 2",
        "source": "CohereLabs/cohere-transcribe-2.0",
        "source_revision": "48365bd792a8542f8a833ee468c261106a9dc80d",
    },
    "2.0-nano": {
        "case": "transcribe2Nano",
        "identifier": "cohere-transcribe-2.0-nano",
        "repository": "mattt/cohere-transcribe-2.0-nano-coreml",
        "title": "Cohere Transcribe 2 Nano",
        "source": "CohereLabs/cohere-transcribe-2.0-nano",
        "source_revision": "5c711e69110b7a9759876fe2e1ad4d831ab7bdc8",
    },
}


def attribution(preset, record):
    """The attribution, with the weights that the published conversion record names."""
    stored = (
        "weights are stored in float16, and weights of large encoder and decoder layers are quantized to int8."
        if record["conversion"]["quantization"]
        else "and encoder and decoder weights are stored in float16."
    )
    return (
        f"{preset['title']} by Cohere and Cohere Labs "
        f"(https://huggingface.co/{preset['source']}), licensed under the Apache License, "
        "Version 2.0 (https://www.apache.org/licenses/LICENSE-2.0). "
        "Converted to Core ML by AnySpeechRecognizer "
        f"(https://huggingface.co/{preset['repository']}): the model is split into an audio encoder, "
        f"a text decoder with a KV cache, and a word aligner, {stored}"
    )


def fetch(url):
    request = urllib.request.Request(url, headers={"User-Agent": "make-cohere-manifest"})
    with urllib.request.urlopen(request) as response:
        return response.read(), dict(response.headers)


def resolve_revision(repository):
    body, _ = fetch(f"{HUB}/api/models/{repository}")
    return json.loads(body)["sha"]


def list_files(repository, revision):
    url = f"{HUB}/api/models/{repository}/tree/{revision}?recursive=true&expand=true"
    entries = []
    while url:
        body, headers = fetch(url)
        entries.extend(json.loads(body))
        link = headers.get("Link") or headers.get("link") or ""
        match = re.search(r'<([^>]+)>;\s*rel="next"', link)
        url = match.group(1) if match else None
    return [entry for entry in entries if entry["type"] == "file"]


def digest(repository, revision, entry):
    size = int(entry["size"])
    lfs = entry.get("lfs")
    if lfs:
        if int(lfs["size"]) != size:
            sys.exit(f"error: {entry['path']} LFS size does not match its tree size")
        return size, lfs["oid"]
    if size > NON_LFS_LIMIT:
        sys.exit(f"error: {entry['path']} is not stored in LFS and exceeds {NON_LFS_LIMIT} bytes")
    quoted = urllib.parse.quote(entry["path"])
    body, _ = fetch(f"{HUB}/{repository}/resolve/{revision}/{quoted}")
    if len(body) != size:
        sys.exit(f"error: {entry['path']} has {len(body)} bytes; the API reports {size}")
    return size, hashlib.sha256(body).hexdigest()


def pinned_files(repository, revision):
    """Every file of the components and the license files, with sizes and digests."""
    wanted = []
    for entry in list_files(repository, revision):
        path = entry["path"]
        top = path.split("/")[0]
        if top in COMPONENTS.values() or path in LICENSE_FILES:
            wanted.append(entry)
    found = {entry["path"].split("/")[0] for entry in wanted}
    missing = [name for name in (*COMPONENTS.values(), *LICENSE_FILES) if name not in found]
    if missing:
        sys.exit(f"error: {repository}@{revision} lacks {', '.join(missing)}")
    return sorted((entry["path"], *digest(repository, revision, entry)) for entry in wanted)


def conversion_record(name, preset, revision, files):
    """The published conversion record, which must be of this variant and describe these files."""
    repository = preset["repository"]
    body, _ = fetch(f"{HUB}/{repository}/resolve/{revision}/conversion.json")
    record = json.loads(body)
    source = {"repository": preset["source"], "revision": preset["source_revision"]}
    if record.get("variant") != name or record.get("source") != source:
        sys.exit(
            f"error: {repository}@{revision} is a conversion of variant {record.get('variant')} "
            f"from {record.get('source')}, not of {name} from {source}"
        )
    recorded = {(entry["path"], entry["size"], entry["sha256"]) for entry in record["files"]}
    if different := recorded ^ set(files):
        paths = ", ".join(sorted({path for path, _, _ in different}))
        sys.exit(f"error: {repository}@{revision} does not match its conversion.json: {paths}")
    if (version := record["conversion"].get("contract_version", 1)) != CONTRACT_VERSION:
        sys.exit(
            f"error: {repository}@{revision} has tensor contract {version}, "
            f"and the runtime reads contract {CONTRACT_VERSION}"
        )
    return record


def swift_string(value):
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def wrap(text, width):
    lines, current = [], ""
    for word in text.split(" "):
        candidate = f"{current} {word}" if current else word
        if current and len(candidate) > width:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


def render(name, preset, revision):
    repository = preset["repository"]
    files = pinned_files(repository, revision)
    record = conversion_record(name, preset, revision, files)
    print(
        f"{repository}@{revision}: {len(files)} files, {sum(f[1] for f in files)} bytes",
        file=sys.stderr,
    )
    out = [
        f"    /// AnySpeechRecognizer's Core ML conversion of {preset['title']}.",
        f"    static let {preset['case']} = CohereModelManifest(",
        f"        identifier: {swift_string(preset['identifier'])},",
        f"        repository: {swift_string(repository)},",
        f"        revision: {swift_string(revision)},",
        f"        contractVersion: {CONTRACT_VERSION},",
        "        files: [",
    ]
    for path, size, sha256 in files:
        # Keep lines short; `mise run format` sets the final layout.
        line = f"                path: {swift_string(path)}, size: {size:_},"
        if len(line) > 100:
            line = f"                path: {swift_string(path)},\n                size: {size:_},"
        out += ["            .init(", line, f"                sha256: {swift_string(sha256)}),"]
    out += ["        ],", '        license: "Apache-2.0",', '        attribution: """']
    lines = wrap(attribution(preset, record), 84)
    for index, line in enumerate(lines):
        out.append(f"            {line}" + (" \\" if index < len(lines) - 1 else ""))
    out += ['            """', "    )"]
    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "variants",
        nargs="*",
        metavar="variant[@revision]",
        help=f"one of {', '.join(PRESETS)}, optionally pinned to a 40-character commit",
    )
    arguments = parser.parse_args()
    pinned = []
    for argument in arguments.variants:
        name, _, revision = argument.partition("@")
        if name not in PRESETS:
            parser.error(f"unknown variant {name!r}")
        preset = PRESETS[name]
        revision = revision or resolve_revision(preset["repository"])
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            parser.error(f"{argument}: the revision must be a 40-character commit hash")
        pinned.append((name, preset, revision))

    command = " ".join(["uv run Tools/make-cohere-manifest.py", *(f"{n}@{r}" for n, _, r in pinned)])
    entries = ", ".join(f".{preset['case']}: .{preset['case']}" for _, preset, _ in pinned) or ":"
    out = [
        "// Generated by Tools/make-cohere-manifest.py. Do not edit.",
        f"// {command}",
        "",
        "extension CohereModelManifest {",
        "    /// The manifests of the published conversions, by variant.",
        "    /// Variants without a manifest load only from a staged directory.",
        f"    static let builtIn: [CohereSpeechModel.Variant: CohereModelManifest] = [{entries}]",
    ]
    for name, preset, revision in pinned:
        out += ["", render(name, preset, revision)]
    out.append("}")
    print("\n".join(out))


if __name__ == "__main__":
    main()
