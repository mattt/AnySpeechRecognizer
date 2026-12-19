# SPDX-License-Identifier: Apache-2.0
"""Check a package from package.py and print the commands that would publish it.

This script never uploads or creates anything on Hugging Face.
It re-hashes every file that conversion.json lists, checks that the package contains nothing
else, hidden or not, except conversion.json and the model card, checks the license, notice, and card,
and prints `hf` commands for a maintainer to review and run by hand.

Usage:
    uv run python upload_dry_run.py --variant 2.0-nano --package /tmp/cohere-2.0-nano-publish
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import sys
from pathlib import Path

import cohere
from package import license_text

# The generated manifests, whose header records the variants and commits that they pin.
BUILT_IN_MANIFESTS = "Sources/AnySpeechRecognizer/Cohere/CohereModelManifest+BuiltIn.swift"


def check(package: Path, variant: cohere.Variant) -> tuple[list[str], dict]:
    problems: list[str] = []
    record = json.loads((package / cohere.CONVERSION_FILE).read_text())
    if record.get("variant") != variant.name:
        problems.append(f"conversion.json describes variant {record.get('variant')!r}")
    if record.get("source") != {"repository": variant.repo, "revision": variant.revision}:
        problems.append(f"conversion.json names the source {record.get('source')}")

    conversion = record.get("conversion")
    weights = "int8" if isinstance(conversion, dict) and conversion.get("quantization") else "float16"
    if record.get("attribution") != cohere.attribution(variant, weights):
        problems.append(f"the attribution does not describe {weights} weights")
    problems.extend(cohere.check_contract(package, record, weights))

    # Every listed file, and nothing else.
    listed = {entry["path"]: entry for entry in record["files"]}
    actual = {e["path"]: e for e in cohere.tree_files(package) if e["path"] != cohere.MODEL_CARD_FILE}
    for path in sorted(set(listed) | set(actual)):
        if path not in actual:
            problems.append(f"missing {path}")
        elif path not in listed:
            problems.append(f"unlisted {path}")
        elif listed[path] != actual[path]:
            problems.append(f"digest mismatch {path}")
    # `hf upload` sends the whole directory, including what tree_files leaves out.
    for path in sorted(package.rglob("*")):
        relative = path.relative_to(package)
        if any(part.startswith(".") for part in relative.parts):
            problems.append(f"hidden {relative}")
        elif path.is_symlink() or not (path.is_file() or path.is_dir()):
            problems.append(f"not a regular file: {relative}")
    required = (*cohere.MODEL_FILES, cohere.LICENSE_FILE, cohere.NOTICE_FILE, cohere.MODEL_CARD_FILE)
    if missing := [f"missing {name}" for name in required if not (package / name).exists()]:
        return problems + missing, record

    # License, notice, and card.
    if (package / cohere.LICENSE_FILE).read_text() != license_text():
        problems.append("LICENSE is not the Apache License, Version 2.0")
    notice = (package / cohere.NOTICE_FILE).read_text()
    for text in (variant.repo, variant.revision, "Cohere Labs", "Apache License, Version 2.0", "changes"):
        if text not in notice:
            problems.append(f"NOTICE does not mention {text!r}")
    card = (package / cohere.MODEL_CARD_FILE).read_text()
    front_matter = card.split("---", 2)[1].splitlines() if card.startswith("---") else []
    for line in ("license: apache-2.0", f"base_model: {variant.repo}", "library_name: coreml"):
        if line not in front_matter:
            problems.append(f"the model card's metadata lacks {line!r}")
    for heading in ("## Limitations", "## Size and resources", "## Evaluation", "## License"):
        if heading not in card:
            problems.append(f"the model card lacks {heading!r}")
    return problems, record


def pinned_variants() -> dict[str, str]:
    """The variants and commits that the checked-in built-in manifests pin."""
    header = (cohere.TOOL_DIR.parent.parent / BUILT_IN_MANIFESTS).read_text().splitlines()[1]
    return dict(re.findall(r"(\S+)@([0-9a-f]{40})", header))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--variant", choices=sorted(cohere.VARIANTS), required=True)
    parser.add_argument("--package", type=Path, required=True, help="A directory that package.py wrote.")
    parser.add_argument("--repo", help="Destination repository (default: the variant's proposed repository)")
    args = parser.parse_args()

    variant = cohere.VARIANTS[args.variant]
    package = args.package.resolve()
    repo = args.repo or variant.upload_repo
    if not (package / cohere.CONVERSION_FILE).is_file():
        print(f"error:\n  missing {package / cohere.CONVERSION_FILE}", file=sys.stderr)
        return 1
    problems, record = check(package, variant)
    files = record["files"]
    print(f"Package: {package}")
    print(f"Files: {len(files)} ({sum(e['size'] for e in files) / 1e9:.3f} GB), plus conversion.json and README.md")
    print(f"Source: {record['source']['repository']}@{record['source']['revision']}")
    if problems:
        print("Problems:", *problems, sep="\n  ")
        return 1
    print("All file digests match conversion.json; LICENSE, NOTICE, and the model card pass their checks.")

    weights = "int8" if record["conversion"]["quantization"] else "float16"
    message = f"Add {variant.title} Core ML artifacts"
    description = (
        f"Converted from {variant.repo}@{variant.revision} with coremltools {record['tools']['coremltools']}, "
        f"with {weights} weights. "
        "Licensed under the Apache License, Version 2.0; see LICENSE and NOTICE."
    )
    upload = ["hf", "upload", repo, str(package), ".", "--repo-type", "model"]
    upload += ["--commit-message", message, "--commit-description", description]
    print("\nDry run. Review, then run these commands yourself:\n")
    print(shlex.join(["hf", "repo", "create", repo, "--repo-type", "model", "--no-private"]))
    print(shlex.join(upload))
    print("\nAfter the upload, record the commit and pin the runtime manifest from the repository root:")
    print(shlex.join(["hf", "models", "info", repo]))
    # Keep the variants that are already pinned.
    pins = pinned_variants() | {variant.name: "<commit>"}
    arguments = " ".join(f"{name}@{commit}" for name, commit in sorted(pins.items()))
    print(f"uv run Tools/make-cohere-manifest.py {arguments} > {BUILT_IN_MANIFESTS}")
    print("mise run format")
    return 0


if __name__ == "__main__":
    sys.exit(main())
