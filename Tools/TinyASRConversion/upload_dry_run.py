# SPDX-License-Identifier: Apache-2.0
"""Check a package from package.py and print the commands that would publish it.

Usage:
    uv run python upload_dry_run.py --package /tmp/tinyasr-publish

This script never uploads anything. It hashes every file again, checks that the package has nothing else, hidden or not,
and prints `hf` commands for a maintainer to review and run.
"""

from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path

import tinyasr
from package import NOTICE, license_text, problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--package", type=Path, required=True)
    package = parser.parse_args().package.resolve()
    expected = {tinyasr.LICENSE_FILE, tinyasr.NOTICE_FILE, tinyasr.MODEL_CARD}
    entries = {path.name for path in package.iterdir()}
    packs = sorted(entries - expected)
    found = [f"{name} is missing" for name in sorted(expected - entries)]
    for name in packs:
        if name in tinyasr.PACKS:
            found += problems(package / name, name)
        else:
            found.append(f"{name} is not a pack")
    if not packs:
        found.append("the package has no packs")
    if not found and (package / tinyasr.LICENSE_FILE).read_text() != license_text():
        found.append("LICENSE is not the Apache License")
    if not found and (package / tinyasr.NOTICE_FILE).read_text() != NOTICE:
        found.append("NOTICE is not the current notice")
    if found:
        print("error:", *found, sep="\n  ", file=sys.stderr)
        return 1
    message = f"Add {', '.join(packs)}"
    print("The package is complete. To publish it, review and run:\n")
    print(f"hf repos create {tinyasr.PUBLISHED_REPOSITORY} --exist-ok")
    print(f"hf upload {tinyasr.PUBLISHED_REPOSITORY} {shlex.quote(str(package))} . --commit-message {message!r}")
    print("\nThen pin the packs at the commit that the upload prints:\n")
    pins = " ".join(packs)
    print(f"uv run Tools/make-tinyasr-manifest.py --revision <commit> {pins} \\")
    print("    > Sources/AnySpeechRecognizer/TinyASR/TinyASRModelManifest+BuiltIn.swift")
    print("mise run format")
    return 0


if __name__ == "__main__":
    sys.exit(main())
