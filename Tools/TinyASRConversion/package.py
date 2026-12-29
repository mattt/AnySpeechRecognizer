# SPDX-License-Identifier: Apache-2.0
"""Package verified TinyASR conversions for publication on Hugging Face.

Usage:
    uv run python package.py --output /tmp/tinyasr-publish en-es-it-pt bn

The package has a folder for each pack, so that an application downloads only the pack of its language:

- <pack>/: the converted files from build/<pack>, copied unchanged after their sizes and digests are checked,
  and their conversion.json.
- LICENSE: the terms of the Apache License, Version 2.0, for TinyASR and for the conversion.
- NOTICE: the sources, the changes, and the license of Silero VAD.
- README.md: the model card, with the results of verify.py from build/reports.

Nothing is uploaded. Check the package with upload_dry_run.py.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import tinyasr

SILERO_LICENSE = """MIT License

Copyright (c) 2020-present Silero Team

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

NOTICE = f"""TinyASR for Core ML

This repository contains modified versions of the TinyASR language packs:
https://huggingface.co/{tinyasr.REPOSITORY}
at revision {tinyasr.REVISION}.
They are licensed under the Apache License, Version 2.0; see LICENSE.

AnySpeechRecognizer ({tinyasr.APP_REPOSITORY}) changed the packs
with its Tools/TinyASRConversion tool. The changes are:

- The audio encoder is a Core ML program, {tinyasr.ENCODER}, with one function for each window length.
  It keeps the INT4 and INT8 codes of the pack's weights, and computes in float16.
- The weights of the decoder, the joiner, and the end-of-turn head, and the language vectors,
  are in weights.safetensors, with the pack's codes and scales.
- tinyasr_config.json holds the pack's settings, languages, and tokens.

weights.safetensors also contains the weights of Silero VAD (https://github.com/snakers4/silero-vad),
which has this license:

{SILERO_LICENSE}"""


def license_text() -> str:
    """The terms of the Apache License, without the appendix, which names this repository's author."""
    terms, end, _ = (
        (tinyasr.TOOL_DIRECTORY.parent.parent / "LICENSE").read_text().partition("END OF TERMS AND CONDITIONS")
    )
    return terms + end + "\n"


def problems(directory: Path, name: str) -> list[str]:
    """What is wrong with a converted pack."""
    path = directory / tinyasr.CONVERSION
    if not path.is_file():
        return [f"{path} is missing"]
    record = json.loads(path.read_text())
    found = []
    if record["pack"] != name or record["source"]["revision"] != tinyasr.REVISION:
        found.append(f"{directory} is not a conversion of {name} from the pinned revision")
    if record["conversion"]["weights"] != "shipped":
        found.append(f"{directory} does not have the shipped weights")
    if record["files"] != tinyasr.tree_files(directory):
        found.append(f"{directory} does not match its {tinyasr.CONVERSION}")
    return found


def model_card(records: list[dict[str, Any]], reports: list[dict[str, Any]]) -> str:
    codes = sorted({code for record in records for code in record["conversion"]["languages"]})
    rows = []
    for record, report in zip(records, reports):
        gpu, cpu = (report["summary"][units] for units in ("CPU_AND_GPU", "CPU_ONLY"))
        size = sum(entry["size"] for entry in record["files"])
        rows.append(
            f"| `{record['pack']}` | {', '.join(record['conversion']['languages'])} | {size / 1e6:.1f} MB "
            f"| {gpu['max_error']:.2%} | {gpu['same_tokens']} of {gpu['runs']} "
            f"| {cpu['max_error']:.2%} | {cpu['same_tokens']} of {cpu['runs']} |"
        )
    table = "\n".join(rows)
    return f"""---
license: apache-2.0
license_link: LICENSE
base_model: {tinyasr.REPOSITORY}
base_model_relation: quantized
pipeline_tag: automatic-speech-recognition
library_name: coreml
tags:
- coreml
- speech-recognition
- word-timestamps
---

# TinyASR for Core ML

This repository contains Core ML conversions of [TinyASR](https://huggingface.co/{tinyasr.REPOSITORY}) language packs
at revision `{tinyasr.REVISION}`,
for [AnySpeechRecognizer]({tinyasr.APP_REPOSITORY}).
Each folder is one pack, and an application downloads only the pack of its language.
The language codes are {", ".join(codes)}.

## Packs

The last columns compare the Core ML encoder on a Mac's GPU and CPU with PyTorch in float32 on test clips:
the largest relative error of an encoder output, and the runs with the same tokens from a greedy search.

| Pack | Languages | Size | Largest error, GPU | Same tokens, GPU | Largest error, CPU | Same tokens, CPU |
| --- | --- | --- | --- | --- | --- | --- |
{table}

The conversions were tested on a Mac with an M4 Max only, not on an iPhone or iPad.

## License

TinyASR and these conversions are licensed under the [Apache License, Version 2.0]({tinyasr.LICENSE_URL}).
The files include the weights of [Silero VAD](https://github.com/snakers4/silero-vad), which has the MIT License.
See `LICENSE` and `NOTICE`.
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output", type=Path, required=True, help="An empty or new package directory.")
    parser.add_argument("packs", nargs="+", choices=tinyasr.PACKS, metavar="PACK")
    arguments = parser.parse_args()
    names = sorted(set(arguments.packs))
    found, records, reports = [], [], []
    for name in names:
        directory = tinyasr.BUILD_DIRECTORY / name
        report = tinyasr.REPORTS_DIRECTORY / f"verify-{name}.json"
        found += problems(directory, name)
        if not report.is_file():
            found.append(f"{report} is missing; run verify.py")
        elif "CPU_AND_GPU" not in (summary := json.loads(report.read_text()))["summary"]:
            found.append(f"{report} has no results for the GPU")
        elif not found:
            records.append(json.loads((directory / tinyasr.CONVERSION).read_text()))
            reports.append(summary)
    if arguments.output.exists() and any(arguments.output.iterdir()):
        found.append(f"{arguments.output} is not empty")
    if found:
        print("error:", *found, sep="\n  ", file=sys.stderr)
        return 1
    arguments.output.mkdir(parents=True, exist_ok=True)
    for name in names:
        shutil.copytree(tinyasr.BUILD_DIRECTORY / name, arguments.output / name)
    (arguments.output / tinyasr.LICENSE_FILE).write_text(license_text())
    (arguments.output / tinyasr.NOTICE_FILE).write_text(NOTICE)
    (arguments.output / tinyasr.MODEL_CARD).write_text(model_card(records, reports))
    print(f"Wrote {arguments.output} with {len(names)} packs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
