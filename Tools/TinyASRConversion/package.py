# SPDX-License-Identifier: Apache-2.0
"""Package verified TinyASR conversions for publication on Hugging Face.

Usage:
    uv run python package.py --output /tmp/tinyasr-publish en-es-it-pt bn

The package has a folder for each pack, so that an application downloads only the pack of its language:

- <pack>/: the converted files from build/<pack>, copied unchanged after the checks in checks.py, and their
  conversion.json. Each folder has its own LICENSE and NOTICE.
- LICENSE: the terms of the Apache License, Version 2.0, for TinyASR and for the conversion.
- NOTICE: the sources, the changes, and the license of Silero VAD.
- README.md: the model card, with the results of verify.py from build/reports
  and the error rates from evaluation/error-rates.json.

A pack is refused if its report in build/reports is missing, incomplete, or failed, or is for other files.
exceptions.json has the failures that are approved, and the model card names them.

Nothing is uploaded. Check the package with upload_dry_run.py.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any

import checks
import notices
import runtime
import tinyasr
from languages import DEFAULT_PACKS, LANGUAGES, SUBSTITUTES

EVALUATION = tinyasr.TOOL_DIRECTORY / "evaluation" / "error-rates.json"
SET_NAMES = {
    "ls-clean-utt": "LibriSpeech test-clean",
    "ls-clean-all": "LibriSpeech test-clean, every utterance",
    "fleurs-en": "FLEURS English",
    "fleurs-es": "FLEURS Spanish",
    "fleurs-it": "FLEURS Italian",
    "fleurs-pt": "FLEURS Portuguese",
    "fleurs-bn": "FLEURS Bengali",
}
# The number, the length, and the utterance, such as `000-02_2094-142345-0041`.
LIBRISPEECH_CLIP = re.compile(r"\d+-\d+_\d+-\d+-\d+")
TOOL_URL = f"{tinyasr.APP_REPOSITORY}/tree/main/Tools/TinyASRConversion"


def listed(items: list[str], conjunction: str = "and") -> str:
    """Items as "a, b, and c"."""
    *rest, last = items
    if not rest:
        return last
    return f"{', '.join(rest)}{',' if len(rest) > 1 else ''} {conjunction} {last}"


def megabytes(record: dict[str, Any]) -> float:
    return sum(entry["size"] for entry in record["files"]) / 1e6


def language_cell(codes: list[str]) -> str:
    """The names of a pack's languages, each with the identifier that selects it or the pack's own code."""
    cells = []
    for code in codes:
        language = LANGUAGES[code]
        cells.append(
            f"{language.name} (`{language.identifier or code}`{'' if language.identifier else ', not selectable'})"
        )
    return ", ".join(cells)


def language_notes(records: list[dict[str, Any]]) -> str:
    """What the table of languages does not say: codes that nothing selects, other codes, and shared languages."""
    codes = [code for record in records for code in record["conversion"]["languages"]]
    packs = {record["pack"]: record["conversion"]["languages"] for record in records}
    notes = []
    if hidden := [f"`{code}`" for code in dict.fromkeys(codes) if LANGUAGES[code].identifier is None]:
        notes.append(
            f"- AnySpeechRecognizer cannot select {listed(hidden, 'or')}. The table gives the code in the pack."
        )
    # A region in place of a variety needs an explanation. The other identifiers follow from the names.
    regions = {"ar-Gulf": "Gulf", "ar-Levantine": "Levantine"}
    if names := [
        f"`{LANGUAGES[code].identifier}` for {name} Arabic" for code, name in regions.items() if code in codes
    ]:
        notes.append(f"- An identifier with a region selects a variety of Arabic, such as {listed(names)}.")
    shared = [code for code in DEFAULT_PACKS if codes.count(code) > 1 and DEFAULT_PACKS[code] in packs]
    if shared:
        defaults = listed([f"`{DEFAULT_PACKS[code]}` for {LANGUAGES[code].name}" for code in shared])
        notes.append(
            f"- Some languages are in more than one pack. AnySpeechRecognizer downloads {defaults}, "
            "and uses the other packs for these languages only from a local copy."
        )
    return "\n".join(notes)


def evaluation_table(evaluation: dict[str, Any], packs: list[str]) -> str:
    def rate(label: str, subset: str) -> str:
        counts = evaluation["results"][f"{label}/{subset}"]["basic"]
        return f"{(counts['S'] + counts['D'] + counts['I']) / counts['N']:.2%}"

    rows = ["| Test set | Pack | WER, GPU | WER, Rust runtime |", "| --- | --- | --- | --- |"]
    for subset, name in SET_NAMES.items():
        if (pack := evaluation["packs"][subset]) in packs:
            files = evaluation["results"][f"swift-gpu/{subset}"]["files"]
            rows.append(
                f"| {name} ({files:,} files) | `{pack}` | {rate('swift-gpu', subset)} | {rate('rust-f32', subset)} |"
            )
    return "\n".join(rows)


def evaluation_section(evaluation: dict[str, Any], packs: list[str]) -> str:
    measured = [f"`{pack}`" for pack in dict.fromkeys(evaluation["packs"].values()) if pack in packs]
    if not measured:
        return "Error rates were not measured for these packs."
    return f"""The table gives the word error rates (WER) of AnySpeechRecognizer's runtime with these conversions,
measured on {evaluation["date"]} with its `Tools/natural-speech-eval.py`.
Error rates were measured only for {listed(measured)}.
The FLEURS sets are the first 100 test files of each language.
Word error rates count words after lowercasing, removing punctuation, and normalizing to Unicode NFC.
The FLEURS references write numbers as digits, and the model can write them as words.
The Rust column is TinyASR's own runtime in float32 with the same pack, voice detector, and beam search.

{evaluation_table(evaluation, packs)}"""


def error_table(records: list[dict[str, Any]], reports: list[dict[str, Any]]) -> str:
    rows = ["| Pack | Clips | Largest error, GPU | Largest error, CPU |", "| --- | --- | --- | --- |"]
    for record, report in zip(records, reports):
        gpu, cpu = (report["summary"][units]["max_error"] for units in checks.UNITS)
        # The excerpts of clips, for the shortest window, are in the errors and not in the count.
        clips = sum(not clip.endswith("-excerpt") for clip in report["clips"])
        rows.append(f"| `{record['pack']}` | {clips} | {gpu:.2%} | {cpu:.2%} |")
    return "\n".join(rows)


def exceptions(records: list[dict[str, Any]], reports: list[dict[str, Any]]) -> str:
    """What the approved failures mean for a person who uses the packs, with the text of exceptions.json."""
    approved = checks.load_exceptions()
    return "".join(
        f"- `{record['pack']}`: {sentence}\n"
        for record, report in zip(records, reports)
        for sentence in dict.fromkeys(
            entry["card"] for entry in checks.verdict(record["pack"], report["clips"], approved)["exceptions"]
        )
    )


def clip_sources(codes: list[str], reports: list[dict[str, Any]]) -> str:
    """Where the clips are from, and the languages whose clips are in another language or variety."""
    found = sorted((LANGUAGES[code].name, SUBSTITUTES[code]) for code in codes if code in SUBSTITUTES)
    text = "- The clips are from FLEURS"
    if found:
        text += (
            f", which has no recordings in {listed([name for name, _ in found], 'or')}. "
            "Those languages were checked with recordings in another language or variety: "
            f"{listed([f'{other} for {name}' for name, other in found])}"
        )
    text += ".\n"
    for report in reports:
        if count := sum(bool(LIBRISPEECH_CLIP.fullmatch(clip)) for clip in report["clips"]):
            text += (
                f"- For English, `{report['pack']}` was checked with {count} clips from LibriSpeech test-clean too.\n"
            )
    if any(code.startswith("ar-") for code in codes):
        text += "- The clips for every variety of Arabic are in Egyptian Arabic, the only one that FLEURS has.\n"
    return text


def model_card(records: list[dict[str, Any]], reports: list[dict[str, Any]], evaluation: dict[str, Any]) -> str:
    packs = [record["pack"] for record in records]
    codes = list(dict.fromkeys(code for record in records for code in record["conversion"]["languages"]))
    metadata = sorted({LANGUAGES[code].metadata for code in codes})
    sizes = [megabytes(record) for record in records]
    size_range = f"{min(sizes):.1f} MB" if len(sizes) == 1 else f"{min(sizes):.1f} to {max(sizes):.1f} MB"
    table = "\n".join(
        f"| `{record['pack']}` | {language_cell(record['conversion']['languages'])} | {size:.1f} MB |"
        for record, size in zip(records, sizes)
    )
    notes = language_notes(records)
    limits = exceptions(records, reports)
    tools = records[0]["tools"]
    footprint = evaluation["peakFootprintMB"]
    front_matter = "\n".join(f"- {code}" for code in metadata)
    return f"""---
license: apache-2.0
license_link: LICENSE
base_model: {tinyasr.REPOSITORY}
pipeline_tag: automatic-speech-recognition
library_name: coreml
language:
{front_matter}
tags:
- coreml
- speech-recognition
- word-timestamps
---

# TinyASR for Core ML

This repository contains Core ML conversions of the language packs of
[TinyASR](https://huggingface.co/{tinyasr.REPOSITORY}),
at revision `{tinyasr.REVISION}`.
[AnySpeechRecognizer]({tinyasr.APP_REPOSITORY}) runs them on Apple silicon
with the same API as Apple's `SpeechTranscriber`.
Each folder is one pack, and an app downloads only the pack of its language.

## Use

```swift
let transcriber = SpeechTranscriber(
    model: TinyASRSpeechModel(language: Locale.Language(identifier: "bn")),
    attributeOptions: [.audioTimeRange]
)
```

A version of AnySpeechRecognizer that pins this revision downloads and verifies the files of the pack
through `AssetInventory`.
It can also load a local copy of one folder:

```swift
let model = TinyASRSpeechModel(
    language: Locale.Language(identifier: "bn"),
    assets: .directory(url)
)
```

If your app contains or distributes the files of a pack, include the pack's `LICENSE` and `NOTICE` files with them.

## Languages

The {len(packs)} packs transcribe speech in {len(metadata)} languages.
The code after each name is the identifier that selects the language in AnySpeechRecognizer.

| Pack | Languages | Size |
| --- | --- | --- |
{table}

{notes}

## Limitations

- The caller must name the language. The model does not detect it.
- Results have no confidence values or alternatives.
- The encoder gives wrong output on `.cpuAndNeuralEngine`, which was found with the pack `bn`,
  so AnySpeechRecognizer does not use these compute units for any pack.
{limits}- These conversions were tested on a Mac with an M4 Max only.
  They have not been tested on an iPhone or iPad.

## Size and resources

| Item | Value |
| --- | --- |
| Files of one pack | {size_range} |
| Files of all packs | {sum(sizes) / 1e3:.2f} GB |
| Peak physical footprint while transcribing a 31-minute file on a Mac | {footprint["file"] / 1e3:.2f} GB |
| Peak physical footprint for the same audio as live input | {footprint["live"] / 1e3:.2f} GB |
| Core ML specification | iOS 18 and macOS 15 |

The footprints are those of `en-es-it-pt` with the encoder on the GPU.

## Evaluation

{evaluation_section(evaluation, packs)}

## Conversion and verification

```sh
uv run python convert.py --pack en-es-it-pt
```

The tools were Python {tools["python"]}, PyTorch {tools["torch"]}, and coremltools {tools["coremltools"]}
on macOS {tools["macos"]}.
The converter keeps the weights that TinyASR ships, in INT4 and INT8, and quantizes nothing again.

`Tools/TinyASRConversion/verify.py` compared each encoder with the same encoder in PyTorch in float32,
and PyTorch with TinyASR's Rust runtime.
Each clip ran in every window that holds it, on the GPU and on the CPU.
The error is the root mean square of the difference, relative to that of the PyTorch output,
and an error of more than {checks.TOLERANCE:.0%} fails.

{error_table(records, reports)}

The checks have these limits:

- They compare the conversion with TinyASR's own runtime. They do not measure the quality of the recognition.
{clip_sources(codes, reports)}
The [conversion tool's documentation]({TOOL_URL}) has the details.

## Files

Each folder has these files:

| File | Contents |
| --- | --- |
| `{tinyasr.ENCODER}` | The audio encoder, with one function for each window |
| `{runtime.WEIGHTS}` | The decoder, the joiner, the end-of-turn head, the language vectors, and Silero VAD |
| `{runtime.CONFIGURATION}` | The settings, the languages, and the tokens |
| `{tinyasr.LICENSE_FILE}`, `{tinyasr.NOTICE_FILE}` | The licenses, the source, and the changes |
| `{tinyasr.CONVERSION}` | The source, the tool versions, and the size and SHA-256 digest of every other file |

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
        found += checks.conversion_problems(directory, name) or checks.report_problems(directory, name, report)
        if not found:
            records.append(json.loads((directory / tinyasr.CONVERSION).read_text()))
            reports.append(json.loads(report.read_text()))
    if len({json.dumps(record["tools"], sort_keys=True) for record in records}) > 1:
        found.append("the packs were converted with different tools, and the model card names one set")
    evaluation = json.loads(EVALUATION.read_text())
    if arguments.output.exists() and any(arguments.output.iterdir()):
        found.append(f"{arguments.output} is not empty")
    if found:
        print("error:", *found, sep="\n  ", file=sys.stderr)
        return 1
    arguments.output.mkdir(parents=True, exist_ok=True)
    for name in names:
        shutil.copytree(tinyasr.BUILD_DIRECTORY / name, arguments.output / name)
    notices.write(arguments.output)
    (arguments.output / tinyasr.MODEL_CARD).write_text(model_card(records, reports, evaluation))
    print(f"Wrote {arguments.output} with {len(names)} packs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
