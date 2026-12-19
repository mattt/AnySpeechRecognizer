# SPDX-License-Identifier: Apache-2.0
"""Package verified Cohere Transcribe 2 Core ML artifacts for publication on Hugging Face.

Usage:
    uv run python package.py --variant 2.0-nano --output /tmp/cohere-2.0-nano-publish
    uv run python package.py --variant 2.0-nano --weights int8 --output /tmp/cohere-2.0-nano-int8-publish

The package contains:

- The converted models, tokenizers, and configuration from build/<variant>
  (build/<variant>-<weights> for weights that are not the variant's default), copied unchanged
  after their sizes and digests are checked against that directory's conversion.json.
- LICENSE: the terms of the Apache License, Version 2.0. The source repository has no license file.
- NOTICE: the source, the credit, and the changes. Section 4(b) of the License requires modified files
  to say that they were changed. Section 4(d) requires only copies of a NOTICE file that the source has,
  and the source repository has none.
- README.md: the model card, with the evaluation in evaluation/<variant>.json
  and the verification report in build/reports.
- conversion.json: the conversion record, with the size and SHA-256 digest of every file
  except conversion.json and README.md.

Nothing is uploaded. Check the package with upload_dry_run.py.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cohere

SET_NAMES = {
    "ls-clean-utt": "LibriSpeech test-clean",
    "ls-other-utt": "LibriSpeech test-other",
    "ls-clean-long": "LibriSpeech test-clean, 3 to 8 minute files",
    "ls-other-long": "LibriSpeech test-other, 3 to 8 minute files",
    "fleurs-de": "FLEURS German",
    "fleurs-fr": "FLEURS French",
    "fleurs-ja": "FLEURS Japanese",
}
APP_REPOSITORY = "https://github.com/mattt/AnySpeechRecognizer"
WHISPER_NOTES_REPOSITORY = "https://github.com/WhisperNotesHQ/cohere-transcribe-2-nano-coreml"


def license_text() -> str:
    """The terms of the Apache License, without the appendix, which names this repository's author."""
    terms, end, _ = (cohere.TOOL_DIR.parent.parent / "LICENSE").read_text().partition("END OF TERMS AND CONDITIONS")
    return terms + end + "\n"


def check_artifacts(artifacts: Path, record: dict[str, Any]) -> list[str]:
    """Problems with the artifacts against their conversion record."""
    problems = []
    for entry in record["files"]:
        path = artifacts / entry["path"]
        if entry["path"] == cohere.MODEL_CARD_FILE:
            continue
        if not path.is_file():
            problems.append(f"missing {entry['path']}")
        elif path.stat().st_size != entry["size"] or cohere.sha256(path) != entry["sha256"]:
            problems.append(f"digest mismatch {entry['path']}")
    return problems


def error_rate(counts: dict[str, int]) -> float:
    return (counts["S"] + counts["D"] + counts["I"]) / counts["N"]


def evaluation_table(results: dict[str, Any], label: str, reference: str) -> str:
    """The error rates, with a column for the original model only if it was run."""
    compared = any(key.startswith(f"{reference}/") for key in results)
    rows = ["| Test set | Measure | Error rate |", "| --- | --- | --- |"]
    if compared:
        rows = [rows[0] + " Transformers, same files |", rows[1] + " --- |"]
    for subset, name in SET_NAMES.items():
        if (result := results.get(f"{label}/{subset}")) is None:
            continue
        other = results.get(f"{reference}/{subset}")
        rows.append(
            f"| {name} ({result['files']} files) | {'CER' if subset == 'fleurs-ja' else 'WER'} "
            f"| {error_rate(result['basic']):.2%} |"
            + (f" {f'{error_rate(other["basic"]):.2%}' if other else 'not run'} |" if compared else "")
        )
    table = "\n".join(rows)
    if compared:
        return f"The transformers column is the original model in transformers with greedy decoding.\n\n{table}"
    return f"The original model was not run on these files.\n\n{table}"


def file_size(size: int) -> str:
    return f"{size / 1e6:,.2f} MB" if size >= 1e6 else f"{size / 1e3:.1f} KB"


def verification_summary(report: dict[str, Any]) -> str:
    rows = report["backends"]["coreml"]
    agreed, total = (sum(row["forced_agreement"][index] for row in rows) for index in (0, 1))
    words = [row["word_times"] for row in rows]
    return (
        f"On the original repository's {len(rows)} test clips, two in each language, "
        f"{sum(row['tokens_match'] for row in rows)} transcripts were identical. "
        f"{agreed:,} of {total:,} tokens matched when the decoder read the original model's transcript, "
        f"and of {sum(w['words'] for w in words)} words, the times of {sum(w['identical'] for w in words)} "
        f"were identical and those of {sum(w.get('within_20_ms', 0) for w in words)} were within 20 ms."
    )


def alternatives(items) -> str:
    """Items as "a, b, or c"."""
    *rest, last = items
    return f"{', '.join(rest)}, or {last}" if rest else last


def encoder_windows(record: dict[str, Any]) -> str:
    """The encoder's windows, as the NOTICE states them."""
    frames = record["conversion"]["windows"]
    seconds = [str((count - 1) // 100) for count in frames]
    if len(frames) == 1:
        return f"one window of {frames[0]:,} mel frames ({seconds[0]} seconds)"
    return (
        f"windows of {alternatives(f'{count:,}' for count in frames)} mel frames\n"
        f"  ({alternatives(seconds)} seconds) with one set of weights"
    )


def whisper_notes_ideas(record: dict[str, Any], classes: str) -> str:
    """The ideas of the Whisper Notes conversion that this conversion uses, with the verb "follow"."""
    head = f"the word timestamp head that scores only {classes}"
    if len(record["conversion"]["windows"]) > 1:
        return f"The encoder windows and {head}\nfollow"
    return f"The {head.removeprefix('the ')}\nfollows"


def notice(variant: cohere.Variant, record: dict[str, Any]) -> str:
    return f"""{variant.title} for Core ML

This repository contains a modified version of {variant.title} by Cohere and Cohere Labs:
https://huggingface.co/{variant.repo}
at revision {variant.revision}.
The original model is licensed under the Apache License, Version 2.0; see LICENSE.

AnySpeechRecognizer ({APP_REPOSITORY}) changed the model on {record["created"][:10]}
with its Tools/CohereConversion tool. The changes are:

- The model was converted from PyTorch to three Core ML programs: AudioEncoder.mlmodelc,
  TextDecoder.mlmodelc, and WordAligner.mlmodelc, which holds the word timestamp and word boundary heads.
- The audio encoder takes {encoder_windows(record)}, and also computes
  the keys and values of the decoder's cross-attention.
- The text decoder takes one token at a time, keeps its caches in Core ML states,
  writes each token's keys and values into them in place, and returns the greedy next token instead of logits.
- The word timestamp head returns the logits of the classes that the caller passes, without the log-softmax.
- RMSNorm divides each row by its largest magnitude before it squares the values,
  so that float16 does not overflow.
- Weights: {record["conversion"]["weights"]}.
- {cohere.TOKENIZERS_FILE} and {cohere.CONFIG_FILE} are new files,
  derived from the original tokenizers and configuration.

{whisper_notes_ideas(record, "the caller's classes")} the Core ML conversion that Whisper Notes published:
{WHISPER_NOTES_REPOSITORY}
No code or model files from it are included.

The changes are licensed under the Apache License, Version 2.0.
"""


def model_card(variant, record, files, evaluation, label, reference, report) -> str:
    sizes: dict[str, int] = {}
    for entry in files:
        top = entry["path"].split("/")[0]
        sizes[top] = sizes.get(top, 0) + entry["size"]
    results = {key: value for key, value in evaluation["results"].items() if key.startswith(f"{label}/")}
    peak = max(result["peakMB"] for result in results.values()) / 1000
    weights = "int8" if record["conversion"]["quantization"] else "float16"
    relation = "base_model_relation: quantized\n" if weights == "int8" else ""
    flag = "" if weights == variant.weights else f" --weights {weights}"
    file_rows = "\n".join(f"| `{name}` | {file_size(size)} |" for name, size in sorted(sizes.items()))
    languages = "\n".join(f"- {code}" for code in sorted(cohere.LANGUAGES))
    names = sorted(cohere.LANGUAGES.values())
    tools = record["tools"]
    return f"""---
license: apache-2.0
license_link: LICENSE
base_model: {variant.repo}
{relation}pipeline_tag: automatic-speech-recognition
library_name: coreml
language:
{languages}
tags:
- coreml
- speech-recognition
- word-timestamps
---

# {variant.title} for Core ML

This repository contains a Core ML conversion of
[{variant.title}](https://huggingface.co/{variant.repo}) by Cohere and Cohere Labs,
at revision `{variant.revision}`.
[AnySpeechRecognizer]({APP_REPOSITORY}) runs it on Apple silicon
with the same API as Apple's `SpeechTranscriber`.

## Languages

The model transcribes speech in 14 languages:
{", ".join(names[:-1])}, and {names[-1]}.
It identifies the language of each segment, or the caller can set the language.
The original model card advises against automatic identification for clips shorter than 4 seconds.

## Use

```swift
let transcriber = SpeechTranscriber(
    model: CohereSpeechModel(variant: .{variant.swift_member}),
    attributeOptions: [.audioTimeRange]
)
```

A version of AnySpeechRecognizer that pins this revision downloads and verifies these files
through `AssetInventory`.
This revision uses tensor contract {cohere.CONTRACT_VERSION}
and needs a version of the package that reads contract {cohere.CONTRACT_VERSION};
such a version can also load a local copy with
`CohereSpeechModel(variant: .{variant.swift_member}, assets: .directory(url))`.
Older versions of AnySpeechRecognizer do not support this revision,
can fail when they compute word times,
and should use the revision of this repository that they pin.

## Limitations

- The model transcribes files. It gives no volatile (partial) results.
  Each final result covers one segment of up to 35 seconds of audio.
- Results have no confidence values or alternatives,
  and the language that the model identifies is not reported.
- This conversion was tested on a Mac with an M4 Max only.
  It has not been tested on an iPhone or iPad.

## Size and resources

| Item | Value |
| --- | --- |
| Files | {sum(sizes.values()) / 1e9:.2f} GB |
| Peak physical footprint while transcribing a 5-minute file on a Mac | {evaluation["peakFootprintMB"] / 1000:.2f} GB |
| Peak resident memory on a Mac | {peak:.2f} GB |
| Core ML specification | iOS 18 and macOS 15 (stateful ML programs) |

## Evaluation

The table gives the error rates of AnySpeechRecognizer's runtime with this conversion,
measured on {evaluation["date"]} with its `Tools/natural-speech-eval.py`.
The FLEURS sets are the first 100 test files of each language.
Word error rates (WER) count words after lowercasing and removing punctuation.
The character error rate (CER) counts characters after NFKC normalization and lowercasing,
without punctuation, symbols, or spaces.
{evaluation_table(evaluation["results"], label, reference)}

## Conversion and verification

```sh
uv run python convert.py --variant {variant.name}{flag}
```

The tools were Python {tools["python"]}, PyTorch {tools["torch"]}, transformers {tools["transformers"]},
and coremltools {tools["coremltools"]} on macOS {tools["macos"]}.

`Tools/CohereConversion/verify.py` compared the conversion with the original model in transformers.
{verification_summary(report)}

## Files

| File | Size |
| --- | --- |
{file_rows}

`conversion.json` lists the size and SHA-256 digest of every file except itself and this card.

## Acknowledgments

{whisper_notes_ideas(record, "a transcript's classes")} the ideas of the [Core ML conversion by Whisper Notes]({WHISPER_NOTES_REPOSITORY}).
This conversion does not include their code or model files.

## License

The original model and this conversion are licensed under the
[Apache License, Version 2.0]({cohere.LICENSE_URL}). See `LICENSE` and `NOTICE`.

{record["attribution"]}
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--variant", choices=sorted(cohere.VARIANTS), required=True)
    parser.add_argument("--artifacts", type=Path, help="Verified artifacts (default: build/<name>).")
    parser.add_argument(
        "--weights",
        choices=["int8", "float16"],
        help="The weights of the artifacts (default: the published form). "
        "<name> is <variant>, or <variant>-<weights> for other weights.",
    )
    parser.add_argument("--output", type=Path, required=True, help="An empty or new package directory.")
    parser.add_argument("--evaluation", type=Path, help="Evaluation results (default: evaluation/<name>.json).")
    parser.add_argument("--label", help="The runtime's run label (default: swift-<name>).")
    parser.add_argument("--reference-label", help="The transformers run label (default: transformers-<variant>).")
    parser.add_argument("--verification", type=Path, help="Default: build/reports/verify-<name>.json.")
    args = parser.parse_args()

    variant = cohere.VARIANTS[args.variant]
    weights = args.weights or variant.weights
    name = variant.directory_name(weights)
    artifacts = (args.artifacts or cohere.BUILD_DIR / name).resolve()
    output = args.output.resolve()
    evaluation_path = args.evaluation or cohere.EVALUATION_DIR / f"{name}.json"
    verification_path = args.verification or cohere.REPORTS_DIR / f"verify-{name}.json"
    label = args.label or f"swift-{name}"
    reference = args.reference_label or f"transformers-{variant.name}"

    def fail(*problems: str) -> int:
        print("error:", *problems, sep="\n  ", file=sys.stderr)
        return 1

    record_path = artifacts / cohere.CONVERSION_FILE
    if not record_path.is_file():
        return fail(f"missing {record_path}")
    record = json.loads(record_path.read_text())
    if record.get("source") != {"repository": variant.repo, "revision": variant.revision}:
        return fail(f"{artifacts} was converted from {record.get('source')}")
    if record.get("attribution") != cohere.attribution(variant, weights):
        return fail(f"{artifacts} does not have {weights} weights or has an old attribution; convert it again")
    if problems := cohere.check_contract(artifacts, record, weights):
        return fail(*problems)
    if problems := check_artifacts(artifacts, record):
        return fail(*problems)
    if not evaluation_path.is_file():
        return fail(f"missing {evaluation_path}")
    evaluation = json.loads(evaluation_path.read_text())
    if not verification_path.is_file():
        return fail(f"missing {verification_path}")
    report = json.loads(verification_path.read_text())
    if (
        report["source"] != f"{variant.repo}@{variant.revision}"
        or report["units"] != cohere.DEFAULT_UNITS
        or not report["backends"].get("coreml")
    ):
        return fail(f"{verification_path} is not a Core ML report of {variant.name} with the default compute units")
    if output.exists() and any(output.iterdir()):
        return fail(f"{output} is not empty")
    output.mkdir(parents=True, exist_ok=True)

    for name in cohere.MODEL_FILES:
        source = artifacts / name
        if source.is_dir():
            shutil.copytree(source, output / name)
        else:
            shutil.copy2(source, output / name)
    (output / cohere.LICENSE_FILE).write_text(license_text())
    (output / cohere.NOTICE_FILE).write_text(notice(variant, record))

    files = cohere.tree_files(output)
    originals = {entry["path"]: entry for entry in record["files"]}
    for entry in files:
        if entry["path"].split("/")[0] in cohere.MODEL_FILES and originals.get(entry["path"]) != entry:
            return fail(f"{entry['path']} changed while copying")
    card = model_card(variant, record, files, evaluation, label, reference, report)
    (output / cohere.MODEL_CARD_FILE).write_text(card)
    package = {
        "variant": variant.name,
        "repository": variant.upload_repo,
        **{key: record[key] for key in ("source", "created", "tools", "conversion", "license", "attribution")},
        "packaged": datetime.now(UTC).isoformat(timespec="seconds"),
        "files": files,
    }
    cohere.write_json(output / cohere.CONVERSION_FILE, package)
    total = sum(entry["size"] for entry in files)
    print(f"Wrote {output}: {len(files)} listed files, {total / 1e9:.3f} GB, plus conversion.json and README.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
