# SPDX-License-Identifier: Apache-2.0
"""What a converted pack and its verification must have before it can be published.

verify.py, package.py, and upload_dry_run.py use the same checks. A report from verify.py applies only to the files
whose digests it has, so a pack that was converted again must be verified again.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import notices
import runtime
import tinyasr

# The largest relative error of an encoder output that is not a failure.
TOLERANCE = 0.05
# The largest relative error of the PyTorch encoder against the Rust runtime that is not a failure.
REFERENCE_TOLERANCE = 1e-3
UNITS = ("CPU_AND_GPU", "CPU_ONLY")
EXCEPTIONS = tinyasr.TOOL_DIRECTORY / "exceptions.json"
MODEL_FILES = {f"{tinyasr.ENCODER}/{name}" for name in ("coremldata.bin", "metadata.json", "model.mil")} | {
    f"{tinyasr.ENCODER}/weights/weight.bin",
    f"{tinyasr.ENCODER}/analytics/coremldata.bin",
}
FILES = MODEL_FILES | {runtime.WEIGHTS, runtime.CONFIGURATION, tinyasr.LICENSE_FILE, tinyasr.NOTICE_FILE}


def function_name(frames: int) -> str:
    return f"window_{frames}"


def conversion_problems(directory: Path, name: str) -> list[str]:
    """What is wrong with a converted pack."""
    path = directory / tinyasr.CONVERSION
    if not path.is_file():
        return [f"{path} is missing"]
    record = json.loads(path.read_text())
    files = tinyasr.tree_files(directory)
    found = []

    def require(condition: bool, problem: str) -> None:
        if not condition:
            found.append(f"{directory} {problem}")

    source, conversion = record["source"], record["conversion"]
    require(record["pack"] == name, f"is not a conversion of {name}")
    require((source["repository"], source["revision"]) == (tinyasr.REPOSITORY, tinyasr.REVISION), "has another source")
    detector = "silero_vad.onnx"
    pins = {file: tinyasr.SOURCES[file]["sha256"] for file in (f"{name}.tzf", detector)}
    require(source["sha256"] == pins, "was not converted from the pinned files")
    require(conversion["weights"] == "shipped", "does not have the shipped weights")
    require(conversion["contract_version"] == runtime.CONTRACT_VERSION, "has another contract version")
    require(tuple(conversion["windows"]) == tinyasr.WINDOWS, "does not have the windows of a release")
    languages = tinyasr.SOURCES[f"{name}.tzf"]["languages"]
    require(conversion["languages"] == languages, "does not have the languages of its source")
    require(record["files"] == files, f"does not match its {tinyasr.CONVERSION}")
    require({entry["path"] for entry in files} == FILES, "does not have exactly the files of a pack")
    if found:
        return found
    configuration = json.loads((directory / runtime.CONFIGURATION).read_text())
    require(
        configuration["pack"] == name
        and configuration["contractVersion"] == runtime.CONTRACT_VERSION
        and tuple(configuration["windows"]) == tinyasr.WINDOWS
        and [language["code"] for language in configuration["languages"]] == languages,
        f"has a {runtime.CONFIGURATION} that does not match its {tinyasr.CONVERSION}",
    )
    metadata = json.loads((directory / tinyasr.ENCODER / "metadata.json").read_text())
    functions = {function["name"] for entry in metadata for function in entry.get("functions", [])}
    require(functions == {function_name(frames) for frames in tinyasr.WINDOWS}, "has an encoder with other functions")
    return found + notices.problems(directory)


def failures(clips: dict[str, dict[str, Any]], units: list[str] | tuple[str, ...]) -> list[dict[str, Any]]:
    """The checks of a verification that did not pass. A value that is not a number does not pass."""

    def passes(value: float, tolerance: float) -> bool:
        return math.isfinite(value) and value <= tolerance

    found = []
    for clip, row in clips.items():
        audio = {"clip": clip, "audio_sha256": row["audio_sha256"]}
        if "pytorch_error" in row:
            if not passes(row["pytorch_error"], REFERENCE_TOLERANCE):
                found.append({**audio, "check": "PyTorch encoder", "error": row["pytorch_error"]})
            if not row["search_tokens"]:
                found.append({**audio, "check": "token search"})
        for unit in units:
            for result in row.get(unit, []):
                if not passes(result["error"], TOLERANCE):
                    check = {"check": f"encoder on {unit}", "window": result["window"], "error": result["error"]}
                    found.append({**audio, **check})
    return found


def approved(pack: str, failure: dict[str, Any], exceptions: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The entry of exceptions.json that covers a failure."""
    subject = {"pack": pack, "check": failure["check"], "audio_sha256": failure["audio_sha256"]}
    for exception in exceptions:
        covered = "error" not in failure or failure["error"] <= exception.get("maximum_error", 0)
        if covered and all(exception[key] == value for key, value in subject.items()):
            return exception
    return None


def load_exceptions() -> list[dict[str, Any]]:
    return json.loads(EXCEPTIONS.read_text())


def gaps(name: str, clips: dict[str, dict[str, Any]]) -> list[str]:
    """What a complete verification of a pack has, and this one does not."""
    found = []
    missing = set(tinyasr.SOURCES[f"{name}.tzf"]["languages"]) - {row["language"] for row in clips.values()}
    if missing:
        found.append(f"no clip for {', '.join(sorted(missing))}")
    if any("pytorch_error" not in row for row in clips.values()):
        found.append("no comparison with the Rust runtime")
    for unit in UNITS:
        windows = {result["window"] for row in clips.values() for result in row.get(unit, [])}
        if missing := set(tinyasr.WINDOWS) - windows:
            found.append(f"no result on {unit} for the windows {', '.join(map(str, sorted(missing)))}")
    return found


def verdict(name: str, clips: dict[str, dict[str, Any]], exceptions: list[dict[str, Any]]) -> dict[str, Any]:
    """The result of a verification, which package.py computes again from the clips of a report."""
    found = failures(clips, UNITS)
    accepted = [approved(name, failure, exceptions) for failure in found]
    missing = gaps(name, clips)
    if not clips or not all(accepted):
        result = "failed"
    elif missing:
        result = "incomplete"
    else:
        result = "passed with exceptions" if found else "passed"
    return {"verdict": result, "failures": found, "exceptions": [entry for entry in accepted if entry], "gaps": missing}


def report_problems(directory: Path, name: str, report: Path) -> list[str]:
    """Why a report does not allow the publication of a converted pack."""
    if not report.is_file():
        return [f"{report} is missing; run verify.py"]
    record = json.loads(report.read_text())
    if record.get("pack") != name or "files" not in record or "verdict" not in record:
        return [f"{report} is not a report of this verifier for {name}"]
    if record["files"] != tinyasr.tree_files(directory):
        return [f"{report} is for other files than {directory}; run verify.py again"]
    result = verdict(name, record["clips"], load_exceptions())
    if result["verdict"] not in ("passed", "passed with exceptions"):
        reasons = [json.dumps(failure) for failure in result["failures"]] + result["gaps"]
        return [f"{report} has the verdict {result['verdict']}: {'; '.join(reasons)}"]
    if record["verdict"] != result["verdict"]:
        return [f"{report} has a verdict that its results do not support; run verify.py again"]
    return []
