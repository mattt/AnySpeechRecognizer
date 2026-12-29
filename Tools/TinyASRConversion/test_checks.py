# SPDX-License-Identifier: Apache-2.0
"""Tests of the checks before publication, without a model: `uv run python -m unittest`."""

import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import checks
import notices
import runtime
import tinyasr


def clips(error: float = 0.01, **changes) -> dict:
    results = [{"window": frames, "error": error} for frames in tinyasr.WINDOWS]
    row = {"language": "bn", "audio_sha256": "a", "pytorch_error": 1e-5, "search_tokens": True}
    return {"clip": row | {unit: results for unit in checks.UNITS} | changes}


class VerdictTests(unittest.TestCase):
    def verdict(self, rows, exceptions=()):
        return checks.verdict("bn", rows, list(exceptions))["verdict"]

    def test_passes(self):
        self.assertEqual(self.verdict(clips()), "passed")

    def test_fails(self):
        for rows in (
            {},
            clips(0.051),
            clips(math.nan),
            clips(math.inf),
            clips(search_tokens=False),
            clips(pytorch_error=0.01),
            clips(pytorch_error=math.nan),
        ):
            self.assertEqual(self.verdict(rows), "failed")

    def test_is_incomplete(self):
        without_runtime = clips()
        del without_runtime["clip"]["pytorch_error"]
        for rows in (
            without_runtime,
            clips(CPU_ONLY=[]),
            clips(CPU_AND_GPU=[{"window": 256, "error": 0.01}]),
            clips(language="en"),
        ):
            self.assertEqual(self.verdict(rows), "incomplete")

    def test_accepts_only_the_approved_failure(self):
        rows = clips(CPU_ONLY=[{"window": frames, "error": 0.08} for frames in tinyasr.WINDOWS])
        exception = {"pack": "bn", "check": "encoder on CPU_ONLY", "audio_sha256": "a", "maximum_error": 0.09}
        self.assertEqual(self.verdict(rows, [exception]), "passed with exceptions")
        changes = {"pack": "yue", "check": "encoder on CPU_AND_GPU", "audio_sha256": "b", "maximum_error": 0.07}
        for key, value in changes.items():
            self.assertEqual(self.verdict(rows, [exception | {key: value}]), "failed")
        self.assertEqual(self.verdict(clips(math.nan), [exception]), "failed")


class FileTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.pack = self.root / "bn"
        self.report = self.root / "verify-bn.json"
        for name in checks.MODEL_FILES | {runtime.WEIGHTS}:
            (self.pack / name).parent.mkdir(parents=True, exist_ok=True)
            (self.pack / name).write_text(name)
        functions = [{"name": checks.function_name(frames)} for frames in tinyasr.WINDOWS]
        tinyasr.write_json(self.pack / tinyasr.ENCODER / "metadata.json", [{"functions": functions}])
        configuration = {"pack": "bn", "contractVersion": 1, "windows": tinyasr.WINDOWS, "languages": [{"code": "bn"}]}
        tinyasr.write_json(self.pack / runtime.CONFIGURATION, configuration)
        notices.write(self.pack)
        self.record()

    def record(self, **changes):
        names = ("bn.tzf", "silero_vad.onnx")
        source = {
            "repository": tinyasr.REPOSITORY,
            "revision": tinyasr.REVISION,
            "sha256": {name: tinyasr.SOURCES[name]["sha256"] for name in names},
        }
        conversion = {"weights": "shipped", "contract_version": 1, "windows": tinyasr.WINDOWS, "languages": ["bn"]}
        files = tinyasr.tree_files(self.pack)
        record = {"pack": "bn", "source": source, "conversion": conversion | changes, "files": files}
        tinyasr.write_json(self.pack / tinyasr.CONVERSION, record)

    def test_accepts_a_complete_conversion(self):
        self.assertEqual(checks.conversion_problems(self.pack, "bn"), [])

    def test_refuses_other_conversions(self):
        for changes in ({"windows": [256]}, {"contract_version": 2}, {"weights": "float16"}, {"languages": ["en"]}):
            self.record(**changes)
            self.assertNotEqual(checks.conversion_problems(self.pack, "bn"), [])
        self.record()
        self.assertNotEqual(checks.conversion_problems(self.pack, "el"), [])

    def test_refuses_changed_missing_and_added_files(self):
        (self.pack / runtime.WEIGHTS).write_text("changed")
        self.assertNotEqual(checks.conversion_problems(self.pack, "bn"), [])
        self.record()
        self.assertEqual(checks.conversion_problems(self.pack, "bn"), [])
        (self.pack / tinyasr.NOTICE_FILE).write_text("changed")
        self.record()
        self.assertNotEqual(checks.conversion_problems(self.pack, "bn"), [])
        (self.pack / tinyasr.NOTICE_FILE).unlink()
        self.record()
        self.assertNotEqual(checks.conversion_problems(self.pack, "bn"), [])
        notices.write(self.pack)
        (self.pack / "other").write_text("")
        self.record()
        self.assertNotEqual(checks.conversion_problems(self.pack, "bn"), [])

    def write_report(self, rows, **changes):
        result = checks.verdict("bn", rows, [])
        report = {"pack": "bn", **result, "files": tinyasr.tree_files(self.pack), "clips": rows}
        tinyasr.write_json(self.report, report | changes)
        return checks.report_problems(self.pack, "bn", self.report)

    def test_binds_a_report_to_the_files(self):
        self.assertNotEqual(checks.report_problems(self.pack, "bn", self.report), [])
        self.assertEqual(self.write_report(clips()), [])
        for rows in (clips(0.1), clips(math.nan), clips(CPU_ONLY=[])):
            self.assertNotEqual(self.write_report(rows), [])
        self.assertNotEqual(self.write_report(clips(0.1), verdict="passed"), [])
        self.assertNotEqual(self.write_report(clips(), pack="el"), [])
        self.write_report(clips())
        (self.pack / runtime.WEIGHTS).write_text("converted again")
        self.record()
        self.assertEqual(checks.conversion_problems(self.pack, "bn"), [])
        self.assertNotEqual(checks.report_problems(self.pack, "bn", self.report), [])

    def test_checks_a_source_for_every_use(self):
        (self.root / "bn.tzf").write_bytes(b"pack")
        with self.assertRaises(SystemExit):
            tinyasr.download("bn.tzf", self.root)
        pin = {"bn.tzf": {"sha256": hashlib.sha256(b"pack").hexdigest()}}
        with mock.patch.object(tinyasr, "SOURCES", pin):
            self.assertEqual(tinyasr.download("bn.tzf", self.root).read_bytes(), b"pack")


class ExceptionTests(unittest.TestCase):
    def test_exceptions_are_complete(self):
        for exception in json.loads(checks.EXCEPTIONS.read_text()):
            self.assertIn(exception["pack"], tinyasr.PACKS)
            self.assertEqual(len(exception["audio_sha256"]), 64)
            self.assertTrue(exception["reason"])

    def test_every_pack_has_a_source(self):
        self.assertEqual({f"{name}.tzf" for name in tinyasr.PACKS} | {"silero_vad.onnx"}, set(tinyasr.SOURCES))


if __name__ == "__main__":
    unittest.main()
