# SPDX-License-Identifier: Apache-2.0
"""Tests of the model card, without a model: `uv run python -m unittest`."""

import json
import unittest

import checks
import package
import tinyasr
from languages import DEFAULT_PACKS, LANGUAGES, SUBSTITUTES


def record(pack: str) -> dict:
    return {
        "pack": pack,
        "tools": {"python": "3", "torch": "2", "coremltools": "9", "macos": "27"},
        "conversion": {"languages": tinyasr.SOURCES[f"{pack}.tzf"]["languages"]},
        "files": [{"path": "file", "size": 50_000_000}],
    }


def report(pack: str) -> dict:
    results = [{"window": frames, "error": 0.01} for frames in tinyasr.WINDOWS]
    rows = {
        code: {"language": code, "audio_sha256": code, "pytorch_error": 0, "search_tokens": True}
        | {unit: results for unit in checks.UNITS}
        for code in tinyasr.SOURCES[f"{pack}.tzf"]["languages"]
    }
    return {
        "pack": pack,
        "clips": rows,
        "summary": {"CPU_AND_GPU": {"max_error": 0.0123}, "CPU_ONLY": {"max_error": 0.0456}},
    }


def card(*packs: str) -> str:
    evaluation = json.loads(package.EVALUATION.read_text())
    return package.model_card([record(pack) for pack in packs], [report(pack) for pack in packs], evaluation)


class ModelCardTests(unittest.TestCase):
    def test_names_every_language(self):
        codes = {code for pack in tinyasr.PACKS for code in tinyasr.SOURCES[f"{pack}.tzf"]["languages"]}
        self.assertEqual(codes, set(LANGUAGES))
        self.assertLessEqual(set(SUBSTITUTES), codes)

    def test_names_the_default_pack_of_a_shared_language(self):
        counts = {}
        for pack in tinyasr.PACKS:
            for code in tinyasr.SOURCES[f"{pack}.tzf"]["languages"]:
                counts.setdefault(code, []).append(pack)
        self.assertEqual({code for code, packs in counts.items() if len(packs) > 1}, set(DEFAULT_PACKS))
        for code, pack in DEFAULT_PACKS.items():
            self.assertIn(pack, counts[code])

    def test_describes_only_its_packs(self):
        text = card("bn")
        self.assertIn("| `bn` | Bengali (`bn`) | 50.0 MB |", text)
        self.assertIn("| `bn` | 1 | 1.23% | 4.56% |", text)
        self.assertIn("language:\n- bn\ntags:", text)
        self.assertNotIn("FLEURS English", text)
        self.assertNotIn("Arabic", text)
        self.assertNotIn("Tatar", text)

    def test_names_codes_that_nothing_selects(self):
        text = card("hi-mr-ur", "nl-sv-no-da-is-af")
        self.assertIn("cannot select `hi-Deva` or `mr-Deva`", text)
        self.assertIn("- nb\n- nl\n- nn\n", text)
        self.assertIn("Error rates were not measured", text)
        self.assertIn("no recordings in Norwegian Nynorsk. ", text)
        self.assertIn("variety: Norwegian Bokmål for Norwegian Nynorsk.", text)

    def test_names_the_pack_of_a_shared_language_once(self):
        text = card("bn", "gu-bn-pa-si-or-as", "en-es-it-pt", "en-fa", "fa")
        self.assertIn("downloads `bn` for Bengali, `en-es-it-pt` for English, and `fa` for Persian, and", text)
        self.assertNotIn("more than one pack", card("bn"))

    def test_has_a_sentence_for_every_exception(self):
        for exception in checks.load_exceptions():
            self.assertTrue(exception["reason"] and exception["card"])


if __name__ == "__main__":
    unittest.main()
