# SPDX-License-Identifier: Apache-2.0
"""The license texts and the notice that every copy of a converted pack must have.

Section 4 of the Apache License requires a copy of the License and a statement of the changes with modified files,
and the MIT License of Silero VAD requires its copyright and permission notices. An application can contain the files
of one pack only, so each pack has both files.
"""

from __future__ import annotations

from pathlib import Path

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

The model files with this notice are modified versions of TinyASR language packs:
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


def write(directory: Path) -> None:
    (directory / tinyasr.LICENSE_FILE).write_text(license_text())
    (directory / tinyasr.NOTICE_FILE).write_text(NOTICE)


def problems(directory: Path) -> list[str]:
    """What is wrong with the notices of a pack or of a package."""
    expected = {tinyasr.LICENSE_FILE: license_text(), tinyasr.NOTICE_FILE: NOTICE}
    return [
        f"{directory / name} is missing or is not the current text"
        for name, text in expected.items()
        if not (directory / name).is_file() or (directory / name).read_text() != text
    ]
