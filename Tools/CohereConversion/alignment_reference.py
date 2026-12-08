# SPDX-License-Identifier: Apache-2.0
"""Write the word times that transformers computes for synthetic logits as a Swift test fixture.

The Swift tests of `CohereWordAligner` generate the same logits and compare with these values.
The fixture has its own tokenizers: the pieces and merges of the checkpoint's tokenizers that the texts use,
with new IDs, and the part of the character map that the texts use.
Run from this directory:

    uv run python alignment_reference.py ../../Tests/AnySpeechRecognizerTests/Cohere/Fixtures/alignment.json
"""

from __future__ import annotations

import base64
import json
import struct
import sys
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers.models.cohere_asr_v2 import processing_cohere_asr_v2 as reference
from transformers.models.cohere_asr_v2.modeling_cohere_asr_v2 import CohereAsrV2AlignmentLogits

import cohere

# Texts beyond the transcripts of the checkpoint's test clips, with the language or None.
TEXTS = [
    ("de", "Die Straße ist groß. STRASSE, GROẞ und Füße: 3,5 km!"),
    ("ar", "بلغ ٣٫١٤ متر، و٢٥٪ من العدد ١٬٠٠٠."),
    ("ar", "السَّلَامُ عَلَيْكُمْ"),
    ("el", "Ο ΟΔΥΣΣΕΥΣ είναι σοφός· πώς;"),
    ("vi", "Tiếng Việt rất đẹp"),
    ("vi", unicodedata.normalize("NFD", "Tiếng Việt rất đẹp")),
    ("ko", "안녕하세요. 2024년 3.5퍼센트"),
    ("ko", unicodedata.normalize("NFD", "안녕하세요")),
    ("en", "It cost $5.00. Version 3.14.15 and .5 or 5. or 1,000.5 (50%)"),
    ("en", 'Well — um… don\'t stop-it, "okay" - & yes'),
    ("en", "The ﬁrst ＡＢＣ１２３ ½ x² №5 ™ café"),
    ("en", "Two  spaces\tand more\u200bwords ▁mark"),
    ("en", "I 😀 it 👨‍👩‍👧 𝔘𝔫𝔦 ꙮ end"),
    ("fr", "L'œuvre coûte 2,50 € à Noël"),
    ("pl", "Zażółć gęślą jaźń, 12.5 zł"),
    ("es", "¿Qué año? ¡Mañana!"),
    ("ja", "今日はＯＫです。ｶﾞｷﾞ3.5パーセント、Hello world!"),
    ("ja", "が" + unicodedata.normalize("NFD", "がぎ") + "𠮷野家で"),
    ("zh", "二十九岁的Mala在T恤衫,50%。你 好"),
    (None, "你好，world"),
    (None, "Hello 世界 again"),
    (None, "…!?"),
    (None, ""),
]


class Generator:
    """The 32-bit linear congruential generator of the Swift tests."""

    def __init__(self, seed: int):
        self.state = seed

    def next(self, bound: int) -> int:
        self.state = (self.state * 1_664_525 + 1_013_904_223) % (1 << 32)
        return (self.state >> 16) % bound

    def values(self, count: int) -> list[float]:
        """Values from -4 to 4 that are multiples of 1/8192, so that few sums of them are equal."""
        return [self.next(65_536) / 8_192 - 4 for _ in range(count)]


def small_character_map(data: bytes, texts: list[str]) -> bytes:
    """The entries of a precompiled character map whose keys are in some texts, as another map."""
    size = struct.unpack("<I", data[:4])[0]
    units = struct.unpack(f"<{size // 4}I", data[4 : 4 + size])
    strings = data[4 + size :]

    def offset(unit: int) -> int:
        return (unit >> 10) << ((unit & (1 << 9)) >> 6)

    entries: dict[bytes, bytes] = {}
    for text in texts:
        for start in range(len(text)):
            for length in range(1, 5):
                key = text[start : start + length].encode()
                node = offset(units[0])
                for index, byte in enumerate(key):
                    node ^= byte
                    if node >= len(units) or units[node] & 0x800000FF != byte:
                        break
                    unit = units[node]
                    node ^= offset(unit)
                    if (unit >> 8) & 1:
                        value = units[node] & 0x7FFFFFFF
                        entries[key[: index + 1]] = strings[value : strings.index(b"\0", value)]

    # A double-array trie: the children of the node at `position` are at `base ^ byte`, and its value at `base`.
    # Every node has its own base, because a child's unit records only its byte.
    output, values, bases = {0: 0}, b"", set()
    nodes = [(0, b"")]
    while nodes:
        position, prefix = nodes.pop(0)
        children = sorted({key[len(prefix)] for key in entries if key.startswith(prefix) and len(key) > len(prefix)})
        slots = children + ([0] if prefix in entries else [])
        base = 1
        while base in bases or any(base ^ slot in output for slot in slots):
            base += 1
        bases.add(base)
        output[position] |= (position ^ base) << 10
        if prefix in entries:
            output[position] |= 1 << 8
            output[base] = 0x80000000 | len(values)
            values += entries[prefix] + b"\0"
        for child in children:
            output[base ^ child] = child
            nodes.append((base ^ child, prefix + bytes([child])))
    count = max(output) + 256
    packed = struct.pack(f"<{count}I", *(output.get(index, 0x800000FE) for index in range(count)))
    return struct.pack("<I", len(packed)) + packed + values


def small_tokenizer(tokenizer: dict[str, Any], sources: str) -> tuple[dict[str, Any], list[int]]:
    """The part of a tokenizer whose pieces are in `sources`, with new IDs, and the original ID of each."""
    pieces = tokenizer["pieces"]
    original = [
        index
        for index, piece in enumerate(pieces)
        if piece
        and (piece in sources or piece.startswith("<0x") or index in tokenizer["special"] + [tokenizer["unknown"]])
    ]
    new = {index: position for position, index in enumerate(original)}
    merges = tokenizer["merges"]
    triples = [merges[index : index + 3] for index in range(0, len(merges), 3)]
    return {
        "pieces": [pieces[index] for index in original],
        "merges": [new[index] for triple in triples if all(i in new for i in triple) for index in triple],
        "special": [new[index] for index in tokenizer["special"] if index in new],
        "unknown": new[tokenizer["unknown"]],
    }, original


def main() -> None:
    path = cohere.snapshot(cohere.VARIANTS["2.0-nano"], cohere.DEFAULT_CACHE_DIR)
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(str(path))
    # One test clip's transcript in each of the 14 languages.
    texts = [(s["language"], s["outputs"]["verbatim"]["transcript"]) for s in cohere.samples(path)[::2]] + TEXTS
    tokenizers = cohere.tokenizers(path)

    def is_unspaced(text: str, language: str | None) -> bool:
        return language in ("ja", "zh") or (language is None and reference._is_chinese_or_japanese_script(text))

    # Everything that the tokenizers and the character map read.
    normalize = processor.tokenizer.backend_tokenizer.normalizer.normalize_str
    label = processor.alignment_tokenizer.backend_tokenizer.normalizer.normalize_str
    labelled_words = [
        processor._map_to_ctc_labels(text, is_unspaced(text, language)) if text else [] for language, text in texts
    ]
    folded = [unicodedata.normalize("NFKC", word).casefold() for words in labelled_words for word, _ in words]
    forms = [text for _, text in texts] + folded
    marked = "\n".join([normalize(text) for _, text in texts] + [label(word) for word in folded] + ["▁"])
    characters = small_character_map(base64.b64decode(tokenizers["characters"]), [*forms, "▁ �"])
    text_tokenizer, text_ids = small_tokenizer(tokenizers["text"], marked)
    alignment_tokenizer, ids = small_tokenizer(tokenizers["alignment"], marked)
    new_ids = {original: index for index, original in enumerate(ids)}
    blank = processor.alignment_tokenizer.convert_tokens_to_ids("▁")

    word_cases = []
    for (language, text), words_of_text in zip(texts, labelled_words):
        word_cases.append(
            {
                "language": language,
                "text": text,
                # Words without labels are not timed.
                "words": [
                    {"text": word, "labels": [new_ids[index] for index in labels]}
                    for word, labels in words_of_text
                    if labels
                ],
            }
        )

    decode_cases = []
    for _, text in texts:
        tokens = [t for t in processor.tokenizer.encode(text, add_special_tokens=False) if t in text_ids]
        decode_cases.append(tokens)
    byte = processor.tokenizer.convert_tokens_to_ids
    decode_cases += [
        [3, *decode_cases[0][:3], byte("<0xF0>"), byte("<0x9F>"), byte("<0x98>"), byte("<0x80>")],
        [*decode_cases[0][:2], byte("<0xF0>"), byte("<0x9F>"), *decode_cases[0][2:4]],
    ]
    decode_cases = [
        {
            "tokens": [text_ids.index(t) for t in tokens if t in text_ids],
            "text": processor.tokenizer.decode([t for t in tokens if t in text_ids], skip_special_tokens=True).strip(),
        }
        for tokens in decode_cases
    ]

    # Times from synthetic logits of the text's labels and the blank, in the order of their new IDs;
    # other classes are very unlikely.
    # Token counts: enough, barely enough, only with each token split in two, and too few, for each text.
    time_cases = []
    seed = 0
    for language, text in texts:
        _, labels, repeats = processor._alignment_targets(text, language) if text else ([], [], 0)
        if not labels:
            continue
        required = len(labels) + repeats
        used = sorted({*labels, blank}, key=new_ids.get)
        for tokens in (required * 2, required, (required + 1) // 2, (required - 1) // 2):
            frames = tokens * 8 - 3
            if tokens < 1 or tokens > cohere.MAX_TOKENS:
                continue
            for flat in (False, True):
                seed += 1
                generator = Generator(seed)
                logits = torch.full((1, tokens, blank + 1), -200.0)
                logits[0][:, used] = torch.tensor(generator.values(tokens * len(used))).reshape(tokens, len(used))
                boundaries = torch.tensor(generator.values(frames * 2)).reshape(1, frames, 2)
                if flat:
                    # Equal scores, for the choice among equal paths.
                    logits[0][:, used] = 0
                    boundaries = torch.zeros_like(boundaries)
                result = processor.align_word_timestamps(
                    text,
                    CohereAsrV2AlignmentLogits(word_timestamp_logits=logits, word_boundary_logits=boundaries),
                    torch.ones(1, frames, dtype=torch.long),
                    language=language,
                )
                time_cases.append(
                    {
                        "language": language,
                        "text": text,
                        "seed": seed,
                        "isFlat": flat,
                        "frameCount": frames,
                        "error": result["alignment_error"],
                        "frames": [round(100 * time) for chunk in result["chunks"] for time in chunk["timestamp"]],
                    }
                )

    boundary_cases = []
    for seed in range(1, 41):
        generator = Generator(seed)
        count = 40 + generator.next(200)
        starts, ends = generator.values(count + 1), generator.values(count + 1)
        anchors, position = [], 0
        for _ in range(1 + generator.next(12)):
            start = min(count, position + generator.next(20))
            position = min(count + 8, start + 1 + generator.next(16))
            anchors.append((start, position))
        window = 4 + generator.next(48)
        placed = reference._place_word_boundaries(np.array(starts), np.array(ends), anchors, window, 0.05, 6)
        boundary_cases.append(
            {
                "seed": seed,
                "count": count,
                "anchors": [value for anchor in anchors for value in anchor],
                "window": window,
                "frames": None if placed is None else [value for pair in placed for value in pair],
            }
        )

    fixture = {
        "tokenizers": {
            "characters": base64.b64encode(characters).decode(),
            "text": text_tokenizer,
            "alignment": alignment_tokenizer,
        },
        "blank": new_ids[blank],
        "words": word_cases,
        "decoding": decode_cases,
        "times": time_cases,
        "boundaries": boundary_cases,
    }
    destination = Path(sys.argv[1])
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(fixture, ensure_ascii=False, separators=(",", ":")) + "\n")
    kinds = {"refined": 0, "CTC times": 0, "unaligned": 0}
    for case in time_cases:
        error = case["error"] or ""
        kinds["CTC times" if "Infeasible" in error else "unaligned" if error else "refined"] += 1
    infeasible = sum(case["frames"] is None for case in boundary_cases)
    print(
        f"Wrote {destination}: {len(word_cases)} texts, {len(time_cases)} timed texts ({kinds}), "
        f"{len(boundary_cases)} boundary placements ({infeasible} infeasible)"
    )


if __name__ == "__main__":
    main()
