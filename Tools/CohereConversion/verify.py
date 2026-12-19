# SPDX-License-Identifier: Apache-2.0
"""Verify converted Cohere Transcribe 2 Core ML models against the transformers reference.

Usage:
    uv run python verify.py --variant 2.0-nano
    uv run python verify.py --variant 2.0-nano --backends wrapper
    uv run python verify.py --variant 2.0-nano --encoder-units CPU_AND_NE --audio clip.wav=en

The fixtures are the checkpoint's test clips, two in each of the 14 languages, and the files that `--audio` adds.
For each fixture, the verifier computes transformers' log-mel features and checks:

1. Encoder: the cross-attention keys and values of the valid tokens, against the decoder's own projections
   of the reference encoder's output.
2. Decoder: with the reference keys and values, the greedy token after each prefix of the reference output.
3. Transcripts: greedy decoding with the converted encoder and decoder, against `generate()`.
4. Word times: transformers' `align_word_timestamps` with the converted aligner's outputs, for the reference transcript,
   against the same method with the reference logits. The aligner scores only the transcript's labels and the blank,
   and the other classes get logits far below them, so the log-softmax normalizes over those classes only, which
   does not change the best alignment.

Each fixture runs in the shortest window of the conversion that holds it, as the runtime runs it.

It also compares the reference run with the outputs that `tests/samples.json` expects.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import coremltools as ct
import numpy as np
import soundfile
import torch
from transformers.models.cohere_asr_v2.modeling_cohere_asr_v2 import CohereAsrV2AlignmentLogits

import cohere

UNITS = ["CPU_ONLY", "CPU_AND_GPU", "CPU_AND_NE", "ALL"]
# The logit of a class that the aligner does not score, far below every scored one.
UNSCORED = -1e9


def load_audio(path: Path) -> np.ndarray:
    audio, rate = soundfile.read(str(path), dtype="float32", always_2d=True)
    if rate != cohere.SAMPLE_RATE:
        raise ValueError(f"{path} is not 16 kHz.")
    return np.ascontiguousarray(audio.mean(axis=1))


class CoreML:
    """The compiled models."""

    def __init__(self, artifacts: Path, encoder: str, decoder: str, aligner: str):
        def load(name: str, units: str):
            return ct.models.CompiledMLModel(str(artifacts / name), compute_units=getattr(ct.ComputeUnit, units))

        self.encoder = load(cohere.ENCODER_FILE, encoder)
        self.decoder = load(cohere.DECODER_FILE, decoder)
        self.aligner = load(cohere.ALIGNMENT_FILE, aligner)
        # coremltools 9.0 releases a prediction's input arrays on a background thread without Python's lock,
        # which crashed the process when it freed them, so the verifier keeps them.
        self.inputs = []

    def encode(self, mel, length) -> dict:
        return self.encoder.predict({"mel": mel, "mel_length": length})

    def start(self, keys, values) -> None:
        keys, values = padded(keys), padded(values)
        self.state = self.decoder.make_state()
        for index in range(len(keys)):
            self.state.write_state(f"cross_key_{index}", keys[index : index + 1].astype(np.float32))
            self.state.write_state(f"cross_value_{index}", values[index : index + 1].astype(np.float32))

    def step(self, token, position, causal, cross) -> int:
        inputs = {"input_ids": token, "position_ids": position, "causal_mask": causal, "cross_mask": cross}
        self.inputs.append(inputs)
        return int(self.decoder.predict(inputs, state=self.state)["token_ids"].reshape(-1)[0])

    def align(self, encoded, mel, length, classes):
        inputs = {name: encoded[name] for name in ("timestamp_states", "boundary_states")}
        inputs |= {"mel": mel, "mel_length": length, "classes": classes}
        self.inputs.append(inputs)
        out = self.aligner.predict(inputs)
        return out["class_logits"], out["boundary_logits"]


class Wrapper:
    """The PyTorch wrappers that the converter traces, for separating wrapper and conversion error."""

    def __init__(self, model):
        self.encoder = cohere.Encoder(model, cohere.MAX_FRAMES).eval()
        self.decoder = cohere.Decoder(model, cohere.CONTEXT, cohere.MAX_TOKENS).eval()
        self.aligner = cohere.WordAligner(model, cohere.MAX_FRAMES).eval()

    def encode(self, mel, length) -> dict:
        with torch.no_grad():
            out = self.encoder(torch.from_numpy(mel), torch.from_numpy(length))
        names = ("cross_keys", "cross_values", "timestamp_states", "boundary_states")
        return {name: value.numpy() for name, value in zip(names, out)}

    def start(self, keys, values) -> None:
        keys, values = padded(keys), padded(values)
        for name in self.decoder.state_shapes():
            getattr(self.decoder, name).zero_()
        for index in range(len(keys)):
            getattr(self.decoder, f"cross_key_{index}")[0] = torch.from_numpy(keys[index])
            getattr(self.decoder, f"cross_value_{index}")[0] = torch.from_numpy(values[index])

    def step(self, *inputs) -> int:
        with torch.no_grad():
            return int(self.decoder(*map(torch.from_numpy, inputs)))

    def align(self, encoded, mel, length, classes):
        arrays = (encoded["timestamp_states"], encoded["boundary_states"], mel, length, classes)
        with torch.no_grad():
            return tuple(value.numpy() for value in self.aligner(*map(torch.from_numpy, arrays)))


def window(frames: int, windows: list[int]) -> int:
    """The shortest encoder window that holds a number of valid mel frames."""
    return next(length for length in windows if length >= frames)


def padded(states: np.ndarray) -> np.ndarray:
    """Keys or values of a window, [L, 8, S, 128], with zero tokens after S up to the decoder's states."""
    out = np.zeros((*states.shape[:2], cohere.MAX_TOKENS, states.shape[3]), dtype=states.dtype)
    out[:, :, : states.shape[2]] = states
    return out


def decode(backend, keys, values, tokens: int, prompt: list[int], end: int, reference: list[int] | None = None):
    """Greedy tokens after a prompt, or with `reference`, the greedy token after each of its prefixes."""
    backend.start(keys, values)
    cross = np.where(np.arange(cohere.MAX_TOKENS) < tokens, 0.0, cohere.MASKED)
    cross = cross.astype(np.float32).reshape(1, 1, 1, -1)
    sequence, predicted = list(prompt), []
    for position in range(cohere.CONTEXT):
        causal = np.where(np.arange(cohere.CONTEXT) <= position, 0.0, cohere.MASKED)
        token = backend.step(
            np.array([[sequence[position]]], dtype=np.int32),
            np.array([position], dtype=np.int32),
            causal.astype(np.float32).reshape(1, 1, 1, -1),
            cross,
        )
        if position + 1 < len(prompt):
            continue
        predicted.append(token)
        if reference is None:
            if token == end:
                break
            sequence.append(token)
        else:
            if len(predicted) == len(reference):
                break
            sequence.append(reference[len(predicted) - 1])
    return predicted


def cosines(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = (np.asarray(x, dtype=np.float64).transpose(0, 2, 1, 3).reshape(-1, 1024) for x in (a, b))
    return (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))


def word_times(output: dict) -> list[tuple[str, float, float]]:
    return [(chunk["text"], *chunk["timestamp"]) for chunk in output["chunks"]]


def compare_words(actual: list, expected: list) -> dict:
    if [w[0] for w in actual] != [w[0] for w in expected]:
        return {"words": len(expected), "same_words": False, "identical": 0, "max_difference": None}
    differences = [max(abs(a[1] - e[1]), abs(a[2] - e[2])) for a, e in zip(actual, expected)]
    return {
        "words": len(expected),
        "same_words": True,
        "identical": sum(d < 0.005 for d in differences),
        "within_20_ms": sum(d < 0.025 for d in differences),
        "max_difference": max(differences, default=0.0),
    }


def check_artifacts(artifacts: Path, variant: cohere.Variant, *, require_models: bool) -> list[str]:
    """Problems with a conversion directory before loading the reference model."""
    if not artifacts.is_dir():
        return [f"{artifacts} does not exist"]
    problems: list[str] = []
    record_path = artifacts / cohere.CONVERSION_FILE
    record = json.loads(record_path.read_text()) if record_path.is_file() else None
    if record is not None:
        expected_source = {"repository": variant.repo, "revision": variant.revision}
        if record.get("source") != expected_source:
            problems.append(f"{artifacts} was converted from {record.get('source')}")
    problems.extend(cohere.check_contract(artifacts, record))
    if require_models:
        for name in (cohere.ENCODER_FILE, cohere.DECODER_FILE, cohere.ALIGNMENT_FILE):
            if not (artifacts / name).exists():
                problems.append(f"missing {name}")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--variant", choices=sorted(cohere.VARIANTS), default="2.0-nano")
    parser.add_argument("--artifacts", type=Path, help="The converted directory (default: build/<variant>).")
    parser.add_argument("--backends", nargs="+", choices=["coreml", "wrapper"], default=["coreml"])
    parser.add_argument("--encoder-units", choices=UNITS, default=cohere.DEFAULT_UNITS["encoder"])
    parser.add_argument("--decoder-units", choices=UNITS, default=cohere.DEFAULT_UNITS["decoder"])
    parser.add_argument("--aligner-units", choices=UNITS, default=cohere.DEFAULT_UNITS["aligner"])
    parser.add_argument("--audio", nargs="*", default=[], help="More 16 kHz files, as path=language or path.")
    parser.add_argument("--cache-dir", type=Path, default=cohere.DEFAULT_CACHE_DIR)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    variant = cohere.VARIANTS[args.variant]
    uses_artifacts = "coreml" in args.backends or args.artifacts is not None
    artifacts = (args.artifacts or cohere.BUILD_DIR / variant.name).resolve() if uses_artifacts else None
    if artifacts is not None:
        if problems := check_artifacts(artifacts, variant, require_models="coreml" in args.backends):
            print("error:", *problems, sep="\n  ", file=sys.stderr)
            return 1
        windows = json.loads((artifacts / cohere.CONFIG_FILE).read_text())["audio"]["windows"]
    else:
        windows = list(cohere.window_frames(variant.weights))
    path = cohere.snapshot(variant, args.cache_dir)
    model, processor = cohere.load_reference(path)

    fixtures = [(s["sample_id"], path / "tests" / s["audio"], s["language"], s) for s in cohere.samples(path)]
    for item in args.audio:
        name, _, language = item.partition("=")
        fixtures.append((Path(name).stem, Path(name), language or None, None))

    references = []
    agreed = {"clips": 0, "transcripts": 0, "word_times": 0}
    for name, audio_path, language, sample in fixtures:
        audio = load_audio(audio_path)
        if len(audio) > 35 * cohere.SAMPLE_RATE:
            raise ValueError(f"{audio_path} is longer than one segment.")
        inputs = processor.apply_transcription_request(audio, language=language)
        output = model.generate(**inputs, return_alignment_logits=True)
        mask = inputs["attention_mask"]
        text = processor.decode(output.sequences, skip_special_tokens=True)[0]
        times = word_times(processor.align_word_timestamps(text, output.alignment_logits, mask, language=language))
        with torch.no_grad():
            encoded = model.model.encoder(inputs["input_features"], attention_mask=mask)
            projected = model.model.multi_modal_projector(encoded.last_hidden_state)
            frames = int(mask.sum())
            tokens = cohere.token_count(frames)
            layers = [layer.encoder_attn for layer in model.model.decoder.layers]
            keys = np.zeros((len(layers), 8, cohere.MAX_TOKENS, 128), dtype=np.float32)
            values = np.zeros_like(keys)
            for index, attn in enumerate(layers):
                shape = (1, projected.shape[1], -1, attn.head_dim)
                k = attn.k_norm(attn.k_proj(projected).view(shape)).transpose(1, 2)
                v = attn.v_proj(projected).view(shape).transpose(1, 2)
                keys[index, :, :tokens], values[index, :, :tokens] = k[0, :, :tokens], v[0, :, :tokens]
        mel = np.zeros((1, cohere.MEL_BINS, cohere.MAX_FRAMES), dtype=np.float32)
        mel[0, :, :frames] = inputs["input_features"][0, :frames].numpy().T
        prompt = inputs["decoder_input_ids"][0].tolist()
        references.append(
            {
                "name": name,
                "language": language,
                "seconds": len(audio) / cohere.SAMPLE_RATE,
                "mel": mel,
                "length": np.array([frames], dtype=np.int32),
                "mask": mask,
                "keys": keys,
                "values": values,
                "prompt": prompt,
                "tokens": output.sequences[0].tolist()[len(prompt) :],
                "text": text,
                "times": times,
                "logits": output.alignment_logits,
                "ctc": output.alignment_logits.word_timestamp_logits[0].float().numpy(),
            }
        )
        if sample:
            expected = sample["outputs"]["verbatim"]
            agreed["clips"] += 1
            agreed["transcripts"] += text == expected["transcript"]
            agreed["word_times"] += [list(w) for w in times] == expected["words"]
    print(f"transformers against tests/samples.json: {agreed}")

    blank = model.config.alignment_head_config.vocab_size - 1
    vocabulary = model.config.alignment_head_config.vocab_size
    report = {
        "artifacts": str(artifacts) if artifacts is not None else None,
        "source": f"{variant.repo}@{variant.revision}",
        "reference": agreed,
        "units": {"encoder": args.encoder_units, "decoder": args.decoder_units, "aligner": args.aligner_units},
        "backends": {},
    }
    for name in args.backends:
        units = (args.encoder_units, args.decoder_units, args.aligner_units)
        backend = Wrapper(model) if name == "wrapper" else CoreML(artifacts, *units)
        rows = []
        for reference in references:
            length, language = reference["length"], reference["language"]
            frames = int(length[0])
            tokens = cohere.token_count(frames)
            mel = np.ascontiguousarray(reference["mel"][:, :, : window(frames, windows)])
            started = time.monotonic()
            encoded = backend.encode(mel, length)
            encode_seconds = time.monotonic() - started
            started = time.monotonic()
            predicted = decode(
                backend,
                encoded["cross_keys"],
                encoded["cross_values"],
                tokens,
                reference["prompt"],
                processor.tokenizer.eos_token_id,
            )
            decode_seconds = time.monotonic() - started
            forced = decode(
                backend, reference["keys"], reference["values"], tokens, reference["prompt"], -1, reference["tokens"]
            )
            key_cosines = cosines(encoded["cross_keys"][:, :, :tokens], reference["keys"][:, :, :tokens])
            value_cosines = cosines(encoded["cross_values"][:, :, :tokens], reference["values"][:, :, :tokens])
            _, labels, _ = processor._alignment_targets(reference["text"], language)
            classes = np.array(sorted({*labels, blank}), dtype=np.int32)
            class_logits, boundaries = backend.align(encoded, mel, length, classes)
            ctc_logits = np.full((class_logits.shape[0], vocabulary), UNSCORED, dtype=np.float32)
            ctc_logits[:, classes] = class_logits
            class_error = float(np.abs(class_logits[:tokens] - reference["ctc"][:tokens, classes]).max())
            logits = CohereAsrV2AlignmentLogits(
                word_timestamp_logits=torch.from_numpy(ctc_logits)[None],
                word_boundary_logits=torch.from_numpy(np.array(boundaries, dtype=np.float32))[None],
            )
            times = word_times(
                processor.align_word_timestamps(reference["text"], logits, reference["mask"], language=language)
            )
            row = {
                "fixture": reference["name"],
                "language": language,
                "seconds": reference["seconds"],
                "key_cosine": [float(key_cosines.mean()), float(key_cosines.min())],
                "value_cosine": [float(value_cosines.mean()), float(value_cosines.min())],
                "forced_agreement": [
                    sum(a == b for a, b in zip(forced, reference["tokens"])),
                    len(reference["tokens"]),
                ],
                "tokens_match": predicted == reference["tokens"],
                "word_times": compare_words(times, reference["times"]),
                "window_frames": mel.shape[2],
                "classes": len(classes),
                "class_logit_error": class_error,
                "encode_seconds": encode_seconds,
                "decode_seconds": decode_seconds,
                "text": processor.tokenizer.decode(predicted, skip_special_tokens=True),
            }
            rows.append(row)
            w = row["word_times"]
            print(
                f"{reference['name']:32} K {row['key_cosine'][0]:.6f}/{row['key_cosine'][1]:.4f} "
                f"V {row['value_cosine'][0]:.6f}/{row['value_cosine'][1]:.4f} "
                f"forced {row['forced_agreement'][0]}/{row['forced_agreement'][1]} match {row['tokens_match']} "
                f"times {w['identical']}/{w['words']} max {w['max_difference']} "
                f"window {mel.shape[2]} classes {len(classes)} logit error {class_error:.2e} "
                f"{encode_seconds * 1000:.0f} + {decode_seconds * 1000:.0f} ms"
            )
            if not row["tokens_match"]:
                print(f"    transformers {reference['text']!r}\n    {name:12} {row['text'].strip()!r}")
        report["backends"][name] = rows
        total = sum(r["word_times"]["words"] for r in rows)
        print(
            f"{name}: key cosine {np.mean([r['key_cosine'][0] for r in rows]):.6f} / {min(r['key_cosine'][1] for r in rows):.4f}, "
            f"value cosine {np.mean([r['value_cosine'][0] for r in rows]):.6f} / {min(r['value_cosine'][1] for r in rows):.4f}, "
            f"forced {sum(r['forced_agreement'][0] for r in rows)} / {sum(r['forced_agreement'][1] for r in rows)}, "
            f"transcripts {sum(r['tokens_match'] for r in rows)} / {len(rows)}, "
            f"word times {sum(r['word_times']['identical'] for r in rows)} identical and "
            f"{sum(r['word_times'].get('within_20_ms', 0) for r in rows)} within 20 ms of {total}"
        )
    report_name = artifacts.name if artifacts is not None else variant.name
    destination = args.report or cohere.REPORTS_DIR / f"verify-{report_name}.json"
    cohere.write_json(destination, report)
    print(f"Wrote {destination}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
