# SPDX-License-Identifier: Apache-2.0
"""Convert a Cohere Transcribe 2 checkpoint into AnySpeechRecognizer's Core ML artifacts.

Usage:
    uv run python convert.py --variant 2.0-nano
    uv run python convert.py --variant 2.0-nano --weights int8

The output directory holds the compiled audio encoder, text decoder, and word aligner, the tokenizers,
the prompt and model configuration, a conversion record, and a model card.
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import subprocess
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import coremltools as ct
import coremltools.optimize.coreml as cto
import numpy as np
import torch

import cohere

# Stateful models need the iOS 18 and macOS 15 specification.
DEPLOYMENT_TARGET = ct.target.iOS18
QUANTIZATION = {
    "mode": "linear_symmetric",
    "dtype": "int8",
    "granularity": "per_channel",
    "weight_threshold": 2048,
}
AUTHOR = "AnySpeechRecognizer"


def convert(module, example: tuple[torch.Tensor, ...], inputs, outputs, precision=ct.precision.FLOAT16, states=None):
    module = module.eval()
    with torch.no_grad():
        # Checking the trace would run stateful modules again and compare changed caches.
        traced = torch.jit.trace(module, example, check_trace=False)
    return ct.convert(
        traced,
        convert_to="mlprogram",
        inputs=inputs,
        outputs=outputs,
        states=states,
        minimum_deployment_target=DEPLOYMENT_TARGET,
        compute_precision=precision,
        skip_model_load=True,
    )


def quantize(model: ct.models.MLModel, weights: str, keep: tuple[str, ...]) -> ct.models.MLModel:
    """Quantizes weights to int8, except constants whose names start with a prefix in `keep`."""
    if weights == "float16":
        return model
    names = [
        op.name for op in model._mil_program.functions["main"].find_ops(op_type="const") if op.name.startswith(keep)
    ]
    config = cto.OptimizationConfig(
        global_config=cto.OpLinearQuantizerConfig(**QUANTIZATION), op_name_configs={name: None for name in names}
    )
    return cto.linear_quantize_weights(model, config=config)


def save(
    model: ct.models.MLModel,
    variant: cohere.Variant,
    weights: str,
    description: str,
    work: Path,
    destination: Path,
) -> None:
    """Compiles a model to `destination`, an .mlmodelc directory, with coremlcompiler."""
    model.short_description = f"{variant.title} {description}"
    model.author = AUTHOR
    model.license = f"{cohere.LICENSE}. {cohere.attribution(variant, weights)}"
    model.version = "1"
    model.user_defined_metadata["source_checkpoint"] = f"{variant.repo}@{variant.revision}"
    package = work / f"{destination.stem}.mlpackage"
    model.save(str(package))
    subprocess.run(
        ["xcrun", "coremlcompiler", "compile", str(package), str(work)], check=True, stdout=subprocess.DEVNULL
    )
    shutil.rmtree(package)
    if destination.exists():
        shutil.rmtree(destination)
    shutil.move(str(work / destination.name), str(destination))


def mel_inputs(weights: str) -> list[ct.TensorType]:
    """The encoder's inputs: `mel` has one enumerated shape for each window, with the longest as the default,
    or a fixed shape if there is only one window."""
    shapes = [(1, cohere.MEL_BINS, frames) for frames in cohere.window_frames(weights)]
    mel = shapes[0] if len(shapes) == 1 else ct.EnumeratedShapes(shapes=shapes, default=shapes[-1])
    return [
        ct.TensorType(name="mel", shape=mel, dtype=np.float32),
        ct.TensorType(name="mel_length", shape=(1,), dtype=np.int32),
    ]


def mel_example() -> tuple[torch.Tensor, torch.Tensor]:
    frames = cohere.MAX_FRAMES
    return torch.zeros(1, cohere.MEL_BINS, frames), torch.tensor([frames], dtype=torch.int32)


def export_encoder(model, weights: str) -> ct.models.MLModel:
    """One set of weights for every window length of the weight format, as enumerated shapes of `mel`."""
    converted = convert(
        cohere.Encoder(model, cohere.MAX_FRAMES),
        mel_example(),
        mel_inputs(weights),
        [
            ct.TensorType(name="cross_keys", dtype=np.float16),
            ct.TensorType(name="cross_values", dtype=np.float16),
            ct.TensorType(name="timestamp_states", dtype=np.float32),
            ct.TensorType(name="boundary_states", dtype=np.float32),
        ],
    )
    return quantize(converted, weights, keep=("rope_",))


def export_decoder(model, weights: str) -> ct.models.MLModel:
    wrapper = cohere.Decoder(model, cohere.CONTEXT, cohere.MAX_TOKENS)
    converted = convert(
        wrapper,
        wrapper.example_inputs(),
        [
            ct.TensorType(name="input_ids", shape=(1, 1), dtype=np.int32),
            ct.TensorType(name="position_ids", shape=(1,), dtype=np.int32),
            ct.TensorType(name="causal_mask", shape=(1, 1, 1, cohere.CONTEXT), dtype=np.float32),
            ct.TensorType(name="cross_mask", shape=(1, 1, 1, cohere.MAX_TOKENS), dtype=np.float32),
        ],
        [ct.TensorType(name="token_ids", dtype=np.int32)],
        states=[
            ct.StateType(wrapped_type=ct.TensorType(shape=shape, dtype=np.float16), name=name)
            for name, shape in wrapper.state_shapes().items()
        ],
    )
    # The token embedding table, which the output head shares, and the rotary tables stay float16.
    return quantize(converted, weights, keep=("embed_tokens", "rope_"))


def export_aligner(model) -> ct.models.MLModel:
    """The word aligner stays in float32, as transformers keeps it: its norms sum over every mel frame.

    Core ML does not allow enumerated and range shapes in one model, and the number of classes needs a range,
    so the window lengths are ranges here too. The runtime passes only the encoder's windows.
    """
    mel, length = mel_example()
    width = model.config.encoder_config.hidden_size
    classes = model.config.alignment_head_config.vocab_size
    states = torch.zeros(1, cohere.MAX_TOKENS, width)
    tokens = ct.RangeDim(1, cohere.MAX_TOKENS, default=cohere.MAX_TOKENS)
    frames = ct.RangeDim(1, cohere.MAX_FRAMES, default=cohere.MAX_FRAMES)
    return convert(
        cohere.WordAligner(model, cohere.MAX_FRAMES),
        (states, states.clone(), mel, length, torch.arange(16, dtype=torch.int32)),
        [
            ct.TensorType(name="timestamp_states", shape=(1, tokens, width), dtype=np.float32),
            ct.TensorType(name="boundary_states", shape=(1, tokens, width), dtype=np.float32),
            ct.TensorType(name="mel", shape=(1, cohere.MEL_BINS, frames), dtype=np.float32),
            ct.TensorType(name="mel_length", shape=(1,), dtype=np.int32),
            ct.TensorType(name="classes", shape=(ct.RangeDim(1, classes, default=16),), dtype=np.int32),
        ],
        [
            ct.TensorType(name="class_logits", dtype=np.float32),
            ct.TensorType(name="boundary_logits", dtype=np.float32),
        ],
        precision=ct.precision.FLOAT32,
    )


def model_config(model, processor, path: Path, weights: str) -> dict[str, Any]:
    tokenizer = processor.tokenizer
    config = model.config
    template = json.loads((path / "processor_config.json").read_text())
    slots = template["prompt_slots"]

    def token(text: str) -> int:
        index = tokenizer.convert_tokens_to_ids(text)
        assert index != tokenizer.unk_token_id, text
        return index

    fixed = [piece for piece in template["prompt_template"] if "{" not in piece]
    # The mode and the language follow the fixed tokens, in this order.
    assert template["prompt_template"] == [*fixed, "<|{transcript_mode}|>", "<|{language}|>"]
    assert sorted(slots["language"]["values"]) == sorted(cohere.LANGUAGES)
    assert sorted(slots["transcript_mode"]["values"]) == sorted(cohere.MODES)
    assert token(fixed[0]) == config.decoder_start_token_id
    blank = processor.alignment_tokenizer.convert_tokens_to_ids(processor.word_start_token)
    assert blank == config.alignment_head_config.vocab_size - 1
    return {
        "contract_version": cohere.CONTRACT_VERSION,
        "context_length": cohere.CONTEXT,
        "decoder_layers": config.decoder_config.num_hidden_layers,
        "attention_heads": config.decoder_config.num_attention_heads,
        "head_size": config.decoder_config.head_dim,
        "encoder_hidden_size": config.encoder_config.hidden_size,
        "vocabulary_size": config.decoder_config.vocab_size,
        "end_token": config.eos_token_id,
        "prompt": {
            "prefix": [token(piece) for piece in fixed],
            "modes": {mode: token(f"<|{mode}|>") for mode in cohere.MODES},
            "languages": {code: token(f"<|{code}|>") for code in sorted(cohere.LANGUAGES)},
            "automatic_language": token(f"<|{slots['language']['auto']}|>"),
        },
        "audio": {
            "sample_rate": cohere.SAMPLE_RATE,
            "mel_bins": cohere.MEL_BINS,
            "frames": cohere.MAX_FRAMES,
            "tokens": cohere.MAX_TOKENS,
            "windows": list(cohere.window_frames(weights)),
            "subsampling_factor": processor.subsampling_factor,
            "dither": processor.feature_extractor.dither,
        },
        "alignment": {
            "classes": config.alignment_head_config.vocab_size,
            "blank": blank,
            "window_frames": processor.word_boundary_window_frames,
            "penalty": processor.word_boundary_penalty,
            "minimum_frames": processor.word_boundary_min_duration_frames,
        },
    }


def model_card(variant: cohere.Variant, record: dict[str, Any]) -> str:
    tools = record["tools"]
    return f"""---
license: apache-2.0
base_model: {variant.repo}
pipeline_tag: automatic-speech-recognition
library_name: coreml
tags:
- coreml
- speech-recognition
---

# {variant.title} for Core ML

This directory contains a Core ML conversion of
[{variant.repo}](https://huggingface.co/{variant.repo}) at revision `{variant.revision}`
for [AnySpeechRecognizer](https://github.com/mattt/AnySpeechRecognizer).

Weights: {record["conversion"]["weights"]}.
Converted with Python {tools["python"]}, PyTorch {tools["torch"]}, transformers {tools["transformers"]},
coremltools {tools["coremltools"]}, and NumPy {tools["numpy"]} on macOS {tools["macos"]}.
`{cohere.CONVERSION_FILE}` lists the size and SHA-256 digest of every file.

## License

{record["attribution"]}
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--variant", choices=sorted(cohere.VARIANTS), default="2.0-nano")
    parser.add_argument(
        "--weights", choices=["int8", "float16"], help="Encoder and decoder weights (default: the published form)."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Default: build/<variant>, or build/<variant>-<weights> for weights that are not the default.",
    )
    parser.add_argument("--cache-dir", type=Path, default=cohere.DEFAULT_CACHE_DIR)
    args = parser.parse_args()

    started = time.monotonic()
    variant = cohere.VARIANTS[args.variant]
    weights = args.weights or variant.weights
    output = (args.output_dir or cohere.BUILD_DIR / variant.directory_name(weights)).resolve()
    output.mkdir(parents=True, exist_ok=True)
    path = cohere.snapshot(variant, args.cache_dir)
    model, processor = cohere.load_reference(path)
    config = model_config(model, processor, path, weights)
    tokenizers = json.dumps(cohere.tokenizers(path), ensure_ascii=False, separators=(",", ":"))
    print(f"Loaded {variant.repo}@{variant.revision} ({time.monotonic() - started:.0f} s)")

    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        for name, description, export in (
            (cohere.ALIGNMENT_FILE, "word timestamp and word boundary heads", lambda: export_aligner(model)),
            (cohere.DECODER_FILE, "text decoder", lambda: export_decoder(model, weights)),
            (
                cohere.ENCODER_FILE,
                "audio encoder for windows of " + ", ".join(map(str, cohere.WINDOW_SECONDS[weights])) + " seconds",
                lambda: export_encoder(model, weights),
            ),
        ):
            save(export(), variant, weights, description, Path(scratch), output / name)
            gc.collect()
            print(f"Exported {name} ({time.monotonic() - started:.0f} s)")

    cohere.write_json(output / cohere.CONFIG_FILE, config)
    (output / cohere.TOKENIZERS_FILE).write_text(tokenizers)
    record = {
        "source": {"repository": variant.repo, "revision": variant.revision},
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "tools": cohere.environment(),
        "conversion": {
            "weights": "float16, and float32 in the word aligner"
            if weights == "float16"
            else "int8 linear symmetric, one scale per output channel, for tensors of 2,048 or more elements, "
            "except the decoder's token embedding table (shared with the output head), the rotary tables, "
            "and the word aligner, which is float32; float16 otherwise",
            "quantization": None if weights == "float16" else QUANTIZATION,
            "compute_precision": "float16; float32 in the word aligner",
            "context_length": cohere.CONTEXT,
            "frames": cohere.MAX_FRAMES,
            "windows": list(cohere.window_frames(weights)),
            "contract_version": cohere.CONTRACT_VERSION,
            "minimum_deployment_target": "iOS18 (macOS 15)",
        },
        "license": cohere.LICENSE,
        "attribution": cohere.attribution(variant, weights),
    }
    (output / cohere.MODEL_CARD_FILE).write_text(model_card(variant, record))
    record["files"] = cohere.tree_files(output)
    cohere.write_json(output / cohere.CONVERSION_FILE, record)
    print(f"Wrote {output} ({time.monotonic() - started:.0f} s)")


if __name__ == "__main__":
    main()
