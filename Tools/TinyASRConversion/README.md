# TinyASR conversion

This maintainer tool converts TinyASR language packs to Core ML
for AnySpeechRecognizer's `TinyASRSpeechModel`.
It also packages verified conversions for Hugging Face
and checks the package before a maintainer uploads it.
The tool is not part of the Swift package products, and it never uploads.

## Source

| Source | Revision | Use |
| --- | --- | --- |
| [TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) | `72d3693c9cebc8e41cdcf687e4d3c7f7dab0c92e` | The language packs, `models/<pack>.tzf.gz`, and Silero VAD |
| [dkaraush/tinyasr](https://github.com/dkaraush/tinyasr) | `ded454fb883c967cbb970a866170ada4b7f85fc9` | The Rust runtime, which is the reference |

Both revisions are licensed under the Apache License, Version 2.0.
Earlier revisions had the GPL-3.0, so do not take code or files from them.

The converter reads the packs that TinyASR ships, not its float32 checkpoints.
A pack stores its weights as INT4 codes in groups of 64, and as INT8 codes in the joiner,
the decoder, and the embedding.
TinyASR trained the model with this quantization,
so the converter keeps the codes and the scales, and quantizes nothing again.
`zipformer.py` computes the encoder in PyTorch without icefall or k2.

## Outputs

`convert.py` writes one directory for each pack, `build/<pack>/`:

| File | Contents | `en-es-it-pt` |
| --- | --- | --- |
| `AudioEncoder.mlmodelc` | The full-context audio encoder, with one function for each window | 36.5 MB |
| `weights.safetensors` | The decoder, the joiner, the end-of-turn head, the language vectors, and Silero VAD | 6.4 MB |
| `tinyasr_config.json` | The settings, the languages, and the tokens | < 0.1 MB |
| `conversion.json` | The source, the tool versions, and the size and SHA-256 digest of every file | < 0.1 MB |

The unpacked source of `en-es-it-pt` has 36.9 MB, without Silero VAD.
The conversion has 42.9 MB.
The difference is the program text of the four windows, float16 constants, and Silero VAD.

### Tensor interface

This is contract version 1.
`tinyasr_config.json` records it, and the runtime rejects another version.

The encoder is an ML program with an iOS 18 and macOS 15 deployment target.
It has the functions `window_256`, `window_512`, `window_1088`, and `window_1536`,
which share one set of weights.
The number is F, the length of the window in frames of 20 ms.

| Tensor | Type and shape | Contents |
| --- | --- | --- |
| `features` | Float16 [1, 2F + 7, 80] | Log-mel features every 10 ms, and zeros after them |
| `language` | Float16 [1, 1, D] | The language's row of `lang_embed.weight` |
| `valid` | Float16 [1, F] | 1 for each frame of the segment, and 0 after them |
| `encoded` (output) | Float16 [1, F / 2, 512] | One row for each 40 ms |

A segment of T feature frames has (T - 7) / 2 valid frames, rounded down,
and half as many valid output rows, rounded up.
The padding is masked, so it does not change the valid rows.

In `weights.safetensors`, a quantized tensor has INT8 codes under its name
and Float32 scales, `[rows, groups]`, under its name with the suffix `.scales`.

## Setup

Requirements:

- macOS on Apple silicon with Xcode, for `xcrun coremlcompiler`.
- [uv](https://docs.astral.sh/uv/).
- For the comparison with the Rust runtime: Rust, and a clone of the runtime at its revision.

```sh
cd Tools/TinyASRConversion
uv sync
```

Set `TINYASR_BUILD_DIR` to keep downloads and outputs outside `build/`.

## Convert

```sh
uv run python convert.py --pack en-es-it-pt
```

The first run downloads the pack, about 32 MB, to `build/cache/`.
The conversion took 91 s on a busy M4 Max.
`tinyasr.py` lists the names of the packs.

## Verify

```sh
uv run python verify.py --pack en-es-it-pt --runtime ~/src/tinyasr --every-window clip.flac=en clip2.flac=es
```

The script compares the features, the PyTorch encoder, and the greedy tokens with the Rust runtime,
and the Core ML encoder with PyTorch.
`reference.py` builds the Rust runtime in `build/reference`
with a small module that exposes these parts,
and it can also print the words of whole recordings.
The reference computes in float32 (`TINYASR_KERNEL=f32`).
By default, the Rust runtime rounds activations to INT8,
which changed the tokens or their frames in 11 of the 38 clips below.

### Results

These are the results for 38 LibriSpeech test-clean clips of about 2, 5, 10, and 20 seconds,
each in every window that holds it, on an M4 Max with macOS 27.0.1.
The error is the root mean square of the difference, relative to that of the reference.

| Pack | Comparison | Runs | Mean error | Largest error | Same tokens |
| --- | --- | --- | --- | --- | --- |
| `en-es-it-pt` | PyTorch with Rust | 38 | | 0.009% | 38 |
| `en-es-it-pt` | Core ML on the GPU with PyTorch | 122 | 0.19% | 0.89% | 120 |
| `en-es-it-pt` | Core ML on the CPU with PyTorch | 122 | 0.88% | 2.25% | 122 |

## Findings

### Core ML and Core AI

Before the runtime was written, the `en-es-it-pt` encoder was exported
from one PyTorch module to Core ML and to Core AI, Apple's newer framework,
and both were measured from Swift.
The Mac was an M4 Max with macOS 27.0.1 that also did other work.
The load is its one-minute load average during the run.
The clips are the 38 above, and the times are medians in milliseconds.

| Asset | Size | Largest error | Same tokens | First load and run | Later load | 2, 5, 10, and 20 s clips | Peak memory | Load |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Core ML, four windows, GPU | 35,568 KiB | 0.84% | 37 of 38 | 3.5 s | 0.04 s | 7.5, 7.3, 9.2, 14.5 | 424 MB | 20 |
| Core AI, four windows, GPU | 36,908 KiB | 0.63% | 36 of 38 | 19.3 s | 0.41 s | 18.7, 18.6, 21.1, 32.4 | 608 MB | 23 |
| Core ML, one window, GPU | 32,216 KiB | 0.73% | 37 of 38 | 1.5 s | 0.04 s | 19.6 for all | 473 MB | 16 |
| Core AI, one window, GPU | 32,892 KiB | 0.78% | 37 of 38 | 5.1 s | 0.10 s | 33.3 for all | 497 MB | 14 |

The windows were 256, 512, 1024, and 1408 frames, and the single window was 1408 frames.
All rows have the shipped INT4 weights.

Core ML was chosen for these reasons:

- It was about twice as fast, and it loaded faster.
- It was correct on the CPU. Core AI on the CPU was wrong for fixed windows:
  its error was 31%, and 17 of 28 clips kept their tokens. The cause was not found.
- It runs on macOS 26 and iOS 26. Core AI needs macOS 27 and iOS 27.

Other results of the comparison:

- Neither framework ran the whole encoder on the Neural Engine.
  Core AI could not compile it for the Neural Engine and used the GPU without an error.
  Core ML placed every operation on the CPU, and the load took 143 s.
- Inputs of variable length were not reliable.
  Core AI stopped the process with frequent reshapes enabled,
  and took 1 to 2.7 s for each new length without them.
  Core ML failed at the 20-second clips, with enumerated shapes and with ranges.
- Core ML's compute plan put all 2,065 operations of each window's function on the GPU.
  Core AI does not report where it runs an operation.

iOS devices, other Macs, power use, and other packs were not tested in this comparison.

### Weights

The shipped codes were as accurate in Core ML as float16 weights,
and the float16 encoder was 3.5 times as large (112,240 KiB for one window).
Core ML's 4-bit palettes, made with k-means and without training, had an error of 23% on the CPU
and unusable output on the GPU, so the shipped codes stay.

### Windows

The longest piece that the runtime decodes has 20 seconds after its first speech,
and usually needs 1,087 frames with the silence around it.
The end-of-turn head can read 30 seconds, which need about 1,510 frames.

### The decoder and Silero VAD

The token search, the end-of-turn head, and Silero VAD run in Swift with Accelerate.
They are small: a beam search over 20 seconds of audio took about 14 ms in a release build,
so another Core ML model would not make the runtime faster.

## Package and upload

```sh
uv run python package.py --output /tmp/tinyasr-publish en-es-it-pt
uv run python upload_dry_run.py --package /tmp/tinyasr-publish
```

The package has a folder for each pack, so that an application downloads only the pack of its language.
`upload_dry_run.py` checks every file and prints the upload commands, but it does not run them.
After an upload, `Tools/make-tinyasr-manifest.py` generates the manifests that pin the packs.
An upload replaces the files at the root of the repository,
so package every published pack together.

## License and attribution

The code in this directory is licensed under the Apache License, Version 2.0.
`zipformer.py`, `transducer.py`, `features.py`, and `pack.py` follow TinyASR's Rust source,
which has the same license.
TinyASR's Zipformer comes from [icefall](https://github.com/k2-fsa/icefall),
which is also licensed under the Apache License, Version 2.0.
[Silero VAD](https://github.com/snakers4/silero-vad) has the MIT License.
