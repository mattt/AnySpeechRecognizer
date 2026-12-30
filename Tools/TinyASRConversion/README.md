# TinyASR conversion

This maintainer tool converts TinyASR language packs to Core ML
for AnySpeechRecognizer's `TinyASRSpeechModel`.
The conversions are published at
[mattt/tinyasr-coreml](https://huggingface.co/mattt/tinyasr-coreml).
The tool also packages verified conversions for Hugging Face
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
The packs have two kinds of encoder, a Zipformer and a Zapformer.
`zipformer.py` and `zapformer.py` compute them in PyTorch without icefall or k2,
with the parts that they share in `modules.py`.

## Outputs

`convert.py` writes one directory for each pack, `build/<pack>/`:

| File | Contents | `en-es-it-pt` (Zipformer) | `bn` (Zapformer) |
| --- | --- | --- | --- |
| `AudioEncoder.mlmodelc` | The full-context audio encoder, with one function for each window | 36.5 MB | 41.9 MB |
| `weights.safetensors` | The decoder, the joiner, the end-of-turn head, the language vectors, and Silero VAD | 6.4 MB | 3.4 MB |
| `tinyasr_config.json` | The settings, the languages, and the tokens | < 0.1 MB | < 0.1 MB |
| `LICENSE`, `NOTICE` | The Apache License, the source, the changes, and the license of Silero VAD | < 0.1 MB | < 0.1 MB |
| `conversion.json` | The source, the tool versions, and the size and SHA-256 digest of every file | < 0.1 MB | < 0.1 MB |

The unpacked source of `en-es-it-pt` has 36.9 MB, without Silero VAD, and the conversion has 42.9 MB.
For `bn`, the sizes are 40.1 MB and 45.3 MB.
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
`tinyasr.py` lists the names of the packs,
and `sources.json` has the digest of each unpacked source file and the languages of each pack.
Every use of a source file checks its digest, also when the file is already in `build/cache/`.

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
which changed the tokens or their frames in 11 of the 38 LibriSpeech clips below.

The report, `build/reports/verify-<pack>.json`, has a verdict and the digests of the files that it is for.
The verdict is `passed` only if all of these are true:

- Every encoder output, on the GPU and on the CPU, has a finite error of at most 5%.
- The PyTorch encoder has an error of at most 0.1% against the Rust runtime.
- The search with the converted decoder, on the Rust runtime's encoder output, gives the Rust runtime's tokens.
- Each language has a clip, and each window has a result on the GPU and on the CPU.
  `--every-window` runs each clip in every window that holds it,
  and adds the first 4 seconds of one clip of each language for the shortest window.

A difference in tokens on Core ML's output is reported, but it does not fail the verification.
`exceptions.json` lists the failures that are approved.
An entry applies to one pack, check, and clip, up to an error, and gives the reason.
Its `card` field is the sentence for the model card.
The verdict is then `passed with exceptions`.

`uv run python -m unittest` tests these rules and the model card without a model.

### Results

These are the results on an M4 Max with macOS 27.0.1.
The clips of `en-es-it-pt` are 38 utterances of LibriSpeech test-clean of about 2, 5, 10, and 20 seconds,
and 10 FLEURS test files in each of its four languages.
Those of `bn` are 40 FLEURS test files.
Each clip runs in every window that holds it,
and the runs include the 4-second excerpts for the shortest window.
The error is the root mean square of the difference, relative to that of the reference.

| Pack | Comparison | Runs | Mean error | Largest error | Same tokens |
| --- | --- | --- | --- | --- | --- |
| `en-es-it-pt` | PyTorch with Rust | 82 | | 0.011% | 82 |
| `en-es-it-pt` | Core ML on the GPU with PyTorch | 227 | 0.17% | 0.89% | 225 |
| `en-es-it-pt` | Core ML on the CPU with PyTorch | 227 | 0.87% | 2.49% | 222 |
| `bn` | PyTorch with Rust | 41 | | 0.010% | 41 |
| `bn` | Core ML on the GPU with PyTorch | 88 | 0.25% | 0.64% | 86 |
| `bn` | Core ML on the CPU with PyTorch | 88 | 0.81% | 1.75% | 88 |

### Every pack

The other 36 packs were converted and verified in the same way, with 8 FLEURS test files for each language
and 4 for each regional variety of Arabic.
The largest error is that of the Core ML encoder.
The last two columns compare the words of the Swift runtime and the Rust runtime for whole files.
In total, 745 of 760 files had the same words on the GPU, and 715 on the CPU.

| Pack | Size | Largest error, GPU | Largest error, CPU | Same words, GPU | Same words, CPU |
| --- | --- | --- | --- | --- | --- |
| `am` | 46.4 MB | 1.48% | 1.31% | 8 of 8 | 8 of 8 |
| `ar` | 53.6 MB | 0.43% | 1.31% | 95 of 96 | 95 of 96 |
| `be` | 46.4 MB | 0.48% | 0.81% | 8 of 8 | 8 of 8 |
| `bg-sr-hr-bs-sl-mk` | 46.4 MB | 1.31% | 4.30% | 54 of 56 | 54 of 56 |
| `el` | 45.3 MB | 0.41% | 1.67% | 8 of 8 | 7 of 8 |
| `en-fa` | 40.5 MB | 1.28% | 4.92% | 16 of 16 | 15 of 16 |
| `en-km` | 40.5 MB | 0.57% | 1.39% | 16 of 16 | 15 of 16 |
| `en-ru-uk` | 44.2 MB | 0.42% | 1.11% | 24 of 24 | 23 of 24 |
| `fa` | 45.3 MB | 0.49% | 1.19% | 8 of 8 | 8 of 8 |
| `fr-de` | 42.9 MB | 0.78% | 1.57% | 16 of 16 | 16 of 16 |
| `gu-bn-pa-si-or-as` | 48.0 MB | 0.86% | 4.06% | 44 of 48 | 40 of 48 |
| `he` | 47.4 MB | 0.49% | 1.69% | 7 of 8 | 6 of 8 |
| `hi-mr-ur` | 48.8 MB | 0.33% | 2.37% | 39 of 40 | 38 of 40 |
| `hu-fi-et` | 47.4 MB | 0.50% | 2.02% | 23 of 24 | 23 of 24 |
| `id-ms` | 42.9 MB | 0.44% | 1.79% | 16 of 16 | 15 of 16 |
| `ja` | 48.5 MB | 1.30% | 2.23% | 24 of 24 | 24 of 24 |
| `ka-hy` | 46.4 MB | 0.50% | 1.61% | 16 of 16 | 15 of 16 |
| `kk-ky` | 47.4 MB | 0.27% | 0.85% | 16 of 16 | 16 of 16 |
| `ko` | 47.4 MB | 1.71% | 3.45% | 8 of 8 | 8 of 8 |
| `ku` | 46.4 MB | 0.61% | 1.98% | 16 of 16 | 12 of 16 |
| `lt-lv` | 46.4 MB | 0.74% | 2.45% | 16 of 16 | 16 of 16 |
| `mn` | 46.4 MB | 0.20% | 0.65% | 8 of 8 | 8 of 8 |
| `my` | 45.3 MB | 0.43% | 2.24% | 8 of 8 | 8 of 8 |
| `nl-sv-no-da-is-af` | 48.0 MB | 0.73% | 1.72% | 56 of 56 | 54 of 56 |
| `pl-cs-sk` | 45.6 MB | 0.59% | 0.93% | 24 of 24 | 24 of 24 |
| `ro-sq` | 46.4 MB | 0.66% | 2.43% | 14 of 16 | 9 of 16 |
| `ta-te-kn-ml` | 48.5 MB | 0.84% | 1.54% | 32 of 32 | 29 of 32 |
| `tg` | 46.4 MB | 0.35% | 0.79% | 8 of 8 | 8 of 8 |
| `th-lo` | 46.4 MB | 0.66% | 1.96% | 16 of 16 | 15 of 16 |
| `tk` | 46.4 MB | 0.34% | 0.97% | 7 of 8 | 7 of 8 |
| `tr-az` | 42.9 MB | 1.43% | 1.30% | 16 of 16 | 16 of 16 |
| `tt-ba` | 47.4 MB | 0.31% | 0.86% | 14 of 16 | 13 of 16 |
| `uz` | 45.0 MB | 0.91% | 3.39% | 32 of 32 | 31 of 32 |
| `vi` | 46.4 MB | 1.63% | 2.64% | 8 of 8 | 8 of 8 |
| `yue` | 49.6 MB | 0.46% | 8.88% | 8 of 8 | 8 of 8 |
| `zh` | 55.8 MB | 1.43% | 2.11% | 16 of 16 | 15 of 16 |

PyTorch gave the same tokens as the Rust runtime for 930 of 933 clips of all 38 packs, with the excerpts.

- **`yue` fails on the CPU.** `verify.py` accepts an error of up to 5%, and one clip has up to 8.9%.
  Two of the clip's 40 ms frames cause it.
  They amplify small differences: noise of 0.1% in the features changes one of them by 6% in PyTorch too.
  In the shortest window that holds each clip, which is the window that the runtime uses,
  the tokens of all 8 clips are the same.
  In the window of 1,536 frames, one other clip has different tokens.
  The Swift runtime's words for all 8 whole files are the same as the Rust runtime's.
  `exceptions.json` approves this failure, so the verdict is `passed with exceptions`.
- **`tt-ba` fails the search check** for 1 of 16 clips, which are 8 Kazakh recordings run as Tatar and as Bashkir.
  In that clip, run as Bashkir, two durations of a blank token
  have scores that differ by less than 0.000004, so rounding can choose the other one.
  The converted decoder then writes two words in another way than the Rust runtime.
  Random noise of 0.01% to 0.3% in the encoder's output, in 40 trials at each of four levels,
  also changed two words of that clip in about half of the trials, and none in the others.
  With a beam search in the Swift runtime, the words of the clip are the same as the Rust runtime's on the GPU,
  and one word differs on the CPU.
  `exceptions.json` approves this failure for this clip only.
- FLEURS has no Sinhala, Albanian, Turkmen, Tatar, Bashkir, or Kurmanji, and no Norwegian in Nynorsk.
  The clips for these languages are Tamil, Romanian, Turkish, Kazakh, Sorani, and Bokmål.
  All varieties of Arabic use the same Egyptian files, because FLEURS has no others.
  One Czech file of 31 seconds was left out of the encoder's comparison, because no window holds it.
  They test the computation, but not the recognition of the language.
- Error rates were measured only for `en-es-it-pt` and `bn`.
  `evaluation/error-rates.json` has the counts of errors, which the model card shows.

## Test fixtures

`fixtures.py` writes the reference values of the Swift tests:
the features of a synthetic signal, and the token searches of small packs with random weights.
It contains nothing from a TinyASR pack.

```sh
uv run python fixtures.py ../../Tests/AnySpeechRecognizerTests/TinyASR/TinyASRFixtures/reference.json
```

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
- Core AI does not report where it runs an operation.

iOS devices, other Macs, power use, and other packs were not tested in this comparison.

### Compute units

`MLComputePlan` gives the same result for each of the four windows of a converted pack:

| Units | `en-es-it-pt`, 2,065 operations | `bn`, 1,892 operations |
| --- | --- | --- |
| `cpuAndGPU` | All on the GPU | All on the GPU |
| `cpuOnly` | All on the CPU | All on the CPU |
| `all` | At most 2 on the Neural Engine, and the others on the GPU | At most 2 on the Neural Engine, and the others on the GPU |

With `all`, the error and the tokens were as on the GPU, for both packs.
With `cpuAndNeuralEngine`, the `bn` encoder loaded without an error but gave wrong output:
the mean error of 8 clips was 27%, and 2 of them kept their tokens.
`MLComputePlan` could not load it for these units.
The `en-es-it-pt` encoder ran on the CPU after a load of 143 s.
Thus the runtime uses the GPU by default and rejects `cpuAndNeuralEngine`.

The converter keeps cumulative sums in float32, because the encoders use them for running means.

### Weights

The shipped codes were as accurate in Core ML as the same weights in float16.
For `en-es-it-pt`, the float16 encoder was 3.5 times as large (112,240 KiB for one window).
For `bn`, the float16 conversion had 132.8 MB in place of 45.3 MB.
On the clips above, its mean error was 0.25% on the GPU and 0.81% on the CPU, as with the shipped codes,
and as many runs kept their tokens.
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

### Live input

TinyASR's live session runs two passes: a streaming encoder with caches,
and the full-context encoder, which decodes the open sentence again about every 0.32 s.
The converter has only the full-context encoder, because that pass alone was enough.
This table compares the package's runtime, which decodes the open sentence again on the GPU,
with TinyASR's session, which ran both passes on the CPU with its default kernel.
The audio is 13 LibriSpeech recordings of 81 to 207 seconds and 30 Spanish FLEURS files,
2,189 s in blocks of 100 ms, with 4,889 words.
The times count from the end of a word, in audio time, without the time of the computation.

| | This runtime | TinyASR's session |
| --- | --- | --- |
| Word first shown, median and 90th percentile | 0.12 s, 0.40 s | 0.14 s, 0.46 s |
| Word shown from then on, median and 90th percentile | 0.16 s, 0.60 s | 0.16 s, 0.56 s |
| Word final, median and 90th percentile | 5.7 s, 12.7 s | 4.1 s, 9.8 s |
| Changed or removed words for 100 final words | 49 | 54 |
| Time for one update, median and 90th percentile | 19 ms, 36 ms | 55 ms, 140 ms |
| Time for all of the audio | 103 s | 470 s |

The load average was 10 to 36.
With the encoder on the CPU, this runtime took 230 s, and the other results were the same within 1%.
The final results of all 43 recordings had the same words as in file mode,
because the runtime decodes a piece in the same way in both modes.
TinyASR's session can end a sentence before the pause at its end, so its words become final sooner.

Live input differs from TinyASR's session on purpose, so that final results are the same as in file mode:

- The session keeps words that two decodings in a row wrote.
  In this runtime, each decoding replaces the last one.
- The session shows an ellipsis at a pause after which the speaker goes on.
  This runtime writes one only at the end of the audio.
- The session asks the end-of-turn head again at 0.48 s of a pause. This runtime asks once in each pause.
- Without a head, the session ends a sentence after 1.6 s of silence, and this runtime after 3 s, as in file mode.
- The session removes words of its streaming pass that repeat the words before them.
  This runtime has no streaming pass.
- This runtime balances quotation marks in volatile results too,
  so a quotation mark appears when its pair does.
- This runtime ends times at the end of the received audio,
  and starts no word before a time through which the caller has finalized.

## Package and upload

```sh
uv run python package.py --output /tmp/tinyasr-publish en-es-it-pt
uv run python upload_dry_run.py --package /tmp/tinyasr-publish
```

The package has a folder for each pack, so that an application downloads only the pack of its language.
Each folder has its own `LICENSE` and `NOTICE`, which the manifest lists, so an installation has them too.
`package.py` writes the model card from the conversion records, the reports, `evaluation/error-rates.json`,
and `languages.py`, which has the names of the languages and the identifiers that select them.
It refuses a pack whose files do not match `conversion.json`, whose windows, contract, or languages
are not those of a release, or whose report is missing, failed, incomplete, or for other files.
`upload_dry_run.py` checks every file and prints the upload commands, but it does not run them.
After an upload, `Tools/make-tinyasr-manifest.py` generates the manifests that pin the packs.
The package pins revision `6bba6aa14642ef524d4425e54a949cacd598e9bd`, which has all 38 packs.
An upload replaces the files at the root of the repository,
so package every published pack together.

## License and attribution

The code in this directory is licensed under the Apache License, Version 2.0.
`modules.py`, `zipformer.py`, `zapformer.py`, `transducer.py`, `features.py`, and `pack.py`
follow TinyASR's Rust source,
which has the same license.
TinyASR's Zipformer comes from [icefall](https://github.com/k2-fsa/icefall),
which is also licensed under the Apache License, Version 2.0.
[Silero VAD](https://github.com/snakers4/silero-vad) has the MIT License.
