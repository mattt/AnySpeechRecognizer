# Cohere Transcribe conversion

This maintainer tool converts Cohere's Transcribe 2 checkpoints to Core ML
for AnySpeechRecognizer's `CohereSpeechModel`,
which transcribes files and reports word times.
It also packages a verified conversion for Hugging Face
and checks the package before a maintainer uploads it.
The tool is not part of the Swift package products, and it never uploads.

## Source

| Variant | Checkpoint | Status |
| --- | --- | --- |
| `2.0-nano` | [CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) at `5c711e69110b7a9759876fe2e1ad4d831ab7bdc8` | Converted and verified with tensor contract 2 |
| `2.0` | [CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) at `48365bd792a8542f8a833ee468c261106a9dc80d` | Converted and verified with tensor contract 2 |

The converter loads the checkpoints with transformers,
whose `CohereAsrV2ForConditionalGeneration` first shipped in 5.27.0,
and traces its own wrappers around the checkpoint's modules.
It does not run code from the checkpoints' repositories.
The two models have the same tensor interface
except for the number of decoder layers (4 in Nano, 8 in 2.0)
and the width of the encoder's hidden states (768 in Nano, 1,280 in 2.0).
Revisions are defined in `cohere.py`.

## Outputs

`convert.py` writes one directory per variant, `build/<variant>/`:

| File | Contents | `2.0-nano` | `2.0` |
| --- | --- | --- | --- |
| `AudioEncoder.mlmodelc` | Audio encoder for windows of 5, 15, and 35 seconds with float16 weights, or 35 seconds with int8 weights, and the keys and values of the decoder's cross-attention | 735 MB | 1,998 MB |
| `TextDecoder.mlmodelc` | Text decoder for one token, with a 512-token KV cache in Core ML states | 152 MB | 152 MB |
| `WordAligner.mlmodelc` | Word timestamp (CTC) head for the classes of a transcript, and word boundary head | 54 MB | 85 MB |
| `tokenizers.json` | The text and alignment tokenizers | 1 MB | 1 MB |
| `cohere_transcribe_config.json` | Prompt token IDs, languages, and audio and alignment settings | < 1 MB | < 1 MB |
| `conversion.json` | Source, tool versions, settings, and the size and SHA-256 digest of every file | < 1 MB | < 1 MB |
| `README.md` | Model card with the license and attribution | < 1 MB | < 1 MB |

Each variant has a default weight format, which is the form to publish:
float16 for `2.0-nano`, and int8 for `2.0`.
`--weights` selects the other one, and `convert.py` then writes `build/<variant>-<weights>`.

int8 weights are linear symmetric, with one scale per output channel,
for encoder and decoder tensors of 2,048 or more elements.
The decoder's token embedding table, which the output head shares,
and the rotary tables stay float16.
The word aligner is float32 in both formats.
See [int8 and float16](#int8-and-float16) for the choice.

### Tensor interface

This is tensor contract 2.
`cohere_transcribe_config.json` records it as `contract_version`,
and the runtime rejects a directory with another contract
(a conversion without the field has contract 1).
Contract 1 had one fixed encoder window and an aligner that returned the logits of every class.

The models are ML programs with an iOS 18 and macOS 15 deployment target,
which stateful models need.
L is the number of decoder layers and D the width of the encoder.
F is the number of mel frames in a window: 501, 1,501, or 3,501, for 5, 15, or 35 seconds.
An int8 encoder has only the 3,501-frame window (see [Findings](#findings)),
and `audio.windows` in `cohere_transcribe_config.json` lists the windows of a conversion.
T is the number of encoder tokens for F frames: 63, 188, or 438.
K is the number of alignment classes that the caller asks for.

| Model | Inputs | Outputs | States |
| --- | --- | --- | --- |
| Encoder | `mel` Float32 [1, 128, F], `mel_length` Int32 [1] | `cross_keys` and `cross_values` Float16 [L, 8, T, 128], `timestamp_states` and `boundary_states` Float32 [1, T, D] | None |
| Decoder | `input_ids` Int32 [1, 1], `position_ids` Int32 [1], `causal_mask` Float32 [1, 1, 1, 512], `cross_mask` Float32 [1, 1, 1, 438] | `token_ids` Int32 [1, 1] | For each layer, `key_cache_<n>` and `value_cache_<n>` Float16 [1, 4, 512, 128], and `cross_key_<n>` and `cross_value_<n>` Float16 [1, 8, 438, 128] |
| Word aligner | `timestamp_states` and `boundary_states` Float32 [1, T, D], `mel` Float32 [1, 128, F], `mel_length` Int32 [1], `classes` Int32 [K] | `class_logits` Float32 [T, K], `boundary_logits` Float32 [F, 2] | None |

With float16 weights, the encoder's `mel` input has the three enumerated shapes,
and one set of weights serves them; with int8 weights, it has the one fixed shape.
The runtime takes the shortest window that holds the segment.
The encoder takes log-mel features with the frames after `mel_length` set to zero.
It masks the padding after each convolution and in attention, as transformers does,
so in exact arithmetic the padding does not change the valid rows
and a segment gets the same rows from each window that holds it.
In float16 on the GPU, rounding can still differ slightly between windows
(see [Findings](#findings)).

The word aligner cannot mix enumerated and range shapes in one model,
so its inputs have ranges: 1 to 438 tokens, 1 to 3,501 frames, and 1 to 14,965 classes.
The caller passes the encoder states and the mel of the same window.

One encoder pass serves the transcript and the word times.
The caller copies `cross_keys` and `cross_values` into the first T tokens of the decoder's states
once for each segment, sets the rest to zero, and masks them with `cross_mask`.
The decoder reads them at each step.
The two other outputs are the hidden states
of the layers that the word timestamp and word boundary heads read.

The word aligner returns the word timestamp logits of the classes in `classes` only:
the alignment labels of the transcript and the blank.
The Viterbi alignment takes exactly one class for each token on every path,
so the log-softmax normalizer, which is the same for every class of a frame,
does not change the best path, and the aligner does not compute it.

The decoder writes the key and value of its token at `position_ids`,
in place (`slice_update`), and attends over the cache with `causal_mask`,
an additive mask that is 0 where the token may attend and -10,000 elsewhere.
`cross_mask` masks the encoder's padding in the same way.
`token_ids` holds the greedy next token.

## Setup

Requirements:

- macOS on Apple silicon with Xcode, for `xcrun coremlcompiler`.
- [uv](https://docs.astral.sh/uv/).
- Disk space for the checkpoints (4.9 GB for both) and the outputs.

```sh
cd Tools/CohereConversion
uv sync
```

The lock file pins Python 3.12, PyTorch 2.8.0, transformers 5.27.0,
coremltools 9.0, and NumPy 2.3.5.
coremltools 9.0 warns that it has not tested PyTorch 2.8,
but transformers 5.27 imports a module that PyTorch 2.7 lacks.
Set `COHERE_BUILD_DIR` to keep checkpoints, outputs, and reports outside `build/`.

## Convert

```sh
uv run python convert.py --variant 2.0-nano
uv run python convert.py --variant 2.0
```

The first run of each variant downloads its checkpoint to `build/cache/`.
On an M4 Max with macOS 27.0.1, with the checkpoint downloaded,
the Nano conversion took about 20 s and the 2.0 conversion 132 s.

## Verify

```sh
uv run python verify.py --variant 2.0-nano
uv run python verify.py --variant 2.0-nano --backends wrapper
uv run python verify.py --variant 2.0-nano --artifacts build/2.0-nano-int8
uv run python verify.py --variant 2.0-nano --encoder-units CPU_AND_NE --decoder-units CPU_AND_NE
```

The fixtures are the checkpoint's 28 test clips, two in each of the 14 languages.
`--audio` adds files.
For each fixture, the verifier checks:

1. **Encoder.** The cross-attention keys and values of the valid tokens against transformers.
2. **Decoder.** With the reference keys and values,
   the greedy token after each prefix of `generate()`'s output (teacher forcing).
3. **Transcripts.** Greedy decoding with the converted encoder and decoder
   against `generate()`, token for token.
4. **Word times.** transformers' word alignment with the converted models' outputs,
   for the reference transcript, against the same method with the reference logits.

`--backends wrapper` runs the traced PyTorch wrappers instead of Core ML,
which separates wrapper error from conversion error.
The report is `build/reports/verify-<directory>.json`.

### Results

Observed on an M4 Max with macOS 27.0.1:
the Nano rows marked "contract 2" on December 14, 2026, the 2.0 rows marked "contract 2"
on December 15, 2026, and the other rows, with the contract 1 conversions, on December 8, 2026.
transformers itself reproduced the checkpoint's expected transcript and word times
for all 28 clips of both variants.
The word times are for 953 words with Nano and 942 with 2.0.

| Artifacts | Encoder / decoder units | Key cosine, mean / min | Teacher-forced tokens | Identical transcripts | Word times identical / within 20 ms |
| --- | --- | --- | --- | --- | --- |
| Nano, PyTorch wrappers, contract 2 | | 1.0000 / 1.0000 | 2,050 / 2,050 | 28 / 28 | 953 / 953 |
| Nano, float16, contract 2 | GPU / CPU | 0.9999 / 0.488 | 2,049 / 2,050 | 28 / 28 | 951 / 953 |
| Nano, PyTorch wrappers | | 1.0000 / 1.0000 | 2,050 / 2,050 | 28 / 28 | 953 / 953 |
| Nano, int8 | GPU / CPU | 0.9992 / 0.404 | 2,049 / 2,050 | 26 / 28 | 933 / 949 |
| Nano, int8 | Neural Engine / Neural Engine | 0.9967 / 0.353 | 2,049 / 2,050 | 26 / 28 | 926 / 942 |
| Nano, float16 | GPU / CPU | 0.9999 / 0.488 | 2,049 / 2,050 | 28 / 28 | 951 / 953 |
| Nano, float16 | Neural Engine / Neural Engine | 0.9965 / 0.352 | 2,049 / 2,050 | 28 / 28 | 925 / 941 |
| 2.0, PyTorch wrappers, contract 2 | | 1.0000 / 0.9999 | 2,056 / 2,056 | 28 / 28 | 942 / 942 |
| 2.0, int8, contract 2 | GPU / CPU | 0.9941 / 0.158 | 2,055 / 2,056 | 26 / 28 | 915 / 929 |
| 2.0, int8 | GPU / CPU | 0.9941 / 0.158 | 2,055 / 2,056 | 26 / 28 | 915 / 929 |
| 2.0, float16 | GPU / CPU | 0.9999 / 0.684 | 2,056 / 2,056 | 25 / 28 | 936 / 940 |

The two transcripts that differ with Nano int8 have "immigrant" for "émigrant" in French
and a comma for a full stop in Chinese.
A few encoder tokens deviate strongly in every conversion, as the minimum cosines show.
The two transcripts that differ with 2.0 in int8, in contract 1 and contract 2,
have commas added in Arabic (`ar_eg-1795__row_000336`)
and "Eroctive 2002." for "(RockTiv, 2002)" in English (`en_us-1852__row_000300`).
A 2.0 int8 conversion with the three windows, which the converter no longer makes,
gave the same 26 transcripts, 2,055 teacher-forced tokens, and 923 / 937 word times.

The verifier pads the reference keys and values of the decoder test to 438 tokens,
as the runtime does,
and compares the aligner's class logits with transformers' logits of the same classes:

- **Nano (float16, contract 2).** 14 of the 28 clips took the 15-second (1,501-frame) window
  and 14 took the 35-second (3,501-frame) window.
  The clip maximum class-logit error against transformers was 0.0002 to 0.018
  (at most 0.02) with the PyTorch wrappers,
  and 0.17 to 16.23 with Core ML at the encoder tokens that deviate.
  Against transformers on the reference transcripts,
  Core ML word times differed by at most 10 ms (951 of 953 identical, all 953 within 20 ms),
  and the PyTorch wrappers matched all 953 word times.
  In the paired Swift runs against the published contract 1 conversion across 36 clips
  (the 28 test clips and 8 FLEURS clips),
  two words differed by 10 ms each (`el_gr-1752__row_000511` and FLEURS `vi_vn/9897090359729012443`),
  and all other word times matched;
  10 ms is the largest difference observed in those paired runs,
  not a bound that `verify.py` checks.
- **2.0 (int8, contract 2).** All 28 clips used the 35-second (3,501-frame) window.
  The clip maximum class-logit error against transformers was 0.008 to 11.01
  with the PyTorch wrappers,
  and 17.81 to 28,882.56 with Core ML at the encoder tokens that deviate.
  Against transformers on the reference transcripts across all 28 clips,
  Core ML matched 915 of 942 word times identically and 929 within 20 ms,
  with a maximum difference of 400 ms on `cmn_hans_cn-1759__row_000709`;
  the contract 1 verification of 2.0 had the same counts
  and the same 400 ms maximum on the same clip.
  The PyTorch wrappers matched all 942 word times.
  In the paired Swift runs against the published contract 1 conversion across all 36 clips,
  every word time matched.

### Test fixtures

Two scripts write what transformers computes for generated signals and logits
into the fixtures of the Swift tests:

```sh
uv run python mel_reference.py ../../Tests/AnySpeechRecognizerTests/Cohere/Fixtures/audio.json
uv run python alignment_reference.py ../../Tests/AnySpeechRecognizerTests/Cohere/Fixtures/alignment.json
```

The Swift word aligner gives exactly transformers' results for every case in the fixture:
the words and labels of 37 texts, 278 timed texts
(188 with refined boundaries, 22 that fall back to CTC times, and 68 that cannot be aligned),
and 40 boundary placements.

### Reference runs

`reference_runs.py` transcribes a subset of `Tools/natural-speech-eval.py`
with the transformers model and writes runs that its `score` command reads:

```sh
uv run python reference_runs.py --root /tmp/natural-eval --set fleurs-de --variant 2.0-nano --threads 4
```

The [README](../../README.md#accuracy-and-performance) has the error rates.
`evaluation/` has the counts behind them, with one file for each conversion.

## Findings

These are from macOS 27.0.1, Xcode 27.2, and coremltools 9.0.
Other jobs used this Mac during the measurements, so treat the times as rough.

- **Windows.** Contract 1 had one fixed window of 35 seconds, the model's longest segment.
  Whisper Notes' conversion has windows of 5, 15, and 35 seconds
  (see [the comparison](reports/whisper-notes-comparison.md)),
  and this conversion takes the same lengths, as enumerated shapes of one encoder.
  With Nano in float16 on the GPU, Core ML prepares the model again each time the input shape changes,
  which took about 450 ms for each call that changed the window.
  The runtime therefore loads one `MLModel` for each window from the same compiled model.
  With Nano in float16 on the GPU, a pass then took 14, 24, and 45 ms for the three windows,
  and the extra instances raised the peak footprint by about 92 MiB.
  With Nano in float16 on the CPU, the passes took 31, 62, and 128 ms.
  In float16 on the GPU, the window can change a result through rounding:
  5 of the 845 files of the Nano evaluation had a different transcript than with contract 1,
  and one more French word was wrong.
  The report lists the five files.
- **Windows with int8 weights.** On the GPU, the first prediction of each window
  unpacks int8 weights again.
  With 2.0 in int8, one instance for each window took 15.6 s to load,
  and the first prediction of the 5-second and 15-second windows took 9.8 s each;
  later passes took 86, 192, and 644 ms.
  With one instance that changes shape, every change took about 10 s.
  A short window saves at most 0.56 s per segment,
  so the two short windows (about 20 s of first predictions) cost time
  unless a process encodes about 36 short segments,
  and int8 conversions have only the 35-second window.
  With that window, the encoder loaded in 9.8 s and took 0.78 s for its first prediction
  and 644 ms later.
  The peak footprint was about 8.7 GB in each form.
- **Transcribe 2 encoder on the CPU.** With int8 weights on the CPU,
  the 2.0 encoder with the three windows loaded in 3.9 s,
  had no slow first prediction (0.3 to 0.54 s),
  took 128, 288, and 531 ms per window,
  and the probe's peak footprint was 238 MiB instead of about 8.7 GB on the GPU.
  The runtime's default encoder units are the GPU for both variants,
  so the published 2.0 conversion keeps the GPU's single window;
  the [report](reports/whisper-notes-comparison.md#transcribe-2) has the measurements.
- **Word aligner.** In contract 1, the word aligner returned the logits of all 14,965 classes
  for 438 tokens.
  On the 28 test clips in the paired runs,
  the aligner prediction fell from 7.39 s (of 13.40 s total) to 0.22 s for Nano in float16
  (0.23 s for all word timing),
  and from 7.68 s (of 34.38 s total) to 0.31 s for 2.0 in int8
  (0.33 s for all word timing).
  Against contract 1 across the 36 paired clips,
  two Nano words moved by 10 ms each (the largest difference observed in those runs,
  not a checked bound) and all 2.0 word times matched;
  against transformers in `verify.py`, Core ML word times differed by up to 10 ms for Nano
  and up to 400 ms for 2.0 (on `cmn_hans_cn-1759__row_000709`,
  the same clip and maximum as in contract 1; see [Results](#results)).
  The aligner stays in float32, as transformers keeps it,
  because its norms sum over every mel frame.
  It returns logits because a log-softmax on the GPU was minus infinity for most classes.
- **Neural Engine.** `MLComputePlan` places all but 4 of the Nano encoder's 2,916 operations
  and all but 21 of Nano's int8 decoder's 590 on the Neural Engine.
  The Nano encoder is about as fast there as on the GPU (49 ms against 58 ms with int8),
  but it took about 14 s to load, and its keys are less exact (see the table).
  The transcript counts were the same, and the word times slightly worse,
  so the runtime uses the GPU for the encoder by default.
  2.0 was not tested on the Neural Engine.
- **Decoder cache.** Each step writes the key and value of its token into the cache state in place.
  Contract 1 rewrote the whole cache at each step,
  and a Nano decoder step on the CPU took 2.0 ms instead of 1.7 ms.
  With `index_put` on float32 caches, Core ML dropped the writes without an error,
  and the transcripts were wrong; `verify.py` catches this.
- **Decoder units.** A Nano decoder step of one token took 2.0 ms on the CPU, 2.5 ms on the GPU,
  and 3.7 ms on the Neural Engine, in float16 with contract 1,
  so the runtime runs the decoder on the CPU by default.
- **int8 decoder.** Whisper Notes' decoder has int8 weights.
  Here, an int8 Nano decoder step took 2.0 ms on the CPU, the same as float16,
  4.6 ms on the GPU, and 3.4 ms on the Neural Engine, so the decoder stays float16.
- **Prompt in one call.** A Nano decoder with a block of 1 to 8 tokens read the 6 prompt tokens
  in 4.1 ms instead of 6 steps of 1.7 ms,
  but its later one-token steps were about 0.1 ms slower, which cancels the saving,
  and it changed one of 36 transcripts ("。" became "," in a Chinese test clip).
  The decoder therefore keeps a block of one token.
- **Float16 overflow.** The residual streams reach about 900,
  and their squares in RMSNorm overflow float16.
  The wrapper divides each row by its largest magnitude first.
- **Embedding table.** With the shared token embedding and output head in int8,
  the Nano decoder on the CPU got one of 171 teacher-forced tokens wrong,
  and with the table in float16, none.
  The table costs 16 MB.
- **coremltools.** The Python binding of coremltools 9.0 frees a prediction's input arrays
  on a background thread without Python's lock, which crashed the verifier.
  `verify.py` keeps the arrays until it exits.

### int8 and float16

The first encoder prediction in each process is slow on the GPU,
because MPSGraph unpacks int8 weights
(and, with several windows, the first prediction of each window):
about 1.7 s with Nano and 9 to 13 s with 2.0,
against about 0.4 s and 2.5 s in float16.
Later predictions do not repeat this work.
int8 halves the size of the files.
Nano is small in float16, starts faster, and matched every transcript in the verification,
so its default is float16.
2.0 needs 4.3 GB in float16, so its default is int8.

Each time below is one run of the release build of `hear evaluate` with word times,
with the contract 1 conversions, and includes loading.
Peak memory is resident memory, which includes mapped weights, and then physical footprint.

| Conversion | 309 s file | 26 s file | Peak resident | Peak footprint |
| --- | --- | --- | --- | --- |
| Nano, int8 | 8.3 s | 2.5 s | 1.11 GB | 0.58 GB |
| Nano, float16 | 6.1 s | 1.0 s | 1.51 GB | 0.56 GB |
| 2.0, int8 | 31.9 s | 11.7 s | 4.34 GB | 9.26 GB |
| 2.0, float16 | 28.4 s | 3.5 s | 8.12 GB | 9.06 GB |

A second run of the 309 s file with 2.0 in float16 took 19.1 s.

## Package and upload

The conversions are meant for the repositories
`mattt/cohere-transcribe-2.0-nano-coreml` and `mattt/cohere-transcribe-2.0-coreml`.

```sh
uv run python package.py --variant 2.0-nano --output /tmp/cohere-2.0-nano-publish
uv run python upload_dry_run.py --variant 2.0-nano --package /tmp/cohere-2.0-nano-publish

uv run python package.py --variant 2.0 --output /tmp/cohere-2.0-publish
uv run python upload_dry_run.py --variant 2.0 --package /tmp/cohere-2.0-publish
```

`package.py` packages the variant's default weights.
It needs a verification report of Core ML with the default compute units.
`--weights` selects the others, from `build/<variant>-<weights>`
with `evaluation/<variant>-<weights>.json`.

`package.py` copies the models, tokenizers, and configuration from `build/<variant>`
after it checks their sizes and digests against that directory's `conversion.json`.
It adds:

| File | Contents |
| --- | --- |
| `LICENSE` | The terms of the Apache License, Version 2.0. The source repositories have no license file. |
| `NOTICE` | The source and revision, the credit, and the changes, which section 4(b) of the License requires modified files to state. The source repositories have no NOTICE file to copy. |
| `README.md` | The model card, with the evaluation from `evaluation/<variant>.json` and the verification from `build/reports/verify-<variant>.json`. |
| `conversion.json` | The conversion record, with the size and SHA-256 digest of every file except itself and the card. |

`upload_dry_run.py` re-hashes every listed file, rejects hidden and unlisted files,
checks the license, the notice, and the card,
and prints the `hf` commands for a maintainer to run.

After the upload, pin the runtime's manifest to the uploaded commit
from the repository root.
Pass every published variant, because the generator replaces the whole file.

```sh
uv run Tools/make-cohere-manifest.py 2.0-nano@<commit> 2.0@<commit> \
    > Sources/AnySpeechRecognizer/Cohere/CohereModelManifest+BuiltIn.swift
mise run format
```

The generator reads sizes and digests from the Hugging Face API without downloading weights.
It refuses a conversion whose `conversion.json` records another tensor contract than the runtime's.
Without arguments, it writes a table without manifests, which is the state before the upload.

## License and attribution

The code in this directory is licensed under the Apache License, Version 2.0.
The wrappers in `cohere.py` reimplement forward passes of transformers'
`CohereAsrV2ForConditionalGeneration`, also licensed under the Apache License, Version 2.0.

The encoder windows of the float16 conversions
and the word aligner that scores only the transcript's classes
follow the conversion that Whisper Notes published in
[WhisperNotesHQ/cohere-transcribe-2-nano-coreml](https://github.com/WhisperNotesHQ/cohere-transcribe-2-nano-coreml).
This directory uses their ideas, not their code or their model files.

Cohere Transcribe 2 is licensed under the Apache License, Version 2.0.
Each output's `README.md`, `conversion.json`, and model metadata contain the attribution
that `cohere.py` defines.
