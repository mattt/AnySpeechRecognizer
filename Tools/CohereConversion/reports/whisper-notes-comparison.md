# Comparison with the Whisper Notes conversion of Nano

This report compares AnySpeechRecognizer's Core ML conversion of Cohere Transcribe 2 Nano
with the conversion that Whisper Notes published on December 14, 2026,
on one Mac, before any change to this package.
Its purpose is to find which of their techniques can help this package.

## Setup

Measured on December 14, 2026,
on an M4 Max with 36 GB of memory, macOS 27.0.1 (26A434), and Xcode 27.2 (Swift 6.4.2).
Other sessions built and tested software on the Mac during the runs.

| Arm | Files | Host | Compute units |
| --- | --- | --- | --- |
| Whisper Notes | [`whispernotes/cohere-transcribe-2-nano-coreml`](https://huggingface.co/whispernotes/cohere-transcribe-2-nano-coreml) at `212777cb`, whose zip had the SHA-256 `978146f4…ad60cd` that their README gives | Their `example/` host from [WhisperNotesHQ/cohere-transcribe-2-nano-coreml](https://github.com/WhisperNotesHQ/cohere-transcribe-2-nano-coreml) at `44f8bd30`, built with their `build.sh`, unchanged | CPU and Neural Engine; CPU for the boundary head |
| This package, float16 | The published [`mattt/cohere-transcribe-2.0-nano-coreml`](https://huggingface.co/mattt/cohere-transcribe-2.0-nano-coreml) at `96c4d63d` | A harness on the package's internal API (`CohereRecognizer` and `CoreMLCohereEngine`), release build | The defaults: GPU encoder, CPU decoder, CPU word aligner |
| This package, int8 | `convert.py --variant 2.0-nano --weights int8` from `main` at `9ad3eba` | The same harness | The same defaults |

Their conversion starts from `CohereLabs/cohere-transcribe-2.0-nano` at `bb5db01c`,
and this package's from `5c711e69`.
The two revisions differ only in `README.md`:
`model.safetensors`, the configuration, the tokenizers,
and all 28 test clips and `tests/samples.json` have the same Git object and LFS digests.

Both hosts load the model, run a warm-up item that is not counted,
and then time each item from the samples to the timed words,
with the language set, verbatim transcripts, and word times on.
The times exclude reading the WAV file.
Peak memory is the peak physical footprint of the process
(`ledger_phys_footprint_peak` of `TASK_VM_INFO`), which both hosts read the same way.

Each run was a fresh process.
There were 8 rounds for each clip set; each round ran the three arms in turn,
and the order went through all six permutations of the arms.
Times below are medians of the 8 runs, and "faster" counts the rounds in which one arm took less time than another.

The clip sets:

- **Test clips:** the checkpoint's 28 test clips, two in each of the 14 languages (10 and 25 seconds each).
  `tests/samples.json` gives the transcripts and word times of transformers for them.
- **FLEURS:** the 8 FLEURS test recordings of their `example/data/clips.csv`, group `M`
  (English, Chinese, Japanese, and Vietnamese, 80.22 seconds in total).
  The FLEURS archives at `70bb2e84` store these recordings as 32-bit float WAV files.
  Converted to PCM16 with `rint(x × 32767)`, they have the right lengths
  but not the digests in the manifest, and no other common conversion matched either,
  so these files are not byte-identical to theirs.
  All arms read the same files.

## Results

### Time and memory

| Clip set | Arm | Seconds, median (range) | Peak footprint, median | Load, median | Warm-up item, median |
| --- | --- | --- | --- | --- | --- |
| 28 test clips | Whisper Notes | **6.32** (6.16–6.55) | **125 MiB** | 0.22 s | 0.19 s |
| 28 test clips | This package, float16 | 13.38 (13.14–14.44) | 630 MiB | 0.17 s | 0.79 s |
| 28 test clips | This package, int8 | 13.85 (13.17–14.89) | 659 MiB | 0.11 s | 2.37 s |
| 8 FLEURS clips | Whisper Notes | **0.81** (0.80–0.92) | **101 MiB** | 0.23 s | 0.07 s |
| 8 FLEURS clips | This package, float16 | 3.17 (3.12–3.43) | 536 MiB | 0.15 s | 0.71 s |
| 8 FLEURS clips | This package, int8 | 3.29 (3.19–3.52) | 564 MiB | 0.11 s | 2.27 s |

| Clip set | Pair | Faster in | Median paired saving |
| --- | --- | --- | --- |
| 28 test clips | Whisper Notes against float16 | Whisper Notes in 8 of 8 | 53.0% less time |
| 28 test clips | Whisper Notes against int8 | Whisper Notes in 8 of 8 | 54.1% less time |
| 28 test clips | float16 against int8 | float16 in 7 of 8 | 2.7% less time |
| 8 FLEURS clips | Whisper Notes against float16 | Whisper Notes in 8 of 8 | 74.3% less time |
| 8 FLEURS clips | Whisper Notes against int8 | Whisper Notes in 8 of 8 | 75.1% less time |
| 8 FLEURS clips | float16 against int8 | float16 in 7 of 8 | 2.4% less time |

Load times are for compiled models whose Core ML caches were warm.
The first load of each arm in this session took 21.3 s for Whisper Notes
(their models on the Neural Engine), 3.1 s for float16, and 2.1 s for int8 (one observation each).
This package's first encoder prediction on the GPU is slow, which the warm-up item shows.

### Stages

The stage times are sums over the clips, medians of the runs.
For Whisper Notes, a copy of their host with timers around the same calls ran 3 times for each set;
the timed runs above used the unchanged host.

| Clip set | Arm | Features | Encoder | Decoder | Word timing |
| --- | --- | --- | --- | --- | --- |
| 28 test clips | Whisper Notes | 0.05 s | 1.50 s | 4.42 s | 0.24 s |
| 28 test clips | This package, float16 | 0.11 s | 1.53 s | 4.25 s | 7.55 s |
| 28 test clips | This package, int8 | 0.11 s | 1.85 s | 4.32 s | 7.60 s |
| 8 FLEURS clips | Whisper Notes | 0.01 s | 0.16 s | 0.60 s | 0.04 s |
| 8 FLEURS clips | This package, float16 | 0.02 s | 0.42 s | 0.62 s | 2.15 s |
| 8 FLEURS clips | This package, int8 | 0.02 s | 0.50 s | 0.62 s | 2.14 s |

Whisper Notes' encoder time includes their separate cross-attention projection model.
In this package, almost all of the word timing (7.49 of 7.55 s) is the `WordAligner` prediction,
which computes and returns the logits of all 14,965 CTC classes for 438 tokens, in float32,
and runs the boundary head over 3,501 frames, for every segment.
The decoder took about 1.9 ms per step in both of this package's arms,
and about 2.2 ms per generated token in Whisper Notes' host.

### Transcripts

Each arm gave the same transcripts in all 8 runs.
On the test clips, against transformers' transcripts in `tests/samples.json`:

| Clip | Whisper Notes | This package, float16 | This package, int8 |
| --- | --- | --- | --- |
| `el_gr-1716__row_000235` | "το" became "τον" | Identical | Identical |
| `fr_fr-1735__row_000425` | Identical | Identical | "émigrant" became "immigrant" |
| `pl_pl-1769__row_000040` | "zniesionych" became "wzniesionych" | Identical | Identical |
| `cmn_hans_cn-1759__row_000709` | "Ballasbah-Lamanian" became "Ballasbahlanan", and "。" became "," | "。" became "," | "。" became "," |

The other 24 clips were identical in every arm.
On the FLEURS clips, the three arms agreed except for one Vietnamese clip
(`vi_vn/9897090359729012443`), where Whisper Notes and int8 wrote "minh" and float16 "Minh".

### Word times

On the test clips, against transformers' word times:

| Arm | Clips with the same number of words | Words compared | Identical | Within 20 ms | Largest difference |
| --- | --- | --- | --- | --- | --- |
| Whisper Notes | 27 of 28 | 890 | 852 | 879 | 1.94 s |
| This package, float16 | 28 of 28 | 953 | 951 | 952 | 80 ms |
| This package, int8 | 28 of 28 | 953 | 933 | 949 | 80 ms |

Words are compared by position when a clip has the same number of words.
On five of Whisper Notes' Chinese and Japanese clips the words' texts also differ,
because their host attaches punctuation, and sometimes the next character, to a token's word
("です。" for "です", "ほど、磁" for "ほど"); the times are still compared by position.
The 1.94 s difference is in `cmn_hans_cn-1759__row_000709`, whose transcript differs.
On the FLEURS clips, which have no reference times,
Whisper Notes and float16 agreed on 185 of 196 word times and int8 and float16 on 191 of 196.

## What the measurements support

| Whisper Notes technique | Evidence here | Decision for this package |
| --- | --- | --- |
| Encoder windows of 5, 15, and 35 seconds with one set of weights | This package runs every segment in the 35 s window. Its encoder took 53 ms for each FLEURS clip (4 to 14 s), against 20 ms in theirs. | Port: an encoder and word aligner with enumerated window lengths. |
| Word timing from the transcript's labels and the blank only | The word aligner is 56% of this package's time on the test clips and 67% on FLEURS, and returns a [438, 14,965] float32 matrix for each segment. Their word timing took 0.24 s against 7.55 s. | Port: the aligner takes the classes to score and returns only their logits. |
| int8 decoder weights | This package's decoder runs on the CPU, where the int8 conversion's decoder took as long as float16 (4.32 s against 4.25 s). Their 42% saving was inside FluidAudio's decoder. | Skip, unless the decoder on another compute unit changes this (checked in phase 2). |
| int8 encoder weights | The int8 encoder took longer than float16 on the GPU (1.85 s against 1.53 s), its first prediction took 2.4 s against 0.8 s, and it changed one transcript. | Keep the current defaults: float16 for Nano, int8 for 2.0 because of its size. |
| The six prompt tokens in one decoder call | The prompt is 6 decoder steps, about 12 ms for each clip, 2.4% of the time on the test clips before other changes. | Adopt only in a form that keeps every transcript identical (checked in phase 2). |
| One cache position returned for each step | This package keeps the self-attention cache in Core ML states, so the decoder returns no cache. Its update still rewrites every position of the cache at each step. | Check whether a one-position state update is faster (phase 2). |

Phase 2 adds its results to this report.
