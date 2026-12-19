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

## Phase 2: the changes and their measurements

Phase 2 changed this package's conversion and runtime to tensor contract 2,
which `Tools/CohereConversion/README.md` describes.
It does not load Whisper Notes' files or run their code.

### What changed and what did not

| Technique | Measurement | Result |
| --- | --- | --- |
| Encoder windows of 5, 15, and 35 seconds | One encoder with enumerated `mel` shapes. On the GPU, Core ML prepared the model again at each change of window, about 450 ms for each such call. With one `MLModel` instance for each window, loaded from the same compiled model, a pass took 14, 24, and 45 ms, and the peak footprint rose by about 92 MiB. | Adopted, with one instance for each window. |
| Word timing from the transcript's classes only | The word aligner takes `classes` and returns their logits only. Its prediction took 0.22 s for the 28 test clips, against 7.39 s. | Adopted. |
| Cache writes at the step's position only | An in-place slice of the cache state (`slice_update`) instead of a rewrite of the whole cache. A Nano decoder step on the CPU took 1.74 ms against 2.02 ms. | Adopted. |
| int8 decoder weights | A Nano decoder step took about 2.0 ms on the CPU, the same as float16, 4.6 ms on the GPU, and 3.4 ms on the Neural Engine. | Skipped: no compute unit was faster than the float16 decoder on the CPU. |
| The six prompt tokens in one decoder call | A decoder with a block of 1 to 8 tokens read the prompt in 4.07 ms instead of 6 steps of 1.74 ms, but its later steps took 1.73 ms against 1.62 ms for the one-token decoder in the same run, which cancels the saving. With the prompt in one call, one of the 36 clips changed: in `cmn_hans_cn-1759__row_000709`, "。" became ",". | Skipped: the output was not identical, and the total time did not fall. |

### Time and memory

Measured on December 14, 2026, on the same Mac and clip sets as phase 1, after the phase 1 runs.
"Published float16" is the published conversion at `96c4d63d` with the runtime before phase 2
(this branch at `c397f6d`), and "contract 2" is the new float16 conversion with the new runtime.
Each round ran both arms in fresh processes, and the order alternated from round to round;
there were 8 rounds.

| Clip set | Arm | Seconds, median (range) | Peak footprint, median | Load, median | Warm-up item, median |
| --- | --- | --- | --- | --- | --- |
| 28 test clips | Published float16 | 13.40 (13.09–14.33) | 628 MiB | 0.16 s | 0.78 s |
| 28 test clips | Contract 2 | **5.09** (4.90–5.29) | 646 MiB | 0.45 s | 0.49 s |
| 8 FLEURS clips | Published float16 | 3.20 (3.11–3.55) | 536 MiB | 0.16 s | 0.70 s |
| 8 FLEURS clips | Contract 2 | **1.13** (1.08–1.59) | 496 MiB | 0.45 s | 0.43 s |

Contract 2 was faster in 8 of 8 rounds on both clip sets,
with a median paired saving of 62.3% on the test clips and 64.7% on the FLEURS clips.
Its load takes longer because it loads three encoder instances.

| Clip set | Arm | Features | Encoder | Decoder | Word timing | Word aligner prediction |
| --- | --- | --- | --- | --- | --- | --- |
| 28 test clips | Published float16 | 0.11 s | 1.64 s | 4.26 s | 7.45 s | 7.39 s |
| 28 test clips | Contract 2 | 0.11 s | 1.13 s | 3.59 s | 0.23 s | 0.22 s |
| 8 FLEURS clips | Published float16 | 0.02 s | 0.44 s | 0.61 s | 2.13 s | 2.11 s |
| 8 FLEURS clips | Contract 2 | 0.02 s | 0.55 s | 0.51 s | 0.04 s | 0.04 s |

On the FLEURS clips, the encoder took longer with contract 2
because the first prediction of each window instance is slow on the GPU:
the warm-up item uses the 5-second or 15-second window,
and the first clip that needs the other one pays about 0.3 s.
Phase 1 measured Whisper Notes' host at 6.32 s and 0.81 s on these sets,
with peak footprints of 125 MiB and 101 MiB, in other runs of the same session.
This package's peak footprint stays near 500 to 650 MiB,
mostly the float16 encoder on the GPU.

### Transcripts and word times

Contract 2 gave the same transcripts as the published conversion on all 28 test clips
and all 8 FLEURS clips, in every run.
Against transformers, 27 of the 28 test transcripts are identical in both arms;
the other is the Chinese "。" that became "," in phase 1.

The word times of the two arms differ in two words, by 10 ms each:
one in `el_gr-1752__row_000511` and one in the FLEURS clip `vi_vn/9897090359729012443`.
All other words of the 36 clips have identical times.
Against transformers' word times on the test clips:

| Arm | Words | Identical | Within 20 ms | Largest difference |
| --- | --- | --- | --- | --- |
| Published float16 | 953 | 951 | 952 | 80 ms |
| Contract 2 | 953 | 950 | 952 | 80 ms |

10 ms (one mel frame) is therefore the largest word-time difference observed
in these paired runs against the published conversion, not a bound that `verify.py` checks.
In exact arithmetic, neither the windows nor the class-only aligner changes a word time:
`verify.py` with the PyTorch wrappers, which pad as the runtime does,
gives all 953 word times identical to transformers,
and with Core ML it gives 951 identical and 953 within 20 ms, as for the published conversion.
Both clips with a 10 ms difference used the 15-second window,
so float16 rounding in the shorter encoder window on the GPU is a likely cause,
but these runs do not separate it from rounding in the aligner.

### Evaluation sets

`Tools/natural-speech-eval.py` ran both arms on the 845 files of the Nano evaluation
(LibriSpeech utterances and 3–8 min files, and 100 FLEURS files each in German, French, and Japanese),
one process for each file, with automatic language.
The published arm used `hear` built from `c397f6d` with the published conversion.

| Set | Files | Published float16, error rate | Contract 2, error rate | Published float16, RTF | Contract 2, RTF |
| --- | --- | --- | --- | --- | --- |
| LibriSpeech test-clean, utterances | 252 | 1.94% | 1.94% | 0.0906 | 0.0526 |
| LibriSpeech test-other, utterances | 281 | 3.34% | 3.34% | 0.1053 | 0.0607 |
| LibriSpeech test-clean, 3–8 min files | 6 | 1.33% | 1.33% | 0.0197 | 0.0088 |
| LibriSpeech test-other, 3–8 min files | 6 | 2.20% | 2.20% | 0.0197 | 0.0088 |
| FLEURS German | 100 | 3.80% | 3.80% | 0.0538 | 0.0262 |
| FLEURS French | 100 | 5.59% | 5.62% | 0.0751 | 0.0433 |
| FLEURS Japanese (CER) | 100 | 4.42% | 4.42% | 0.0600 | 0.0318 |

The real-time factors include each process's slow first prediction.
On the 309-second file `clean-1188-133604-long`, three runs of each arm in alternating order
took 6.0 to 8.7 s with the published conversion and 3.1 s with contract 2,
with peak physical footprints of 554 to 573 MB and 480 to 482 MB.

The transcripts of 5 of the 845 files differ:

| File | Published float16 | Contract 2 | transformers (float32, CPU) |
| --- | --- | --- | --- |
| LibriSpeech `5764-299665-0005` | "their Creator" | "their creator" | "their Creator" |
| LibriSpeech `7975-280057-0002` | "Fristow" (3 times) | "Frostow" (3 times) | "Frostow" |
| FLEURS fr `10399459061919571703` | "site web" | "site Web" | "site Web" |
| FLEURS fr `10551999992203614767` | "des photos, etc. de suspects" | "des photos (exc.) de suspects" | "des photos, etc. de suspects" |
| FLEURS ja `11636650127940796108` | "マリーン" | "マリーニ" | "マリーン" |

Contract 2 matches transformers in two of these files and the published conversion in three.
For `7975-280057-0002` and `10551999992203614767`,
the verifier's Python pipeline with the contract 2 encoder on the GPU
gave each published transcript in the 35-second window and the contract 2 transcript in the 15-second window.
On the CPU, both windows gave the contract 2 transcript.
So on the GPU, the window changes these results through float16 rounding.
With the PyTorch wrappers in float32, the padding does not change the encoder's valid rows
(see `verify.py --backends wrapper`).

## Transcribe 2

Measured on December 15, 2026, on the same Mac and clip sets as for Nano.
The published arm is `mattt/cohere-transcribe-2.0-coreml` at `4e421e88` (contract 1, int8),
whose 19 files matched the digests that `main` pins,
with a harness on the runtime of `origin/main` at `9ad3eba`.
The contract 2 arm is `convert.py --variant 2.0` with its default int8 weights, with this branch's runtime.
Both used the default compute units: the encoder on the GPU and the decoder and word aligner on the CPU.

### Encoder windows with int8 weights

The first contract 2 conversion of Transcribe 2 had the three windows, as Nano has.
A probe that loads only the encoder measured it on the GPU, in a fresh process for each row:

| Encoder | Load | First prediction, 5 / 15 / 35 s | Later predictions, 5 / 15 / 35 s | Peak footprint |
| --- | --- | --- | --- | --- |
| One instance for each window | 15.6 s | 9,800 / 9,770 / 648 ms | 86 / 192 / 644 ms | 8,859 MiB |
| One instance for every window | 9.9 s | 10,163 / 10,234 / 10,590 ms | 10,079 / 10,172 / 10,660 ms | 8,686 MiB |
| One instance, 35 s window only | 9.8 s | 775 ms | 644 ms | 8,724 MiB |

On the GPU, Core ML unpacks the int8 weights at the first prediction of each input shape,
and with one shared instance, again at every change of shape.
With one instance for each window, a process pays about 10 s once for each short window that it uses,
and a short window saves at most 0.56 s per segment.
In a smoke run of the full runtime, the FLEURS clips took 12.3 s with the three windows,
because their second window cost 10 s.
So the converter now gives int8 encoders only the 35-second window,
and the published Transcribe 2 conversion keeps the encoder that contract 1 had.
Its word aligner and decoder have the contract 2 changes.
Memory was not the cost: the instances added about 140 MiB to a peak of 8.7 GB.

On the CPU, the same int8 encoder with the three windows behaved differently:

| Encoder | Load | First prediction, 5 / 15 / 35 s | Later predictions, 5 / 15 / 35 s | Peak footprint |
| --- | --- | --- | --- | --- |
| CPU, one instance for each window | 3.9 s | 299 / 328 / 540 ms | 128 / 288 / 531 ms | 238 MiB |

One smoke run of the full runtime with the three-window conversion, the encoder on the CPU, and the decoder on the CPU:

| Clip set | Encoder | Load | Warm-up item | Seconds | Peak footprint |
| --- | --- | --- | --- | --- | --- |
| 28 test clips | GPU | 12.0 s | 10.4 s | 19.3 | 8,971 MiB |
| 28 test clips | CPU | 5.9 s | 0.8 s | 18.5 | 424 MiB |
| 8 FLEURS clips | GPU | 9.8 s | 10.2 s | 12.3 | 8,820 MiB |
| 8 FLEURS clips | CPU | 0.1 s | 0.4 s | 3.2 | 166 MiB |

These are single runs, not paired rounds.
Moving the Transcribe 2 encoder to the CPU would change the runtime's default compute units,
which `CohereSpeechModel` shares between the variants,
so this branch does not make that change.

### Time and memory

8 rounds, each with both arms in fresh processes, in alternating order.

| Clip set | Arm | Seconds, median (range) | Peak footprint, median | Load, median | Warm-up item, median |
| --- | --- | --- | --- | --- | --- |
| 28 test clips | Published, contract 1 | 34.38 (33.71–43.68) | 8,945 MiB | 1.42 s | 11.38 s |
| 28 test clips | Contract 2 | **25.57** (25.21–31.00) | 8,926 MiB | 0.73 s | 11.14 s |
| 8 FLEURS clips | Published, contract 1 | 8.55 (8.43–8.67) | 8,851 MiB | 1.94 s | 11.20 s |
| 8 FLEURS clips | Contract 2 | **6.37** (6.21–6.47) | 8,830 MiB | 1.39 s | 10.94 s |

Contract 2 was faster in 8 of 8 rounds on both clip sets,
with median paired savings of 25.2% on the test clips and 25.7% on the FLEURS clips.

| Clip set | Arm | Features | Encoder | Decoder | Word timing | Word aligner prediction |
| --- | --- | --- | --- | --- | --- | --- |
| 28 test clips | Published, contract 1 | 0.11 s | 18.23 s | 8.25 s | 7.75 s | 7.68 s |
| 28 test clips | Contract 2 | 0.11 s | 18.19 s | 6.92 s | 0.33 s | 0.31 s |
| 8 FLEURS clips | Published, contract 1 | 0.02 s | 5.16 s | 1.19 s | 2.14 s | 2.13 s |
| 8 FLEURS clips | Contract 2 | 0.02 s | 5.20 s | 1.04 s | 0.09 s | 0.09 s |

The encoder, the same in both arms, is now most of the time.

### Transcripts and word times

The two arms gave the same transcripts on all 28 test clips and all 8 FLEURS clips, in every run,
and the same time for every word of the 36 clips.
Against transformers, 26 of the 28 test transcripts are identical in both arms,
and of 942 word times, 914 are identical and 929 within 20 ms.

### Evaluation sets

`Tools/natural-speech-eval.py` ran the contract 2 conversion on all 845 files of the evaluation sets,
and the published conversion, with `hear` built from `origin/main`,
on the 312 files of the sets that the earlier Transcribe 2 evaluation used.
All 312 transcripts are identical between the two arms.

| Set | Files | Published, error rate | Contract 2, error rate | Published, RTF | Contract 2, RTF |
| --- | --- | --- | --- | --- | --- |
| LibriSpeech test-clean, utterances | 252 | | 1.75% | | 1.7560 |
| LibriSpeech test-other, utterances | 281 | | 2.86% | | 2.9840 |
| LibriSpeech test-clean, 3–8 min files | 6 | 1.31% | 1.31% | 0.0802 | 0.0771 |
| LibriSpeech test-other, 3–8 min files | 6 | 1.88% | 1.88% | 0.0823 | 0.0698 |
| FLEURS German | 100 | 2.87% | 2.87% | 0.7324 | 0.7523 |
| FLEURS French | 100 | 3.62% | 3.62% | 1.1152 | 1.0258 |
| FLEURS Japanese (CER) | 100 | 2.75% | 2.75% | 1.0015 | 0.8795 |

The real-time factors of short files are high because each file runs in a new process,
and the int8 encoder's first prediction on the GPU takes about 10 s.
The evaluation ran in several parts after interruptions, with other jobs on the Mac,
so these real-time factors are rough.
On the 309-second file `clean-1188-133604-long`, three runs of each arm in alternating order
took 27.6 to 29.3 s with the published conversion and 23.7 to 25.5 s with contract 2,
with peak physical footprints of 9,272 to 9,275 MB and 9,248 to 9,250 MB.
