# AnySpeechRecognizer

AnySpeechRecognizer is a Swift package that implements Apple's modern Speech API
with a choice of recognition engine.
Code written for `SpeechAnalyzer`, `SpeechTranscriber`, `DictationTranscriber`,
`SpeechDetector`, and `AssetInventory` builds against this package
when you change the import statement:

```diff
- import Speech
+ import AnySpeechRecognizer
```

The default backend is Apple's Speech framework.
The package also has its own runtime for NVIDIA's
[Parakeet TDT](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) models on Core ML,
with file and live input, volatile results, and word timing,
and runtimes for Alibaba's [Qwen3-ASR](#qwen3-asr)
and Cohere's [Transcribe 2](#cohere-transcribe) models, which transcribe files.
It also runs [TinyASR](#tinyasr)'s small language packs for 75 languages,
with file and live input.
`OpenAISpeechModel` sends audio instead to a server
with [OpenAI's transcription API](#openai-compatible-servers),
such as OpenAI, OpenRouter, Groq, or a local server,
and `GeminiSpeechModel` sends it to Google's [Gemini API](#gemini).
To use Parakeet, pass a model instead of a locale when you create the transcriber:

```diff
  let transcriber = SpeechTranscriber(
-     locale: locale,
+     model: ParakeetSpeechModel(variant: .v3),
      transcriptionOptions: [],
      reportingOptions: [.volatileResults],
      attributeOptions: [.audioTimeRange]
  )
```

Asset installation, analysis, and results use the same API for every backend.
`SpeakerDiarizer`, which is exclusive to this package, identifies who speaks when
with NVIDIA's Streaming Sortformer model, on the same timeline as the transcriber.
The package does not implement the older `SFSpeechRecognizer` API.

## Requirements

- Swift 6.3 or later, with Xcode 26.4 or later
- macOS 26 or later, or iOS 26 or later
- Apple silicon for the Core ML models

## Installation

Add the package to your `Package.swift`:

```swift
.package(url: "https://github.com/mattt/AnySpeechRecognizer", from: "0.6.0")
```

The package uses
[swift-huggingface](https://github.com/huggingface/swift-huggingface)
to download and cache model files.

## Usage

### Transcribe a file

Resolve a locale, install assets explicitly,
and read results while the analyzer reads the file:

```swift
import AVFoundation
import AnySpeechRecognizer

func transcribe(_ url: URL) async throws -> AttributedString {
    guard let locale = await SpeechTranscriber.supportedLocale(
        equivalentTo: Locale(identifier: "en-US")
    ) else {
        throw SpeechRecognitionError.unsupportedLanguage("English is unavailable.")
    }
    let transcriber = SpeechTranscriber(
        locale: locale,
        transcriptionOptions: [],
        reportingOptions: [],
        attributeOptions: [.audioTimeRange]
    )
    if let request = try await AssetInventory.assetInstallationRequest(
        supporting: [transcriber]
    ) {
        try await request.downloadAndInstall()
    }

    let analyzer = SpeechAnalyzer(modules: [transcriber])
    async let text: AttributedString = {
        var text = AttributedString()
        for try await result in transcriber.results {
            text.append(result.text)
        }
        return text
    }()

    do {
        let file = try AVAudioFile(forReading: url)
        _ = try await analyzer.analyzeSequence(from: file)
        try await analyzer.finalizeAndFinishThroughEndOfInput()
        return try await text
    } catch {
        await analyzer.cancelAndFinishNow()
        throw error
    }
}
```

Each final result is a phrase, emitted once in source order,
with attributed text, alternatives, and a source time range.
Times stay on the source recording's timeline,
including a file's starting position.

### Transcribe live audio

Supply buffers as an `AsyncStream<AnalyzerInput>` and request volatile results.
A volatile result replaces earlier volatile text for the same audio;
a final result never changes.

```swift
let transcriber = SpeechTranscriber(locale: locale, preset: .progressiveTranscription)
let (audio, input) = AsyncStream<AnalyzerInput>.makeStream()
let analyzer = SpeechAnalyzer(inputSequence: audio, modules: [transcriber])

Task {
    var finalized = AttributedString()
    for try await result in transcriber.results {
        if result.isFinal {
            finalized.append(result.text)
            show(finalized, pending: nil)
        } else {
            show(finalized, pending: result.text)
        }
    }
}

// Feed capture buffers as they arrive, then finish.
input.yield(AnalyzerInput(buffer: buffer))
input.finish()
try await analyzer.finalizeAndFinishThroughEndOfInput()
```

The package does not capture audio.
Supply PCM buffers at any sample rate; the analyzer converts them for each module.
`finalize(through:)` makes results final through a time while input continues,
and `volatileRange` reports the audio whose results can still change.

> [!WARNING]
> On macOS 27.0.1, Apple's `AnalyzerInput` initializers accept only Int16 buffers
> with one channel, and trap for others.
> Convert capture buffers to mono Int16 before you wrap them.

### Dictation and speech detection

`DictationTranscriber` and `SpeechDetector` use Apple's backend.
All Apple modules in one analyzer share one native analyzer:

```swift
let dictation = DictationTranscriber(locale: locale, preset: .longDictation)
let detector = SpeechDetector()
let analyzer = SpeechAnalyzer(modules: [dictation, detector])
```

### Results and cancellation

A module belongs to one analyzer and permits one result iterator.
One input operation runs at a time.
Read results concurrently with analysis:
each module buffers at most 256 results and 4 MiB of text.
A newer volatile result replaces an unread one,
but final results are never dropped;
too many unread final results fail the session with
`SpeechRecognitionError.bufferOverflow`.

If you stop reading results early, cancel the analyzer:

```swift
for try await result in transcriber.results {
    if shouldStop(result) {
        await analyzer.cancelAndFinishNow()
        break
    }
    display(result)
}
```

Cancellation discards buffered results, ends every module's results,
and waits for cleanup.
The active input operation throws `CancellationError`.
If the session already failed, it keeps the original error.
An input sequence that throws `CancellationError` also cancels the session.
To stop recording and keep the results, end the sequence without an error,
and then call `finalizeAndFinishThroughEndOfInput()`.

Keep a reference to an analyzer that reads input by itself.
Releasing it ends the input and closes every module's results,
and the results that are already published can still be read.
Three operations delay the release until they end:
the preparation of the modules for the first buffer,
after the last buffer, the wait until each module has read its input,
and, after an input without audio, the check that each model is available.
An analyzer that you start with `finishAfterFile: true`
finishes its file without a reference.
You can also finish such a session yourself:
a finish that you call after the file has ended waits for the analyzer's own finish.

`finish(after:)` and `finalizeAndFinish(through:)` can finish a session
while an input operation is still reading input.
The session then finishes without an error and its state is `finished`.
The finish can interrupt the input operation, which then throws `CancellationError`:
a feeder that receives this error while the state is `finished` has reached the end of the session.
A module can read audio after the time before the session finishes,
so the time is not a limit on the audio that the analyzer reads.

A finish does not wait for `setModules(_:)` to add a module.
If the session finishes while a change is adding a module,
the module's results close without a finalization.
A module that is installed after the finish has chosen its modules
loses the results that it has not published when the session finishes,
also when `setModules(_:)` has returned.
If a change is removing a module that is not Apple-backed,
`finish(after:)` stops the module and closes its results,
and the finishes that finalize wait for its final results.

When a session fails, the results of each module that are still open end with the error.
The analyzer does not wrap the error:
an error from Apple's Speech framework, your input sequence, or your own model arrives as it is.
The package's own checks and the built-in Core ML models throw `SpeechRecognitionError`,
whose `kind` is `backendFailure` when Core ML fails.
A consumer first reads the results that are still in the buffer,
and then receives the error once.
After the error, the iterator returns `nil`.
The first end that a module's results record is final.
Results that ended with an error deliver that error,
also to a consumer that starts to read after the end.
Results that ended without an error stay that way when the session fails later,
for example when a module finishes and its backend then fails while it shuts down.

### Differences from Apple's Speech framework

The package has its own analyzer, module, and result types that match Apple's,
and it reuses Speech value types such as `AnalyzerInput` and `AnalysisContext`.
Package modules do not conform to `Speech.SpeechModule`,
so the package analyzer does not accept Apple's module instances.

> [!IMPORTANT]
> Import only AnySpeechRecognizer, which re-exports Speech.
> In a file that imports both modules,
> names such as `SpeechAnalyzer` can be ambiguous,
> so qualify them: `AnySpeechRecognizer.SpeechAnalyzer`.

To use one of Apple's types, qualify its name, such as `Speech.SpeechTranscriber`;
this doesn't need a second import.
Read word timing and confidence with Speech's attribute keys:

```swift
let range = run[AttributeScopes.SpeechAttributes.TimeRangeAttribute.self]
let confidence = run[AttributeScopes.SpeechAttributes.ConfidenceAttribute.self]
```

`SpeechAnalyzer.state`, which reports the session's lifecycle, is exclusive to this package.
The package's own models do not support custom language models,
but an Apple-backed `DictationTranscriber` passes Apple's
`.customizedLanguage(modelConfiguration:)` content hint to Speech.
The package does not provide the OS 27 capture and asset input providers.

## Backends

| Capability | Apple | Parakeet | Qwen3-ASR | Cohere Transcribe | TinyASR | OpenAI-compatible server | Gemini |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `SpeechTranscriber` | Yes | Yes | Yes | Yes | Yes | Yes | Yes |
| `DictationTranscriber`, `SpeechDetector` | Yes | No | No | No | No | No | No |
| Live input and volatile results | Yes | Yes | No; live input gives final results per segment | No; live input gives final results per segment | Yes | No; live input gives final results per segment | No; live input gives final results per segment |
| Fast results | Yes | Yes, with less right context | No | No | No | No | No |
| Alternatives, etiquette replacement | Yes | No | No | No | No | No | No |
| Word timing | Yes | Yes, in 80 ms frames | No; each result has its segment's range | Yes, in 10 ms frames | Yes, in 40 ms frames | The server's word times, when it returns them | Yes, the server's word times |
| Confidence | Yes | Yes, the geometric mean of token probabilities | No | No | No | No | No |
| Contextual strings | Passed to Apple's Speech framework | No; ignored | No; ignored | No; ignored | No; ignored | Yes, as the request's `prompt`, or as `keywords[]` for `gpt-transcribe` | Yes, up to 1,000, as the request's `custom_vocabulary` |
| Language | Selected by locale | Detected automatically, not reported; English only for `.unified` | Detected automatically, not reported, or forced | Detected automatically, not reported, or set | Required; it selects the pack | Detected by the server, not reported, or set | Detected by the server, not reported; a language you give is a hint |
| Assets | Apple's inventory | Pinned files in the Hugging Face cache | Pinned files in the Hugging Face cache | Pinned files in the Hugging Face cache | Pinned files in the Hugging Face cache; only the pack of the language | None; audio goes to the server | None; audio goes to Google |

For a model other than Apple's, the analyzer rejects a module or an option
that the model does not support before the model processes audio.
The analysis context is a separate input, which each model applies or ignores:
a model whose `capabilities.contextualStrings` is `false`
ignores the context's contextual strings without an error.

The models that run on Core ML take Core ML's `MLComputeUnits`
for each `computeUnits`, `encoderComputeUnits`, or `decoderComputeUnits` parameter.
The package re-exports the type,
so `ParakeetSpeechModel(computeUnits: .cpuAndGPU)` needs no `import CoreML`.

### Apple

Modules created with a locale use Apple's Speech framework through `SystemSpeechModel`,
with every preset and option that Speech supports.
For these modules, `AssetInventory` forwards to Apple's inventory,
including locale reservations.

### Parakeet

`ParakeetSpeechModel` has three variants:

- `.v3` is NVIDIA's
  [Parakeet TDT 0.6B v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3),
  which recognizes 25 European languages.
- `.ultra` is Moondream's
  [Parakeet Ultra](https://huggingface.co/moondream/parakeet-ultra),
  a post-trained version of v3 that is more accurate in most of our measurements.
- `.unified` is NVIDIA's
  [Parakeet Unified EN 0.6B](https://huggingface.co/nvidia/parakeet-unified-en-0.6b),
  which recognizes English only.
  It is the most accurate variant on English read speech,
  especially in live mode, but not on meetings.
  It is licensed under the NVIDIA Open Model License (see [License](#license)).

Creating a model does not download or load weights.
`AssetInventory` downloads pinned files from Hugging Face
and verifies the size and SHA-256 digest of each one.
`.v3` and `.ultra` need about 632 MB each, and `.unified` about 614 MB.
Modules with volatile or fast results also use an 8-second live encoder,
about 591 MB more, which makes live transcription faster
but raises its word error rate on long files.
Until it is installed, those modules use the 15-second encoder,
and `AssetInventory.status(forModules:)` reports them as not installed.
`.fastResults` alone gives only final results.
For provisional results, request `.volatileResults`, alone or together with it.

The files go into the standard Hugging Face cache:
`HF_HUB_CACHE` or `$HF_HOME/hub` if set,
`~/.cache/huggingface/hub` for Mac apps outside the sandbox,
and `Application Support/AnySpeechRecognizer/HuggingFace/hub`
for sandboxed apps and iOS apps.

To use the model offline, stage a directory with the compiled models and vocabulary:

```swift
let model = ParakeetSpeechModel(
    variant: .v3,
    assets: .directory(URL(fileURLWithPath: "/path/to/parakeet-models")),
    computeUnits: .cpuAndNeuralEngine
)
```

The directory contains `Encoder_v2.mlmodelc` or `Encoder.mlmodelc`,
`Decoder.mlmodelc`, `JointDecisionv3.mlmodelc`, `parakeet_vocab.json`,
and optionally the live encoder, `Encoder8s.mlmodelc`.
The runtime does not verify a staged directory.

### Qwen3-ASR

`QwenSpeechModel` runs Alibaba's
[Qwen3-ASR-0.6B](https://huggingface.co/Qwen/Qwen3-ASR-0.6B-hf) (`.small`) or
[Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf) (`.large`, the default)
on Core ML for file transcription.
It recognizes 30 languages and 22 Chinese dialects,
including Mandarin, Cantonese, Japanese, and Korean, which Parakeet does not cover.
The conversions are published at
[mattt/qwen3-asr-0.6b-coreml](https://huggingface.co/mattt/qwen3-asr-0.6b-coreml)
and [mattt/qwen3-asr-1.7b-coreml](https://huggingface.co/mattt/qwen3-asr-1.7b-coreml),
and `AssetInventory` installs and verifies their pinned files as it does Parakeet's:

```swift
let transcriber = SpeechTranscriber(
    model: QwenSpeechModel(
        variant: .large,
        language: Locale.Language(identifier: "yue")  // or nil to detect it
    ),
    transcriptionOptions: [],
    reportingOptions: [],
    attributeOptions: []
)
```

To use a conversion that you make with [`Tools/QwenConversion`](Tools/QwenConversion),
pass its output directory as `assets: .directory(url)`.

The model transcribes audio in segments of up to 40 seconds,
cut at the quietest point near 30 seconds, as the original Qwen3-ASR library cuts long audio.
Each segment becomes one final result with the segment's source range.
Results arrive when a segment is complete:
at a cut, at a gap in the input, or at finalization.
Live input works, but results trail the audio by up to 40 seconds.
Requests for volatile or fast results, word timing, confidence, or dictation
fail with `SpeechRecognitionError.unsupportedConfiguration` before the model processes audio.
The model card's separate forced-alignment model, Qwen3-ForcedAligner-0.6B,
predicts word timing but is not integrated,
so results have no time attributes.

Qwen3-ASR-1.7B is more accurate than 0.6B in every test below.
Each converted model is an int8 audio encoder and an int8 text decoder
with a float16 embedding table:
0.94 GB for 0.6B (187 MB and 754 MB) and 2.36 GB for 1.7B (319 MB and 2,035 MB).
Both models run on the GPU; Core ML cannot build the decoder for the Neural Engine.
While it transcribes, a Mac needs about 1.7 GB of memory for 0.6B and 4.4 GB for 1.7B,
for a 10-second file as for a 36-minute meeting.

### Cohere Transcribe

`CohereSpeechModel` runs Cohere's
[Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)
(`.transcribe2Nano`, the default) or
[Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (`.transcribe2`)
on Core ML for file transcription with word timing.
It recognizes 14 languages: Arabic, Chinese, Dutch, English, French, German, Greek,
Italian, Japanese, Korean, Polish, Portuguese, Spanish, and Vietnamese.

The conversions are published at
[mattt/cohere-transcribe-2.0-nano-coreml](https://huggingface.co/mattt/cohere-transcribe-2.0-nano-coreml)
and [mattt/cohere-transcribe-2.0-coreml](https://huggingface.co/mattt/cohere-transcribe-2.0-coreml),
and `AssetInventory` installs and verifies their pinned files as it does Parakeet's:

```swift
let transcriber = SpeechTranscriber(
    model: CohereSpeechModel(
        language: Locale.Language(identifier: "de")  // or nil to detect it
    ),
    transcriptionOptions: [],
    reportingOptions: [],
    attributeOptions: [.audioTimeRange]
)
```

To use a conversion that you make with [`Tools/CohereConversion`](Tools/CohereConversion),
pass its output directory as `assets: .directory(url)`.
This version reads conversions with tensor contract 2,
which score only the transcript's classes for word timing.
The Nano conversion also encodes each segment in a window of 5, 15, or 35 seconds;
the Transcribe 2 conversion, whose encoder has int8 weights, keeps one 35-second window.
Availability checks only file presence for a staged directory;
preparation rejects a contract 1 directory with `SpeechRecognitionError`
of kind `.missingAssets`, so convert the model again with the current tool.

Set the language of recordings shorter than 4 seconds:
the model card advises against automatic detection for them.
`transcriptMode: .clean` leaves out fillers and repetitions,
which the default, `.verbatim`, keeps.

The model transcribes audio in segments of up to 35 seconds, cut at quiet points.
Each segment becomes one final result, when the segment is complete:
at a cut, at a gap in the input, or at finalization.
A segment without speech gives no result.
With `.audioTimeRange`, each word has a time range;
in Chinese and Japanese, each token of the model's vocabulary has one.
Punctuation that stands alone has no time,
and no word does in a segment whose speech is too fast to align.
Requests for volatile or fast results, confidence, or dictation
fail with `SpeechRecognitionError.unsupportedConfiguration` before the model processes audio.

By default, the encoder runs on the GPU and the decoder on the CPU.
The published conversions store Nano's encoder and decoder in float16
and those of Transcribe 2 in int8:

| Model | Files | Peak memory on a Mac | First segment in a process |
| --- | --- | --- | --- |
| Nano | 0.94 GB | about 0.5 GB (1.6 GB resident) | about 0.4 seconds longer |
| Transcribe 2 | 2.24 GB | about 9 GB (4.3 GB resident) | 9 to 13 seconds longer |

Peak memory is the physical footprint, which includes memory that the GPU uses
and decides whether a model fits on a device.
Resident memory counts mapped weights but leaves out much of the GPU's memory.
The first segment takes longer because the GPU runtime prepares the weights.

### TinyASR

`TinyASRSpeechModel` runs the language packs of
[TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) on Core ML,
with file and live input, volatile results, and word timing.
A pack has the weights for one to seven languages and takes 40 to 56 MB.
Together the packs recognize 75 languages,
many of which no other on-device model in this package recognizes,
such as Georgian, Kazakh, Khmer, and Uzbek.

The conversions are published at
[mattt/tinyasr-coreml](https://huggingface.co/mattt/tinyasr-coreml),
and `AssetInventory` installs and verifies the pinned files of your language's pack
as it does Parakeet's:

```swift
let transcriber = SpeechTranscriber(
    model: TinyASRSpeechModel(language: Locale.Language(identifier: "bn")),
    transcriptionOptions: [],
    reportingOptions: [.volatileResults],
    attributeOptions: [.audioTimeRange]
)
```

To use a conversion that you make with [`Tools/TinyASRConversion`](Tools/TinyASRConversion),
or a copy of one folder of the published repository,
pass its directory as `assets: .directory(url)`.
Availability checks only file presence for a staged directory.
If your app contains or distributes the files of a pack,
include the pack's `LICENSE` and `NOTICE` files with them.

The language is required, because the model does not detect it.
`TinyASRSpeechModel.supportedLanguages` lists the languages,
and the `pack` property names the language's pack, such as `en-es-it-pt`.
The script and the region of the language select a variant:
`uz-Latn` or `uz-Cyrl`, `zh-Hans` or `zh-Hant`, `sr-Cyrl` or `sr-Latn`,
Kurmanji (`ku-Latn`) or Sorani (`ku-Arab`),
and a regional variety of Arabic, such as `ar-EG` for Egypt.
Text in `uz-Latn` has the letters `ş`, `ç`, `ö`, and `ğ`
instead of the usual `sh`, `ch`, `oʻ`, and `gʻ`.
For a language that no pack has,
preparation fails with `SpeechRecognitionError` of kind `.unsupportedLanguage`
before the model reads a file or audio.

The model transcribes audio sentence by sentence.
A result becomes final at a pause where the model finds that the speaker has finished,
after 3 seconds of silence, or 20 seconds after the first speech.
With `.volatileResults`, the model also gives the words of the open sentence.
It decodes that sentence again about every third of a second,
or less often on a slow device,
and the final results are the same as without volatile results.
With `.audioTimeRange`, each word has a time range,
or in Mandarin Chinese and Korean, each character, and in Khmer, each syllable.
In Japanese and Cantonese, which have no spaces between words,
one range can cover a whole sentence.
Requests for fast results, confidence, or dictation
fail with `SpeechRecognitionError.unsupportedConfiguration` before the model processes audio.

By default, the encoder runs on the GPU, and the rest of the model on the CPU.
With `encoderComputeUnits: .cpuOnly`, the model needs less memory and more time.
On the CPU, the Cantonese pack, `yue`, did not pass the verification of its conversion:
the encoder's output for one of 8 clips had an error of up to 8.9%, and the limit is 5%.
In the shortest window that holds each clip, which is the window that the model uses,
the tokens of all 8 clips were the same.
In the longest window, one other clip had different tokens.
The pack passed on the GPU.

When the GPU cannot load or run the encoder, the model uses the CPU
and tries the GPU again a short time later,
with longer waits if the GPU keeps failing.
An iOS app can lose the GPU in the background, for example.
The model writes these changes to the system log.
With `.cpuAndNeuralEngine`, the model is unavailable,
because an encoder gave wrong output with these units.

### OpenAI-compatible servers

`OpenAISpeechModel` sends audio to a server with OpenAI's transcription API,
`POST {baseURL}/audio/transcriptions`.
OpenAI, OpenRouter, Groq, and some local servers implement that API.
Unlike the on-device backends, this model sends the audio that the analyzer reads
to the server at `baseURL`.
The server decides what the requests cost and how it handles and keeps the audio.

```swift
let transcriber = SpeechTranscriber(
    model: OpenAISpeechModel(
        apiKey: ProcessInfo.processInfo.environment["OPENAI_API_KEY"],
        model: "gpt-transcribe",
        language: Locale.Language(identifier: "en")  // or nil to let the server detect it
    ),
    transcriptionOptions: [],
    reportingOptions: [],
    attributeOptions: []  // `json`, without word times
)
```

For word times, request `.audioTimeRange` from a model that returns them,
such as OpenAI's `whisper-1`:

```swift
let timed = SpeechTranscriber(
    model: OpenAISpeechModel(
        apiKey: ProcessInfo.processInfo.environment["OPENAI_API_KEY"],
        model: "whisper-1"
    ),
    transcriptionOptions: [],
    reportingOptions: [],
    attributeOptions: [.audioTimeRange]  // `verbose_json` with word times
)
```

Of OpenAI's models, only `whisper-1` gives word times.
OpenAI [shuts it down](https://developers.openai.com/api/docs/deprecations)
on February 26, 2027, with the `gpt-4o` transcription models,
and has no replacement with word times:
`gpt-transcribe`, which replaces these models for files, gives none.
After that date, use another server or an on-device backend for word times.
A request for `.audioTimeRange` fails
with `SpeechRecognitionError.unsupportedConfiguration` before the model sends audio
when the last path component of the model ID starts with
`gpt-transcribe`, `gpt-4o-transcribe`, or `gpt-4o-mini-transcribe`,
such as `openai/gpt-transcribe`.
This check applies to every server, also one that you pass as `baseURL`.

The default base URL is OpenAI's, `https://api.openai.com/v1/`.
For another server, pass its base URL, such as `https://openrouter.ai/api/v1`,
and its model ID, such as `microsoft/mai-transcribe-2.5`.
The model sends the key as a bearer token with each request;
a `nil` or empty key, for a local server, sends no `Authorization` header.
Spaces and line breaks around the key are removed.
The key never appears in errors or diagnostics:
a key that the server repeats is replaced with `[redacted]`,
and a header that keeps it in an encoded form is left out.
A body that keeps it in an encoded form, or that starts as JSON but does not parse,
is left out, and so is the start of that body,
which an error otherwise shows as its message.
Requests and answers do not go into the URL cache of the model's session.
Versions 0.3.0 to 0.5.0 stored them there, with the key and the audio,
and an update alone does not remove them.
After the update, call `removeAllCachedResponses()` once on that cache,
which is `URLCache.shared` unless you pass a `session` with another one.
The call returns before the entries are gone,
so the app must keep running for a few seconds after it.
A command-line tool can instead delete its own folder in `~/Library/Caches`
before its first request.
Do not put credentials in the base URL,
because the `URLError` of a request that fails on the way names the request's URL.
The model reads at most 4 MiB of a response;
it stops a larger response, and the error has a message about the size and no body.
`options` sets the temperature, from 0 through 1, the longest segment,
and extra form fields for parameters that the model does not send.
An extra field's name is one or more ASCII letters, digits, and the characters
`_`, `-`, `.`, `[`, and `]`, which the request sends exactly as written.
Options outside these limits fail before the model processes audio.
The model sends a language's ISO 639-1 code,
or the locale's code for a language without one, such as `yue` for Cantonese.
`gpt-transcribe` accepts `yue` and some other codes of this kind;
OpenAI's older models reject them.

OpenAI's `gpt-transcribe` takes other fields than the older models:
the language is in `languages[]`, and each contextual string is one `keywords[]` field.
Each model ID that starts with `gpt-transcribe` and has no path gets these fields,
on every server, also one that you pass as `baseURL`.
A model ID with a path, such as `openai/gpt-transcribe`, belongs to a router such as OpenRouter,
whose own API takes `language` and `prompt`, so the model sends those.
For `gpt-transcribe` without a path:

- Chinese with a region or a script has the code `zh-cn`, `zh-tw`, or `zh-hk`:
  `zh-Hans` gives `zh-cn`, and `zh-Hant` gives `zh-tw`.
- A space replaces `<`, `>`, and line breaks in a contextual string,
  because OpenAI rejects a request that has them in a keyword.
- The extra field `prompt` can describe the recording,
  and `languages[]` or `keywords[]` adds one more value, such as a second language,
  which the request sends as written:
  `options: .init(extraFields: ["prompt": "A support call.", "languages[]": "fr"])`.

The model cuts the input at quiet points into segments of up to 60 seconds,
because OpenRouter advises splitting recordings longer than about a minute,
and sends each segment as a 16 kHz mono 16-bit WAV file in its own request.
`Options.maximumSegmentDuration` changes the longest segment,
up to 780 seconds, whose file is just under the 25 MB that OpenAI accepts.
Each request gives one final result with the segment's source range.
Results arrive when a segment is complete:
at a gap in the input, at finalization,
or at a cut, which waits until 4 seconds of audio follow the longest segment.
Live input works, but with the default segment length,
the model cuts live input only when more than 64 seconds of audio wait.
Each request also takes time, and the model reads no more input
until a request that analysis sends is answered,
so a slow server can delay later results further.
A request fails the session with `URLError.timedOut`
when the server sends no data for five times the longest segment,
which is 5 minutes with the default of 60 seconds, and never less than 60 seconds.
`Options.requestTimeout` sets another time.
Without it, a longer `timeoutIntervalForRequest` of the model's `session` applies,
and a shorter one does not.
The session's `timeoutIntervalForResource` still limits the whole request.
`finalize(through:)` waits until the results of every segment through its time arrive,
including a segment whose request is in flight.
A cancelled finalization stops waiting, but the request continues,
so each segment is sent once.
The model sends one request at a time, in source order,
so a long file takes one round trip per segment.
A segment shorter than 0.1 seconds is not sent,
and a segment without text gives no result.
The analysis context's contextual strings become the request's `prompt`,
or its `keywords[]` for `gpt-transcribe`,
and a new context changes them in later requests.

With `.audioTimeRange`, the model asks for `verbose_json` with word times;
otherwise it asks for `json`.
Servers return words without the text's punctuation,
so the model puts each word's time on the matching run of the result's text;
a word that does not match, such as "ten" for "10", keeps its text without a time.
A server that answers without words, or with words that cannot be read,
gives results without times, with the segment's range.
A server that rejects `verbose_json` or the word granularity,
as some OpenRouter models do,
fails the session with the server's message;
request the transcriber without `.audioTimeRange` for that server.
Requests for volatile or fast results, confidence, or dictation
fail with `SpeechRecognitionError.unsupportedConfiguration`
before the model processes audio.

The model has no assets, and `AssetInventory` and availability checks
make no network request.
A server that cannot be reached, or that answers with an error status,
fails the session when analysis sends audio,
with the `URLError` of a request that failed on the way,
or an `OpenAISpeechModelError` with the server's status, message, and headers,
such as `Retry-After`.
The model does not follow a redirect to another scheme, host, or port:
the session fails with an error that names the other server, which gets no audio or key.
To use that server, set `baseURL` to it.
The model does not retry a request, and sends none after a request fails.
Cancelling the analyzer cancels the request in flight.

### Gemini

`GeminiSpeechModel` sends audio to Google's
[Gemini API](https://ai.google.dev/gemini-api/docs/transcribe)
for the model `gemini-transcribe-1`,
which recognizes up to 93 languages.

> [!IMPORTANT]
> This model sends the audio that the analyzer reads to Google.
> On the free tier of the Gemini API,
> Google uses the content to improve its products.
> Google says that it does not do this on the paid tier,
> or on either tier in the European Economic Area, Switzerland, and the United Kingdom.
> An app that you make available to users there must use the paid tier.
> Read Google's [terms](https://ai.google.dev/gemini-api/terms)
> and [prices](https://ai.google.dev/gemini-api/docs/pricing) before you send audio.

```swift
let transcriber = SpeechTranscriber(
    model: GeminiSpeechModel(
        apiKey: ProcessInfo.processInfo.environment["GEMINI_API_KEY"] ?? "",
        model: "gemini-transcribe-1",
        language: Locale.Language(identifier: "en-US")  // a hint, or nil for none
    ),
    transcriptionOptions: [],
    reportingOptions: [],
    attributeOptions: [.audioTimeRange]  // or [] without word times
)
```

The model sends each segment to `POST {baseURL}/{apiVersion}/interactions`
as an inline 16 kHz mono 16-bit WAV file, with the key in the `x-goog-api-key` header.
Google stores the requests and answers of this API by default,
so each request sets `store` to `false`.
The model asks for a `verbatim` transcript, and, with `.audioTimeRange`, for word times.
It does not ask for Google's speaker labels;
use [`SpeakerDiarizer`](#speaker-diarization) to identify speakers.

Segments, results, finalization, the time limit of a request,
the handling of the key in errors,
and the URL cache, which stores no request and no answer,
are the same as for [`OpenAISpeechModel`](#openai-compatible-servers).
These points are different:

- `Options.maximumSegmentDuration` accepts 10 to 1,800 seconds, and the default is 60.
  Google limits the number of requests per minute and per day,
  and longer segments need fewer requests.
- Each word's time goes on the text at the byte indices that Google sends,
  whatever the word's spelling, so "ten" gives "10" a time.
  A word without usable indices is matched by its spelling,
  as for `OpenAISpeechModel`.
- The analysis context's contextual strings become the request's `custom_vocabulary`,
  which takes up to 1,000 terms.
  With more, preparation or `setContext(_:)`
  throws `SpeechRecognitionError.unsupportedConfiguration`.
- The model sends the language's BCP-47 code, such as `en-US`.
  Google takes it as a hint and can answer in another language,
  so `capabilities.languageControl` is `false`.
  Google [lists](https://ai.google.dev/gemini-api/docs/transcribe#supported-languages)
  Mandarin Chinese as `cmn-Hans-CN`.
- A failed request throws a `GeminiSpeechModelError`, or the `URLError`
  of a request that failed on the way.
  An answer that Google did not complete also throws,
  because its transcript can be cut short.
  A completed answer without text gives no result, as for silence,
  but it throws if it lists an error or reports output tokens.

## Speaker diarization

`SpeakerDiarizer` identifies who speaks when.
Apple's Speech framework has no diarization module,
so code that uses it doesn't build with `import Speech`.
Add it to the same analyzer as a transcriber from any backend.
Both modules receive the same input,
and the diarizer does not change the transcriber's results:

```swift
let transcriber = SpeechTranscriber(
    model: ParakeetSpeechModel(variant: .v3),
    attributeOptions: [.audioTimeRange]
)
let diarizer = SpeakerDiarizer(model: SortformerDiarizationModel())
if let request = try await AssetInventory.assetInstallationRequest(
    supporting: [transcriber, diarizer]
) {
    try await request.downloadAndInstall()
}
let analyzer = SpeechAnalyzer(modules: [transcriber, diarizer])

async let transcript: AttributedString = {
    var text = AttributedString()
    for try await result in transcriber.results where result.isFinal {
        text.append(result.text)
    }
    return text
}()
async let speakers: SpeakerTimeline = {
    var timeline = SpeakerTimeline()
    for try await result in diarizer.results { timeline.apply(result) }
    return timeline
}()

let file = try AVAudioFile(forReading: url)
_ = try await analyzer.analyzeSequence(from: file)
try await analyzer.finalizeAndFinishThroughEndOfInput()

let attributed = try await speakers.attributing(try await transcript)
for turn in attributed.speakerTurns {
    print(turn.speaker?.description ?? "Unknown", String(turn.text.characters))
}
```

Each result lists speaker segments in a source range;
overlapping speech appears as overlapping segments.
`SpeakerTimeline` collects results
and attributes each timed word to the speaker who overlaps it the most.
The speaker attribute is in the package's own attribute scope,
`AttributeScopes.AnySpeechRecognizerAttributes`.
Request `.audioTimeRange` from the transcriber so that words have times.
A transcriber usually recognizes only the louder voice in overlapping speech,
so a short interjection can lack its own words.

`SortformerDiarizationModel` runs NVIDIA's Streaming Sortformer on Core ML.
It reports up to four speakers, numbered from 0 in order of arrival
and stable within one analyzer session.
Accuracy degrades with five or more speakers.
Final results trail the input by about 2 seconds.
File input and live input give the same results,
except near a `finalize(through:)` call or a gap in the input.
Each model version needs about 246 MB.

- `.v2`, the default, is
  [Streaming Sortformer 4spk v2](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2),
  licensed under CC BY 4.0.
- `.v2_1` is
  [Streaming Sortformer 4spk v2.1](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2.1),
  which NVIDIA trained with additional meeting data.
  It has the same architecture and latency,
  and is licensed under the NVIDIA Open Model License (see [License](#license)).

The default compute units are `cpuAndNeuralEngine`.
`cpuAndGPU` runs about three times faster
but uses about 530 MB of memory instead of about 135 MB.
To use a staged model, pass its version and the compiled model:
`SortformerDiarizationModel(version: .v2_1, assets: .compiledModel(url))`.

## Custom providers

To add a recognition engine,
implement `SpeechRecognitionModel` for its configuration
and `SpeechRecognitionExecutor` for one module's session.
The executor pulls timed buffers from its input
and publishes results through a sink that validates their timing.
Capabilities declare the modules and options the provider supports;
a module's request for anything else fails with
`SpeechRecognitionError.unsupportedConfiguration` before the model processes audio.
The analysis context is a separate input, which the analyzer does not check.

This provider reports placeholder text instead of recognizing speech,
and installs an empty file in place of model weights:

```swift
import AVFoundation
import AnySpeechRecognizer
import CoreMedia
import Foundation

struct ExampleModel: SpeechRecognitionModel {
    let modelID = "example/placeholder"
    let capabilities = SpeechRecognitionCapabilities(
        transcription: .init(reportingOptions: [.volatileResults]),
        liveInput: true
    )
    let weights = URL.applicationSupportDirectory.appending(path: "Example/weights.bin")

    func makeExecutor() -> any SpeechRecognitionExecutor { ExampleExecutor() }

    var weightsInstalled: Bool { FileManager.default.fileExists(atPath: weights.path) }

    func availability(for request: SpeechRecognitionRequest) async
        -> SpeechRecognitionAvailability
    {
        weightsInstalled ? .available : .unavailable(.assetsNotInstalled)
    }

    func assetInstallationRequest(supporting requests: [SpeechRecognitionRequest])
        async throws -> AssetInstallationRequest?
    {
        guard !weightsInstalled else { return nil }
        let weights = weights
        let progress = Progress(totalUnitCount: 1)
        return AssetInstallationRequest(progress: progress) {
            try FileManager.default.createDirectory(
                at: weights.deletingLastPathComponent(),
                withIntermediateDirectories: true
            )
            try Data().write(to: weights)
            progress.completedUnitCount = 1
        }
    }
}

actor ExampleExecutor: SpeechRecognitionExecutor {
    private var results: SpeechRecognitionResultSink?
    private var finalized = CMTime.zero
    private var consumed = CMTime.zero
    private var emission: Task<Void, any Error>?

    func prepare(_ preparation: SpeechRecognitionPreparation) async throws {
        try preparation.request.validate(for: ExampleModel().capabilities)
    }

    func analyze(_ input: SpeechAnalysisInput, results: SpeechRecognitionResultSink) async throws {
        self.results = results
        for try await buffer in input {
            consumed = buffer.endTime
            let pending = CMTimeRange(start: finalized, end: consumed)
            results.setVolatileRange(pending)
            try await publish(
                .init(text: "Speech so far", range: pending, resultsFinalizationTime: finalized)
            )
        }
    }

    func finalize(through time: CMTime) async throws {
        guard let results, time > finalized else { return }
        let range = CMTimeRange(start: finalized, end: min(time, consumed))
        finalized = range.end
        // Audio that is consumed but not finalized stays volatile.
        let pending = CMTimeRange(start: finalized, end: consumed)
        results.setVolatileRange(pending.isEmpty ? nil : pending)
        try await publish(
            .init(text: "Final text. ", range: range, resultsFinalizationTime: range.end)
        )
    }

    /// Emits results in order, although analysis and finalization can overlap at each `await`.
    private func publish(_ result: SpeechRecognitionResult) async throws {
        guard let results else { return }
        let previous = emission
        let task = Task {
            _ = await previous?.result
            try await results.emit(result)
        }
        emission = task
        try await task.value
    }

    func cancel() async {}
}

let transcriber = SpeechTranscriber(model: ExampleModel(), reportingOptions: [.volatileResults])
```

`finalize(through:)` and other controls refer to source times,
so the executor applies them when its input reaches them.
The analyzer calls the executor's `finalize(through:)`
only after the executor pulls input through that time
and then asks for more input or returns from `analyze(_:results:)`.
An executor that handles each buffer before it asks for the next one
has then handled all the audio to finalize.

The analyzer calls `prepare(_:)` with the request, the audio format, the context,
and the analyzer's options, such as the model retention that the caller asked for.
The context is the one that the analyzer holds when it prepares the module.
After preparation, `SpeechAnalyzer.setContext(_:)` passes each new context
to the executor's `setContext(_:)`,
whose default implementation does nothing.
A provider that uses the context's contextual strings
reads them in both methods and declares `contextualStrings: true` in its capabilities;
a provider that ignores them keeps the default `false`.

`availability(for:)` tells the analyzer whether analysis of a request can start.
It returns one of two cases:

- `.available` means that analysis can start.
  It does not mean that every asset is installed,
  because a request can run without assets that only improve it.
- `.unavailable(reason)` means that analysis cannot start.
  The reason is `.assetsNotInstalled`, `.assetsInstalling`,
  `.unsupportedHardware`, or `.unsupportedLanguage`.

When an input operation starts,
the analyzer checks the request of each module that is not prepared yet
against the model's capabilities, before it reads input.
A request for an option that the capabilities exclude fails there,
also when the input is empty.
The analyzer reads `capabilities` again when it prepares the module,
so the property must return quickly.

Before the analyzer prepares an executor,
it checks the request against the model's capabilities
and calls `availability(for:)`.
For `.unavailable`, it throws a `SpeechRecognitionError`
and does not call the executor's `prepare(_:)`.
Without a call to `prepareToAnalyze(in:)`,
the session's first preparation happens at its first buffer,
so for the modules that it prepares, an unavailable model, missing required assets,
and a configuration that only the executor's `prepare(_:)` rejects
fail after the analyzer has read that buffer.
An input operation that reads no audio starts no preparation.
If no preparation has started when that operation ends,
the analyzer calls `availability(for:)` for each module that runs a model's executor.
For `.unavailable`, the operation throws the same error and the session fails.
The analyzer does not call the executor's `prepare(_:)` there,
so a configuration that only `prepare(_:)` rejects does not fail with empty input.
Callers who need these errors before any input can call `prepareToAnalyze(in:)` first.
After that, `setModules(_:)` prepares an added module during the change.
The error's kind is `.missingAssets` for `.assetsNotInstalled` and `.assetsInstalling`,
`.unavailableProvider` for `.unsupportedHardware`,
and `.unsupportedLanguage` for `.unsupportedLanguage`.
While assets install,
await the installation request's `downloadAndInstall()` before analysis.

`assetStatus(for:)` tells `AssetInventory` how complete the request's assets are,
including assets that only improve the request.
By default, it maps the availability:
`.available` to `.installed`, `.assetsNotInstalled` to `.supported`,
`.assetsInstalling` to `.downloading`, and any other reason to `.unsupported`.
The example uses this default.
`assetInstallationRequest(supporting:)` returns one request
for the missing assets of every module that uses the model,
without downloading them;
the request's `downloadAndInstall()` method does the work.

For a provider written for version 0.3,
[Migrating to version 0.4](Sources/AnySpeechRecognizer/AnySpeechRecognizer.docc/MigratingToVersion0.4.md)
shows the changes to preparation, availability, and asset installation.

## Migrating to 0.6.0

Your code should compile without changes, but these behaviors are different:

- A Parakeet transcriber with only `.fastResults` gives final results alone.
  To keep the provisional results, add `.volatileResults` to the reporting options.
  With `hear --backend parakeet --fast --json`, add `--live`.
- If the sequence that you pass to `start(inputSequence:)` or to the analyzer's initializer
  throws `CancellationError`, the session is cancelled.
  It loses the results that are not final yet, and final results that your code has not read.
  To keep them, end the sequence without an error, and then finish the session.
- Input without audio fails if a model is unavailable,
  such as one whose assets are not installed.
  It used to end without results or an error.
- `OpenAISpeechModel` waits five times the longest segment for a server,
  which is 5 minutes by default, and not 60 seconds.
  To set another limit, use `Options.requestTimeout`.
  A shorter `timeoutIntervalForRequest` of your `URLSession` no longer applies.
- `OpenAISpeechModel` does not follow a redirect to another scheme, host, or port.
  Set `baseURL` to that server.
- A request for `.audioTimeRange` fails for OpenAI's `gpt-4o-transcribe`
  and `gpt-4o-mini-transcribe` models and their variants, on every server.
  These models never gave times.
- `hear transcribe --backend qwen --diarize` needs `--json`,
  and `hear evaluate --rttm` rejects a file without a `SPEAKER` line.

## Migrating to 0.5.0

- `CohereSpeechModel` requires Core ML conversions with tensor contract 2.
  For staged directories passed with `assets: .directory(url)`,
  availability checks only file presence,
  so a contract 1 directory fails at preparation
  with `SpeechRecognitionError` of kind `.missingAssets`
  (match `error.kind == .missingAssets`).
  Convert staged Cohere directories again with the current
  [`Tools/CohereConversion`](Tools/CohereConversion) tool.
- The built-in Cohere conversions also have new revisions,
  so files that version 0.4.1 installed no longer count as installed.
  Until the new files are installed,
  `CohereSpeechModel` reports `.unavailable(.assetsNotInstalled)`,
  and analysis throws `SpeechRecognitionError` of kind `.missingAssets`.
  Request an installation with `AssetInventory` again,
  or run `hear prepare --backend cohere`,
  with `--version 2.0` for Transcribe 2.
  The files are 0.94 GB for Nano and 2.24 GB for Transcribe 2.
  Files that did not change are not downloaded again while the old revision is in the cache,
  which leaves about 0.89 GB for Nano and 0.15 GB for Transcribe 2.
  The old revision's files stay on disk,
  and you can delete them after the new installation.
- Nano's transcripts can differ slightly from those of version 0.4.1:
  5 of the 845 files of our evaluation had a different transcript.

## Migrating to 0.4.0

Version 0.4.0 has these breaking changes.
The DocC article
[Migrating to version 0.4](Sources/AnySpeechRecognizer/AnySpeechRecognizer.docc/MigratingToVersion0.4.md)
shows the code before and after each change.

- `SpeechRecognitionError` is a struct with `kind`, `message`, and `underlyingError`,
  so match `error.kind` instead of the enum's cases.
- Errors from Speech, from your input sequence, and from custom models
  arrive unchanged instead of wrapped in a `backendFailure` error.
  The built-in Core ML models still report a Core ML failure as `backendFailure`.
- A built-in executor that you call directly throws a Core ML failure as `backendFailure`
  instead of Core ML's own error.
- An audio converter error is `invalidAudio` instead of `backendFailure`.
- A cancelled installation whose download stops with `URLError(.cancelled)`
  throws `CancellationError` instead of `backendFailure`.
- `SystemSpeechModel.assetInstallationRequest(supporting:)` passes on Speech's result
  for an unsupported locale instead of throwing an `unsupportedLanguage` error.
- `AssetInventory.Status` has the case order of OS 27, with `downloading` before `supported`,
  and no raw value, so `status >= .downloading` is now true for `.supported`.
- `AssetInventory.status(forModules:)` returns `.downloading` instead of `.supported`
  for a mix of supported and downloading modules,
  except that Speech still combines the states of Apple-backed modules.
- `setModules(_:)` throws `missingAssets` when it adds an Apple-backed module without assets
  to an analyzer that has prepared its Apple-backed modules.
- `SpeechRecognitionAvailability` has the two cases `available` and `unavailable(reason)`,
  and `SpeechRecognitionModel` no longer has `availability()` or `assetInstallationRequest()`.
- An `unavailable` result from `availability(for:)` now stops preparation
  before the executor's `prepare(_:)`, so report `available`
  for assets that only improve a request and for a model load that preparation can wait for.
- Executors implement only `prepare(_:)`,
  without `prepare(request:format:context:)` or `prepare(request:format:)`.
- A pending finish stops waiting for the modules' finish work
  when the session is cancelled or fails, while a module can still be stopping.
  Cancelling the task that awaits a finish during module finish work now cancels the session.
- The Core ML models take Core ML's `MLComputeUnits` instead of their own `ComputeUnits` enum,
  so overloads that differ only in that type no longer compile.
- A `switch` over `SpeechAnalyzer.State`, `SpeakerDiarizer.ReportingOption`,
  `SpeechRecognitionRequest`, `SpeechRecognitionAvailability.UnavailableReason`,
  `AssetInventory.Status`, or an `Assets` enum needs an `@unknown default`,
  and `QwenSpeechModel.Variant` is a struct.
- `SpeechRecognitionCapabilities` excludes word times by default,
  so a provider that reports them must state `attributeOptions: [.audioTimeRange]`.
- `hear status` prints a line such as `available; assets installed` instead of `ready`,
  fails for an option that the model does not support,
  and `--diarizer-compute-units` requires `--diarize`.
- Swift 6.3 is the minimum Swift version.

## Command-line tool

The `hear` executable transcribes, diarizes, and evaluates local files:

```console
$ swift run hear prepare --backend parakeet --live --diarize
$ swift run hear transcribe meeting.wav --backend parakeet --live --diarize
$ swift run hear transcribe recording.wav --backend apple --locale en-US --json
```

Every command requires an explicit `--backend`.
`--backend qwen` uses the built-in assets of the size that `--version` selects
(default: 1.7b) unless `--model-directory` names a staged directory,
and its `--locale` forces a language, such as `--locale ja`.
`--backend cohere` takes the same options;
its `--version` selects `2.0-nano` (the default) or `2.0`.
`--backend tinyasr` requires `--locale`, such as `--locale bn`, which selects the pack.
`--backend openai` sends the audio to the server at `--base-url`
(default: OpenAI's API) and requires `--model`;
it reads the API key from the `OPENAI_API_KEY` environment variable
and sends none when the variable is not set.
It asks for plain text (`json`) unless `--word-times` asks for `verbose_json`
with word times, which not every model supports.
Speaker turns from `transcribe --diarize` need word times,
so that command requires `--word-times` with `--backend openai` or `gemini`
and does not accept `--backend qwen`,
unless `--json` writes speaker segments and results separately.
With `--live`, it reads the file in 100 ms blocks
and gives final results, one per segment:

```console
$ swift run hear transcribe recording.wav --backend openai \
    --base-url http://127.0.0.1:8080/v1 --model whisper-1 --locale en --word-times
```

`--backend gemini` sends the audio to Google's Gemini API
and reads the API key from the `GEMINI_API_KEY` environment variable.
Its `--model` defaults to `gemini-transcribe-1`,
and it takes `--locale`, `--word-times`, and `--live` as `--backend openai` does:

```console
$ swift run hear transcribe recording.wav --backend gemini --locale en-US --word-times
```

With `--backend openai` or `gemini`, `--request-timeout` sets how many seconds
a request waits for a slow server, in place of the default of 300.

`hear` keeps no URL cache on disk.
When it starts, it deletes the one that versions 0.3.0 to 0.5.0 left,
which can contain the API key and the audio,
and warns about files that it finds but cannot delete.
A renamed copy of `hear` or a copy in an app does not delete old files,
so delete `Cache.db`, `Cache.db-wal`, `Cache.db-shm`, and `fsCachedData` by hand
from the folder with the copy's name or the app's bundle identifier
in `~/Library/Caches` and in the directory that `getconf DARWIN_USER_CACHE_DIR` prints.

`prepare` is the only command that downloads;
`status` checks assets without downloading.

`--live` reads the file in 100 ms blocks with volatile results,
which `--backend openai` and `gemini` do not give for the transcript.
The `qwen` and `cohere` backends do not accept `--live`.
`--diarize` adds a Sortformer diarizer
and prints one line for each speaker turn.
`--json` writes one record per line with word ranges, speaker segments,
and finalization times.
`evaluate` also reports elapsed time, peak memory,
and, with `--reference` or `--rttm`, the word error rate or diarization error rate.
Run `swift run hear help transcribe`, or the name of another command, for its options.

## Accuracy and performance

We measured the `hear` CLI on an M4 Max Mac Studio with macOS 27.0.1.
Each LibriSpeech row has about 30 minutes of audio,
each FLEURS row the first 100 test files,
and the AMI row four test meetings (1.5 hours).
Word error rates are computed after lowercasing and removing punctuation.
Parakeet Unified recognizes English only, so it was not run on FLEURS.
Apple's transcriber was not run on FLEURS.

| Test set | Parakeet v3, file | v3, live | Ultra, file | Ultra, live | Unified, file | Unified, live | Apple, file |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LibriSpeech test-clean, utterances | 2.57% | 3.28% | 2.27% | 2.51% | 2.07% | 2.24% | 2.81% |
| LibriSpeech test-other, utterances | 3.51% | 4.19% | 3.53% | 3.92% | 3.09% | 3.23% | 4.54% |
| LibriSpeech test-clean, 3–8 min files | 1.55% | 4.73% | 1.66% | 2.65% | 1.43% | 1.45% | 2.12% |
| LibriSpeech test-other, 3–8 min files | 2.78% | 4.29% | 2.55% | 3.28% | 2.19% | 2.42% | 3.97% |
| FLEURS German | 4.90% | 7.30% | 4.22% | 4.39% | | | |
| FLEURS French | 6.55% | 9.13% | 5.62% | 5.82% | | | |
| AMI meetings, headset mix | 26.72% | 23.95% | 25.17% | 23.56% | 25.25% | 25.41% | 29.24% |

Parakeet v3 and Ultra process an hour of audio in 18 to 31 seconds in file mode
and in 93 to 112 seconds in live mode;
Unified takes 33 to 42 seconds and 124 to 136 seconds.
Peak memory is about 100 MB except while Core ML compiles a model,
which can take about 680 MB.
Parakeet v3 and Ultra word start times have a median error of 60 ms
against forced alignments of LibriSpeech.

For Qwen3-ASR, the table below gives character error rates on the first 100 FLEURS test files,
counted after NFKC normalization, without punctuation, symbols, or spaces;
Cantonese texts are first converted to simplified characters with OpenCC,
because the references use traditional characters and the model writes either script.
The references write numbers as digits, Latin names in Latin script,
and some English glosses in parentheses that speakers did not always read.
The model often writes such numbers in words and such names in the local script,
so these rates are higher than the model card's.
The transformers columns transcribe each file in one call with greedy decoding on the CPU;
the package's runtime stays within 0.32 points of them.

| Test set | 0.6B | 0.6B, transformers | 1.7B | 1.7B, transformers |
| --- | --- | --- | --- | --- |
| FLEURS Mandarin | 7.11% | 7.14% | 6.28% | 6.25% |
| FLEURS Japanese | 9.49% | 9.31% | 6.10% | 6.08% |
| FLEURS Korean | 5.29% | 4.97% | 3.93% | 3.80% |
| FLEURS Cantonese | 8.15% | | 6.25% | |
| LibriSpeech test-clean, utterances (WER) | 2.14% | 2.10% | 1.97% | 1.86% |
| LibriSpeech test-other, utterances (WER) | 4.65% | 4.63% | 3.46% | 3.40% |

On the other sets of the first table,
Qwen3-ASR had word error rates of 1.68% with 0.6B and 1.58% with 1.7B
on the test-clean 3–8 min files,
2.63% and 1.94% on the test-other 3–8 min files,
6.67% and 3.88% on FLEURS German, 8.71% and 5.12% on FLEURS French,
and 26.31% and 24.49% on the AMI meetings.

On the sets of this table, Qwen3-ASR file mode took 10.5 to 15.4 minutes per hour of audio
with 0.6B and 14.5 to 21.2 minutes with 1.7B;
the 3–8 min files took 7.9 to 8.1 minutes per hour with 0.6B
and 12.6 to 12.9 minutes with 1.7B.
These times leave out model loading and Core ML compilation,
and each is the median of two runs that differed by less than 2%.
Peak memory was 1.7 GB for 0.6B and 4.4 GB for 1.7B.

For Cohere Transcribe, the table below gives word error rates,
and character error rates for Japanese, with automatic language detection.
The Nano column is the float16 conversion and the Transcribe 2 column the int8 conversion.
The transformers column is the original Nano model with greedy decoding on the CPU;
the package's runtime stays within 0.05 points of it.
Transcribe 2's error rates were not compared with transformers.

| Test set | Nano | Nano, transformers | Transcribe 2 |
| --- | --- | --- | --- |
| LibriSpeech test-clean, utterances | 1.94% | 1.94% | 1.75% |
| LibriSpeech test-other, utterances | 3.34% | 3.36% | 2.86% |
| LibriSpeech test-clean, 3–8 min files | 1.33% | | 1.31% |
| LibriSpeech test-other, 3–8 min files | 2.20% | | 1.88% |
| FLEURS German | 3.80% | 3.84% | 2.87% |
| FLEURS French | 5.62% | 5.59% | 3.62% |
| FLEURS Japanese (CER) | 4.42% | 4.42% | 2.75% |

On the 3–8 min files, Nano took about 32 seconds per hour of audio
and Transcribe 2 about 4.4 minutes, without model loading.
Short files in separate processes take longer, because of the slow first segment:
Transcribe 2's int8 encoder takes about 10 s for its first prediction on the GPU.
Peak memory on a 309-second file was a physical footprint of 0.5 GB for Nano
and 9.3 GB for Transcribe 2.
The figures are from the tensor contract 2 conversions.

For TinyASR, the table below gives word error rates with the converted packs on the GPU.
A test program with the package's own runtime wrote these transcripts.
`hear evaluate` gave the same text for every set but the second, which it did not run.
The Rust column is TinyASR's own runtime in float32 with the same pack, voice detector, and beam search.
The two columns compare complete runtimes:
the converted encoder, the audio features, and the arithmetic of the search all differ a little.
The first row has the same 252 utterances as the tables above, and the second row has all 2,620.
The FLEURS references write numbers as digits, as described above.
Words are compared in Unicode NFC, because 64 of the 100 Bengali references are not in that form.

| Test set | TinyASR | TinyASR, Rust runtime | Words that differ |
| --- | --- | --- | --- |
| LibriSpeech test-clean, utterances | 5.36% | 5.31% | 4 of 5,332 |
| LibriSpeech test-clean, every utterance | 5.17% | 5.16% | 30 of 52,320 |
| FLEURS English | 8.90% | 8.94% | 1 of 2,109 |
| FLEURS Spanish | 5.30% | 5.30% | 0 of 2,501 |
| FLEURS Italian | 5.22% | 5.22% | 0 of 2,517 |
| FLEURS Portuguese | 7.25% | 7.25% | 0 of 2,539 |
| FLEURS Bengali | 13.60% | 13.70% | 3 of 1,885 |

With the encoder on the CPU, 124 words of all LibriSpeech test-clean utterances
differ from the Rust runtime, and the word error rate is 5.20%.
A greedy search in place of the beam search of width 4 gives 5.33% on the GPU.

Speed was measured on 31 minutes of LibriSpeech in one file,
and it depends on what else uses the GPU.
At best, file mode took 17 seconds per hour of audio on the GPU,
and live mode, with volatile results, 172 seconds.
With more work on the Mac, and load averages of 21 to 62,
the same runs took 19 to 46 seconds and 272 to 597 seconds.
Peak memory was a physical footprint of 0.68 GB for file mode and 0.72 GB for live mode.
With the encoder on the CPU, file mode took 35 to 71 seconds per hour
in a test program without the command-line tool.
That program needed 0.54 GB, with the whole recording in memory,
and 0.26 GB for the same audio in 13 files.
In live mode, on 36 minutes of English and Spanish,
a word appeared in a volatile result 0.12 seconds of audio after its end (median),
and in a final result 5.7 seconds after its end.

With Parakeet v3 in the same analyzer,
Sortformer's diarization error rate on the 16 AMI test meetings,
with overlapping speech and no collar,
was 25.73% for v2 and 23.42% for v2.1.

## Limitations

- Fast results are not usable on natural speech:
  they insert repeated filler, such as "and the other thing",
  and reach 15% to 22% WER on long recordings.
  Live mode does this less often.
- Parakeet sometimes decodes a window of speech as silence.
  This occurs mostly in live mode and in recordings of several speakers,
  also when they take turns without overlapping speech.
- Parakeet Unified's word start times are currently about 300 ms late.
- Parakeet on a physical iPhone and the OS 26 runtime are not yet tested.
- Qwen3-ASR transcribes files only, with no word timing and no context prompt,
  and it is not tested on iOS devices.
  Its decoder runs only on the GPU, and file mode takes 8 to 21 minutes per hour of audio,
  where Parakeet v3 and Ultra take 18 to 31 seconds.
- Cohere Transcribe transcribes files only.
  It is not tested on iOS devices,
  and the larger model's peak footprint is about 9 GB.
- TinyASR has no contextual strings and no language detection.
  In rare cases, it leaves out a whole sentence.
  It is not tested on iOS devices or on macOS 26.
  Its fallback to the CPU is tested with simulated failures of the GPU only.
  Error rates were measured for the languages in the table above;
  the packs of the other languages were only compared with TinyASR's own runtime.
- `OpenAISpeechModel` has been run against OpenAI
  with only two short recordings of synthetic speech, and not with `gpt-transcribe`.
  It has not been run against OpenRouter, Groq, or a local server,
  and the opt-in integration tests have not been run.
- `GeminiSpeechModel` has not been run against Google's server.
  Its tests use answers written from the examples in Google's documentation.
- Removing an Apple-backed module with `setModules(_:)`
  discards its results that are not final yet.
  To keep them, first call `finalize(through:)` with a time that the input has passed.
- Apple's Speech framework ends the process
  when a session starts with a `SpeechDetector` and no Apple-backed transcriber.
  It can also end the process when `setModules(_:)` adds a `SpeechDetector`
  and the session has no detector with the same sensitivity,
  also if the change replaces a detector or the session has only model-backed modules.
  Replacing a detector with an equal one can do the same
  if the change also removes another Apple-backed module.
- If you add an Apple-backed module to a running session,
  audio that arrives while `setModules(_:)` adds the module
  can produce no results for it when no more audio follows.
- An interrupted download keeps the files that finished,
  but a partial file starts over
  ([swift-huggingface#97](https://github.com/huggingface/swift-huggingface/issues/97)).

## Development

The repository uses [mise](https://mise.jdx.dev/) tasks.
Swift comes from the selected Xcode.

| Task | Description |
| --- | --- |
| `mise run setup` | Resolve package dependencies. |
| `mise run build` | Build the library and CLI. |
| `mise run build:ios` | Compile the library for iOS. |
| `mise run test` | Run the tests without model downloads. |
| `mise run test:compatibility` | Build the [fixtures](Tests/Fixtures/Compatibility) with `import Speech` and with `import AnySpeechRecognizer`. |
| `mise run test:integration` | Run opt-in tests with local recordings and installed assets. |
| `mise run lint` | Check formatting with swift-format. |
| `mise run format` | Format the Swift sources in place. |
| `mise run evaluate` | Run `hear evaluate` on a local recording. |
| `mise run prepare:apple` | Download and prepare Apple Speech assets. |
| `mise run prepare:parakeet` | Download and prepare Parakeet models. |

Integration tests read their inputs from environment variables:
`ANYSPEECH_INTEGRATION_AUDIO` selects the Apple tests,
`ANYSPEECH_PARAKEET_MODELS` with `ANYSPEECH_PARAKEET_LONG_AUDIO`
selects the Parakeet tests,
`ANYSPEECH_QWEN_MODELS` with `ANYSPEECH_QWEN_AUDIO` selects the Qwen3-ASR tests,
`ANYSPEECH_COHERE_MODELS` with `ANYSPEECH_COHERE_AUDIO` selects the Cohere Transcribe tests,
`ANYSPEECH_TINYASR_MODELS` with `ANYSPEECH_TINYASR_AUDIO` selects the TinyASR tests
(`ANYSPEECH_TINYASR_LANGUAGE` gives the recording's language, `en` by default),
and `ANYSPEECH_OPENAI_BASE_URL` with `ANYSPEECH_OPENAI_MODEL` and `ANYSPEECH_OPENAI_AUDIO`
selects the tests of an OpenAI-compatible server,
which send `OPENAI_API_KEY` when it is set.
`ANYSPEECH_OPENAI_WORD_TIMES=1` adds the test of word times,
for a server model that returns them, such as `whisper-1`.
These tests send the recording to the server, which can charge for them.

The [`Tools`](Tools) directory contains the development tools:

- [`ParakeetConversion`](Tools/ParakeetConversion) and
  [`SortformerConversion`](Tools/SortformerConversion)
  convert NVIDIA's checkpoints to the Core ML models that the package downloads.
- [`QwenConversion`](Tools/QwenConversion) converts, verifies, and packages Qwen3-ASR
  for `QwenSpeechModel`.
- [`CohereConversion`](Tools/CohereConversion) converts, verifies, and packages
  Cohere Transcribe 2 for `CohereSpeechModel`.
- [`TinyASRConversion`](Tools/TinyASRConversion) converts, verifies, and packages
  TinyASR's language packs for `TinyASRSpeechModel`.
- `make-parakeet-manifest.py`, `make-sortformer-manifest.py`, `make-qwen-manifest.py`,
  `make-cohere-manifest.py`, and `make-tinyasr-manifest.py`
  generate the pinned model manifests.
- `natural-speech-eval.py` downloads the test sets
  and reproduces most of the measurements above.
- `make-evaluation-audio.swift` and `make-diarization-audio.swift`
  generate synthetic recordings for stress and diarization tests.

## License

AnySpeechRecognizer is available under the Apache License, Version 2.0.
See [LICENSE](LICENSE) for details.

The package downloads model weights at run time
and does not include them.
If an app downloads or bundles a model,
list the model in the app's acknowledgments
with its license and any required notice.
The `attribution` property of each model has this text.
If the app distributes the model files, for example in an app bundle,
also include the license text and the notice file from the model's repository.

These models are licensed under CC BY 4.0:

- Parakeet v3 by NVIDIA
  ([source](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3),
  [Core ML conversion](https://huggingface.co/mattt/parakeet-tdt-0.6b-v3-coreml)).
- Parakeet Ultra by Moondream
  ([source](https://huggingface.co/moondream/parakeet-ultra),
  [Core ML conversion](https://huggingface.co/mattt/parakeet-ultra-coreml)).
- Sortformer v2 by NVIDIA
  ([source](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2),
  [Core ML conversion](https://huggingface.co/mattt/diar-streaming-sortformer-4spk-v2-coreml)).

These models are licensed under the
[Apache License, Version 2.0](https://www.apache.org/licenses/LICENSE-2.0):

- Qwen3-ASR 0.6B by the Qwen team, Alibaba Cloud
  ([source](https://huggingface.co/Qwen/Qwen3-ASR-0.6B-hf),
  [Core ML conversion](https://huggingface.co/mattt/qwen3-asr-0.6b-coreml)).
- Qwen3-ASR 1.7B by the Qwen team, Alibaba Cloud
  ([source](https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf),
  [Core ML conversion](https://huggingface.co/mattt/qwen3-asr-1.7b-coreml)).
- Cohere Transcribe 2 Nano by Cohere and Cohere Labs
  ([source](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano),
  [Core ML conversion](https://huggingface.co/mattt/cohere-transcribe-2.0-nano-coreml)).
- Cohere Transcribe 2 by Cohere and Cohere Labs
  ([source](https://huggingface.co/CohereLabs/cohere-transcribe-2.0),
  [Core ML conversion](https://huggingface.co/mattt/cohere-transcribe-2.0-coreml)).
- The TinyASR language packs by TinyASR's authors
  ([source](https://huggingface.co/TelegramMessenger/TinyASR),
  [Core ML conversion](https://huggingface.co/mattt/tinyasr-coreml)).
  A converted pack also has the weights of
  [Silero VAD](https://github.com/snakers4/silero-vad) by Silero Team, licensed under the MIT License.

These models are licensed under the
[NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/):

- Parakeet Unified by NVIDIA
  ([source](https://huggingface.co/nvidia/parakeet-unified-en-0.6b),
  [Core ML conversion](https://huggingface.co/mattt/parakeet-unified-en-0.6b-coreml)).
- Sortformer v2.1 by NVIDIA
  ([source](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2.1),
  [Core ML conversion](https://huggingface.co/mattt/diar-streaming-sortformer-4spk-v2.1-coreml)).

<details>
<summary>NVIDIA Open Model License conditions</summary>

The Core ML conversions are Derivative Models under the
NVIDIA Open Model License Agreement, version released October 24, 2025.
Section 3.1 of the agreement requires this notice
in a `Notice` text file with every copy of the model files:

```text
Licensed by NVIDIA Corporation under the NVIDIA Open Model License
```

Each conversion's repository has the agreement in its `LICENSE` file
and the notice in its `NOTICE` file.
Each model's `attribution` text also contains the notice.
Use must be consistent with NVIDIA's
[Trustworthy AI terms](https://www.nvidia.com/en-us/agreements/trustworthy-ai/terms/),
which prohibit use in violation of applicable law,
such as illegal surveillance
or illegal collection or processing of biometric information.

</details>

## Acknowledgments

The Parakeet runtime follows the window layout, duration mapping,
and frame padding of
[FluidAudio](https://github.com/FluidInference/FluidAudio),
and the conversion tools derive from FluidInference's
[möbius](https://github.com/FluidInference/mobius);
both are licensed under the Apache License, Version 2.0.
The Sortformer speaker cache, features, chunking, and post-processing
port or follow [NVIDIA NeMo](https://github.com/NVIDIA/NeMo),
licensed under the Apache License, Version 2.0.
The Cohere segmentation, features, and word alignment follow
[transformers](https://github.com/huggingface/transformers),
licensed under the Apache License, Version 2.0.
The Cohere encoder windows and the word aligner that scores only a transcript's classes
follow the Core ML conversion of
[Whisper Notes](https://github.com/WhisperNotesHQ/cohere-transcribe-2-nano-coreml).
The TinyASR features, token search, segmentation, and text rules
are ported from [TinyASR's Rust runtime](https://github.com/dkaraush/tinyasr),
licensed under the Apache License, Version 2.0.
