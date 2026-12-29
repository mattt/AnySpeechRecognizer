# Migrating from Apple's Speech framework

Use AnySpeechRecognizer in code that you wrote for Apple's Speech framework.

## Overview

AnySpeechRecognizer implements ``SpeechAnalyzer-15uy6``, ``SpeechTranscriber-4hzdf``,
``DictationTranscriber-718h6``, ``SpeechDetector-88d0e``, and ``AssetInventory-enum``
with the same call shape as Apple's Speech framework.
Code that uses these types builds against the package
when you change the import statement.
The package has its own analyzer, module, and result types,
and it reuses Speech value types such as `AnalyzerInput` and `AnalysisContext`.
The package does not implement the older `SFSpeechRecognizer` API.

### Change the import

Replace the import of Speech with the import of AnySpeechRecognizer.

Before:

```swift
import Speech
```

After:

```swift
import AnySpeechRecognizer
```

AnySpeechRecognizer re-exports Speech,
so its value types, such as `AnalysisContext` and the attribute keys of a transcript,
need no second import.
Read word timing and confidence with Speech's attribute keys:

```swift
let range = run[AttributeScopes.SpeechAttributes.TimeRangeAttribute.self]
let confidence = run[AttributeScopes.SpeechAttributes.ConfidenceAttribute.self]
```

To use one of Apple's types that the package also declares,
qualify its name, such as `Speech.SpeechTranscriber`.
This does not need a second import.

### Import one of the modules in each file

Do not import both Speech and AnySpeechRecognizer in one file.
In a file that imports both modules,
names such as `SpeechAnalyzer` can be ambiguous, depending on the compiler.
If a file must import both, qualify each shared name,
such as `AnySpeechRecognizer.SpeechAnalyzer`.

Package modules do not conform to `Speech.SpeechModule`,
so the package's analyzer does not accept Apple's module instances,
and Apple's analyzer does not accept the package's modules.
Create the analyzer and its modules with the same framework.

### Expect errors from each source

The analyzer does not wrap errors.
This table lists the errors that each source can deliver.
Different sources can deliver an error of the same type:
for example, an input sequence and a custom executor can both throw `URLError`.

| Source | Errors it can deliver |
| --- | --- |
| Apple's Speech framework, for an Apple-backed module, such as a transcriber that you create with a locale | Apple's error, such as `SFSpeechError` |
| The input sequence or the audio file that you analyze | The error of the input |
| A custom model or executor | The error that the model or executor threw |
| A network or file system failure during an installation | That error, or `CancellationError` for a download that stops with `URLError(.cancelled)` because you cancelled the installation |
| ``OpenAISpeechModel`` | `URLError` or ``OpenAISpeechModelError`` |
| ``GeminiSpeechModel`` | `URLError` or ``GeminiSpeechModelError`` |
| A built-in Core ML model | ``SpeechRecognitionError``, of the kind ``SpeechRecognitionError/Kind/backendFailure`` when Core ML fails |
| The package's own checks of configuration, audio, and session state | ``SpeechRecognitionError`` |
| Task cancellation | `CancellationError` |

An Apple-backed module passes on Apple's errors unchanged.
For example, an Apple-backed module with a locale that Speech does not support
fails analysis with the error that Speech throws, such as `SFSpeechError`.
Speech can throw errors of other types, so handle them too:

```swift
do {
    for try await result in transcriber.results { display(result) }
} catch let error as SFSpeechError {
    print("Speech failed: \(error.code)")
} catch let error as SpeechRecognitionError {
    print("Analysis failed: \(error.kind): \(error.message)")
} catch {
    print("Analysis failed: \(error)")
}
```

### Start the input before you finish

``SpeechAnalyzer-15uy6/finalizeAndFinishThroughEndOfInput()``
waits for the input operation that is active when you call it.
If no input operation has started, the package's session finishes without input,
at once or after a preparation that is in progress,
and an input operation that starts later throws an error.
Speech's analyzer waits in this case until an input sequence starts and ends.
So if one task starts the input and another task finishes the session,
make the second task wait until the first one has started the input.

``SpeechAnalyzer-15uy6/finish(after:)`` also accepts no input operation after the call.
On a prepared session without input, it waits for a time that the modules cannot reach,
and it ends only when the session is cancelled or fails.

### Expect one order of asset states

``AssetInventory-enum/Status`` declares its cases in the order of Speech in OS 27,
on every OS version that the package supports:
``AssetInventory-enum/Status/unsupported``, ``AssetInventory-enum/Status/downloading``,
``AssetInventory-enum/Status/supported``, and ``AssetInventory-enum/Status/installed``.
In OS 26, Speech's own type orders `supported` before `downloading`.
So on OS 26, `status >= .downloading` is true for
``AssetInventory-enum/Status/supported`` with the package and false with Speech;
for every other state, the result is the same.
To test for a state that is downloading or installed in either order, match the cases:

```swift
let downloadingOrInstalled = status == .downloading || status == .installed
```

In both orders, `status < .installed` is true for every state except
``AssetInventory-enum/Status/installed``:

```swift
if await AssetInventory.status(forModules: [transcriber]) < .installed {
    if let request = try await AssetInventory.assetInstallationRequest(supporting: [transcriber]) {
        try await request.downloadAndInstall()
    }
}
```

Speech combines the states of Apple-backed modules.
In OS 26, it reports ``AssetInventory-enum/Status/supported``
for a mix of Apple-backed modules that are supported and downloading.

More states can be added, so a `switch` over a status needs an `@unknown default` case.
Unlike Speech's type, ``AssetInventory-enum/Status`` conforms to `Sendable`.

### Find what the package adds and leaves out

``SpeechAnalyzer-15uy6/state``, which reports the session's lifecycle,
is exclusive to the package, as are ``SpeakerDiarizer``
and the custom providers that ``SpeechRecognitionModel`` describes.
Code that uses them no longer builds against Speech.

The package's own models do not support custom language models.
An Apple-backed ``DictationTranscriber-718h6`` passes Apple's content hints,
including `.customizedLanguage(modelConfiguration:)`, to Speech,
so it can use a custom language model that you prepare with Speech.
The package does not provide the OS 27 capture and asset input providers.
