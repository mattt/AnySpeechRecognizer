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

### Catch each error by its source

The analyzer does not wrap errors,
so the type of an error tells you where it came from:

| Source | Error |
| --- | --- |
| Apple's Speech framework, for an Apple-backed module, such as a transcriber that you create with a locale | Apple's error, such as `SFSpeechError` |
| The input sequence or the audio file that you analyze | The error of the input |
| A custom model or executor | The error that the model or executor threw |
| A network or file system failure during an installation | That error |
| ``OpenAISpeechModel`` | `URLError` or ``OpenAISpeechModelError`` |
| A built-in Core ML model | ``SpeechRecognitionError``, of the kind ``SpeechRecognitionError/Kind/backendFailure`` when Core ML fails |
| The package's own checks of configuration, audio, and session state | ``SpeechRecognitionError`` |
| Task cancellation | `CancellationError` |

An Apple-backed module passes on Apple's errors unchanged.
For example, an Apple-backed module with a locale that Speech does not support
fails analysis with `SFSpeechError`:

```swift
do {
    for try await result in transcriber.results { display(result) }
} catch let error as SFSpeechError {
    print("Speech failed: \(error.code)")
} catch let error as SpeechRecognitionError {
    print("Analysis failed: \(error.kind): \(error.message)")
}
```

### Expect one order of asset states

``AssetInventory-enum/Status`` declares its cases in the order of Speech in OS 27,
on every OS version that the package supports:
``AssetInventory-enum/Status/unsupported``, ``AssetInventory-enum/Status/downloading``,
``AssetInventory-enum/Status/supported``, and ``AssetInventory-enum/Status/installed``.
In OS 26, Speech's own type orders `supported` before `downloading`,
so on OS 26 a comparison such as `status >= .downloading`
gives a different result for those states with the package.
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

The package does not provide custom language models
or the OS 27 capture and asset input providers.
