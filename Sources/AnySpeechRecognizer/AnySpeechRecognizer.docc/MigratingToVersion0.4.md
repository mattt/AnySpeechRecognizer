# Migrating to version 0.4

Update code that uses version 0.3 of AnySpeechRecognizer.

## Overview

Version 0.4 changes the error type, the order of asset states,
the availability that a model reports, the preparation of custom executors,
the type of compute units, the enums that can get more cases,
the default capabilities, and the minimum Swift version.
Code that uses only the API that Apple's Speech framework also has
can need the changes to errors, asset states, and Swift.
Code that uses API that is exclusive to AnySpeechRecognizer,
such as ``SpeechRecognitionError`` or a custom provider,
can need every change.

Some changes do not cause a compiler error.
Read <doc:#Errors-pass-through-unchanged>, <doc:#Asset-states-have-the-order-of-OS-27>,
<doc:#A-model-reports-two-availability-cases>,
and <doc:#Capabilities-exclude-word-times-by-default>
even if your code compiles.

### Errors are a structure

``SpeechRecognitionError`` is now a structure with the properties
``SpeechRecognitionError/kind``, ``SpeechRecognitionError/message``,
and ``SpeechRecognitionError/underlyingError``.
Code that creates an error compiles unchanged,
because each former case is now a static factory method or property with the same message.
Code that matches a case does not compile.

Before:

```swift
do {
    try await analyzer.prepareToAnalyze(in: nil)
} catch SpeechRecognitionError.missingAssets(let message) {
    print("Install the assets first: \(message)")
}
```

After:

```swift
do {
    try await analyzer.prepareToAnalyze(in: nil)
} catch let error as SpeechRecognitionError where error.kind == .missingAssets {
    print("Install the assets first: \(error.message)")
}
```

A `switch` over the error becomes a `switch` over its kind,
and the kind of a backend failure no longer binds the underlying error.
More kinds can be added, so the `switch` needs a `default` case.

Before:

```swift
switch error {
case .missingAssets(let message): print("Install the assets first: \(message)")
case .backendFailure(let underlying): print("The backend failed: \(underlying)")
default: print(error.message)
}
```

After:

```swift
switch error.kind {
case .missingAssets: print("Install the assets first: \(error.message)")
case .backendFailure: print("The backend failed: \(error.underlyingError, default: "unknown")")
default: print(error.message)
}
```

An error prints as its ``SpeechRecognitionError/message``, without the name of a case.
An `NSError` that is made from the error has the same code for every kind,
so read ``SpeechRecognitionError/kind`` instead of the code.

### Errors pass through unchanged

Through version 0.3, the analyzer and ``AssetInstallationRequest-6zjus``
wrapped each error that was not a ``SpeechRecognitionError`` or a `CancellationError`
in an error of the kind ``SpeechRecognitionError/Kind/backendFailure``.
In version 0.4, these errors arrive unchanged:

- An error from Apple's Speech framework, such as `SFSpeechError`.
- An error from the input sequence or the audio file that you analyze.
- An error from a custom model or executor.
- A network or file system error from an installation.
- `URLError` and ``OpenAISpeechModelError`` from ``OpenAISpeechModel``.

The package's own checks still throw ``SpeechRecognitionError``.
The built-in Core ML models throw an error of the kind
``SpeechRecognitionError/Kind/backendFailure`` when Core ML fails,
and an error of the kind ``SpeechRecognitionError/Kind/assetVerificationFailed``
when a downloaded file does not match its digest.
This change does not cause a compiler error,
so find each `catch` that reads ``SpeechRecognitionError/underlyingError``
and catch the original error instead.

Before:

```swift
do {
    for try await result in transcriber.results { display(result) }
} catch let error as SpeechRecognitionError where error.kind == .backendFailure {
    if let inputError = error.underlyingError as? MicrophoneError {
        print("The microphone stopped: \(inputError)")
    }
}
```

After:

```swift
do {
    for try await result in transcriber.results { display(result) }
} catch let error as MicrophoneError {
    print("The microphone stopped: \(error)")
}
```

An Apple-backed module with a locale that Speech does not support
now fails analysis with Apple's `SFSpeechError`,
instead of an error of the kind ``SpeechRecognitionError/Kind/missingAssets``.

### Asset states have the order of OS 27

``AssetInventory-enum/Status`` now declares its cases in the order of Speech in OS 27,
on every OS version that the package supports:
``AssetInventory-enum/Status/unsupported``, ``AssetInventory-enum/Status/downloading``,
``AssetInventory-enum/Status/supported``, and ``AssetInventory-enum/Status/installed``.
Through version 0.3, ``AssetInventory-enum/Status/supported``
came before ``AssetInventory-enum/Status/downloading``.
In both orders, `status < .installed` is true for every state except
``AssetInventory-enum/Status/installed``.
A comparison with another state, such as `status >= .downloading`,
gives a different result for ``AssetInventory-enum/Status/supported``
and ``AssetInventory-enum/Status/downloading``,
and the compiler does not report it.
Compare a status to ``AssetInventory-enum/Status/installed``, or match its cases.

The type no longer has a raw value,
and more states can be added,
so a `switch` over a status needs an `@unknown default` case.

Before:

```swift
UserDefaults.standard.set(status.rawValue, forKey: "assetStatus")
```

After:

```swift
func name(of status: AssetInventory.Status) -> String {
    switch status {
    case .unsupported: "unsupported"
    case .downloading: "downloading"
    case .supported: "supported"
    case .installed: "installed"
    @unknown default: "unsupported"
    }
}

UserDefaults.standard.set(name(of: status), forKey: "assetStatus")
```

An integer that version 0.3 stored has the meaning of the old order:
`0` is ``AssetInventory-enum/Status/unsupported``,
`1` is ``AssetInventory-enum/Status/supported``,
`2` is ``AssetInventory-enum/Status/downloading``,
and `3` is ``AssetInventory-enum/Status/installed``.
Convert each stored integer to a state by the name of its old case:

```swift
func statusFromVersion03(rawValue: Int) -> AssetInventory.Status? {
    switch rawValue {
    case 0: .unsupported
    case 1: .supported
    case 2: .downloading
    case 3: .installed
    default: nil
    }
}
```

### A model reports two availability cases

``SpeechRecognitionAvailability`` now has two cases:
``SpeechRecognitionAvailability/available``,
and ``SpeechRecognitionAvailability/unavailable(_:)``
with a ``SpeechRecognitionAvailability/UnavailableReason``.
Replace each old case:

| Version 0.3 | Version 0.4 |
| --- | --- |
| `.ready` | `.available` |
| `.missingAssets` | `.unavailable(.assetsNotInstalled)` |
| `.preparing` | `.unavailable(.assetsInstalling)` |
| `.unsupportedHardware` | `.unavailable(.unsupportedHardware)` |
| `.unsupportedLanguage` | `.unavailable(.unsupportedLanguage)` |

``SpeechRecognitionModel/availability(for:)`` now reports
whether analysis of a request can start,
and the analyzer stops preparation for every
``SpeechRecognitionAvailability/unavailable(_:)``.
Through version 0.3, the analyzer prepared the executor for `.preparing`,
and for `.missingAssets` when `availability()` returned `.ready`.
So use ``SpeechRecognitionAvailability/unavailable(_:)`` only for assets
that the request cannot run without, and return
``SpeechRecognitionAvailability/available`` for assets that only improve the request.
Report those assets through ``SpeechRecognitionModel/assetStatus(for:)``.

Before:

```swift
func availability(for request: SpeechRecognitionRequest) async
    -> SpeechRecognitionAvailability
{
    weightsInstalled ? .ready : .missingAssets
}
```

After:

```swift
func availability(for request: SpeechRecognitionRequest) async
    -> SpeechRecognitionAvailability
{
    weightsInstalled ? .available : .unavailable(.assetsNotInstalled)
}
```

Version 0.4 also removes the requirements `availability()` and `assetInstallationRequest()`
from ``SpeechRecognitionModel``.
Move their work to ``SpeechRecognitionModel/availability(for:)``
and ``SpeechRecognitionModel/assetInstallationRequest(supporting:)``.

Before:

```swift
func assetInstallationRequest() async throws -> AssetInstallationRequest? {
    weightsInstalled ? nil : AssetInstallationRequest(progress: progress, downloadAndInstall: install)
}
```

After:

```swift
func assetInstallationRequest(supporting requests: [SpeechRecognitionRequest])
    async throws -> AssetInstallationRequest?
{
    weightsInstalled ? nil : AssetInstallationRequest(progress: progress, downloadAndInstall: install)
}
```

> Warning: A provider that still declares `availability()` or `assetInstallationRequest()`
> compiles, because the declaration no longer needs to match a requirement,
> but nothing calls the method.
> A provider that implemented only `assetInstallationRequest()`
> compiles without a warning, and ``AssetInventory-enum`` never installs its assets.
> A provider that implemented only `availability()`
> compiles without a warning if its method does not return a removed case,
> and analysis starts without its assets.

### Executors prepare from one value

Version 0.4 removes `prepare(request:format:context:)` from ``SpeechRecognitionExecutor``
and `prepare(request:format:)` from ``SpeakerDiarizationExecutor``.
Implement ``SpeechRecognitionExecutor/prepare(_:)`` or
``SpeakerDiarizationExecutor/prepare(_:)``,
and read the request, the audio format, and, for recognition, the context
from the preparation.

Before:

```swift
func prepare(
    request: SpeechRecognitionRequest,
    format: AVAudioFormat,
    context: AnalysisContext
) async throws {
    try request.validate(for: ExampleModel().capabilities)
    sampleRate = format.sampleRate
}
```

After:

```swift
func prepare(_ preparation: SpeechRecognitionPreparation) async throws {
    try preparation.request.validate(for: ExampleModel().capabilities)
    sampleRate = preparation.audioFormat.sampleRate
}
```

An executor that declares only the old method does not compile.
An executor that declares both methods compiles,
and the analyzer calls only ``SpeechRecognitionExecutor/prepare(_:)``.

An untyped reference to `executor.prepare` through `any SpeechRecognitionExecutor`
now has the type `(SpeechRecognitionPreparation) async throws -> Void`,
instead of `(SpeechRecognitionRequest, AVAudioFormat, AnalysisContext) async throws -> Void`.
Through `any SpeakerDiarizationExecutor`, it has the type
`(SpeakerDiarizationPreparation) async throws -> Void`,
instead of `(SpeakerDiarizationRequest, AVAudioFormat) async throws -> Void`.

Before:

```swift
let prepare = executor.prepare
try await prepare(request, format, context)
```

After:

```swift
let prepare = executor.prepare
try await prepare(.init(request: request, audioFormat: format, context: context))
```

### Models take Core ML compute units

The `ComputeUnits` type of ``ParakeetSpeechModel``, ``QwenSpeechModel``,
``CohereSpeechModel``, and ``SortformerDiarizationModel``
is now Core ML's `MLComputeUnits`, with the same case names and defaults.
The package re-exports `MLComputeUnits`, so your code needs no `import CoreML`.
The old name remains as a deprecated type alias.
Code that uses the cases, such as `.cpuAndGPU`, compiles unchanged.

`MLComputeUnits` has an `Int` raw value and does not conform to `Codable`.
Code that stored the old string raw values must convert them itself:

Before:

```swift
let units = ParakeetSpeechModel.ComputeUnits(rawValue: stored) ?? .cpuAndNeuralEngine
let model = ParakeetSpeechModel(computeUnits: units)
```

After:

```swift
func computeUnits(named name: String) -> MLComputeUnits? {
    switch name {
    case "cpuOnly": .cpuOnly
    case "cpuAndGPU": .cpuAndGPU
    case "cpuAndNeuralEngine": .cpuAndNeuralEngine
    case "all": .all
    default: nil
    }
}

let model = ParakeetSpeechModel(computeUnits: computeUnits(named: stored) ?? .cpuAndNeuralEngine)
```

Core ML can add cases to `MLComputeUnits`,
so a `switch` over compute units needs an `@unknown default` case.

### Some enums can get more cases

More cases can be added to these enums,
so a `switch` over one of them needs an `@unknown default` case:

- ``SpeechAnalyzer-15uy6/State``
- ``SpeakerDiarizer/ReportingOption``
- ``SpeechRecognitionRequest``
- ``SpeechRecognitionAvailability/UnavailableReason``
- ``AssetInventory-enum/Status``
- ``ParakeetSpeechModel/Assets``, ``QwenSpeechModel/Assets``,
  ``CohereSpeechModel/Assets``, and ``SortformerDiarizationModel/Assets``

Before:

```swift
switch await analyzer.state {
case .configured, .preparing, .analyzing, .draining: showProgress()
case .finished, .failed, .cancelled: hideProgress()
}
```

After:

```swift
switch await analyzer.state {
case .configured, .preparing, .analyzing, .draining: showProgress()
case .finished, .failed, .cancelled: hideProgress()
@unknown default: hideProgress()
}
```

``QwenSpeechModel/Variant`` is now a structure with the static properties
``QwenSpeechModel/Variant/small`` and ``QwenSpeechModel/Variant/large``,
as the variants of Parakeet and Cohere Transcribe are.
Its raw values and its coded form, a string such as `"1.7b"`, do not change.
A `switch` over a variant needs a `default` case.

Before:

```swift
switch variant {
case .small: print("0.6B parameters")
case .large: print("1.7B parameters")
}
```

After:

```swift
switch variant {
case .small: print("0.6B parameters")
case .large: print("1.7B parameters")
default: print(variant.rawValue)
}
```

### Capabilities exclude word times by default

The default `attributeOptions` of ``SpeechRecognitionCapabilities/Transcription``
and ``SpeechRecognitionCapabilities/Dictation`` is now an empty set,
instead of `[.audioTimeRange]`.
A provider that reports word times must state `attributeOptions: [.audioTimeRange]`.
Otherwise, when the analyzer prepares the module,
it rejects a request for `.audioTimeRange` before the executor's
``SpeechRecognitionExecutor/prepare(_:)``,
with an error of the kind ``SpeechRecognitionError/Kind/unsupportedConfiguration``.
The compiler does not report this change.

Before:

```swift
let capabilities = SpeechRecognitionCapabilities(
    transcription: .init(reportingOptions: [.volatileResults]),
    liveInput: true
)
```

After:

```swift
let capabilities = SpeechRecognitionCapabilities(
    transcription: .init(reportingOptions: [.volatileResults], attributeOptions: [.audioTimeRange]),
    liveInput: true
)
```

### Swift 6.3 is the minimum version

Version 0.4 requires Swift 6.3 or later, with Xcode 26.4 or later,
because its manifest declares the Swift tools version 6.3.
Your own package can keep its tools version.

Before:

```swift
.package(url: "https://github.com/mattt/AnySpeechRecognizer", from: "0.3.0")
```

After:

```swift
.package(url: "https://github.com/mattt/AnySpeechRecognizer", from: "0.4.0")
```
