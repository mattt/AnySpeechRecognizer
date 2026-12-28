# Migrating to version 0.4

Update code that uses version 0.3 of AnySpeechRecognizer.

## Overview

Version 0.4 changes the error type, the order of asset states,
the availability that a model reports, the preparation of custom executors,
the end of a finish, the type of compute units, the enums that can get more cases,
the default capabilities, the `hear` command-line tool, and the minimum Swift version.
Code that uses only the API that Apple's Speech framework also has
can need the changes to errors, asset states, and Swift.
Code that uses API that is exclusive to AnySpeechRecognizer,
such as ``SpeechRecognitionError`` or a custom provider,
can need every change.

Some changes do not cause a compiler error.
Read <doc:#Errors-pass-through-unchanged>, <doc:#Asset-states-have-the-order-of-OS-27>,
<doc:#A-model-reports-two-availability-cases>, <doc:#A-finish-ends-with-its-session>,
<doc:#Capabilities-exclude-word-times-by-default>,
and <doc:#The-hear-tool-checks-more-and-reports-more>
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
The exception was a model file that failed asset verification,
because its size or digest did not match or the cache did not have it,
which became an error of the kind ``SpeechRecognitionError/Kind/assetVerificationFailed``.
In version 0.4, these errors arrive unchanged:

- An error from Apple's Speech framework.
- An error from the input sequence or the audio file that you analyze.
- An error from a custom model or executor.
- A network or file system error from an installation,
  such as a `POSIXError` for a cached file that cannot be read, such as `EACCES`.
  Through version 0.3, a failed lookup of a cached file could be
  ``SpeechRecognitionError/Kind/assetVerificationFailed`` instead.
- `URLError` and ``OpenAISpeechModelError`` from ``OpenAISpeechModel``.

The package's own checks still throw ``SpeechRecognitionError``.
The built-in Core ML models throw an error of the kind
``SpeechRecognitionError/Kind/backendFailure`` when Core ML fails,
and an error of the kind ``SpeechRecognitionError/Kind/assetVerificationFailed``
when a model file fails verification.
This change does not cause a compiler error.
Find each `catch` that reads ``SpeechRecognitionError/underlyingError``
to find one of the errors in the list above, and catch that error instead.
Keep a handler for the kind ``SpeechRecognitionError/Kind/backendFailure``
if you use a built-in model:
its ``SpeechRecognitionError/underlyingError`` still has the Core ML error.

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
} catch let error as SpeechRecognitionError where error.kind == .backendFailure {
    print("Core ML failed: \(error.underlyingError, default: "unknown")")
}
```

A built-in executor that you call directly, outside an analyzer,
now throws a Core ML failure as an error of the kind
``SpeechRecognitionError/Kind/backendFailure``, instead of Core ML's own error.
A Sortformer model directory that does not exist now throws an error of the kind
``SpeechRecognitionError/Kind/missingAssets``.

Before:

```swift
do {
    try await executor.prepare(request: request, format: format)
} catch let error as MLModelError {
    print("Core ML failed: \(error)")
}
```

After:

```swift
do {
    try await executor.prepare(.init(request: request, audioFormat: format))
} catch let error as SpeechRecognitionError where error.kind == .backendFailure {
    print("Core ML failed: \(error.underlyingError, default: "unknown")")
}
```

An error of the audio converter, which was of the kind
``SpeechRecognitionError/Kind/backendFailure``, is now of the kind
``SpeechRecognitionError/Kind/invalidAudio``, with the converter's error in
``SpeechRecognitionError/underlyingError``.

Before:

```swift
do {
    for try await result in transcriber.results { display(result) }
} catch let error as SpeechRecognitionError where error.kind == .backendFailure {
    print("The audio could not be converted: \(error.message)")
}
```

After:

```swift
do {
    for try await result in transcriber.results { display(result) }
} catch let error as SpeechRecognitionError where error.kind == .invalidAudio {
    print("The audio could not be converted: \(error.message)")
}
```

An installation that you cancel throws `CancellationError`
when its download stops with `URLError(.cancelled)`;
through version 0.3, it threw an error of the kind
``SpeechRecognitionError/Kind/backendFailure`` with that `URLError`.

Before:

```swift
do {
    try await installation.downloadAndInstall()
} catch let error as SpeechRecognitionError where error.underlyingError is URLError {
    print("The installation stopped: \(error.message)")
}
```

After:

```swift
do {
    try await installation.downloadAndInstall()
} catch is CancellationError {
    print("The installation was cancelled.")
} catch let error as URLError {
    print("The installation stopped: \(error)")
}
```

An Apple-backed module with a locale that Speech does not support
now fails analysis with the error that Speech throws, such as `SFSpeechError`,
instead of an error of the kind ``SpeechRecognitionError/Kind/missingAssets``.

The installation request of ``SystemSpeechModel`` also changed.
Through version 0.3, the model checked its locale with a transcription module
and threw an error of the kind ``SpeechRecognitionError/Kind/unsupportedLanguage``
for a locale that Speech does not support.
In version 0.4, ``SystemSpeechModel/assetInstallationRequest(supporting:)``
asks Speech's asset inventory for a module of each request,
and passes on the result or the error of Speech.
It still throws an error of the kind ``SpeechRecognitionError/Kind/unavailableProvider``
on a device that Speech does not support.
``AssetInventory-enum/assetInstallationRequest(supporting:)`` does not change
for Apple-backed modules, because it asks Speech for them directly in both versions.
To keep the old check, ask the model's availability for the request first.

Before:

```swift
do {
    if let installation = try await model.assetInstallationRequest(supporting: [request]) {
        try await installation.downloadAndInstall()
    }
} catch let error as SpeechRecognitionError where error.kind == .unsupportedLanguage {
    print(error.message)
}
```

After:

```swift
if case .unavailable(.unsupportedLanguage) = await model.availability(for: request) {
    print("Apple Speech does not support \(model.locale.identifier).")
} else if let installation = try await model.assetInstallationRequest(supporting: [request]) {
    try await installation.downloadAndInstall()
}
```

When you add an Apple-backed module to an analyzer that has prepared its Apple-backed modules,
``SpeechAnalyzer-15uy6/setModules(_:)`` now checks the new module's assets
before Speech receives it, because Speech could otherwise start a download.
For a module without installed assets, it throws an error of the kind
``SpeechRecognitionError/Kind/missingAssets``.
Through version 0.3, the analyzer passed the modules to Speech directly.
Install the module's assets before you add it.

Before:

```swift
try await analyzer.setModules([transcriber, added])
```

After:

```swift
if let installation = try await AssetInventory.assetInstallationRequest(supporting: [added]) {
    try await installation.downloadAndInstall()
}
try await analyzer.setModules([transcriber, added])
```

### Asset states have the order of OS 27

``AssetInventory-enum/Status`` now declares its cases in the order of Speech in OS 27,
on every OS version that the package supports:
``AssetInventory-enum/Status/unsupported``, ``AssetInventory-enum/Status/downloading``,
``AssetInventory-enum/Status/supported``, and ``AssetInventory-enum/Status/installed``.
Through version 0.3, ``AssetInventory-enum/Status/supported``
came before ``AssetInventory-enum/Status/downloading``.
In both orders, `status < .installed` is true for every state except
``AssetInventory-enum/Status/installed``.
A comparison with ``AssetInventory-enum/Status/downloading`` or
``AssetInventory-enum/Status/supported`` can give a different result,
and the compiler does not report it.
For example, `status >= .downloading` was false for
``AssetInventory-enum/Status/supported`` and is now true;
for every other state, the result does not change.
Compare a status to ``AssetInventory-enum/Status/installed``, or match its cases.

Before:

```swift
let downloadingOrInstalled = status >= .downloading
```

After:

```swift
let downloadingOrInstalled = status == .downloading || status == .installed
```

``AssetInventory-enum/status(forModules:)`` returns the lowest state of its modules,
so it can return a different combined state.
For modules that are ``AssetInventory-enum/Status/supported``
and ``AssetInventory-enum/Status/downloading``,
it returned ``AssetInventory-enum/Status/supported`` and now returns
``AssetInventory-enum/Status/downloading``.
Speech still combines the states of Apple-backed modules,
so in OS 26 a group of them can still report ``AssetInventory-enum/Status/supported``.
To find whether any module needs an installation, check the status of each module.

Before:

```swift
if await AssetInventory.status(forModules: modules) == .supported {
    showInstallButton()
}
```

After:

```swift
for module in modules where await AssetInventory.status(forModules: [module]) == .supported {
    showInstallButton()
    break
}
```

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
| `.missingAssets`, for assets that the request needs | `.unavailable(.assetsNotInstalled)` |
| `.missingAssets`, for assets that only improve the request | `.available` |
| `.preparing`, while assets that the request needs install | `.unavailable(.assetsInstalling)` |
| `.preparing`, while assets that only improve the request install | `.available` |
| `.preparing`, for a shared model load that preparation can wait for | `.available` |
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
func availability() async -> SpeechRecognitionAvailability {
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
> A method body that returns a removed case, such as `.ready`, does not compile:
> remove the method, or move its work to the method that replaces it.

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

A diarization executor makes the same change
with a ``SpeakerDiarizationPreparation``, which has no context.

Before:

```swift
func prepare(request: SpeakerDiarizationRequest, format: AVAudioFormat) async throws {
    try request.validate(for: ExampleDiarizationModel().capabilities)
    sampleRate = format.sampleRate
}
```

After:

```swift
func prepare(_ preparation: SpeakerDiarizationPreparation) async throws {
    try preparation.request.validate(for: ExampleDiarizationModel().capabilities)
    sampleRate = preparation.audioFormat.sampleRate
}
```

An executor that declares only the old method does not compile.
An executor that declares both methods compiles,
and the analyzer calls only the method `prepare(_:)`.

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

### A finish ends with its session

Through version 0.3, a pending ``SpeechAnalyzer-15uy6/finish(after:)``,
``SpeechAnalyzer-15uy6/finalizeAndFinish(through:)``,
or ``SpeechAnalyzer-15uy6/finalizeAndFinishThroughEndOfInput()``
returned or threw only after the module finish work that was in progress had ended.
In version 0.4, the finish stops waiting for that work
when the session is cancelled or fails, or when the task that awaits the finish is cancelled.
It then throws `CancellationError` or the session's error,
while a module can still be stopping.
``SpeechAnalyzer-15uy6/finalizeAndFinishThroughEndOfInput()``
first waits for the active input operation to end, as in version 0.3,
and through version 0.5.0 that wait ends only when the input sequence
returns from `next()`.
In later versions, cancelling the task that awaits the finish also ends that wait
and cancels the session.
A finish that returns without an error still returns
after the finish work of every module has ended.
The compiler does not report this change.

So let one task own the finish of an analyzer,
and release a resource that a module uses only after a finish that succeeds.
In both versions, a second finish call while one is pending throws an error of the kind
``SpeechRecognitionError/Kind/invalidSessionState``, and the modules keep running.
When the session is cancelled or fails, leave the release to the executor that uses the resource:
the analyzer calls its ``SpeechRecognitionExecutor/cancel()`` method.
Do not release the resource at the end of
``SpeechRecognitionExecutor/analyze(_:results:)``,
because the analyzer can call ``SpeechRecognitionExecutor/finalize(through:)`` after it.

Before:

```swift
do {
    try await analyzer.finalizeAndFinishThroughEndOfInput()
} catch let error as SpeechRecognitionError where error.kind == .invalidSessionState {
    throw error  // The analyzer rejected this call.
} catch {
    // The session was cancelled or failed.
    await analyzer.cancelAndFinishNow()
}
await sharedModel.unload()
```

After:

```swift
do {
    try await analyzer.finalizeAndFinishThroughEndOfInput()
    await sharedModel.unload()  // The finish work of every module has ended.
} catch let error as SpeechRecognitionError where error.kind == .invalidSessionState {
    throw error  // The analyzer rejected this call, and its modules can still be running.
} catch is CancellationError {
    // The session was cancelled. Each executor's cancel() unloads what it uses.
} catch {
    // The session failed. Each executor's cancel() unloads what it uses.
}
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

The four former types are now one type,
so overloads that differ only in the compute-units type
are an invalid redeclaration.
Combine the overloads, or give them distinct argument labels.

Before:

```swift
func label(_ units: ParakeetSpeechModel.ComputeUnits) -> String { "Parakeet: \(units)" }
func label(_ units: SortformerDiarizationModel.ComputeUnits) -> String { "Sortformer: \(units)" }
```

After:

```swift
func label(parakeet units: MLComputeUnits) -> String { "Parakeet: \(units)" }
func label(sortformer units: MLComputeUnits) -> String { "Sortformer: \(units)" }
```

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

### The hear tool checks more and reports more

The `hear` command-line tool changes in three ways that can break a script:

- `hear status` prints whether analysis can start and how complete the assets are,
  instead of the name of an availability case.
- `hear status` checks the request that `hear transcribe` would analyze,
  and fails for an option that the model does not support,
  instead of reporting it as ready.
- `--diarizer-compute-units` requires `--diarize`,
  as the other diarizer options do, instead of being ignored without it.

Before:

```console
$ hear status --backend openai --model whisper-1
ready
$ hear status --backend openai --model whisper-1 --fast
ready
$ hear status --backend openai --model whisper-1 --diarizer-compute-units cpuAndGPU
ready
```

After:

```console
$ hear status --backend openai --model whisper-1
available; assets installed
$ hear status --backend openai --model whisper-1 --fast
error: The model does not support the reporting option fastResults.
$ hear status --backend openai --model whisper-1 --diarizer-compute-units cpuAndGPU
Error: --diarizer-model, --diarizer-version, --diarizer-compute-units, and --diarizer-post-processing require --diarize.
```

Each new error exits with a nonzero status.

An unavailable model prints the reason and the asset status,
such as `unavailable (assetsNotInstalled); assets supported`.
With `--diarize`, `hear status` prints a second line in the same form for the diarizer.

### Swift 6.3 is the minimum version

Version 0.4 requires Swift 6.3 or later, with Xcode 26.4 or later,
because its manifest declares the Swift tools version 6.3.
Version 0.3 builds with Swift 6.2 and Xcode 26.1 through 26.3.
Select a newer Xcode where you build, such as on a continuous integration runner.

Before:

```console
$ xcrun swift --version
swift-driver version: ... Apple Swift version 6.2 (...)
```

After:

```console
$ xcrun swift --version
swift-driver version: ... Apple Swift version 6.3 (...)
```

Your own package can keep its tools version.
A dependency requirement of `from: "0.3.0"` allows the range `0.3.0..<1.0.0`,
which includes version 0.4.
Another requirement or an existing `Package.resolved` file can keep 0.3 selected,
so run `swift package update`, or raise the lower bound to `"0.4.0"` to require version 0.4.
