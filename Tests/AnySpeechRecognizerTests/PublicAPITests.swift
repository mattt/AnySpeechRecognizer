import AVFoundation
import CoreMedia
import Foundation
import Synchronization
import Testing

import AnySpeechRecognizer

private struct UpstreamError: LocalizedError, Equatable, CustomStringConvertible {
    var description: String { "upstream: stopped" }
    var errorDescription: String? { "The upstream model stopped." }
}

private let errorCases: [(SpeechRecognitionError, SpeechRecognitionError.Kind, String)] = [
    (.unsupportedConfiguration("No such option."), .unsupportedConfiguration, "No such option."),
    (.unavailableProvider("No Neural Engine."), .unavailableProvider, "No Neural Engine."),
    (.unsupportedLanguage("No Klingon."), .unsupportedLanguage, "No Klingon."),
    (.missingAssets("Install the model."), .missingAssets, "Install the model."),
    (.assetVerificationFailed("model.bin"), .assetVerificationFailed, "model.bin"),
    (.invalidAudio("Empty audio."), .invalidAudio, "Empty audio."),
    (.invalidSessionState("Already finished."), .invalidSessionState, "Already finished."),
    (
        .bufferOverflow, .bufferOverflow,
        "The result buffer is full. Consume results during analysis, or cancel the analyzer."
    ),
    (.invalidResult("Bad timing."), .invalidResult, "Bad timing."),
    (
        .backendFailure(underlying: UpstreamError()), .backendFailure,
        "Speech recognition failed: The upstream model stopped."
    ),
]

private let kindDescriptions: [(SpeechRecognitionError.Kind, String)] = [
    (.unsupportedConfiguration, "Unsupported configuration"),
    (.unavailableProvider, "Unavailable provider"),
    (.unsupportedLanguage, "Unsupported language"),
    (.missingAssets, "Missing assets"),
    (.assetVerificationFailed, "Asset verification failed"),
    (.invalidAudio, "Invalid audio"),
    (.invalidSessionState, "Invalid session state"),
    (.bufferOverflow, "Buffer overflow"),
    (.invalidResult, "Invalid result"),
    (.backendFailure, "Backend failure"),
]

@Test func errorFactoriesSetEveryProperty() {
    for (error, kind, message) in errorCases {
        #expect(error.kind == kind)
        #expect(error.message == message)
        #expect(error.errorDescription == message)
        #expect(String(describing: error) == message)
        #expect(error.localizedDescription == message)
        if error.kind == .backendFailure {
            #expect(error.underlyingError as? UpstreamError == UpstreamError())
        } else {
            #expect(error.underlyingError == nil)
        }
    }
}

@Test func errorKindsAreDistinctAndDescribed() {
    #expect(kindDescriptions.count == errorCases.count)
    for (index, (kind, description)) in kindDescriptions.enumerated() {
        #expect(kind.description == description)
        #expect(kind == kind)
        for (otherIndex, (other, _)) in kindDescriptions.enumerated() where otherIndex != index {
            #expect(kind != other)
        }
    }
    #expect(Set(kindDescriptions.map(\.0)).count == kindDescriptions.count)
}

@Test func errorFactoriesAreFunctionValues() {
    let typed: (String) -> SpeechRecognitionError = SpeechRecognitionError.missingAssets
    let untyped = SpeechRecognitionError.missingAssets
    #expect(typed("a").kind == .missingAssets)
    #expect(untyped("b").message == "b")

    let typedFailure: (any Error) -> SpeechRecognitionError =
        SpeechRecognitionError.backendFailure(underlying:)
    let untypedFailure = SpeechRecognitionError.backendFailure(underlying:)
    #expect(typedFailure(UpstreamError()).underlyingError is UpstreamError)
    #expect(untypedFailure(UpstreamError()).kind == .backendFailure)

    let unsupportedConfiguration = SpeechRecognitionError.unsupportedConfiguration
    let unavailableProvider = SpeechRecognitionError.unavailableProvider
    let unsupportedLanguage = SpeechRecognitionError.unsupportedLanguage
    let assetVerificationFailed = SpeechRecognitionError.assetVerificationFailed
    let invalidAudio = SpeechRecognitionError.invalidAudio
    let invalidSessionState = SpeechRecognitionError.invalidSessionState
    let invalidResult = SpeechRecognitionError.invalidResult
    let untypedResults: [(SpeechRecognitionError, SpeechRecognitionError.Kind)] = [
        (unsupportedConfiguration("c"), .unsupportedConfiguration),
        (unavailableProvider("c"), .unavailableProvider),
        (unsupportedLanguage("c"), .unsupportedLanguage),
        (assetVerificationFailed("c"), .assetVerificationFailed),
        (invalidAudio("c"), .invalidAudio),
        (invalidSessionState("c"), .invalidSessionState),
        (invalidResult("c"), .invalidResult),
    ]
    for (error, kind) in untypedResults {
        #expect(error.kind == kind)
        #expect(error.message == "c")
    }

    let constructors: [(String) -> SpeechRecognitionError] = [
        SpeechRecognitionError.unsupportedConfiguration,
        SpeechRecognitionError.unavailableProvider,
        SpeechRecognitionError.unsupportedLanguage,
        SpeechRecognitionError.missingAssets,
        SpeechRecognitionError.assetVerificationFailed,
        SpeechRecognitionError.invalidAudio,
        SpeechRecognitionError.invalidSessionState,
        SpeechRecognitionError.invalidResult,
    ]
    #expect(constructors.map { $0("reason").message } == Array(repeating: "reason", count: 8))
}

@Test func handlersMatchByKind() {
    var matched = false
    do {
        throw SpeechRecognitionError.missingAssets("Install the model.")
    } catch let error as SpeechRecognitionError where error.kind == .missingAssets {
        matched = error.message == "Install the model."
    } catch {
        Issue.record("Unexpected error: \(error)")
    }
    #expect(matched)
}

@Test func handlersReadTheUnderlyingError() {
    var underlying: (any Error)?
    do {
        throw SpeechRecognitionError.backendFailure(underlying: UpstreamError())
    } catch let error as SpeechRecognitionError {
        underlying = error.underlyingError
    } catch {
        Issue.record("Unexpected error: \(error)")
    }
    #expect(underlying as? UpstreamError == UpstreamError())
}

@Test func errorsDescribeThemselvesWithoutAMessage() {
    let kindOnly = SpeechRecognitionError(kind: .invalidAudio)
    #expect(kindOnly.kind == .invalidAudio)
    #expect(kindOnly.message == "Invalid audio")
    #expect(kindOnly.underlyingError == nil)

    let caused = SpeechRecognitionError(kind: .invalidAudio, underlyingError: UpstreamError())
    #expect(caused.kind == .invalidAudio)
    #expect(caused.message == "Invalid audio: upstream: stopped")
    #expect(caused.underlyingError as? UpstreamError == UpstreamError())

    let described = SpeechRecognitionError(
        kind: .invalidAudio,
        message: "Conversion failed.",
        underlyingError: UpstreamError()
    )
    #expect(described.kind == .invalidAudio)
    #expect(described.message == "Conversion failed.")
    #expect(described.localizedDescription == "Conversion failed.")
    #expect(described.underlyingError as? UpstreamError == UpstreamError())
}

private let availabilityCases:
    [(SpeechRecognitionAvailability, SpeechRecognitionAvailability.UnavailableReason?, AssetInventory.Status)] = [
        (.available, nil, .installed),
        (.unavailable(.assetsNotInstalled), .assetsNotInstalled, .supported),
        (.unavailable(.assetsInstalling), .assetsInstalling, .downloading),
        (.unavailable(.unsupportedHardware), .unsupportedHardware, .unsupported),
        (.unavailable(.unsupportedLanguage), .unsupportedLanguage, .unsupported),
    ]

@Test func availabilityAccessorsDescribeEveryCase() {
    for (availability, reason, _) in availabilityCases {
        #expect(availability.isAvailable == (availability == .available))
        #expect(availability.unavailableReason == reason)
    }
}

@Test func availabilityValuesAreHashable() {
    let values = availabilityCases.map(\.0)
    #expect(Set(values).count == values.count)
    for (index, value) in values.enumerated() {
        #expect(value == value)
        #expect(Set([value, value]).count == 1)
        for (otherIndex, other) in values.enumerated() where otherIndex != index {
            #expect(value != other)
        }
    }
    let reasons = availabilityCases.compactMap(\.1)
    #expect(Set(reasons).count == reasons.count)
}

/// Records the asset methods that the package calls on a custom provider.
private final class ProviderCalls: Sendable {
    private let names = Mutex<[String]>([])
    func record(_ name: String) { names.withLock { $0.append(name) } }
    var recorded: [String] { names.withLock { $0 } }
}

private struct IdleExecutor: SpeechRecognitionExecutor {
    func prepare(
        request: SpeechRecognitionRequest,
        format: AVAudioFormat,
        context: AnalysisContext
    ) async throws {}
    func analyze(_ input: SpeechAnalysisInput, results: SpeechRecognitionResultSink) async throws {}
    func finalize(through time: CMTime) async throws {}
    func cancel() async {}
}

private struct IdleDiarizationExecutor: SpeakerDiarizationExecutor {
    func prepare(request: SpeakerDiarizationRequest, format: AVAudioFormat) async throws {}
    func analyze(_ input: SpeechAnalysisInput, results: SpeakerDiarizationResultSink) async throws {}
    func finalize(through time: CMTime) async throws {}
    func cancel() async {}
}

/// A provider written for version 0.1, with only the asset methods without arguments,
/// which version 0.4 removes from the protocol.
private struct Version01Model: SpeechRecognitionModel {
    let modelID = "test/version-0.1"
    let capabilities = SpeechRecognitionCapabilities()
    let calls: ProviderCalls
    var executor: any SpeechRecognitionExecutor = IdleExecutor()

    func makeExecutor() -> any SpeechRecognitionExecutor { executor }

    func availability() async -> SpeechRecognitionAvailability {
        calls.record("availability()")
        return .unavailable(.assetsNotInstalled)
    }

    func assetInstallationRequest() async throws -> AssetInstallationRequest? {
        calls.record("assetInstallationRequest()")
        let calls = calls
        return AssetInstallationRequest(progress: Progress(totalUnitCount: 1)) {
            calls.record("install")
        }
    }
}

/// A provider that implements the asset methods of version 0.4.
/// Its live requests use assets that only improve them.
private struct MigratedModel: SpeechRecognitionModel {
    let modelID = "test/migrated"
    let capabilities = SpeechRecognitionCapabilities(
        transcription: .init(reportingOptions: [.volatileResults]),
        liveInput: true
    )
    let calls: ProviderCalls

    func makeExecutor() -> any SpeechRecognitionExecutor { IdleExecutor() }

    func availability(for request: SpeechRecognitionRequest) async
        -> SpeechRecognitionAvailability
    {
        calls.record("availability(for:)")
        return .available
    }

    func assetStatus(for request: SpeechRecognitionRequest) async -> AssetInventory.Status {
        calls.record("assetStatus(for:)")
        return request.includesVolatileResults ? .supported : .installed
    }

    func assetInstallationRequest(supporting requests: [SpeechRecognitionRequest]) async throws
        -> AssetInstallationRequest?
    {
        calls.record("assetInstallationRequest(supporting:) \(requests.count)")
        let calls = calls
        return AssetInstallationRequest(progress: Progress(totalUnitCount: 1)) {
            calls.record("install")
        }
    }
}

@Test func version01ProviderMethodsDoNotRun() async throws {
    let calls = ProviderCalls()
    let model: any SpeechRecognitionModel = Version01Model(calls: calls)
    let request = SpeechRecognitionRequest.transcription(.init())

    // The defaults apply: analysis can start, and there is nothing to install.
    #expect(await model.availability(for: request) == .available)
    #expect(await model.assetStatus(for: request) == .installed)
    #expect(try await model.assetInstallationRequest(supporting: [request]) == nil)

    let transcriber = SpeechTranscriber(model: Version01Model(calls: calls))
    #expect(await AssetInventory.status(forModules: [transcriber]) == .installed)
    #expect(try await AssetInventory.assetInstallationRequest(supporting: [transcriber]) == nil)

    let executor = FakeExecutor()
    let analyzer = SpeechAnalyzer(modules: [
        SpeechTranscriber(model: Version01Model(calls: calls, executor: executor))
    ])
    try await analyzer.prepareToAnalyze(in: nil)
    #expect(await executor.prepareCount == 1)
    await analyzer.cancelAndFinishNow()
    #expect(calls.recorded.isEmpty)
}

@Test func migratedProvidersReceiveTheNewAssetMethods() async throws {
    let calls = ProviderCalls()
    let model: any SpeechRecognitionModel = MigratedModel(calls: calls)
    let file = SpeechRecognitionRequest.transcription(.init())
    let live = SpeechRecognitionRequest.transcription(.init(reportingOptions: [.volatileResults]))

    #expect(await model.availability(for: live) == .available)
    #expect(await model.assetStatus(for: live) == .supported)
    #expect(await model.assetStatus(for: file) == .installed)
    #expect(try await model.assetInstallationRequest(supporting: [file, live]) != nil)
    #expect(
        calls.recorded == [
            "availability(for:)", "assetStatus(for:)", "assetStatus(for:)",
            "assetInstallationRequest(supporting:) 2",
        ]
    )

    let modules = [
        SpeechTranscriber(model: MigratedModel(calls: calls)),
        SpeechTranscriber(model: MigratedModel(calls: calls), reportingOptions: [.volatileResults]),
    ]
    let before = calls.recorded.count
    #expect(await AssetInventory.status(forModules: [modules[0]]) == .installed)
    #expect(await AssetInventory.status(forModules: modules) == .supported)
    let installation = try #require(
        try await AssetInventory.assetInstallationRequest(supporting: modules)
    )
    try await installation.downloadAndInstall()
    #expect(
        Array(calls.recorded.dropFirst(before)) == [
            "assetStatus(for:)", "assetStatus(for:)", "assetStatus(for:)",
            "assetInstallationRequest(supporting:) 2", "install",
        ]
    )
}

/// A provider that implements only `availability(for:)`.
private struct RequestAvailabilityModel: SpeechRecognitionModel {
    let modelID = "test/request-availability"
    let capabilities = SpeechRecognitionCapabilities()
    let state: SpeechRecognitionAvailability

    func makeExecutor() -> any SpeechRecognitionExecutor { IdleExecutor() }
    func availability(for request: SpeechRecognitionRequest) async
        -> SpeechRecognitionAvailability
    {
        state
    }
}

/// A diarization provider that implements only `availability(for:)`.
private struct RequestAvailabilityDiarizationModel: SpeakerDiarizationModel {
    let modelID = "test/request-availability-diarization"
    let capabilities = SpeakerDiarizationCapabilities(maximumSpeakerCount: 2)
    let state: SpeechRecognitionAvailability

    func makeExecutor() -> any SpeakerDiarizationExecutor { IdleDiarizationExecutor() }
    func availability(for request: SpeakerDiarizationRequest) async
        -> SpeechRecognitionAvailability
    {
        state
    }
}

/// A diarization provider whose asset status differs from its availability.
private struct AssetStatusDiarizationModel: SpeakerDiarizationModel {
    let modelID = "test/asset-status-diarization"
    let capabilities = SpeakerDiarizationCapabilities(maximumSpeakerCount: 2)

    func makeExecutor() -> any SpeakerDiarizationExecutor { IdleDiarizationExecutor() }
    func availability(for request: SpeakerDiarizationRequest) async
        -> SpeechRecognitionAvailability
    {
        .available
    }
    func assetStatus(for request: SpeakerDiarizationRequest) async -> AssetInventory.Status {
        .supported
    }
}

@Test func inventoryUsesDiarizerAssetStatus() async {
    let diarizer = SpeakerDiarizer(model: AssetStatusDiarizationModel())
    #expect(await AssetInventory.status(forModules: [diarizer]) == .supported)
}

@Test func assetStatusHasTheOrderOfSpeechInOS27() {
    let order: [AssetInventory.Status] = [.unsupported, .downloading, .supported, .installed]
    #expect(order.reversed().sorted() == order)
    #expect(Set(order).count == order.count)
}

@Test func inventoryCombinesModulesIntoTheLowestStatus() async {
    func status(_ states: SpeechRecognitionAvailability...) async -> AssetInventory.Status {
        await AssetInventory.status(
            forModules: states.map {
                SpeechTranscriber(model: RequestAvailabilityModel(state: $0))
            }
        )
    }
    let installing = SpeechRecognitionAvailability.unavailable(.assetsInstalling)
    let missing = SpeechRecognitionAvailability.unavailable(.assetsNotInstalled)
    #expect(await status(installing, missing) == .downloading)
    #expect(await status(missing, installing) == .downloading)
    #expect(await status(.available, installing) == .downloading)
    #expect(await status(.available, missing) == .supported)
    #expect(await status(installing, .unavailable(.unsupportedLanguage)) == .unsupported)
}

@Test func defaultAssetStatusMapsAvailability() async {
    for (availability, _, status) in availabilityCases {
        let model: any SpeechRecognitionModel = RequestAvailabilityModel(state: availability)
        #expect(await model.assetStatus(for: .transcription(.init())) == status)
        let transcriber = SpeechTranscriber(model: RequestAvailabilityModel(state: availability))
        #expect(await AssetInventory.status(forModules: [transcriber]) == status)

        let diarizationModel: any SpeakerDiarizationModel =
            RequestAvailabilityDiarizationModel(state: availability)
        #expect(await diarizationModel.assetStatus(for: .init()) == status)
        let diarizer = SpeakerDiarizer(
            model: RequestAvailabilityDiarizationModel(state: availability)
        )
        #expect(await AssetInventory.status(forModules: [diarizer]) == status)
    }
}

/// Records the preparation methods that the package calls on a custom executor,
/// with the analyzer options that each call received.
private final class PreparationLog: Sendable {
    private let entries = Mutex<[(String, SpeechAnalyzer.Options?)]>([])
    func record(_ name: String, _ options: SpeechAnalyzer.Options? = nil) {
        entries.withLock { $0.append((name, options)) }
    }
    var names: [String] { entries.withLock { $0.map(\.0) } }
    var options: [SpeechAnalyzer.Options?] { entries.withLock { $0.map(\.1) } }
}

/// An executor written for version 0.1, with only the old preparation method.
private struct Version01Executor: SpeechRecognitionExecutor {
    let log: PreparationLog

    func prepare(
        request: SpeechRecognitionRequest,
        format: AVAudioFormat,
        context: AnalysisContext
    ) async throws {
        log.record("prepare(request:format:context:)")
    }
    func analyze(_ input: SpeechAnalysisInput, results: SpeechRecognitionResultSink) async throws {
        for try await _ in input {}
    }
    func finalize(through time: CMTime) async throws {}
    func cancel() async {}
}

/// An executor that implements the preparation method that version 0.4.0 keeps.
private struct PreparationExecutor: SpeechRecognitionExecutor {
    let log: PreparationLog

    func prepare(
        request: SpeechRecognitionRequest,
        format: AVAudioFormat,
        context: AnalysisContext
    ) async throws {
        log.record("prepare(request:format:context:)")
    }
    func prepare(_ preparation: SpeechRecognitionPreparation) async throws {
        log.record("prepare(_:)", preparation.options)
    }
    func analyze(_ input: SpeechAnalysisInput, results: SpeechRecognitionResultSink) async throws {
        for try await _ in input {}
    }
    func finalize(through time: CMTime) async throws {}
    func cancel() async {}
}

/// A diarization executor written for version 0.1, with only the old preparation method.
private struct Version01DiarizationExecutor: SpeakerDiarizationExecutor {
    let log: PreparationLog

    func prepare(request: SpeakerDiarizationRequest, format: AVAudioFormat) async throws {
        log.record("prepare(request:format:)")
    }
    func analyze(_ input: SpeechAnalysisInput, results: SpeakerDiarizationResultSink) async throws {
        for try await _ in input {}
    }
    func finalize(through time: CMTime) async throws {}
    func cancel() async {}
}

/// A diarization executor that implements the preparation method that version 0.4.0 keeps.
private struct PreparationDiarizationExecutor: SpeakerDiarizationExecutor {
    let log: PreparationLog

    func prepare(request: SpeakerDiarizationRequest, format: AVAudioFormat) async throws {
        log.record("prepare(request:format:)")
    }
    func prepare(_ preparation: SpeakerDiarizationPreparation) async throws {
        log.record("prepare(_:)", preparation.options)
    }
    func analyze(_ input: SpeechAnalysisInput, results: SpeakerDiarizationResultSink) async throws {
        for try await _ in input {}
    }
    func finalize(through time: CMTime) async throws {}
    func cancel() async {}
}

private struct ExecutorModel: SpeechRecognitionModel {
    let modelID = "test/executor"
    let capabilities = SpeechRecognitionCapabilities()
    let executor: any SpeechRecognitionExecutor

    func makeExecutor() -> any SpeechRecognitionExecutor { executor }
}

private struct ExecutorDiarizationModel: SpeakerDiarizationModel {
    let modelID = "test/diarization-executor"
    let capabilities = SpeakerDiarizationCapabilities(maximumSpeakerCount: 2)
    let executor: any SpeakerDiarizationExecutor

    func makeExecutor() -> any SpeakerDiarizationExecutor { executor }
}

private let preparationFormat = AVAudioFormat(standardFormatWithSampleRate: 16_000, channels: 1)!

/// Options that ask for a model retention other than the default.
private let customOptions = SpeechAnalyzer.Options(priority: .userInitiated, modelRetention: .processLifetime)

@Test func executorsReceiveTheirOwnPreparationMethod() async throws {
    let request = SpeechRecognitionRequest.transcription(.init())
    let preparation = SpeechRecognitionPreparation(request: request, audioFormat: preparationFormat)

    let oldLog = PreparationLog()
    let old: any SpeechRecognitionExecutor = Version01Executor(log: oldLog)
    try await old.prepare(preparation)
    try await old.prepare(request: request, format: preparationFormat, context: .init())
    #expect(oldLog.names == ["prepare(request:format:context:)", "prepare(request:format:context:)"])

    let newLog = PreparationLog()
    let new: any SpeechRecognitionExecutor = PreparationExecutor(log: newLog)
    try await new.prepare(preparation)
    try await new.prepare(request: request, format: preparationFormat, context: .init())
    #expect(newLog.names == ["prepare(_:)", "prepare(request:format:context:)"])

    let diarizationRequest = SpeakerDiarizationRequest()
    let diarizationPreparation = SpeakerDiarizationPreparation(
        request: diarizationRequest,
        audioFormat: preparationFormat
    )

    let oldDiarizationLog = PreparationLog()
    let oldDiarization: any SpeakerDiarizationExecutor =
        Version01DiarizationExecutor(log: oldDiarizationLog)
    try await oldDiarization.prepare(diarizationPreparation)
    try await oldDiarization.prepare(request: diarizationRequest, format: preparationFormat)
    #expect(oldDiarizationLog.names == ["prepare(request:format:)", "prepare(request:format:)"])

    let newDiarizationLog = PreparationLog()
    let newDiarization: any SpeakerDiarizationExecutor =
        PreparationDiarizationExecutor(log: newDiarizationLog)
    try await newDiarization.prepare(diarizationPreparation)
    try await newDiarization.prepare(request: diarizationRequest, format: preparationFormat)
    #expect(newDiarizationLog.names == ["prepare(_:)", "prepare(request:format:)"])
}

@Test func preparationMethodsAreFunctionValues() async throws {
    let request = SpeechRecognitionRequest.transcription(.init())
    let log = PreparationLog()
    let executor: any SpeechRecognitionExecutor = PreparationExecutor(log: log)

    let untyped = executor.prepare
    let typedOld: (SpeechRecognitionRequest, AVAudioFormat, AnalysisContext) async throws -> Void =
        executor.prepare
    let labeledOld = executor.prepare(request:format:context:)
    let typedNew: (SpeechRecognitionPreparation) async throws -> Void = executor.prepare
    let labeledNew = executor.prepare(_:)
    try await untyped(request, preparationFormat, .init())
    try await typedOld(request, preparationFormat, .init())
    try await labeledOld(request, preparationFormat, .init())
    try await typedNew(.init(request: request, audioFormat: preparationFormat))
    try await labeledNew(.init(request: request, audioFormat: preparationFormat))
    #expect(
        log.names == [
            "prepare(request:format:context:)", "prepare(request:format:context:)",
            "prepare(request:format:context:)", "prepare(_:)", "prepare(_:)",
        ]
    )

    let diarizationRequest = SpeakerDiarizationRequest()
    let diarizationLog = PreparationLog()
    let diarization: any SpeakerDiarizationExecutor =
        PreparationDiarizationExecutor(log: diarizationLog)

    let untypedDiarization = diarization.prepare
    let typedOldDiarization: (SpeakerDiarizationRequest, AVAudioFormat) async throws -> Void =
        diarization.prepare
    let labeledOldDiarization = diarization.prepare(request:format:)
    let typedNewDiarization: (SpeakerDiarizationPreparation) async throws -> Void =
        diarization.prepare
    let labeledNewDiarization = diarization.prepare(_:)
    try await untypedDiarization(diarizationRequest, preparationFormat)
    try await typedOldDiarization(diarizationRequest, preparationFormat)
    try await labeledOldDiarization(diarizationRequest, preparationFormat)
    try await typedNewDiarization(.init(request: diarizationRequest, audioFormat: preparationFormat))
    try await labeledNewDiarization(.init(request: diarizationRequest, audioFormat: preparationFormat))
    #expect(
        diarizationLog.names == [
            "prepare(request:format:)", "prepare(request:format:)", "prepare(request:format:)",
            "prepare(_:)", "prepare(_:)",
        ]
    )
}

@Test func analyzersPassTheirOptionsToExecutors() async throws {
    let log = PreparationLog()
    let transcriber = SpeechTranscriber(model: ExecutorModel(executor: PreparationExecutor(log: log)))
    let analyzer = SpeechAnalyzer(modules: [transcriber], options: customOptions)
    try await analyzer.prepareToAnalyze(in: nil)
    #expect(log.names == ["prepare(_:)"])
    #expect(log.options == [customOptions])
    await analyzer.cancelAndFinishNow()

    let diarizationLog = PreparationLog()
    let diarizer = SpeakerDiarizer(
        model: ExecutorDiarizationModel(executor: PreparationDiarizationExecutor(log: diarizationLog))
    )
    let diarizationAnalyzer = SpeechAnalyzer(modules: [diarizer], options: customOptions)
    try await diarizationAnalyzer.prepareToAnalyze(in: nil)
    #expect(diarizationLog.names == ["prepare(_:)"])
    #expect(diarizationLog.options == [customOptions])
    await diarizationAnalyzer.cancelAndFinishNow()

    let defaultLog = PreparationLog()
    let defaultAnalyzer = SpeechAnalyzer(modules: [
        SpeechTranscriber(model: ExecutorModel(executor: PreparationExecutor(log: defaultLog)))
    ])
    try await defaultAnalyzer.prepareToAnalyze(in: nil)
    #expect(defaultLog.options == [nil])
    await defaultAnalyzer.cancelAndFinishNow()
}

@Test func analyzersStillPrepareVersion01Executors() async throws {
    let log = PreparationLog()
    let analyzer = SpeechAnalyzer(
        modules: [
            SpeechTranscriber(model: ExecutorModel(executor: Version01Executor(log: log))),
            SpeakerDiarizer(model: ExecutorDiarizationModel(executor: Version01DiarizationExecutor(log: log))),
        ],
        options: customOptions
    )
    try await analyzer.prepareToAnalyze(in: nil)
    #expect(Set(log.names) == ["prepare(request:format:context:)", "prepare(request:format:)"])
    #expect(log.names.count == 2)
    await analyzer.cancelAndFinishNow()
}

@Test func preparationsHaveDefaults() {
    let request = SpeechRecognitionRequest.transcription(.init())
    var preparation = SpeechRecognitionPreparation(request: request, audioFormat: preparationFormat)
    #expect(preparation.request == request)
    #expect(preparation.audioFormat == preparationFormat)
    #expect(preparation.context.contextualStrings.isEmpty)
    #expect(preparation.options == nil)
    let context = AnalysisContext()
    preparation.context = context
    preparation.options = customOptions
    #expect(preparation.context === context)
    #expect(preparation.options == customOptions)

    let typed:
        (SpeechRecognitionRequest, AVAudioFormat, AnalysisContext, SpeechAnalyzer.Options?) ->
            SpeechRecognitionPreparation = SpeechRecognitionPreparation.init
    let untyped = SpeechRecognitionPreparation.init(request:audioFormat:context:options:)
    #expect(typed(request, preparationFormat, context, customOptions).options == customOptions)
    #expect(untyped(request, preparationFormat, context, nil).context === context)

    let diarizationRequest = SpeakerDiarizationRequest(reportingOptions: [.volatileResults])
    var diarizationPreparation = SpeakerDiarizationPreparation(
        request: diarizationRequest,
        audioFormat: preparationFormat
    )
    #expect(diarizationPreparation.request == diarizationRequest)
    #expect(diarizationPreparation.audioFormat == preparationFormat)
    #expect(diarizationPreparation.options == nil)
    diarizationPreparation.options = customOptions
    #expect(diarizationPreparation.options == customOptions)

    let typedDiarization:
        (SpeakerDiarizationRequest, AVAudioFormat, SpeechAnalyzer.Options?) ->
            SpeakerDiarizationPreparation = SpeakerDiarizationPreparation.init
    let untypedDiarization = SpeakerDiarizationPreparation.init(request:audioFormat:options:)
    #expect(typedDiarization(diarizationRequest, preparationFormat, customOptions).options == customOptions)
    #expect(untypedDiarization(diarizationRequest, preparationFormat, nil).options == nil)
}

/// The README's custom provider is the fixture that `mise run test:compatibility` compiles
/// and runs, so that the example cannot stop compiling or regress without a failure.
@Test func readmeCustomProviderMatchesItsCompiledFixture() throws {
    let root = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
    let readme = try String(contentsOf: root.appending(path: "README.md"), encoding: .utf8)
    let fixture = try String(
        contentsOf: root.appending(path: "Tests/Fixtures/PackageOnly/CustomProvider.swift"),
        encoding: .utf8
    )
    let end = try #require(fixture.range(of: "\n// The README's example ends here."))
    // The fixture's driver needs one more import than the example.
    let example = fixture[..<end.lowerBound]
        .replacingOccurrences(of: "import Synchronization\n", with: "")
    #expect(example.contains("actor ExampleExecutor"))
    #expect(readme.contains("```swift\n" + example + "```"))
}

/// Reports one volatile result for each buffer, as the README's example provider does.
private actor PlaceholderExecutor: SpeechRecognitionExecutor {
    func prepare(
        request: SpeechRecognitionRequest,
        format: AVAudioFormat,
        context: AnalysisContext
    ) async throws {}

    func analyze(_ input: SpeechAnalysisInput, results: SpeechRecognitionResultSink) async throws {
        for try await buffer in input {
            let range = CMTimeRange(start: .zero, end: buffer.endTime)
            results.setVolatileRange(range)
            try await results.emit(.init(text: "Speech so far", range: range, resultsFinalizationTime: .zero))
        }
    }

    func finalize(through time: CMTime) async throws {}
    func cancel() async {}
}

/// Collects what a closure sink receives.
private final class SinkRecord: Sendable {
    private let state = Mutex<(results: [CMTimeRange], volatile: [CMTimeRange?])>(([], []))
    func result(_ range: CMTimeRange) { state.withLock { $0.results.append(range) } }
    func volatile(_ range: CMTimeRange?) { state.withLock { $0.volatile.append(range) } }
    var results: [CMTimeRange] { state.withLock { $0.results } }
    var volatile: [CMTimeRange?] { state.withLock { $0.volatile } }
}

/// Buffers whose iterator is a value, so that each copy keeps its own position.
private struct BufferSequence: AsyncSequence, Sendable {
    let buffers: [TimedAudioBuffer]

    struct AsyncIterator: AsyncIteratorProtocol {
        var remaining: ArraySlice<TimedAudioBuffer>

        mutating func next() async -> TimedAudioBuffer? { remaining.popFirst() }
    }

    func makeAsyncIterator() -> AsyncIterator { AsyncIterator(remaining: buffers[...]) }
}

@Test func callerInputIteratorsKeepValueSemantics() async throws {
    let buffers = (0 ..< 2).map { index in
        TimedAudioBuffer(
            buffer: AVAudioPCMBuffer(pcmFormat: preparationFormat, frameCapacity: 1)!,
            startTime: CMTime(value: CMTimeValue(index), timescale: 16_000)
        )
    }
    var iterator = SpeechAnalysisInput(BufferSequence(buffers: buffers)).makeAsyncIterator()
    var copy = iterator
    for buffer in buffers {
        let next = try await iterator.next()
        #expect(next?.startTime == buffer.startTime)
    }
    let end = try await iterator.next()
    #expect(end?.startTime == nil)
    let first = try await copy.next()
    #expect(first?.startTime == buffers[0].startTime)
}

@Test func executorsRunWithACallerInputAndClosureSinks() async throws {
    let buffers = (0 ..< 2).map { index in
        let buffer = AVAudioPCMBuffer(pcmFormat: preparationFormat, frameCapacity: 1_600)!
        buffer.frameLength = 1_600
        return TimedAudioBuffer(
            buffer: buffer,
            startTime: CMTime(value: CMTimeValue(index * 1_600), timescale: 16_000)
        )
    }
    let (stream, continuation) = AsyncStream<TimedAudioBuffer>.makeStream()
    for buffer in buffers { continuation.yield(buffer) }
    continuation.finish()

    let record = SinkRecord()
    let sink = SpeechRecognitionResultSink(
        emit: { record.result($0.range) },
        setVolatileRange: { record.volatile($0) }
    )
    let executor: any SpeechRecognitionExecutor = PlaceholderExecutor()
    try await executor.analyze(SpeechAnalysisInput(stream), results: sink)
    let expected = buffers.map { CMTimeRange(start: .zero, end: $0.endTime) }
    #expect(record.results == expected)
    #expect(record.volatile == expected)

    let quiet = SpeechRecognitionResultSink(emit: { record.result($0.range) })
    try await quiet.emit(.init(text: "", range: expected[0], resultsFinalizationTime: .zero))
    quiet.setVolatileRange(nil)
    #expect(record.results.count == 3)
    #expect(record.volatile.count == 2)

    let (throwing, throwingContinuation) = AsyncThrowingStream<TimedAudioBuffer, any Error>.makeStream()
    throwingContinuation.yield(buffers[0])
    throwingContinuation.finish(throwing: UpstreamError())
    var times: [CMTime] = []
    await #expect(throws: UpstreamError.self) {
        for try await buffer in SpeechAnalysisInput(throwing) { times.append(buffer.startTime) }
    }
    #expect(times == [buffers[0].startTime])

    let diarizationRecord = SinkRecord()
    let diarizationSink = SpeakerDiarizationResultSink(
        emit: { diarizationRecord.result($0.range) },
        setVolatileRange: { diarizationRecord.volatile($0) }
    )
    try await diarizationSink.emit(.init(segments: [], range: expected[1], resultsFinalizationTime: .zero))
    diarizationSink.setVolatileRange(nil)
    #expect(diarizationRecord.results == [expected[1]])
    #expect(diarizationRecord.volatile == [nil])
    let quietDiarization = SpeakerDiarizationResultSink(emit: { diarizationRecord.result($0.range) })
    quietDiarization.setVolatileRange(expected[0])
    #expect(diarizationRecord.volatile == [nil])
}

private let sampleDiagnostics = SpeechRecognitionDiagnostics(
    provider: "Provider",
    modelID: "model",
    runtimeVersion: "1.0",
    modelRepository: "owner/model",
    modelRevision: "abc123",
    computeConfiguration: "cpuOnly",
    requestedLocale: "en_US",
    effectiveLocale: "en_GB",
    capabilities: .init(liveInput: true)
)

@Test func diagnosticsInitializersAreFunctionValues() {
    let typed:
        (
            String, String, String?, String?, String?, String, String?, String?,
            SpeechRecognitionCapabilities?
        ) -> SpeechRecognitionDiagnostics = SpeechRecognitionDiagnostics.init
    let untyped = SpeechRecognitionDiagnostics.init(
        provider:
        modelID:
        runtimeVersion:
        modelRepository:
        modelRevision:
        computeConfiguration:
        requestedLocale:
        effectiveLocale:
        capabilities:
    )
    for make in [typed, untyped] {
        let diagnostics = make(
            "Provider",
            "model",
            "1.0",
            "owner/model",
            "abc123",
            "cpuOnly",
            "en_US",
            "en_GB",
            .init(liveInput: true)
        )
        #expect(diagnostics == sampleDiagnostics)
    }
}

@Test func diagnosticsAreMutableAndHashable() {
    let changes: [(inout SpeechRecognitionDiagnostics) -> Void] = [
        { $0.provider = "Other" },
        { $0.modelID = "other" },
        { $0.runtimeVersion = nil },
        { $0.modelRepository = nil },
        { $0.modelRevision = nil },
        { $0.computeConfiguration = "all" },
        { $0.requestedLocale = nil },
        { $0.effectiveLocale = nil },
        { $0.operatingSystem = "Other" },
        { $0.supportedOptions = ["other"] },
    ]
    var values: Set = [sampleDiagnostics]
    for change in changes {
        var changed = sampleDiagnostics
        #expect(changed == sampleDiagnostics)
        #expect(changed.hashValue == sampleDiagnostics.hashValue)
        change(&changed)
        #expect(changed != sampleDiagnostics)
        values.insert(changed)
    }
    #expect(values.count == changes.count + 1)
    #expect(values.contains(sampleDiagnostics))
}

@Test func diagnosticsRoundTripThroughJSON() throws {
    var diagnostics = sampleDiagnostics
    diagnostics.operatingSystem = "Another system"
    diagnostics.supportedOptions = ["first", "second"]
    let minimal = SpeechRecognitionDiagnostics(provider: "Provider", modelID: "model", computeConfiguration: "all")
    for value in [diagnostics, minimal] {
        let data = try JSONEncoder().encode(value)
        #expect(try JSONDecoder().decode(SpeechRecognitionDiagnostics.self, from: data) == value)
    }
}

private let samplePostProcessing = SortformerDiarizationModel.PostProcessing(
    onset: 0.75,
    offset: 0.5,
    padOnset: 0.1,
    padOffset: 0.2,
    minimumSpeechDuration: 0.3,
    minimumGapDuration: 0.6
)

@Test func postProcessingInitializerIsAFunctionValue() {
    let make = SortformerDiarizationModel.PostProcessing.init
    #expect(make(0.75, 0.5, 0.1, 0.2, 0.3, 0.6) == samplePostProcessing)
}

@Test func postProcessingDecodesStoredJSON() throws {
    let json = """
        {"onset": 0.75, "offset": 0.5, "padOnset": 0.1, "padOffset": 0.2,
         "minimumSpeechDuration": 0.3, "minimumGapDuration": 0.6}
        """
    let decoded = try JSONDecoder().decode(
        SortformerDiarizationModel.PostProcessing.self,
        from: Data(json.utf8)
    )
    #expect(decoded == samplePostProcessing)
}

@Test func postProcessingRoundTripsThroughJSON() throws {
    let data = try JSONEncoder().encode(samplePostProcessing)
    let decoded = try JSONDecoder().decode(SortformerDiarizationModel.PostProcessing.self, from: data)
    #expect(decoded == samplePostProcessing)
}
