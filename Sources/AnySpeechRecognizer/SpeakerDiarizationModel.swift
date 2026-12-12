import AVFoundation
import CoreMedia
import Foundation

/// Immutable diarization configuration that creates an executor for each diarizer in a session.
/// Construction and status queries must not load models or start downloads.
///
/// - Note: This API is exclusive to AnySpeechRecognizer
///   and using it means your code is no longer drop-in compatible
///   with the Speech framework.
public protocol SpeakerDiarizationModel: Sendable {
    /// The identifier of the selected model.
    var modelID: String { get }
    /// The speakers, options, and input modes the model supports.
    var capabilities: SpeakerDiarizationCapabilities { get }
    /// Creates an unloaded executor for one diarizer in one analyzer.
    func makeExecutor() -> any SpeakerDiarizationExecutor
    /// The audio formats the executor accepts for a request, in order of preference.
    /// The analyzer converts input to the first format unless the source already matches one.
    func compatibleAudioFormats(for request: SpeakerDiarizationRequest) async -> [AVAudioFormat]
    /// Reports whether diarization of one request can start now, without downloading.
    ///
    /// Before it prepares the executor, the analyzer validates the request
    /// against ``capabilities`` and calls this method.
    /// When this method reports ``SpeechRecognitionAvailability/unavailable(_:)``,
    /// the analyzer throws a ``SpeechRecognitionError`` and does not prepare the executor.
    /// The default implementation returns ``SpeechRecognitionAvailability/available``.
    /// - Parameter request: A diarizer's request.
    func availability(for request: SpeakerDiarizationRequest) async -> SpeechRecognitionAvailability
    /// Reports how complete the asset installation for one request is, without downloading.
    ///
    /// ``AssetInventory/status(forModules:)`` calls this method.
    /// The default implementation maps ``availability(for:)``:
    /// ``SpeechRecognitionAvailability/available`` to ``AssetInventory/Status/installed``,
    /// ``SpeechRecognitionAvailability/UnavailableReason/assetsNotInstalled``
    /// to ``AssetInventory/Status/supported``,
    /// ``SpeechRecognitionAvailability/UnavailableReason/assetsInstalling``
    /// to ``AssetInventory/Status/downloading``,
    /// and any other reason to ``AssetInventory/Status/unsupported``.
    /// - Parameter request: A diarizer's request.
    func assetStatus(for request: SpeakerDiarizationRequest) async -> AssetInventory.Status
    /// Creates one explicit installation request for the assets that a set of requests use,
    /// or returns `nil` when they exist.
    /// The returned request performs network work only when its download method is called.
    /// The default implementation returns `nil`.
    /// - Parameter requests: The requests of the diarizers that use this model.
    func assetInstallationRequest(supporting requests: [SpeakerDiarizationRequest]) async throws
        -> AssetInstallationRequest?
    /// Describes the runtime and model without including audio.
    func diagnostics() async -> SpeechRecognitionDiagnostics
}

/// Performs diarization for one diarizer in one analyzer, with private model state.
///
/// The analyzer calls ``prepare(_:)`` once,
/// then ``analyze(_:results:)`` once for the life of the session.
/// Control methods run concurrently with `analyze`.
/// Each control refers to a time in the source timeline.
///
/// - Note: This API is exclusive to AnySpeechRecognizer
///   and using it means your code is no longer drop-in compatible
///   with the Speech framework.
public protocol SpeakerDiarizationExecutor: Sendable {
    /// Validates the request and loads local resources without downloading.
    ///
    /// Version 0.4.0 removes this requirement in favor of ``prepare(_:)``.
    /// The analyzer calls that method, whose default implementation calls this one.
    /// Until then, every provider must implement this method,
    /// which can call the provider's own ``prepare(_:)``.
    /// - Parameters:
    ///   - request: The options to serve.
    ///   - format: The format of every buffer that ``analyze(_:results:)`` receives.
    /// - Throws: A configuration, availability, or preparation error.
    func prepare(request: SpeakerDiarizationRequest, format: AVAudioFormat) async throws

    /// Validates a request and loads local resources without downloading.
    ///
    /// The analyzer calls this method once, before ``analyze(_:results:)``.
    /// The default implementation calls ``prepare(request:format:)``.
    /// Version 0.4.0 removes that method and this method's `@_disfavoredOverload` attribute,
    /// so a provider should implement this method.
    /// - Parameter preparation: The request, audio format, and analyzer options to prepare for.
    /// - Throws: A configuration, availability, or preparation error.
    @_disfavoredOverload
    func prepare(_ preparation: SpeakerDiarizationPreparation) async throws

    /// Pulls input until the sequence ends, publishing results as they become available.
    ///
    /// Do not finalize remaining audio when input ends; the analyzer calls
    /// ``finalize(through:)`` first when results must be final.
    /// - Parameters:
    ///   - input: Buffers in the prepared format, with source start times.
    ///   - results: A bounded sink that validates results and can throw on cancellation or overflow.
    /// - Throws: Any error, or `CancellationError`.
    ///   The analyzer fails the session with the error, which reaches the caller unchanged.
    func analyze(_ input: SpeechAnalysisInput, results: SpeakerDiarizationResultSink) async throws

    /// Publishes final results through a time and returns when they are published.
    ///
    /// The analyzer calls this method only after the executor has processed input through `time`:
    /// after it pulled the input, and then asked for more input
    /// or returned from ``analyze(_:results:)``.
    /// An executor that handles each buffer before it asks for the next one
    /// has therefore handled all audio through `time`.
    /// Between buffers, do not wait for this method to run,
    /// or for anything that happens only after finalization,
    /// such as a signal that the caller sends when the analyzer's finalization returns.
    /// The analyzer waits for the executor to ask for more input, so neither would continue.
    /// Later results must not start before `time`.
    /// - Parameter time: The inclusive source time to finalize through.
    /// - Throws: Any error, or `CancellationError`.
    ///   The analyzer fails the session with an error other than `CancellationError`,
    ///   and the error reaches the caller unchanged.
    ///   Cancelling a finalization can leave the session usable.
    func finalize(through time: CMTime) async throws

    /// Requests that analysis skip audio before a time. This request is best effort.
    /// - Parameter time: The source time before which results are no longer wanted.
    func cancelAnalysis(before time: CMTime) async

    /// Stops input and inference, discards late output, and releases session resources.
    /// Repeated calls must be safe, including during preparation.
    func cancel() async
}

extension SpeakerDiarizationExecutor {
    @_disfavoredOverload
    public func prepare(_ preparation: SpeakerDiarizationPreparation) async throws {
        try await prepare(request: preparation.request, format: preparation.audioFormat)
    }
    public func cancelAnalysis(before time: CMTime) async {}
}

/// What a diarization executor prepares for: one diarizer's request in one analyzer.
///
/// - Note: This API is exclusive to AnySpeechRecognizer
///   and using it means your code is no longer drop-in compatible
///   with the Speech framework.
public struct SpeakerDiarizationPreparation: Sendable {
    /// The options to serve.
    public var request: SpeakerDiarizationRequest
    /// The format of every buffer that the executor's `analyze(_:results:)` method receives.
    public var audioFormat: AVAudioFormat
    /// The analyzer's options, which include the model retention that the caller asked for,
    /// or `nil` when the caller used the defaults.
    public var options: SpeechAnalyzer.Options?

    /// Creates a preparation without validating the request or loading resources.
    /// - Parameters:
    ///   - request: The options to serve.
    ///   - audioFormat: The format of every buffer that the executor receives.
    ///   - options: The analyzer's options, or `nil` for defaults.
    public init(
        request: SpeakerDiarizationRequest,
        audioFormat: AVAudioFormat,
        options: SpeechAnalyzer.Options? = nil
    ) {
        self.request = request
        self.audioFormat = audioFormat
        self.options = options
    }
}

extension SpeakerDiarizationModel {
    public func compatibleAudioFormats(for request: SpeakerDiarizationRequest) async
        -> [AVAudioFormat]
    {
        [AudioFormats.monoFloat16k]
    }
    public func availability(for request: SpeakerDiarizationRequest) async
        -> SpeechRecognitionAvailability
    {
        .available
    }
    public func assetStatus(for request: SpeakerDiarizationRequest) async
        -> AssetInventory.Status
    {
        AssetInventory.Status(await availability(for: request))
    }
    public func assetInstallationRequest(supporting requests: [SpeakerDiarizationRequest])
        async throws -> AssetInstallationRequest?
    {
        nil
    }
    public func diagnostics() async -> SpeechRecognitionDiagnostics {
        .init(
            provider: String(describing: Self.self),
            modelID: modelID,
            computeConfiguration: "provider-defined"
        )
    }
}

/// The options that a diarization executor serves.
///
/// - Note: This API is exclusive to AnySpeechRecognizer
///   and using it means your code is no longer drop-in compatible
///   with the Speech framework.
public struct SpeakerDiarizationRequest: Sendable, Hashable {
    /// Options that affect result delivery.
    public let reportingOptions: Set<SpeakerDiarizer.ReportingOption>

    /// Creates a request without performing validation or inference.
    /// - Parameter reportingOptions: Options that affect result delivery.
    public init(reportingOptions: Set<SpeakerDiarizer.ReportingOption> = []) {
        self.reportingOptions = reportingOptions
    }

    /// Whether volatile results were requested.
    public var includesVolatileResults: Bool { reportingOptions.contains(.volatileResults) }

    /// Checks the request against a model's capabilities.
    /// - Parameter capabilities: The selected model's capabilities.
    /// - Throws: ``SpeechRecognitionError/unsupportedConfiguration(_:)``.
    public func validate(for capabilities: SpeakerDiarizationCapabilities) throws {
        let unsupported = reportingOptions.subtracting(capabilities.reportingOptions)
        guard unsupported.isEmpty else {
            let names = unsupported.map(\.rawValue).sorted().joined(separator: ", ")
            throw SpeechRecognitionError.unsupportedConfiguration(
                "The diarization model does not support the reporting option \(names)."
            )
        }
    }
}

/// The speakers, options, and input modes a diarization model supports.
///
/// - Note: This API is exclusive to AnySpeechRecognizer
///   and using it means your code is no longer drop-in compatible
///   with the Speech framework.
public struct SpeakerDiarizationCapabilities: Sendable, Hashable {
    /// The largest number of distinct speakers the model can report in one session.
    public var maximumSpeakerCount: Int
    /// Whether the model reports overlapping speech of several speakers.
    public var overlappingSpeech: Bool
    /// Whether the model produces results while input continues,
    /// with latency suitable for live audio.
    public var liveInput: Bool
    /// Supported result delivery options.
    public var reportingOptions: Set<SpeakerDiarizer.ReportingOption>

    /// Creates a capability description.
    /// - Parameters:
    ///   - maximumSpeakerCount: The largest number of distinct speakers in one session.
    ///   - overlappingSpeech: Whether the model reports overlapping speech.
    ///   - liveInput: Whether the model supports live input.
    ///   - reportingOptions: Supported result delivery options.
    public init(
        maximumSpeakerCount: Int,
        overlappingSpeech: Bool = false,
        liveInput: Bool = false,
        reportingOptions: Set<SpeakerDiarizer.ReportingOption> = []
    ) {
        self.maximumSpeakerCount = maximumSpeakerCount
        self.overlappingSpeech = overlappingSpeech
        self.liveInput = liveInput
        self.reportingOptions = reportingOptions
    }
}

/// A sink for diarization results.
///
/// The analyzer's sink is bounded, and validates results before publishing them to one diarizer.
///
/// - Note: This API is exclusive to AnySpeechRecognizer
///   and using it means your code is no longer drop-in compatible
///   with the Speech framework.
public struct SpeakerDiarizationResultSink: Sendable {
    let publish: @Sendable (SpeakerDiarizer.Result) async throws -> Void
    let volatile: @Sendable (CMTimeRange?) -> Void

    /// Publishes a result and waits until the sink accepts it.
    /// - Parameter result: A final or volatile result in source time.
    /// - Throws: From the analyzer's sink, a validation error,
    ///   ``SpeechRecognitionError/bufferOverflow``, or `CancellationError`.
    ///   From a sink that a caller creates, the error that its closure throws.
    public func emit(_ result: SpeakerDiarizer.Result) async throws {
        try await publish(result)
    }

    /// Reports the audio range whose results can still change, or `nil` when none can.
    /// - Parameter range: The volatile source range.
    public func setVolatileRange(_ range: CMTimeRange?) { volatile(range) }
}

extension SpeakerDiarizationResultSink {
    /// Creates a sink that passes results to closures, for tests of an executor.
    ///
    /// This sink does not validate results; the analyzer's sink does.
    /// It skips the analyzer's checks of timing, finalization, and consumption,
    /// so a unit test with this sink does not prove that the analyzer accepts the results.
    /// - Parameters:
    ///   - emit: Receives each result that the executor emits.
    ///   - setVolatileRange: Receives each volatile range that the executor reports.
    public init(
        emit: @escaping @Sendable (SpeakerDiarizer.Result) async throws -> Void,
        setVolatileRange: @escaping @Sendable (CMTimeRange?) -> Void = { _ in }
    ) {
        self.init(publish: emit, volatile: setVolatileRange)
    }
}
