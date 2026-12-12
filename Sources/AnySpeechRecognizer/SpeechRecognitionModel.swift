import AVFoundation
import CoreMedia
import Foundation
import Speech

/// Immutable recognition configuration that creates an executor for each module in a session.
/// Construction and status queries must not load models or start downloads.
///
/// ## Availability
///
/// Before the analyzer prepares an executor,
/// it validates the module's request against ``capabilities``
/// and calls ``availability(for:)``.
/// When the model reports ``SpeechRecognitionAvailability/unavailable(_:)``,
/// the analyzer throws a ``SpeechRecognitionError`` and does not prepare the executor:
///
/// - ``SpeechRecognitionAvailability/UnavailableReason/assetsNotInstalled``
///   and ``SpeechRecognitionAvailability/UnavailableReason/assetsInstalling``
///   give the kind ``SpeechRecognitionError/Kind/missingAssets``.
///   While assets install, await the installation request's
///   ``AssetInstallationRequest/downloadAndInstall()`` before analysis.
/// - ``SpeechRecognitionAvailability/UnavailableReason/unsupportedHardware``
///   gives the kind ``SpeechRecognitionError/Kind/unavailableProvider``.
/// - ``SpeechRecognitionAvailability/UnavailableReason/unsupportedLanguage``
///   gives the kind ``SpeechRecognitionError/Kind/unsupportedLanguage``.
///
/// ``assetStatus(for:)`` reports how complete the asset installation is,
/// and ``assetInstallationRequest(supporting:)`` creates the request that installs assets.
///
/// ## Migration from version 0.3
///
/// Version 0.4 removes the requirements `availability()` and `assetInstallationRequest()`.
/// A provider that still declares them compiles,
/// because the declarations no longer need to match a requirement,
/// but nothing calls them.
/// A method body that returns a removed ``SpeechRecognitionAvailability`` case,
/// such as `.ready`, does not compile:
/// remove the method, or change the body to use the cases below.
/// A provider that kept either method needs its replacement:
///
/// - A provider that implemented only `assetInstallationRequest()`
///   must implement ``assetInstallationRequest(supporting:)``,
///   or ``AssetInventory`` never installs its assets.
/// - A provider that implemented only `availability()`
///   must implement ``availability(for:)``,
///   or analysis starts without its assets.
///
/// ``SpeechRecognitionAvailability`` now has the cases
/// ``SpeechRecognitionAvailability/available``
/// and ``SpeechRecognitionAvailability/unavailable(_:)``.
/// Through version 0.3, the analyzer prepared the executor
/// for `.preparing`, and for `.missingAssets` from ``availability(for:)``
/// when `availability()` returned `.ready`.
/// In version 0.4, every ``SpeechRecognitionAvailability/unavailable(_:)`` stops analysis,
/// so translate each old result by whether preparation can proceed:
///
/// - Replace `.ready` with `.available`.
/// - Replace `.missingAssets` with `.unavailable(.assetsNotInstalled)`
///   only for assets that the request cannot run without.
/// - Replace `.preparing` with `.unavailable(.assetsInstalling)`
///   only while an installation of required assets runs.
/// - Return `.available` where the old result reported missing or downloading assets
///   that only improve the request, or a shared model load that preparation can wait for.
///   Report those assets through ``assetStatus(for:)``,
///   as ``AssetInventory/Status/supported`` or ``AssetInventory/Status/downloading``.
/// - Replace `.unsupportedHardware` and `.unsupportedLanguage`
///   with `.unavailable` and the reason of the same name.
///
/// - Note: This API is exclusive to AnySpeechRecognizer
///   and using it means your code is no longer drop-in compatible
///   with the Speech framework.
public protocol SpeechRecognitionModel: Sendable {
    /// The identifier of the selected model.
    var modelID: String { get }
    /// The modules, options, and input modes the model supports.
    var capabilities: SpeechRecognitionCapabilities { get }
    /// Creates an unloaded executor for one module in one analyzer.
    func makeExecutor() -> any SpeechRecognitionExecutor
    /// The audio formats the executor accepts for a request, in order of preference.
    /// The analyzer converts input to the first format unless the source already matches one.
    func compatibleAudioFormats(for request: SpeechRecognitionRequest) async -> [AVAudioFormat]
    /// Reports whether analysis of one request can start now, without downloading.
    ///
    /// Before it prepares the executor, the analyzer validates the request
    /// against ``capabilities`` and calls this method.
    /// When this method reports ``SpeechRecognitionAvailability/unavailable(_:)``,
    /// the analyzer throws a ``SpeechRecognitionError`` and does not prepare the executor.
    /// Report ``SpeechRecognitionAvailability/available`` when the assets that the request needs
    /// are installed, even if assets that only improve the request are not;
    /// ``assetStatus(for:)`` reports those.
    /// The default implementation returns ``SpeechRecognitionAvailability/available``.
    /// - Parameter request: A module's request.
    func availability(for request: SpeechRecognitionRequest) async -> SpeechRecognitionAvailability
    /// Reports how complete the asset installation for one request is, without downloading.
    ///
    /// ``AssetInventory/status(forModules:)`` calls this method.
    /// The status includes assets that only improve the request,
    /// so it can be ``AssetInventory/Status/supported``
    /// while ``availability(for:)`` reports ``SpeechRecognitionAvailability/available``.
    /// The default implementation maps ``availability(for:)``:
    /// ``SpeechRecognitionAvailability/available`` to ``AssetInventory/Status/installed``,
    /// ``SpeechRecognitionAvailability/UnavailableReason/assetsNotInstalled``
    /// to ``AssetInventory/Status/supported``,
    /// ``SpeechRecognitionAvailability/UnavailableReason/assetsInstalling``
    /// to ``AssetInventory/Status/downloading``,
    /// and any other reason to ``AssetInventory/Status/unsupported``.
    /// - Parameter request: A module's request.
    func assetStatus(for request: SpeechRecognitionRequest) async -> AssetInventory.Status
    /// Creates one explicit installation request for the assets that a set of requests use,
    /// or returns `nil` when they exist.
    ///
    /// ``AssetInventory/assetInstallationRequest(supporting:)`` calls this method once
    /// for each model, with the requests of every module that uses the model,
    /// so that assets the requests share install once.
    /// The returned request performs network work only when its download method is called.
    /// The default implementation returns `nil`.
    /// - Parameter requests: The requests of the modules that use this model.
    func assetInstallationRequest(supporting requests: [SpeechRecognitionRequest]) async throws
        -> AssetInstallationRequest?
    /// Describes the runtime and model without including recognized text or audio.
    func diagnostics() async -> SpeechRecognitionDiagnostics
}

/// Performs recognition for one module in one analyzer, with private decoder state.
///
/// The analyzer calls ``prepare(_:)`` once,
/// then ``analyze(_:results:)`` once for the life of the session.
/// Control methods run concurrently with `analyze`.
/// Each control refers to a time in the source timeline, so its effect does not depend on
/// when it arrives relative to input.
///
/// - Note: This API is exclusive to AnySpeechRecognizer
///   and using it means your code is no longer drop-in compatible
///   with the Speech framework.
public protocol SpeechRecognitionExecutor: Sendable {
    /// Validates the request and loads local resources without downloading.
    ///
    /// Version 0.4.0 removes this requirement in favor of ``prepare(_:)``.
    /// The analyzer calls that method, whose default implementation calls this one.
    /// Until then, every provider must implement this method,
    /// which can call the provider's own ``prepare(_:)``.
    /// - Parameters:
    ///   - request: The module and options to serve.
    ///   - format: The format of every buffer that ``analyze(_:results:)`` receives.
    ///   - context: The initial analysis context.
    /// - Throws: A configuration, availability, or preparation error.
    func prepare(
        request: SpeechRecognitionRequest,
        format: AVAudioFormat,
        context: AnalysisContext
    ) async throws

    /// Validates a request and loads local resources without downloading.
    ///
    /// The analyzer calls this method once, before ``analyze(_:results:)``.
    /// The default implementation calls ``prepare(request:format:context:)``.
    /// Version 0.4.0 removes that method and this method's `@_disfavoredOverload` attribute,
    /// so a provider should implement this method.
    /// - Parameter preparation: The request, audio format, context,
    ///   and analyzer options to prepare for.
    /// - Throws: A configuration, availability, or preparation error.
    @_disfavoredOverload
    func prepare(_ preparation: SpeechRecognitionPreparation) async throws

    /// Pulls input until the sequence ends, publishing results as they become available.
    ///
    /// Input ends when the analyzer finishes or the module is removed.
    /// Do not finalize remaining audio when input ends; the analyzer calls
    /// ``finalize(through:)`` first when results must be final.
    /// - Parameters:
    ///   - input: Buffers in the prepared format, with source start times.
    ///   - results: A bounded sink that validates results and can throw on cancellation or overflow.
    /// - Throws: Any error, or `CancellationError`.
    ///   The analyzer fails the session with the error, which reaches the caller unchanged.
    func analyze(_ input: SpeechAnalysisInput, results: SpeechRecognitionResultSink) async throws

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

    /// Applies new context as soon as possible.
    /// - Parameter context: The replacement context.
    /// - Throws: An error if the executor cannot apply the context.
    func setContext(_ context: AnalysisContext) async throws

    /// Stops input and inference, discards late output, and releases session resources.
    /// Repeated calls must be safe, including during preparation.
    func cancel() async
}

extension SpeechRecognitionExecutor {
    @_disfavoredOverload
    public func prepare(_ preparation: SpeechRecognitionPreparation) async throws {
        try await prepare(
            request: preparation.request,
            format: preparation.audioFormat,
            context: preparation.context
        )
    }
    public func cancelAnalysis(before time: CMTime) async {}
    public func setContext(_ context: AnalysisContext) async throws {}
}

/// What an executor prepares for: one module's request in one analyzer.
///
/// - Note: This API is exclusive to AnySpeechRecognizer
///   and using it means your code is no longer drop-in compatible
///   with the Speech framework.
public struct SpeechRecognitionPreparation: Sendable {
    /// The module and options to serve.
    public var request: SpeechRecognitionRequest
    /// The format of every buffer that the executor's `analyze(_:results:)` method receives.
    public var audioFormat: AVAudioFormat
    /// The initial analysis context.
    public var context: AnalysisContext
    /// The analyzer's options, which include the model retention that the caller asked for,
    /// or `nil` when the caller used the defaults.
    public var options: SpeechAnalyzer.Options?

    /// Creates a preparation without validating the request or loading resources.
    /// - Parameters:
    ///   - request: The module and options to serve.
    ///   - audioFormat: The format of every buffer that the executor receives.
    ///   - context: The initial analysis context.
    ///   - options: The analyzer's options, or `nil` for defaults.
    public init(
        request: SpeechRecognitionRequest,
        audioFormat: AVAudioFormat,
        context: AnalysisContext = .init(),
        options: SpeechAnalyzer.Options? = nil
    ) {
        self.request = request
        self.audioFormat = audioFormat
        self.context = context
        self.options = options
    }
}

/// The module and options that an executor serves.
///
/// - Note: This API is exclusive to AnySpeechRecognizer
///   and using it means your code is no longer drop-in compatible
///   with the Speech framework.
public enum SpeechRecognitionRequest: Sendable, Hashable {
    /// A ``SpeechTranscriber`` request.
    case transcription(SpeechRecognitionConfiguration)
    /// A ``DictationTranscriber`` request.
    case dictation(DictationRecognitionConfiguration)

    /// Whether word timing attributes were requested.
    public var includesAudioTimeRange: Bool {
        switch self {
        case .transcription(let configuration):
            configuration.attributeOptions.contains(.audioTimeRange)
        case .dictation(let configuration):
            configuration.attributeOptions.contains(.audioTimeRange)
        }
    }

    /// Whether confidence attributes were requested.
    public var includesConfidence: Bool {
        switch self {
        case .transcription(let configuration):
            configuration.attributeOptions.contains(.transcriptionConfidence)
        case .dictation(let configuration):
            configuration.attributeOptions.contains(.transcriptionConfidence)
        }
    }

    /// Whether volatile results were requested.
    public var includesVolatileResults: Bool {
        switch self {
        case .transcription(let configuration):
            configuration.reportingOptions.contains(.volatileResults)
        case .dictation(let configuration):
            configuration.reportingOptions.contains(.volatileResults)
        }
    }

    /// Checks the request against a model's capabilities.
    /// - Parameter capabilities: The selected model's capabilities.
    /// - Throws: ``SpeechRecognitionError/unsupportedConfiguration(_:)``.
    public func validate(for capabilities: SpeechRecognitionCapabilities) throws {
        switch self {
        case .transcription(let configuration):
            guard let support = capabilities.transcription else {
                throw SpeechRecognitionError.unsupportedConfiguration(
                    "The model does not support SpeechTranscriber."
                )
            }
            try Self.check(
                configuration.transcriptionOptions,
                supported: support.transcriptionOptions,
                kind: "transcription option"
            )
            try Self.check(
                configuration.reportingOptions,
                supported: support.reportingOptions,
                kind: "reporting option"
            )
            try Self.check(
                configuration.attributeOptions,
                supported: support.attributeOptions,
                kind: "attribute option"
            )
        case .dictation(let configuration):
            guard let support = capabilities.dictation else {
                throw SpeechRecognitionError.unsupportedConfiguration(
                    "The model does not support DictationTranscriber."
                )
            }
            guard configuration.contentHints.isEmpty || support.contentHints else {
                throw SpeechRecognitionError.unsupportedConfiguration(
                    "The model does not support dictation content hints."
                )
            }
            try Self.check(
                configuration.transcriptionOptions,
                supported: support.transcriptionOptions,
                kind: "dictation transcription option"
            )
            try Self.check(
                configuration.reportingOptions,
                supported: support.reportingOptions,
                kind: "dictation reporting option"
            )
            try Self.check(
                configuration.attributeOptions,
                supported: support.attributeOptions,
                kind: "dictation attribute option"
            )
        }
    }

    private static func check<Option: Hashable>(
        _ requested: Set<Option>,
        supported: Set<Option>,
        kind: String
    ) throws {
        let unsupported = requested.subtracting(supported)
        guard unsupported.isEmpty else {
            let names = unsupported.map { String(describing: $0) }.sorted().joined(separator: ", ")
            throw SpeechRecognitionError.unsupportedConfiguration(
                "The model does not support the \(kind) \(names)."
            )
        }
    }
}

/// Whether a model can start analysis of a request now.
///
/// The cases have the same names as AnyLanguageModel's `Availability`.
/// AnyLanguageModel lets each provider declare its own reason type;
/// here, every provider uses the shared ``UnavailableReason``,
/// because the analyzer maps each reason to a ``SpeechRecognitionError`` kind
/// and ``AssetInventory`` maps it to an ``AssetInventory/Status``
/// for modules of any provider.
/// A provider cannot add its own reasons, and a new reason needs a package release.
///
/// ``available`` means that analysis of the request can start.
/// It does not mean that every asset is installed:
/// a model can start without assets that only improve a request.
/// ``SpeechRecognitionModel/assetStatus(for:)`` reports how complete the installation is.
///
/// - Note: This API is exclusive to AnySpeechRecognizer
///   and using it means your code is no longer drop-in compatible
///   with the Speech framework.
public enum SpeechRecognitionAvailability: Sendable, Hashable {
    /// Analysis of the request can start.
    case available
    /// Analysis of the request cannot start.
    case unavailable(UnavailableReason)

    /// Why analysis of a request cannot start. More reasons can be added,
    /// so a `switch` over them needs an `@unknown default`.
    #if hasAttribute(nonexhaustive)
        @nonexhaustive
    #endif
    public enum UnavailableReason: Sendable, Hashable {
        /// Assets must be installed explicitly.
        case assetsNotInstalled
        /// An installation of the assets is in progress.
        case assetsInstalling
        /// The device cannot run this provider.
        case unsupportedHardware
        /// The selected locale is unsupported.
        case unsupportedLanguage
    }

    /// A Boolean value that indicates whether analysis of the request can start.
    public var isAvailable: Bool { self == .available }

    /// Why analysis of the request cannot start, or `nil` when it can.
    public var unavailableReason: UnavailableReason? {
        switch self {
        case .available: nil
        case .unavailable(let reason): reason
        }
    }
}

/// The modules, options, and input modes a provider supports.
/// Requests for anything else fail before audio is consumed.
///
/// - Note: This API is exclusive to AnySpeechRecognizer
///   and using it means your code is no longer drop-in compatible
///   with the Speech framework.
public struct SpeechRecognitionCapabilities: Sendable, Hashable {
    /// Options a provider supports for ``SpeechTranscriber``.
    public struct Transcription: Sendable, Hashable {
        /// Supported text options.
        public var transcriptionOptions: Set<SpeechTranscriber.TranscriptionOption>
        /// Supported result delivery options.
        public var reportingOptions: Set<SpeechTranscriber.ReportingOption>
        /// Supported result attributes.
        public var attributeOptions: Set<SpeechTranscriber.ResultAttributeOption>

        /// Creates a transcription capability description.
        ///
        /// Version 0.4.0 changes the default `attributeOptions` to an empty set,
        /// so a provider that reports word times should pass `[.audioTimeRange]`.
        /// - Parameters:
        ///   - transcriptionOptions: Supported text options.
        ///   - reportingOptions: Supported result delivery options.
        ///   - attributeOptions: Supported result attributes.
        public init(
            transcriptionOptions: Set<SpeechTranscriber.TranscriptionOption> = [],
            reportingOptions: Set<SpeechTranscriber.ReportingOption> = [],
            attributeOptions: Set<SpeechTranscriber.ResultAttributeOption> = [.audioTimeRange]
        ) {
            self.transcriptionOptions = transcriptionOptions
            self.reportingOptions = reportingOptions
            self.attributeOptions = attributeOptions
        }

        /// Every option Apple's transcriber defines.
        public static var all: Self {
            .init(
                transcriptionOptions: Set(SpeechTranscriber.TranscriptionOption.allCases),
                reportingOptions: Set(SpeechTranscriber.ReportingOption.allCases),
                attributeOptions: Set(SpeechTranscriber.ResultAttributeOption.allCases)
            )
        }
    }

    /// Options a provider supports for ``DictationTranscriber``.
    public struct Dictation: Sendable, Hashable {
        /// Whether content hints are supported.
        public var contentHints: Bool
        /// Supported text options.
        public var transcriptionOptions: Set<DictationTranscriber.TranscriptionOption>
        /// Supported result delivery options.
        public var reportingOptions: Set<DictationTranscriber.ReportingOption>
        /// Supported result attributes.
        public var attributeOptions: Set<DictationTranscriber.ResultAttributeOption>

        /// Creates a dictation capability description.
        ///
        /// Version 0.4.0 changes the default `attributeOptions` to an empty set,
        /// so a provider that reports word times should pass `[.audioTimeRange]`.
        /// - Parameters:
        ///   - contentHints: Whether content hints are supported.
        ///   - transcriptionOptions: Supported text options.
        ///   - reportingOptions: Supported result delivery options.
        ///   - attributeOptions: Supported result attributes.
        public init(
            contentHints: Bool = false,
            transcriptionOptions: Set<DictationTranscriber.TranscriptionOption> = [],
            reportingOptions: Set<DictationTranscriber.ReportingOption> = [],
            attributeOptions: Set<DictationTranscriber.ResultAttributeOption> = [.audioTimeRange]
        ) {
            self.contentHints = contentHints
            self.transcriptionOptions = transcriptionOptions
            self.reportingOptions = reportingOptions
            self.attributeOptions = attributeOptions
        }

        /// Every option Apple's dictation transcriber defines.
        public static var all: Self {
            .init(
                contentHints: true,
                transcriptionOptions: Set(DictationTranscriber.TranscriptionOption.allCases),
                reportingOptions: Set(DictationTranscriber.ReportingOption.allCases),
                attributeOptions: Set(DictationTranscriber.ResultAttributeOption.allCases)
            )
        }
    }

    /// ``SpeechTranscriber`` support, or `nil` if the provider cannot serve it.
    public var transcription: Transcription?
    /// ``DictationTranscriber`` support, or `nil` if the provider cannot serve it.
    public var dictation: Dictation?
    /// Whether the provider produces results while input continues,
    /// with latency suitable for live audio.
    public var liveInput: Bool
    /// Whether the caller can constrain the recognition language.
    public var languageControl: Bool

    /// Creates a provider capability description.
    ///
    /// Version 0.4.0 removes word times from the default `transcription`,
    /// so a provider that reports them should pass `.init(attributeOptions: [.audioTimeRange])`.
    /// - Parameters:
    ///   - transcription: ``SpeechTranscriber`` support, or `nil`.
    ///   - dictation: ``DictationTranscriber`` support, or `nil`.
    ///   - liveInput: Whether the provider supports live input.
    ///   - languageControl: Whether the provider can constrain the language.
    public init(
        transcription: Transcription? = Transcription(),
        dictation: Dictation? = nil,
        liveInput: Bool = false,
        languageControl: Bool = false
    ) {
        self.transcription = transcription
        self.dictation = dictation
        self.liveInput = liveInput
        self.languageControl = languageControl
    }
}

/// The requested ``SpeechTranscriber`` options.
///
/// - Note: This API is exclusive to AnySpeechRecognizer
///   and using it means your code is no longer drop-in compatible
///   with the Speech framework.
public struct SpeechRecognitionConfiguration: Sendable, Hashable {
    /// Options that affect text.
    public let transcriptionOptions: Set<SpeechTranscriber.TranscriptionOption>
    /// Options that affect result delivery.
    public let reportingOptions: Set<SpeechTranscriber.ReportingOption>
    /// Attributes requested in each result's text.
    public let attributeOptions: Set<SpeechTranscriber.ResultAttributeOption>

    /// Creates a request without performing validation or inference.
    /// - Parameters:
    ///   - transcriptionOptions: The requested text behavior.
    ///   - reportingOptions: The requested result delivery behavior.
    ///   - attributeOptions: The requested result attributes.
    public init(
        transcriptionOptions: Set<SpeechTranscriber.TranscriptionOption> = [],
        reportingOptions: Set<SpeechTranscriber.ReportingOption> = [],
        attributeOptions: Set<SpeechTranscriber.ResultAttributeOption> = []
    ) {
        self.transcriptionOptions = transcriptionOptions
        self.reportingOptions = reportingOptions
        self.attributeOptions = attributeOptions
    }
}

/// The requested ``DictationTranscriber`` options.
///
/// - Note: This API is exclusive to AnySpeechRecognizer
///   and using it means your code is no longer drop-in compatible
///   with the Speech framework.
public struct DictationRecognitionConfiguration: Sendable, Hashable {
    /// Hints about the expected speech.
    public let contentHints: Set<DictationTranscriber.ContentHint>
    /// Options that affect text.
    public let transcriptionOptions: Set<DictationTranscriber.TranscriptionOption>
    /// Options that affect result delivery.
    public let reportingOptions: Set<DictationTranscriber.ReportingOption>
    /// Attributes requested in each result's text.
    public let attributeOptions: Set<DictationTranscriber.ResultAttributeOption>

    /// Creates a request without performing validation or inference.
    /// - Parameters:
    ///   - contentHints: Hints about the expected speech.
    ///   - transcriptionOptions: The requested text behavior.
    ///   - reportingOptions: The requested result delivery behavior.
    ///   - attributeOptions: The requested result attributes.
    public init(
        contentHints: Set<DictationTranscriber.ContentHint> = [],
        transcriptionOptions: Set<DictationTranscriber.TranscriptionOption> = [],
        reportingOptions: Set<DictationTranscriber.ReportingOption> = [],
        attributeOptions: Set<DictationTranscriber.ResultAttributeOption> = []
    ) {
        self.contentHints = contentHints
        self.transcriptionOptions = transcriptionOptions
        self.reportingOptions = reportingOptions
        self.attributeOptions = attributeOptions
    }
}

/// A recognition result that an executor publishes for a transcription or dictation module.
///
/// - Note: This API is exclusive to AnySpeechRecognizer
///   and using it means your code is no longer drop-in compatible
///   with the Speech framework.
public struct SpeechRecognitionResult: SpeechModuleResult, Sendable, Hashable {
    /// The most likely text, with the backend's spacing and attributes.
    public let text: AttributedString
    /// Alternative interpretations, in backend order.
    public let alternatives: [AttributedString]
    /// The range in the source recording.
    public let range: CMTimeRange
    /// The exclusive boundary before which no result can change.
    /// A result is volatile when this time is before the end of its range.
    public let resultsFinalizationTime: CMTime

    /// Creates a result without rewriting text or manufacturing timing.
    /// - Parameters:
    ///   - text: The attributed phrase snapshot.
    ///   - alternatives: The backend's alternative interpretations.
    ///   - range: The source audio range.
    ///   - resultsFinalizationTime: The finalized audio boundary after this result.
    public init(
        text: AttributedString,
        alternatives: [AttributedString] = [],
        range: CMTimeRange,
        resultsFinalizationTime: CMTime
    ) {
        self.text = text
        self.alternatives = alternatives
        self.range = range
        self.resultsFinalizationTime = resultsFinalizationTime
    }
}

/// An audio buffer with its start time in the source recording.
/// The buffer must not be mutated after it is wrapped.
///
/// - Note: This API is exclusive to AnySpeechRecognizer
///   and using it means your code is no longer drop-in compatible
///   with the Speech framework.
public struct TimedAudioBuffer: @unchecked Sendable {
    /// The audio samples.
    public let buffer: AVAudioPCMBuffer
    /// The source time of the first frame.
    public let startTime: CMTime

    /// Wraps a buffer and its source start time.
    /// - Parameters:
    ///   - buffer: The audio samples. Do not mutate the buffer afterward.
    ///   - startTime: The source time of the first frame.
    public init(buffer: AVAudioPCMBuffer, startTime: CMTime) {
        self.buffer = buffer
        self.startTime = startTime
    }

    /// The source time after the last frame.
    public var endTime: CMTime {
        startTime
            + CMTime(
                value: CMTimeValue(buffer.frameLength),
                timescale: CMTimeScale(buffer.format.sampleRate)
            )
    }
}

/// The input sequence for one executor, in the executor's prepared format.
///
/// - Note: This API is exclusive to AnySpeechRecognizer
///   and using it means your code is no longer drop-in compatible
///   with the Speech framework.
public struct SpeechAnalysisInput: AsyncSequence, Sendable {
    public typealias Element = TimedAudioBuffer
    public typealias Failure = any Error

    private enum Source: Sendable {
        /// The analyzer's input queue, which tracks consumption and cancellation.
        case branch(AudioBranch)
        /// A caller's sequence, for tests of an executor.
        case buffers(any TimedAudioBufferSource)
    }

    private let source: Source

    init(branch: AudioBranch) {
        source = .branch(branch)
    }

    /// The analyzer's input queue, for tests.
    var branch: AudioBranch? {
        if case .branch(let branch) = source { branch } else { nil }
    }

    public func makeAsyncIterator() -> AsyncIterator {
        switch source {
        case .branch(let branch): AsyncIterator(base: .branch(branch))
        case .buffers(let buffers): AsyncIterator(base: .buffers(buffers.makeIterator()))
        }
    }

    /// Pulls buffers; pulling from the analyzer's input marks them consumed.
    public struct AsyncIterator: AsyncIteratorProtocol {
        fileprivate enum Base {
            case branch(AudioBranch)
            case buffers(any TimedAudioBufferIterator)
        }

        fileprivate var base: Base

        public mutating func next() async throws -> TimedAudioBuffer? {
            switch base {
            case .branch(let branch):
                return try await branch.next()
            case .buffers(var iterator):
                defer { base = .buffers(iterator) }
                return try await iterator.next()
            }
        }
    }
}

extension SpeechAnalysisInput {
    /// Creates an input from a sequence of buffers, for tests of an executor.
    ///
    /// The input passes buffers to the executor as the sequence produces them.
    /// Unlike the analyzer's input, it does not track which buffers the executor consumed,
    /// so a unit test with this input does not prove that the analyzer accepts the executor's results.
    /// - Parameter buffers: Buffers in the executor's prepared format, with source start times.
    public init<Buffers: AsyncSequence & Sendable>(_ buffers: Buffers)
    where Buffers.Element == TimedAudioBuffer {
        source = .buffers(TimedAudioBuffers(base: buffers))
    }
}

/// A caller's buffer sequence with its type erased.
private protocol TimedAudioBufferSource: Sendable {
    func makeIterator() -> any TimedAudioBufferIterator
}

/// An iterator over a caller's buffer sequence with its type erased.
private protocol TimedAudioBufferIterator {
    mutating func next() async throws -> TimedAudioBuffer?
}

private struct TimedAudioBuffers<Base: AsyncSequence & Sendable>: TimedAudioBufferSource
where Base.Element == TimedAudioBuffer {
    let base: Base

    func makeIterator() -> any TimedAudioBufferIterator {
        Iterator(base: base.makeAsyncIterator())
    }

    struct Iterator: TimedAudioBufferIterator {
        var base: Base.AsyncIterator

        mutating func next() async throws -> TimedAudioBuffer? {
            try await base.next()
        }
    }
}

/// A sink for recognition results.
///
/// The analyzer's sink is bounded, and validates results before publishing them to one module.
///
/// - Note: This API is exclusive to AnySpeechRecognizer
///   and using it means your code is no longer drop-in compatible
///   with the Speech framework.
public struct SpeechRecognitionResultSink: Sendable {
    let publish: @Sendable (SpeechRecognitionResult) async throws -> Void
    let volatile: @Sendable (CMTimeRange?) -> Void

    /// Publishes a result and waits until the sink accepts it.
    /// - Parameter result: A final or volatile result in source time.
    /// - Throws: From the analyzer's sink, a validation error,
    ///   ``SpeechRecognitionError/bufferOverflow``, or `CancellationError`.
    ///   From a sink that a caller creates, the error that its closure throws.
    public func emit(_ result: SpeechRecognitionResult) async throws {
        try await publish(result)
    }

    /// Reports the audio range whose results can still change, or `nil` when none can.
    /// - Parameter range: The volatile source range.
    public func setVolatileRange(_ range: CMTimeRange?) { volatile(range) }
}

extension SpeechRecognitionResultSink {
    /// Creates a sink that passes results to closures, for tests of an executor.
    ///
    /// This sink does not validate results; the analyzer's sink does.
    /// It skips the analyzer's checks of timing, finalization, and consumption,
    /// so a unit test with this sink does not prove that the analyzer accepts the results.
    /// - Parameters:
    ///   - emit: Receives each result that the executor emits.
    ///   - setVolatileRange: Receives each volatile range that the executor reports.
    public init(
        emit: @escaping @Sendable (SpeechRecognitionResult) async throws -> Void,
        setVolatileRange: @escaping @Sendable (CMTimeRange?) -> Void = { _ in }
    ) {
        self.init(publish: emit, volatile: setVolatileRange)
    }
}

/// Runtime metadata for diagnosis and evaluations.
///
/// Use this type for logs and evaluation records.
/// The text of every property can change in any release,
/// so code must not parse it.
///
/// - Note: This API is exclusive to AnySpeechRecognizer
///   and using it means your code is no longer drop-in compatible
///   with the Speech framework.
public struct SpeechRecognitionDiagnostics: Codable, Sendable, Hashable {
    /// The provider name.
    public var provider: String
    /// The model identifier.
    public var modelID: String
    /// The upstream runtime version, if known.
    public var runtimeVersion: String?
    /// The model repository, if applicable.
    public var modelRepository: String?
    /// An immutable revision or local content digest, if available.
    public var modelRevision: String?
    /// The compute configuration.
    public var computeConfiguration: String
    /// The requested locale; automatic language selection has none.
    public var requestedLocale: String?
    /// The effective locale; automatic selection leaves this unset.
    public var effectiveLocale: String?
    /// The OS version and build string.
    public var operatingSystem: String
    /// Options and input modes the provider supports.
    public var supportedOptions: [String]

    /// Creates diagnostic metadata without loading resources.
    /// - Parameters:
    ///   - provider: The runtime name.
    ///   - modelID: The selected model identifier.
    ///   - runtimeVersion: The inference library version, if known.
    ///   - modelRepository: The upstream model repository, if applicable.
    ///   - modelRevision: An immutable revision or local content digest.
    ///   - computeConfiguration: The configured compute units and relevant options.
    ///   - requestedLocale: The caller's requested recognition locale.
    ///   - effectiveLocale: The resolved recognition locale, if the backend reports one.
    ///   - capabilities: The capabilities to list as supported options.
    public init(
        provider: String,
        modelID: String,
        runtimeVersion: String? = nil,
        modelRepository: String? = nil,
        modelRevision: String? = nil,
        computeConfiguration: String,
        requestedLocale: String? = nil,
        effectiveLocale: String? = nil,
        capabilities: SpeechRecognitionCapabilities? = nil
    ) {
        self.provider = provider
        self.modelID = modelID
        self.runtimeVersion = runtimeVersion
        self.modelRepository = modelRepository
        self.modelRevision = modelRevision
        self.computeConfiguration = computeConfiguration
        self.requestedLocale = requestedLocale
        self.effectiveLocale = effectiveLocale
        self.operatingSystem = ProcessInfo.processInfo.operatingSystemVersionString
        self.supportedOptions = capabilities.map(Self.describe) ?? []
    }

    private static func describe(_ capabilities: SpeechRecognitionCapabilities) -> [String] {
        var options: [String] = []
        if capabilities.liveInput { options.append("liveInput") }
        if capabilities.languageControl { options.append("languageControl") }
        if let transcription = capabilities.transcription {
            options.append("SpeechTranscriber")
            options += transcription.transcriptionOptions.map { "\($0)" }
            options += transcription.reportingOptions.map { "\($0)" }
            options += transcription.attributeOptions.map { "\($0)" }
        }
        if let dictation = capabilities.dictation {
            options.append("DictationTranscriber")
            if dictation.contentHints { options.append("contentHints") }
            options += dictation.transcriptionOptions.map { "dictation.\($0)" }
            options += dictation.reportingOptions.map { "dictation.\($0)" }
            options += dictation.attributeOptions.map { "dictation.\($0)" }
        }
        return Array(Set(options)).sorted()
    }
}

extension SpeechRecognitionModel {
    public func compatibleAudioFormats(for request: SpeechRecognitionRequest) async
        -> [AVAudioFormat]
    {
        [AudioFormats.monoFloat16k]
    }
    public func availability(for request: SpeechRecognitionRequest) async
        -> SpeechRecognitionAvailability
    {
        .available
    }
    public func assetStatus(for request: SpeechRecognitionRequest) async
        -> AssetInventory.Status
    {
        AssetInventory.Status(await availability(for: request))
    }
    public func assetInstallationRequest(supporting requests: [SpeechRecognitionRequest])
        async throws -> AssetInstallationRequest?
    {
        nil
    }
    public func diagnostics() async -> SpeechRecognitionDiagnostics {
        .init(
            provider: String(describing: Self.self),
            modelID: modelID,
            computeConfiguration: "provider-defined",
            capabilities: capabilities
        )
    }
}

enum AudioFormats {
    /// 16 kHz mono Float32, the default executor format.
    static let monoFloat16k = AVAudioFormat(
        commonFormat: .pcmFormatFloat32,
        sampleRate: 16_000,
        channels: 1,
        interleaved: false
    )!
}
