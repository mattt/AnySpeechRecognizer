import AVFoundation
import CoreMedia
import Foundation
import Speech

/// A speech recognition model that sends audio to Google's Gemini API,
/// `POST {baseURL}/{apiVersion}/interactions`, for `gemini-transcribe-1`.
///
/// This model sends the audio that the analyzer reads to Google.
/// On the free tier of the Gemini API, Google uses the content to improve its products,
/// except in the European Economic Area, Switzerland, and the United Kingdom,
/// where the data terms of the paid tier apply.
/// An app that you make available to users there must use the paid tier.
/// Read Google's [terms](https://ai.google.dev/gemini-api/terms)
/// and [prices](https://ai.google.dev/gemini-api/docs/pricing) before you send audio.
/// Google stores interactions by default, so each request sets `store` to `false`.
///
/// ```swift
/// let transcriber = SpeechTranscriber(
///     model: GeminiSpeechModel(
///         apiKey: ProcessInfo.processInfo.environment["GEMINI_API_KEY"] ?? "",
///         model: "gemini-transcribe-1"
///     ),
///     attributeOptions: [.audioTimeRange]
/// )
/// ```
///
/// The model sends audio as ``OpenAISpeechModel`` does.
/// It cuts input at quiet points into segments of up to
/// ``Options-swift.struct/maximumSegmentDuration``, 60 seconds by default,
/// and sends each segment as a 16 kHz mono 16-bit WAV file, inline in its own request,
/// one request at a time, in source order.
/// Each segment that has text gives one final result with the segment's source range.
/// Results arrive when a segment is complete: at a gap in the input, at finalization,
/// or at a cut, which waits until 4 seconds of audio follow the longest segment.
/// A segment shorter than 0.1 seconds is not sent.
///
/// Requests ask for a `verbatim` transcript.
/// The attribute option `audioTimeRange` also asks for word times,
/// and puts each word's time on the run of the result's text that Google names,
/// or on the matching run when Google names none.
/// A word that does not match the text keeps its text without a time.
/// The model does not support volatile or fast results, confidence, alternatives,
/// or dictation; requests for them fail before the model processes audio.
/// It does not ask for speaker labels; use ``SpeakerDiarizer`` for speakers.
///
/// The analysis context's contextual strings become the request's `custom_vocabulary`,
/// which takes up to ``maximumContextualStrings`` terms.
/// With more, preparation fails before the model processes audio,
/// and ``SpeechAnalyzer-15uy6/setContext(_:)`` throws
/// and later requests keep the strings that they had.
/// The analyzer still keeps the context that failed for modules that it prepares later,
/// so set a valid context before you change its modules.
///
/// The model has no assets, and checks of its availability make no network request.
/// A server that cannot be reached, or that answers with an error status,
/// fails the session when analysis sends audio,
/// with the `URLError` of a request that failed on the way,
/// or a ``GeminiSpeechModelError`` with the server's status and message.
/// A redirect to another origin also fails the session, and that origin gets no audio.
/// The model does not retry a request, and sends none after a request fails.
///
/// - Note: This API is exclusive to AnySpeechRecognizer
///   and using it means your code is no longer drop-in compatible
///   with the Speech framework.
public struct GeminiSpeechModel: SpeechRecognitionModel, HostedSpeechModel {
    /// The default base URL for the Gemini API.
    public static let defaultBaseURL = URL(string: "https://generativelanguage.googleapis.com")!

    /// The default version of the Gemini API.
    public static let defaultAPIVersion = "v1beta"

    /// The most contextual strings that a request can send: 1,000.
    public static let maximumContextualStrings = 1_000

    /// Request options for the Gemini API.
    public struct Options: Sendable, Hashable {
        /// The longest segment that the model sends by default: 60 seconds.
        public static let defaultMaximumSegmentDuration = Duration.seconds(60)
        /// The values of ``maximumSegmentDuration`` that the model accepts: 10 to 1,800 seconds.
        /// The request for an 1,800-second segment is about 77 MB.
        /// Google's page about file input allows 100 MB of inline data,
        /// but its audio guide allows 20 MB, or about 460 seconds.
        /// The model has not been run against Google's server, so try a long segment before you rely on it.
        public static let supportedSegmentDurations = Duration.seconds(10) ... .seconds(1_800)

        /// The longest segment of audio that one request sends.
        ///
        /// The model cuts longer audio at the quietest 100 ms of the last 5 seconds
        /// before this length.
        /// Longer segments need fewer requests, which Google limits per minute and per day,
        /// but the server takes longer to answer each one.
        /// A value outside ``supportedSegmentDurations`` fails analysis
        /// before the model processes audio.
        public var maximumSegmentDuration: Duration

        /// How long a request waits while the server sends no data,
        /// or `nil`, the default, to wait five times ``maximumSegmentDuration``,
        /// at least 60 seconds,
        /// or the `timeoutIntervalForRequest` of the model's session when that is longer.
        /// A shorter `timeoutIntervalForRequest` does not apply;
        /// set this property to wait less.
        /// The session's `timeoutIntervalForResource`, 7 days by default,
        /// still limits the time of the whole request.
        ///
        /// A server sends nothing until it has transcribed a segment.
        /// A request that waits longer fails the session with `URLError.timedOut`.
        /// A value that is not 1 second to 24 hours fails analysis
        /// before the model processes audio.
        public var requestTimeout: Duration?

        /// Creates request options.
        ///
        /// - Parameters:
        ///   - maximumSegmentDuration: The longest segment of audio that one request sends.
        ///   - requestTimeout: How long a request waits while the server sends no data,
        ///     or `nil` for a time that depends on the longest segment.
        public init(
            maximumSegmentDuration: Duration = defaultMaximumSegmentDuration,
            requestTimeout: Duration? = nil
        ) {
            self.maximumSegmentDuration = maximumSegmentDuration
            self.requestTimeout = requestTimeout
        }
    }

    /// The base URL for the API endpoint.
    public let baseURL: URL

    /// The closure that provides the API key for each request.
    private let tokenProvider: @Sendable () -> String

    /// The version of the API to use, such as `v1beta`.
    public let apiVersion: String

    /// The model identifier to send, such as `gemini-transcribe-1`.
    public let model: String

    /// The expected language of the audio, which the server takes as a hint,
    /// or `nil` to let the server detect it.
    public let language: Locale.Language?

    /// The request options.
    public let options: Options

    /// The session that sends requests.
    let session: URLSession

    public var modelID: String { model }

    public let capabilities = SpeechRecognitionCapabilities(
        transcription: .init(reportingOptions: [], attributeOptions: [.audioTimeRange]),
        liveInput: false,
        // Google calls the language that a request names a hint.
        languageControl: false,
        contextualStrings: true
    )

    /// Creates a model without sending a request.
    ///
    /// - Parameters:
    ///   - baseURL: The base URL for the API endpoint. Defaults to Google's API.
    ///     Do not put credentials in it, because a `URLError` names the URL of the request.
    ///   - tokenProvider: The API key, or an expression that returns it, which the model evaluates
    ///     for each request and sends in the `x-goog-api-key` header.
    ///     An empty key sends no header, and Google rejects the request.
    ///     Whitespace around the key is removed.
    ///   - apiVersion: The version of the API to use.
    ///   - model: The model identifier, such as `"gemini-transcribe-1"`.
    ///   - language: The expected language, such as `Locale.Language(identifier: "de-DE")`,
    ///     or `nil` to let the server detect it, also when the language changes.
    ///     Google takes it as a hint, and can answer in another language.
    ///     The model sends its BCP-47 code. Google lists Mandarin Chinese as `cmn-Hans-CN`.
    ///   - options: The request options.
    ///   - session: The URL session that sends requests.
    public init(
        baseURL: URL = defaultBaseURL,
        apiKey tokenProvider: @escaping @autoclosure @Sendable () -> String,
        apiVersion: String = defaultAPIVersion,
        model: String,
        language: Locale.Language? = nil,
        options: Options = .init(),
        session: URLSession = .shared
    ) {
        var baseURL = baseURL
        if !baseURL.path.hasSuffix("/") {
            baseURL = baseURL.appendingPathComponent("")
        }
        self.baseURL = baseURL
        self.tokenProvider = tokenProvider
        self.apiVersion = apiVersion
        self.model = model
        self.language = language
        self.options = options
        self.session = session
    }

    /// The BCP-47 code to send, such as `en-US`, or `nil` to let the server detect the language.
    ///
    /// `Locale.Language` reports a likely script when its identifier named none,
    /// so the code has a script only when the language differs from the one without it.
    var languageCode: String? {
        guard let language, let code = language.languageCode?.identifier else { return nil }
        let region = language.region.map { "-\($0.identifier)" } ?? ""
        guard let script = language.script?.identifier,
            language != Locale.Language(identifier: code + region)
        else { return code + region }
        return "\(code)-\(script)\(region)"
    }

    /// Why the options cannot be used, or `nil` when they can.
    private var optionsProblem: String? {
        let duration = options.maximumSegmentDuration
        guard Options.supportedSegmentDurations.contains(duration) else {
            return "The longest segment must be 10 to 1,800 seconds, not \(duration)."
        }
        return HostedRequestTimeout.problem(with: options.requestTimeout)
    }

    /// The longest segment, in samples at 16 kHz,
    /// or the default's when the options cannot be used, which preparation reports.
    var maximumSegmentSamples: Int {
        AudioSegmenter.samples(
            in: optionsProblem == nil
                ? options.maximumSegmentDuration : Options.defaultMaximumSegmentDuration
        )
    }

    /// The client that sends this model's requests.
    var client: GeminiTranscriptionClient {
        GeminiTranscriptionClient(
            url: baseURL.appendingPathComponent(apiVersion).appendingPathComponent("interactions"),
            apiKey: tokenProvider,
            session: session,
            model: model,
            language: languageCode,
            timeout: HostedRequestTimeout.seconds(
                options.requestTimeout,
                maximumSegmentSamples: maximumSegmentSamples,
                session: session
            )
        )
    }

    func validateOptions() throws {
        if let optionsProblem {
            throw SpeechRecognitionError.unsupportedConfiguration(optionsProblem)
        }
    }

    func validate(contextualStrings: [String]) throws {
        guard contextualStrings.count <= Self.maximumContextualStrings else {
            throw SpeechRecognitionError.unsupportedConfiguration(
                "GeminiSpeechModel supports up to \(Self.maximumContextualStrings) contextual strings, "
                    + "not \(contextualStrings.count)."
            )
        }
    }

    public func makeExecutor() -> any SpeechRecognitionExecutor {
        HostedTranscriptionExecutor(model: self)
    }

    /// Reports that analysis can start, without a network request.
    /// The model has no assets, and it does not check whether the server can be reached.
    public func availability(for request: SpeechRecognitionRequest) async
        -> SpeechRecognitionAvailability
    {
        .available
    }

    /// Reports ``AssetInventory-enum/Status/installed`` for a request that the model supports,
    /// because the model has no assets, and ``AssetInventory-enum/Status/unsupported`` otherwise.
    public func assetStatus(for request: SpeechRecognitionRequest) async -> AssetInventory.Status {
        (try? request.validate(for: capabilities)) == nil ? .unsupported : .installed
    }

    /// Reports the server, the model, the language hint, and the segment length,
    /// without the API key.
    /// The effective locale is `nil`, because Google can answer in another language.
    public func diagnostics() async -> SpeechRecognitionDiagnostics {
        var settings = [
            "segments of up to \(options.maximumSegmentDuration)",
            "one request at a time",
            languageCode.map { "language hint \($0)" } ?? "language detected by the server",
        ]
        if let optionsProblem { settings.append("unusable options: \(optionsProblem)") }
        return .init(
            provider: "AnySpeechRecognizer Gemini API",
            modelID: modelID,
            runtimeVersion: "POST \(apiVersion)/interactions",
            modelRepository: baseURL.withoutCredentials,
            computeConfiguration: settings.joined(separator: "; "),
            requestedLocale: language?.minimalIdentifier,
            capabilities: capabilities
        )
    }
}

/// Why a request to the Gemini API failed:
/// the server answered with an error status, its answer was not an HTTP response,
/// a successful answer could not be read, or the server did not complete the transcription.
///
/// A request that fails on the way, such as one that the network drops,
/// throws the session's `URLError` instead, which names the URL of the request.
/// A cancelled request throws `CancellationError`.
///
/// The error never contains the API key.
/// A key that the server repeats in its answer is replaced with `[redacted]`,
/// and a header or body that the model cannot check for the key is left out.
///
/// - Note: This API is exclusive to AnySpeechRecognizer
///   and using it means your code is no longer drop-in compatible
///   with the Speech framework.
public struct GeminiSpeechModelError: Error, Sendable, CustomStringConvertible, LocalizedError {
    /// What went wrong. More kinds can be added, so a `switch` over them needs a `default`.
    public struct Kind: Hashable, Sendable, CustomStringConvertible {
        public let description: String

        private init(_ description: String) {
            self.description = description
        }

        /// The server answered with an error status: the error has its status and message.
        public static let httpError = Kind("HTTP error")
        /// The answer was not an HTTP response.
        public static let invalidResponse = Kind("Invalid response")
        /// A successful answer could not be read as a transcription.
        public static let decodingError = Kind("Decoding error")
        /// The server answered with an interaction whose status is not `completed`,
        /// such as `failed` or `incomplete`, so its transcript can be missing or cut short,
        /// or with a completed one that has no text but lists an error or reports output tokens.
        public static let incompleteInteraction = Kind("Incomplete interaction")
    }

    /// What went wrong.
    public let kind: Kind

    /// The HTTP status code, when the server answered.
    public let statusCode: Int?

    /// The response's header fields, when the server answered.
    public let headerFields: [String: String]

    /// The server's error message, or the start of a body that is not JSON.
    /// For a response that was larger than 4 MiB, the message says so.
    public let message: String?

    /// The server's error code, such as `rate_limit_exceeded`, if it sent one.
    public let code: String?

    /// The response's body, with the API key replaced, or `nil` when it was not read.
    /// A body larger than 4 MiB is not read to its end and is `nil`,
    /// and so is a body that is larger than 4 MiB after the API key is replaced.
    /// With an API key, a body that keeps the key in an encoded form,
    /// that is not UTF-8, or that starts as JSON but does not parse, is `nil`.
    public let body: Data?

    /// The error that caused this one, such as a decoding error's.
    public let underlyingError: (any Error)?

    init(
        kind: Kind,
        statusCode: Int? = nil,
        headerFields: [String: String] = [:],
        message: String? = nil,
        code: String? = nil,
        body: Data? = nil,
        underlyingError: (any Error)? = nil
    ) {
        self.kind = kind
        self.statusCode = statusCode
        self.headerFields = headerFields
        self.message = message
        self.code = code
        self.body = body
        self.underlyingError = underlyingError
    }

    init(_ failure: HostedRequestFailure) {
        let kind: Kind =
            switch failure.kind {
            case .httpError: .httpError
            case .invalidResponse: .invalidResponse
            case .decodingError: .decodingError
            }
        self.init(
            kind: kind,
            statusCode: failure.statusCode,
            headerFields: failure.headerFields,
            message: failure.message,
            code: failure.code,
            body: failure.body,
            underlyingError: failure.underlyingError
        )
    }

    public var description: String {
        var description = kind.description
        if let statusCode { description += " (status \(statusCode))" }
        if let message, !message.isEmpty { description += ": \(message)" }
        if let code, !code.isEmpty { description += " [\(code)]" }
        if let underlyingError { description += ": \(underlyingError.localizedDescription)" }
        return description
    }

    public var errorDescription: String? { description }
}
