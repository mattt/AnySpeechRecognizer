import AVFoundation
import CoreMedia
import Foundation
import Speech

/// A speech recognition model that sends audio to a server
/// with OpenAI's transcription API, `POST {baseURL}/audio/transcriptions`.
///
/// Use this model with OpenAI or with another server that implements the same API,
/// such as OpenRouter, Groq, or a local server.
/// This model sends the audio that the analyzer reads to the server at ``baseURL``.
/// The server's terms decide what the requests cost and how it handles the audio.
///
/// ```swift
/// let transcriber = SpeechTranscriber(
///     model: OpenAISpeechModel(
///         apiKey: ProcessInfo.processInfo.environment["OPENAI_API_KEY"],
///         model: "gpt-transcribe"
///     ),
///     attributeOptions: []
/// )
/// ```
///
/// The model cuts input at quiet points into segments of up to
/// ``Options-swift.struct/maximumSegmentDuration``, 60 seconds by default,
/// and sends each segment as a 16 kHz mono 16-bit WAV file in its own request.
/// Each request gives one final result with the segment's source range.
/// Results arrive when a segment is complete: at a gap in the input, at finalization,
/// or at a cut, which waits until 4 seconds of audio follow the longest segment.
/// So, with the default segment length, live input is cut when more than 64 seconds wait;
/// each request also takes time, and a slow request delays the requests after it.
/// A segment shorter than 0.1 seconds is not sent, and a segment without text gives no result.
/// The model sends one request at a time, in source order.
/// ``SpeechRecognitionExecutor/finalize(through:)`` waits until the results of every segment
/// through the time are published, including a segment whose request is in flight.
/// A cancelled finalization stops waiting, but the request continues,
/// so that each segment is sent once.
///
/// The model trims the whitespace around each segment's text and separates
/// the results of adjacent segments with one space.
/// It adds no space when either character at the boundary is in a script
/// that writes words without spaces (Chinese, Japanese, Thai, Lao, Khmer, Myanmar, or Tibetan),
/// or is Chinese or Japanese punctuation, including full-width sentence punctuation,
/// quotation marks, and brackets: `你好！` and `Hello` give `你好！Hello`.
/// Full-width Latin letters, digits, and symbols are spaced: `Ａ`, `＋`, and `Ｂ` give `Ａ ＋ Ｂ`.
///
/// The attribute option `audioTimeRange` asks the server for `verbose_json`
/// with word times, and puts each word's time on the matching run of the result's text.
/// Not every model supports that format. Of OpenAI's models, only `whisper-1` does;
/// OpenAI shuts it down on February 26, 2027, and has no replacement with word times.
/// For a model identifier whose last path component starts with
/// `gpt-transcribe`, `gpt-4o-transcribe`, or `gpt-4o-mini-transcribe`,
/// such as `openai/gpt-transcribe`,
/// ``capabilities`` excludes `audioTimeRange`,
/// so a request for it fails before the model processes audio.
/// The model cannot tell whether another server model supports the format.
/// A word that does not match the text keeps its text without a time.
/// A server that answers without words, or with words that it cannot read,
/// gives results without times, with the segment's range.
/// The model does not support volatile or fast results, confidence, alternatives,
/// or dictation; requests for them fail before the model processes audio.
///
/// The analysis context's contextual strings become the request's `prompt`.
///
/// OpenAI's `gpt-transcribe` takes other fields:
/// the language is in `languages[]`, and each contextual string is a `keywords[]` field.
/// Every identifier that starts with `gpt-transcribe` and has no path gets these fields,
/// on every server, also one that you pass as ``baseURL``.
/// OpenAI rejects a keyword with `<`, `>`, or a line break,
/// so the model sends a space in place of these characters.
/// An identifier with a path, such as `openai/gpt-transcribe`, belongs to a router
/// such as OpenRouter, whose API takes `language` and `prompt`, so it gets those.
///
/// The model has no assets, and checks of its availability make no network request.
/// A server that cannot be reached, or that answers with an error status,
/// fails the session when analysis sends audio,
/// with the `URLError` of a request that failed on the way,
/// or an ``OpenAISpeechModelError`` with the server's status and message.
/// After a failed request, the model sends no more requests.
/// A redirect to another origin also fails the session, and that origin gets no audio.
/// The model does not retry a request.
///
/// - Note: This API is exclusive to AnySpeechRecognizer
///   and using it means your code is no longer drop-in compatible
///   with the Speech framework.
public struct OpenAISpeechModel: SpeechRecognitionModel, HostedSpeechModel {
    /// The default base URL for OpenAI's API.
    public static let defaultBaseURL = URL(string: "https://api.openai.com/v1/")!

    /// Request options for OpenAI-compatible transcription APIs.
    public struct Options: Sendable, Hashable {
        /// The longest segment that the model sends by default: 60 seconds.
        public static let defaultMaximumSegmentDuration = Duration.seconds(60)
        /// The values of ``maximumSegmentDuration`` that the model accepts: 10 to 780 seconds.
        /// A 780-second segment's WAV file is just under the 25 MB that OpenAI accepts.
        public static let supportedSegmentDurations = Duration.seconds(10) ... .seconds(780)

        /// The sampling temperature, from 0 through 1, or `nil` for the server's default.
        /// Another value, including one that is not finite, fails analysis
        /// before the model processes audio.
        public var temperature: Double?

        /// The longest segment of audio that one request sends.
        ///
        /// The model cuts longer audio at the quietest 100 ms of the last 5 seconds
        /// before this length.
        /// The default is 60 seconds, because OpenRouter advises splitting recordings
        /// longer than about a minute.
        /// OpenAI accepts files of up to 25 MB, about 780 seconds of the model's WAV files.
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

        /// Additional form fields to send with every request,
        /// for parameters that this type does not model, such as vendor-specific options.
        ///
        /// A name is one or more ASCII letters, digits, and the characters `_`, `-`, `.`,
        /// `[`, and `]`, which the request sends exactly as written.
        /// Another name, or the name of a field that the model sends,
        /// such as `model` or `response_format`,
        /// fails analysis before the model processes audio.
        ///
        /// For `gpt-transcribe` without a path, `prompt` can be an extra field,
        /// which describes the recording,
        /// and `languages[]` or `keywords[]` adds one more value, such as a second language,
        /// which the request sends as written.
        /// `language` cannot, because OpenAI says not to send it with `languages[]`.
        public var extraFields: [String: String]

        /// Creates request options.
        ///
        /// - Parameters:
        ///   - temperature: The sampling temperature, or `nil` for the server's default.
        ///   - maximumSegmentDuration: The longest segment of audio that one request sends.
        ///   - extraFields: Additional form fields to send with every request.
        ///   - requestTimeout: How long a request waits while the server sends no data,
        ///     or `nil` for a time that depends on the longest segment.
        public init(
            temperature: Double? = nil,
            maximumSegmentDuration: Duration = defaultMaximumSegmentDuration,
            extraFields: [String: String] = [:],
            requestTimeout: Duration? = nil
        ) {
            self.temperature = temperature
            self.maximumSegmentDuration = maximumSegmentDuration
            self.extraFields = extraFields
            self.requestTimeout = requestTimeout
        }
    }

    /// The base URL for the API endpoint.
    public let baseURL: URL

    /// The closure that provides the API key for each request.
    private let tokenProvider: @Sendable () -> String?

    /// The model identifier to send, such as `gpt-transcribe`.
    public let model: String

    /// The language of the audio, or `nil` to let the server detect it.
    public let language: Locale.Language?

    /// The request options.
    public let options: Options

    /// The session that sends requests.
    let session: URLSession

    /// What the model's name decides about its requests.
    let family: OpenAIModelFamily

    /// Why the options cannot be used, or `nil` when they can.
    /// The initializer checks them without arithmetic, so that no value traps.
    let optionsProblem: String?

    public var modelID: String { model }

    public let capabilities: SpeechRecognitionCapabilities

    /// Creates a model without sending a request.
    ///
    /// - Parameters:
    ///   - baseURL: The base URL for the API endpoint. Defaults to OpenAI's API.
    ///     Do not put credentials in it, because a `URLError` names the URL of the request.
    ///   - tokenProvider: The API key, or an expression that returns it, which the model evaluates
    ///     for each request. `nil` or an empty key, the default for a local server,
    ///     sends no `Authorization` header. Whitespace around the key is removed.
    ///   - model: The model identifier, such as `"gpt-transcribe"`
    ///     or `"microsoft/mai-transcribe-2.5"`.
    ///   - language: The language of the audio, such as `Locale.Language(identifier: "de")`,
    ///     or `nil` to let the server detect it. The model sends its ISO 639-1 code,
    ///     or the locale's code for a language without one, such as `yue` for Cantonese.
    ///     `gpt-transcribe` accepts `yue` and some other codes of this kind;
    ///     OpenAI's older models reject them.
    ///     For Chinese with a region or a script, `gpt-transcribe` gets
    ///     `zh-cn`, `zh-tw`, or `zh-hk`.
    ///   - options: The request options.
    ///   - session: The URL session that sends requests.
    public init(
        baseURL: URL = defaultBaseURL,
        apiKey tokenProvider: @escaping @autoclosure @Sendable () -> String? = nil,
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
        self.model = model
        self.language = language
        self.options = options
        self.session = session
        let family = OpenAIModelFamily(model: model)
        self.family = family
        capabilities = SpeechRecognitionCapabilities(
            transcription: .init(
                reportingOptions: [],
                attributeOptions: family.canTimeWords ? [.audioTimeRange] : []
            ),
            liveInput: false,
            languageControl: true,
            contextualStrings: true
        )
        optionsProblem = Self.problem(with: options, family: family)
    }

    /// Why options cannot be used, found by comparisons alone, or `nil` when they can.
    static func problem(with options: Options, family: OpenAIModelFamily) -> String? {
        let duration = options.maximumSegmentDuration
        guard Options.supportedSegmentDurations.contains(duration) else {
            return "The longest segment must be 10 to 780 seconds, not \(duration)."
        }
        if let problem = HostedRequestTimeout.problem(with: options.requestTimeout) {
            return problem
        }
        if let temperature = options.temperature,
            !(temperature.isFinite && (0 ... 1).contains(temperature))
        {
            return "The temperature must be from 0 through 1, not \(temperature)."
        }
        let names = options.extraFields.keys
        guard names.allSatisfy(MultipartForm.isValidName) else {
            return "Extra field names must be ASCII letters, digits, and the characters _ - . [ ]."
        }
        if family == .gptTranscribe, names.contains("language") {
            return "Set the model's `language` instead of the extra field `language`."
        }
        let conflicts = family.reservedFieldNames.intersection(names).sorted()
        guard conflicts.isEmpty else {
            return "Extra fields cannot replace the fields that the model sends: "
                + conflicts.joined(separator: ", ") + "."
        }
        return nil
    }

    /// The language code to send, such as `de`, or `nil` to let the server detect the language.
    var languageCode: String? { language.flatMap(family.code) }

    /// The longest segment, in samples at 16 kHz,
    /// or the default's when the options cannot be used, which preparation reports.
    var maximumSegmentSamples: Int {
        let duration =
            optionsProblem == nil
            ? options.maximumSegmentDuration : Options.defaultMaximumSegmentDuration
        return AudioSegmenter.samples(in: duration)
    }

    /// The client that sends this model's requests.
    var client: OpenAITranscriptionClient {
        OpenAITranscriptionClient(
            url: baseURL.appendingPathComponent("audio/transcriptions"),
            apiKey: tokenProvider,
            session: session,
            model: model,
            family: family,
            language: languageCode,
            options: options,
            timeout: HostedRequestTimeout.seconds(
                options.requestTimeout,
                maximumSegmentSamples: maximumSegmentSamples,
                session: session
            )
        )
    }

    /// Throws the problem with the options that the initializer found.
    func validateOptions() throws {
        if let optionsProblem {
            throw SpeechRecognitionError.unsupportedConfiguration(optionsProblem)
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

    /// Reports the server, the model, the language, and the segment length,
    /// without the API key.
    public func diagnostics() async -> SpeechRecognitionDiagnostics {
        var settings = [
            "segments of up to \(options.maximumSegmentDuration)",
            "one request at a time",
            languageCode.map { "language set to \($0)" } ?? "language detected by the server",
        ]
        if let temperature = options.temperature { settings.append("temperature \(temperature)") }
        if let optionsProblem { settings.append("unusable options: \(optionsProblem)") }
        if !options.extraFields.isEmpty {
            settings.append("extra fields " + options.extraFields.keys.sorted().joined(separator: ", "))
        }
        return .init(
            provider: "AnySpeechRecognizer OpenAI-compatible API",
            modelID: modelID,
            runtimeVersion: "POST audio/transcriptions",
            modelRepository: baseURL.withoutCredentials,
            computeConfiguration: settings.joined(separator: "; "),
            requestedLocale: language?.minimalIdentifier,
            effectiveLocale: languageCode,
            capabilities: capabilities
        )
    }
}

/// Why a request to an OpenAI-compatible server failed:
/// the server answered with an error status, its answer was not an HTTP response,
/// or a successful answer could not be read.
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
public struct OpenAISpeechModelError: Error, Sendable, CustomStringConvertible, LocalizedError {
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
    }

    /// What went wrong.
    public let kind: Kind

    /// The HTTP status code, when the server answered.
    public let statusCode: Int?

    /// The response's header fields, when the server answered,
    /// for example to wait as a `Retry-After` header says.
    public let headerFields: [String: String]

    /// The server's error message, such as the `message` of an `error` object,
    /// or the start of a body that is not JSON.
    /// For a response that was larger than 4 MiB, the message says so.
    public let message: String?

    /// The server's error code or type, such as `invalid_api_key`, if it sent one.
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
