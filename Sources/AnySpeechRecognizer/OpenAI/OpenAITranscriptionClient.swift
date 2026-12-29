import Foundation

/// Sends one segment of audio to `POST {baseURL}/audio/transcriptions` and reads the answer.
struct OpenAITranscriptionClient: HostedTranscriptionClient {
    /// The server's answer.
    struct Transcription: Decodable {
        let text: String
        /// The words that the server sent and that could be read, in order,
        /// or `nil` when it sent no array of words.
        let words: [HostedTranscription.Word]?

        /// Reads the text, and the words that can be read:
        /// a word without a `word` string is skipped,
        /// a word whose `start` or `end` is not a number keeps its place without a time,
        /// and a `words` value that is not an array is ignored.
        init(from decoder: any Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            text = try container.decode(String.self, forKey: .text)
            words = (try? container.decode([LenientWord].self, forKey: .words))?
                .compactMap(\.word)
        }

        private enum CodingKeys: String, CodingKey { case text, words }

        private struct LenientWord: Decodable {
            let word: HostedTranscription.Word?

            init(from decoder: any Decoder) throws {
                guard let container = try? decoder.container(keyedBy: CodingKeys.self),
                    let text = try? container.decode(String.self, forKey: .word)
                else {
                    word = nil
                    return
                }
                word = HostedTranscription.Word(
                    word: text,
                    start: try? container.decode(Double.self, forKey: .start),
                    end: try? container.decode(Double.self, forKey: .end)
                )
            }

            private enum CodingKeys: String, CodingKey { case word, start, end }
        }
    }

    /// The names of the fields that the client sends, which extra fields cannot replace.
    static let fieldNames: Set<String> = [
        "file", "model", "language", "prompt", "response_format", "timestamp_granularities[]",
        "temperature",
    ]

    let url: URL
    let apiKey: @Sendable () -> String?
    let session: URLSession
    let model: String
    let language: String?
    let options: OpenAISpeechModel.Options
    /// How long a request waits for data, in seconds.
    let timeout: TimeInterval

    /// Sends 16 kHz mono samples and returns their transcription.
    ///
    /// - Parameters:
    ///   - samples: The segment's samples.
    ///   - contextualStrings: The strings that the request's prompt lists.
    ///   - timesWords: Whether to ask for `verbose_json` with word times instead of `json`.
    /// - Throws: `URLError` for a request that fails on the way, `CancellationError`,
    ///   or ``OpenAISpeechModelError``.
    func transcribe(_ samples: [Float], contextualStrings: [String], timesWords: Bool) async throws
        -> HostedTranscription
    {
        // The server gets a header without the whitespace around the key,
        // so the redaction must look for the key without it too.
        let trimmed = apiKey()?.trimmingCharacters(in: .whitespacesAndNewlines)
        let key = trimmed.flatMap { $0.isEmpty ? nil : $0 }
        let request = makeRequest(
            samples,
            prompt: Self.prompt(from: contextualStrings),
            timesWords: timesWords,
            key: key
        )
        do {
            let transcription = try await HostedResponse.response(
                to: request,
                session: session,
                secret: key
            ).decode(Transcription.self)
            return HostedTranscription(
                text: transcription.text,
                words: timesWords ? transcription.words : nil
            )
        } catch let failure as HostedRequestFailure {
            throw OpenAISpeechModelError(failure)
        }
    }

    /// The contextual strings, separated by commas, or `nil` when there are none.
    static func prompt(from contextualStrings: [String]) -> String? {
        contextualStrings.isEmpty ? nil : contextualStrings.joined(separator: ", ")
    }

    /// The multipart request for one segment.
    func makeRequest(_ samples: [Float], prompt: String?, timesWords: Bool, key: String?)
        -> URLRequest
    {
        var form = MultipartForm()
        form.append("model", model)
        if let language { form.append("language", language) }
        if let prompt, !prompt.isEmpty { form.append("prompt", prompt) }
        if timesWords {
            form.append("response_format", "verbose_json")
            form.append("timestamp_granularities[]", "word")
        } else {
            form.append("response_format", "json")
        }
        if let temperature = options.temperature { form.append("temperature", "\(temperature)") }
        for (name, value) in options.extraFields.sorted(by: { $0.key < $1.key }) {
            form.append(name, value)
        }
        form.appendFile(
            "file",
            filename: "audio.wav",
            contentType: "audio/wav",
            data: WAVEncoding.encode(samples, sampleRate: AudioSegmenter.sampleRate)
        )
        var request = URLRequest(url: url, timeoutInterval: timeout)
        request.httpMethod = "POST"
        request.setValue(form.contentType, forHTTPHeaderField: "Content-Type")
        request.setValue("application/json", forHTTPHeaderField: "Accept")
        if let key { request.setValue("Bearer \(key)", forHTTPHeaderField: "Authorization") }
        request.httpBody = form.finished()
        return request
    }
}

/// A `multipart/form-data` body.
struct MultipartForm {
    let boundary = "AnySpeechRecognizer-\(UUID().uuidString)"
    private var body = Data()

    var contentType: String { "multipart/form-data; boundary=\(boundary)" }

    /// Whether a field name is one that the form writes exactly as it is:
    /// one or more ASCII letters, digits, and the characters `_`, `-`, `.`, `[`, and `]`.
    /// A quoted parameter needs no escape for these, and parsers do not change them.
    static func isValidName(_ name: String) -> Bool {
        !name.isEmpty
            && name.unicodeScalars.allSatisfy { scalar in
                scalar.isASCII
                    && (scalar.properties.isAlphabetic || ("0" ... "9").contains(scalar)
                        || "_-.[]".unicodeScalars.contains(scalar))
            }
    }

    /// Appends a field whose name ``isValidName(_:)`` accepts.
    mutating func append(_ name: String, _ value: String) {
        assert(Self.isValidName(name))
        body.append(Data("--\(boundary)\r\n".utf8))
        body.append(Data("Content-Disposition: form-data; name=\"\(name)\"\r\n\r\n".utf8))
        body.append(Data("\(value)\r\n".utf8))
    }

    /// Appends a file whose field name and filename ``isValidName(_:)`` accepts.
    mutating func appendFile(_ name: String, filename: String, contentType: String, data: Data) {
        assert(Self.isValidName(name) && Self.isValidName(filename))
        body.append(Data("--\(boundary)\r\n".utf8))
        body.append(
            Data(
                "Content-Disposition: form-data; name=\"\(name)\"; filename=\"\(filename)\"\r\n"
                    .utf8
            )
        )
        body.append(Data("Content-Type: \(contentType)\r\n\r\n".utf8))
        body.append(data)
        body.append(Data("\r\n".utf8))
    }

    func finished() -> Data { body + Data("--\(boundary)--\r\n".utf8) }

}
