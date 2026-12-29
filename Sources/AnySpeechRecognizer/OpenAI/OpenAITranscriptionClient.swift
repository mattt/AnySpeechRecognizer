import Foundation

/// Sends one segment of audio to `POST {baseURL}/audio/transcriptions` and reads the answer.
struct OpenAITranscriptionClient: Sendable {
    /// The text of a segment, and its words with times in seconds from the segment's start.
    struct Transcription: Decodable, Sendable, Equatable {
        /// A word, and its time when the server sent one that can be read.
        struct Word: Decodable, Sendable, Equatable {
            let word: String
            let start: Double?
            let end: Double?

            init(word: String, start: Double?, end: Double?) {
                self.word = word
                self.start = start
                self.end = end
            }

            /// Reads the word, which is required, and each time that is a number.
            init(from decoder: any Decoder) throws {
                let container = try decoder.container(keyedBy: CodingKeys.self)
                word = try container.decode(String.self, forKey: .word)
                start = try? container.decode(Double.self, forKey: .start)
                end = try? container.decode(Double.self, forKey: .end)
            }

            private enum CodingKeys: String, CodingKey { case word, start, end }
        }

        let text: String
        /// The words that the server sent and that could be read, in order,
        /// or `nil` when it sent no array of words.
        let words: [Word]?

        init(text: String, words: [Word]?) {
            self.text = text
            self.words = words
        }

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
            let word: Word?
            init(from decoder: any Decoder) throws { word = try? Word(from: decoder) }
        }
    }

    /// The names of the fields that the client sends, which extra fields cannot replace.
    static let fieldNames: Set<String> = [
        "file", "model", "language", "prompt", "response_format", "timestamp_granularities[]",
        "temperature",
    ]

    /// The most bytes of a response that the client reads and can keep in an error.
    /// A transcription of the longest segment is far smaller.
    static let maximumResponseBytes = 4 * 1024 * 1024

    let url: URL
    let apiKey: @Sendable () -> String?
    let session: URLSession
    let model: String
    let language: String?
    let options: OpenAISpeechModel.Options

    /// Sends 16 kHz mono samples and returns their transcription.
    ///
    /// - Parameters:
    ///   - samples: The segment's samples.
    ///   - prompt: Text that guides the transcription, or `nil`.
    ///   - timesWords: Whether to ask for `verbose_json` with word times instead of `json`.
    /// - Throws: `URLError` for a request that fails on the way, `CancellationError`,
    ///   or ``OpenAISpeechModelError``.
    func transcribe(_ samples: [Float], prompt: String?, timesWords: Bool) async throws
        -> Transcription
    {
        let key = apiKey().flatMap { $0.isEmpty ? nil : $0 }
        let request = makeRequest(samples, prompt: prompt, timesWords: timesWords, key: key)
        // The body is `nil` when it is larger than the limit.
        let data: Data?
        let response: URLResponse
        do {
            let bytes: URLSession.AsyncBytes
            (bytes, response) = try await session.bytes(for: request, delegate: UncachedDelegate())
            data = try await Self.read(bytes, expectedLength: response.expectedContentLength)
        } catch {
            if Task.isCancelled { throw CancellationError() }
            throw error
        }
        try Task.checkCancellation()
        guard let response = response as? HTTPURLResponse else {
            throw OpenAISpeechModelError(kind: .invalidResponse)
        }
        let redactor = SecretRedactor(secret: key)
        let headers = redactor.headers(response.allHeaderFields)
        let succeeded = (200 ..< 300).contains(response.statusCode)
        guard let data else {
            throw OpenAISpeechModelError(
                kind: succeeded ? .decodingError : .httpError,
                statusCode: response.statusCode,
                headerFields: headers,
                message: "The response is larger than \(Self.maximumResponseBytes) bytes."
            )
        }
        guard succeeded else {
            let failure = Self.failure(in: data, redactor: redactor)
            throw OpenAISpeechModelError(
                kind: .httpError,
                statusCode: response.statusCode,
                headerFields: headers,
                message: failure.message,
                code: failure.code,
                body: Self.keptBody(data, redactor: redactor)
            )
        }
        let transcription: Transcription
        do {
            transcription = try JSONDecoder().decode(Transcription.self, from: data)
        } catch {
            throw OpenAISpeechModelError(
                kind: .decodingError,
                statusCode: response.statusCode,
                headerFields: headers,
                body: Self.keptBody(data, redactor: redactor),
                underlyingError: error
            )
        }
        return timesWords ? transcription : Transcription(text: transcription.text, words: nil)
    }

    /// Reads a response's body up to ``maximumResponseBytes``.
    ///
    /// - Returns: The body, or `nil` when it is larger than the limit.
    ///   The request is then cancelled, and the rest of the body is not read.
    static func read(_ bytes: URLSession.AsyncBytes, expectedLength: Int64) async throws -> Data? {
        let limit = maximumResponseBytes
        guard expectedLength <= Int64(limit) else {
            bytes.task.cancel()
            return nil
        }
        var body: [UInt8] = []
        body.reserveCapacity(Int(max(0, expectedLength)))
        for try await byte in bytes {
            guard body.count < limit else {
                bytes.task.cancel()
                return nil
            }
            body.append(byte)
        }
        return Data(body)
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
        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.setValue(form.contentType, forHTTPHeaderField: "Content-Type")
        request.setValue("application/json", forHTTPHeaderField: "Accept")
        // URLSession stores neither the request nor an answer to it, also not a redirect.
        request.setValue("no-store", forHTTPHeaderField: "Cache-Control")
        if let key { request.setValue("Bearer \(key)", forHTTPHeaderField: "Authorization") }
        request.httpBody = form.finished()
        return request
    }

    /// The body for an error, with the secret replaced.
    ///
    /// Replacing a short secret can make the body larger than the response was,
    /// so a redacted body larger than ``maximumResponseBytes`` is left out.
    static func keptBody(_ body: Data, redactor: SecretRedactor) -> Data? {
        redactor.body(body).flatMap { $0.count <= maximumResponseBytes ? $0 : nil }
    }

    /// The message and code of an error response, without the secret:
    /// OpenAI's `{"error": {"message": …, "code": …, "type": …}}`,
    /// an `error`, `message`, or `detail` string, or else the start of the body,
    /// which is left out when the secret remains in it in an encoded form.
    static func failure(in body: Data, redactor: SecretRedactor) -> (message: String?, code: String?) {
        func string(_ value: Any?) -> String? {
            let text: String? =
                switch value {
                case let value as String: redactor.text(value)
                case let value as NSNumber: redactor.text(value.stringValue)
                default: nil
                }
            // Replacing a short secret can make a message larger than the response was.
            return text.flatMap { $0.utf8.count <= maximumResponseBytes ? $0 : nil }
        }
        if let object = try? JSONSerialization.jsonObject(with: body) as? [String: Any] {
            if let error = object["error"] as? [String: Any] {
                return (string(error["message"]), string(error["code"]) ?? string(error["type"]))
            }
            if let message = string(object["error"]) ?? string(object["message"])
                ?? string(object["detail"])
            {
                return (message, string(object["code"]))
            }
        }
        // The start of the text is shown only when the whole text passes the check of a body,
        // which also looks for the secret behind JSON escapes, and is redacted first,
        // because shortening could cut the secret.
        guard let cleared = redactor.body(Data(String(decoding: body, as: UTF8.self).utf8)) else {
            return (nil, nil)
        }
        let start = String(String(decoding: cleared, as: UTF8.self).prefix(500))
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return (start.isEmpty ? nil : start, nil)
    }
}

/// Removes a secret, such as an API key, from what a server sends back,
/// so that an error never contains a secret that the server repeats.
///
/// Text is checked as it is, percent-decoded, and with JSON string escapes decoded,
/// and a body is also checked in every string that JSON decoding gives.
/// A value that still contains the secret in a form that cannot be replaced,
/// such as a JSON escape or percent-encoding, is left out.
/// So is a body that is not UTF-8, or that starts as JSON but does not parse,
/// because a truncated document can hide the secret from the JSON check.
struct SecretRedactor {
    static let replacement = "[redacted]"
    let secret: String?

    /// The text with the secret replaced, or `nil` when the secret remains in an encoded form.
    func text(_ text: String) -> String? {
        guard let secret, !secret.isEmpty else { return text }
        let redacted = text.replacingOccurrences(of: secret, with: Self.replacement)
        return contains(secret, decoding: redacted) ? nil : redacted
    }

    /// The header fields, each with the secret replaced; a field that keeps it is left out.
    func headers(_ fields: [AnyHashable: Any]) -> [String: String] {
        fields.reduce(into: [:]) { headers, field in
            guard let name = text(String(describing: field.key)),
                let value = text(String(describing: field.value))
            else { return }
            headers[name] = value
        }
    }

    /// The body with the secret replaced, or `nil` when it is not UTF-8,
    /// starts as JSON but does not parse, or keeps the secret in an encoded form.
    func body(_ data: Data) -> Data? {
        guard let secret, !secret.isEmpty else { return data }
        guard let text = String(data: data, encoding: .utf8) else { return nil }
        let redacted = text.replacingOccurrences(of: secret, with: Self.replacement)
        guard !contains(secret, decoding: redacted) else { return nil }
        let isJSON = redacted.drop { $0.isWhitespace }.first.map { "{[\"".contains($0) } ?? false
        if isJSON {
            guard let strings = Self.strings(inJSON: Data(redacted.utf8)),
                !strings.contains(where: { $0.contains(secret) })
            else { return nil }
        }
        return Data(redacted.utf8)
    }

    /// Whether text contains the secret: as it is, percent-decoded,
    /// or with JSON string escapes decoded.
    private func contains(_ secret: String, decoding text: String) -> Bool {
        text.contains(secret) || (text.removingPercentEncoding?.contains(secret) ?? false)
            || Self.decodingEscapes(text).contains(secret)
    }

    /// Text with each JSON string escape, such as `\u002d` or `\/`, replaced by its character.
    /// An escape that does not form a character is removed.
    static func decodingEscapes(_ text: String) -> String {
        guard text.contains("\\") else { return text }
        var scalars = Substring(text).unicodeScalars
        var decoded = String.UnicodeScalarView()
        while let scalar = scalars.popFirst() {
            guard scalar == "\\", let escape = scalars.popFirst() else {
                decoded.append(scalar)
                continue
            }
            switch escape {
            case "u":
                let digits = String(String.UnicodeScalarView(scalars.prefix(4)))
                guard digits.count == 4, let value = UInt32(digits, radix: 16) else {
                    decoded.append(escape)
                    continue
                }
                scalars.removeFirst(4)
                if let character = Unicode.Scalar(value) { decoded.append(character) }
            case "b": decoded.append("\u{8}")
            case "f": decoded.append("\u{C}")
            case "n": decoded.append("\n")
            case "r": decoded.append("\r")
            case "t": decoded.append("\t")
            default: decoded.append(escape)
            }
        }
        return String(decoded)
    }

    /// Every key and string value in JSON data, or `nil` when it is not JSON.
    private static func strings(inJSON data: Data) -> [String]? {
        guard let object = try? JSONSerialization.jsonObject(with: data, options: .fragmentsAllowed)
        else { return nil }
        var strings: [String] = []
        func visit(_ value: Any) {
            switch value {
            case let value as String: strings.append(value)
            case let value as [String: Any]:
                for (key, item) in value {
                    strings.append(key)
                    visit(item)
                }
            case let value as [Any]: value.forEach(visit)
            default: break
            }
        }
        visit(object)
        return strings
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

/// Encodes mono Float32 samples as a 16-bit PCM WAV file.
enum WAVEncoding {
    static func encode(_ samples: [Float], sampleRate: Int) -> Data {
        let dataSize = UInt32(samples.count * 2)
        var data = Data(capacity: 44 + Int(dataSize))
        func append<T: FixedWidthInteger>(_ value: T) {
            withUnsafeBytes(of: value.littleEndian) { data.append(contentsOf: $0) }
        }
        data.append(Data("RIFF".utf8))
        append(UInt32(36) + dataSize)
        data.append(Data("WAVEfmt ".utf8))
        append(UInt32(16))  // The size of the format chunk.
        append(UInt16(1))  // PCM.
        append(UInt16(1))  // One channel.
        append(UInt32(sampleRate))
        append(UInt32(sampleRate * 2))  // Bytes per second.
        append(UInt16(2))  // Bytes per frame.
        append(UInt16(16))  // Bits per sample.
        data.append(Data("data".utf8))
        append(dataSize)
        for sample in samples {
            let clamped = sample.isNaN ? 0 : min(max(sample, -1), 1)
            append(Int16((clamped * Float(Int16.max)).rounded()))
        }
        return data
    }
}

/// Keeps a request and its answer out of the session's URL cache,
/// which stores them on disk: the headers with the API key, the audio, and the transcript.
///
/// URLSession does not ask a delegate about a permanent redirect, which it also stores,
/// so a request needs the header `Cache-Control: no-store` too.
private final class UncachedDelegate: NSObject, URLSessionDataDelegate {
    /// Lets the session's delegate, whose method this one replaces, decide about a redirect,
    /// and sets the header again, because that delegate can give a new request.
    func urlSession(
        _ session: URLSession,
        task: URLSessionTask,
        willPerformHTTPRedirection response: HTTPURLResponse,
        newRequest request: URLRequest,
        completionHandler: @escaping @Sendable (URLRequest?) -> Void
    ) {
        let follow: @Sendable (URLRequest?) -> Void = { decided in
            var decided = decided
            decided?.setValue("no-store", forHTTPHeaderField: "Cache-Control")
            completionHandler(decided)
        }
        // A call on `AnyObject` asks whether the delegate responds to the message, as URLSession does.
        // Its class can have the method without declaring `URLSessionTaskDelegate`.
        let decided: Void? = (session.delegate as AnyObject?)?.urlSession?(
            session,
            task: task,
            willPerformHTTPRedirection: response,
            newRequest: request,
            completionHandler: follow
        )
        if decided == nil { follow(request) }
    }

    func urlSession(
        _ session: URLSession,
        dataTask: URLSessionDataTask,
        willCacheResponse proposedResponse: CachedURLResponse,
        completionHandler: @escaping @Sendable (CachedURLResponse?) -> Void
    ) {
        completionHandler(nil)
    }
}
