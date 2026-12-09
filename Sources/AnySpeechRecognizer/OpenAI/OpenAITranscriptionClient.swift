import Foundation

/// Sends one segment of audio to `POST {baseURL}/audio/transcriptions` and reads the answer.
struct OpenAITranscriptionClient: Sendable {
    /// The text of a segment, and its words with times in seconds from the segment's start.
    struct Transcription: Decodable, Sendable, Equatable {
        struct Word: Decodable, Sendable, Equatable {
            let word: String
            let start: Double
            let end: Double
        }

        let text: String
        /// The words, or `nil` when the server sent none.
        let words: [Word]?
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
        let data: Data
        let response: URLResponse
        do {
            (data, response) = try await session.data(for: request)
        } catch {
            if Task.isCancelled { throw CancellationError() }
            throw error
        }
        try Task.checkCancellation()
        guard let response = response as? HTTPURLResponse else {
            throw OpenAISpeechModelError(kind: .invalidResponse)
        }
        let body = Self.redacting(key, in: data)
        let headers = response.allHeaderFields.reduce(into: [String: String]()) {
            $0[String(describing: $1.key)] = String(describing: $1.value)
        }
        guard (200 ..< 300).contains(response.statusCode) else {
            let failure = Self.failure(in: body)
            throw OpenAISpeechModelError(
                kind: .httpError,
                statusCode: response.statusCode,
                headerFields: headers,
                message: failure.message,
                code: failure.code,
                body: body
            )
        }
        do {
            return try JSONDecoder().decode(Transcription.self, from: data)
        } catch {
            throw OpenAISpeechModelError(
                kind: .decodingError,
                statusCode: response.statusCode,
                headerFields: headers,
                body: body,
                underlyingError: error
            )
        }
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
        if let key { request.setValue("Bearer \(key)", forHTTPHeaderField: "Authorization") }
        request.httpBody = form.finished()
        return request
    }

    /// The message and code of an error response:
    /// OpenAI's `{"error": {"message": …, "code": …, "type": …}}`,
    /// an `error`, `message`, or `detail` string, or the start of a body that is not JSON.
    static func failure(in body: Data) -> (message: String?, code: String?) {
        func string(_ value: Any?) -> String? {
            switch value {
            case let value as String: value
            case let value as NSNumber: value.stringValue
            default: nil
            }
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
        let text = String(decoding: body.prefix(500), as: UTF8.self)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return (text.isEmpty ? nil : text, nil)
    }

    /// The body with each occurrence of the API key replaced,
    /// so that an error never contains a key that the server repeats.
    static func redacting(_ key: String?, in body: Data) -> Data {
        guard let key, !key.isEmpty, let text = String(data: body, encoding: .utf8),
            text.contains(key)
        else { return body }
        return Data(text.replacingOccurrences(of: key, with: "[redacted]").utf8)
    }
}

/// A `multipart/form-data` body.
struct MultipartForm {
    let boundary = "AnySpeechRecognizer-\(UUID().uuidString)"
    private var body = Data()

    var contentType: String { "multipart/form-data; boundary=\(boundary)" }

    mutating func append(_ name: String, _ value: String) {
        body.append(Data("--\(boundary)\r\n".utf8))
        body.append(Data("Content-Disposition: form-data; name=\"\(Self.escape(name))\"\r\n\r\n".utf8))
        body.append(Data("\(value)\r\n".utf8))
    }

    mutating func appendFile(_ name: String, filename: String, contentType: String, data: Data) {
        body.append(Data("--\(boundary)\r\n".utf8))
        body.append(
            Data(
                ("Content-Disposition: form-data; name=\"\(Self.escape(name))\"; "
                    + "filename=\"\(Self.escape(filename))\"\r\n").utf8
            )
        )
        body.append(Data("Content-Type: \(contentType)\r\n\r\n".utf8))
        body.append(data)
        body.append(Data("\r\n".utf8))
    }

    func finished() -> Data { body + Data("--\(boundary)--\r\n".utf8) }

    /// Escapes a name as browsers do in form data.
    private static func escape(_ name: String) -> String {
        name.replacingOccurrences(of: "\r", with: "%0D")
            .replacingOccurrences(of: "\n", with: "%0A")
            .replacingOccurrences(of: "\"", with: "%22")
    }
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
