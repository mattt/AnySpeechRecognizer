import Foundation

/// Sends one segment of audio to `POST {baseURL}/{apiVersion}/interactions`
/// and reads the answer.
struct GeminiTranscriptionClient: HostedTranscriptionClient {
    let url: URL
    let apiKey: @Sendable () -> String
    let session: URLSession
    let model: String
    /// The BCP-47 code of the audio's language, or `nil` to let the server detect it.
    let language: String?
    /// How long a request waits for data, in seconds.
    let timeout: TimeInterval

    /// Sends 16 kHz mono samples and returns their transcription.
    ///
    /// - Parameters:
    ///   - samples: The segment's samples.
    ///   - contextualStrings: The terms of the request's `custom_vocabulary`.
    ///   - timesWords: Whether to ask for word times.
    /// - Throws: `URLError` for a request that fails on the way, `CancellationError`,
    ///   or ``GeminiSpeechModelError``.
    func transcribe(_ samples: [Float], contextualStrings: [String], timesWords: Bool) async throws
        -> HostedTranscription
    {
        // The server gets a header without the whitespace around the key,
        // so the redaction must look for the key without it too.
        let key = apiKey().trimmingCharacters(in: .whitespacesAndNewlines)
        let request = try makeRequest(
            samples,
            vocabulary: contextualStrings,
            timesWords: timesWords,
            key: key
        )
        do {
            let response = try await HostedResponse.response(
                to: request,
                session: session,
                secret: key
            )
            let interaction = try response.decode(Interaction.self)
            guard interaction.status == Interaction.completed,
                !interaction.text.isEmpty || interaction.isSilence
            else {
                throw Self.failure(of: interaction, in: response)
            }
            return HostedTranscription(
                text: interaction.text,
                words: timesWords ? interaction.words : nil
            )
        } catch let failure as HostedRequestFailure {
            throw GeminiSpeechModelError(failure)
        }
    }

    /// The JSON request for one segment.
    func makeRequest(_ samples: [Float], vocabulary: [String], timesWords: Bool, key: String) throws
        -> URLRequest
    {
        let body = RequestBody(
            model: model,
            input: [
                .init(data: WAVEncoding.encode(samples, sampleRate: AudioSegmenter.sampleRate))
            ],
            generationConfig: .init(
                transcriptionConfig: .init(
                    languageCodes: language.map { [$0] },
                    customVocabulary: vocabulary.isEmpty ? nil : vocabulary,
                    mode: .init(timestampGranularities: timesWords ? ["word"] : nil)
                )
            )
        )
        let encoder = JSONEncoder()
        encoder.keyEncodingStrategy = .convertToSnakeCase
        // Base64 has slashes, and escaping them makes the body larger.
        encoder.outputFormatting = [.withoutEscapingSlashes, .sortedKeys]
        var request = URLRequest(url: url, timeoutInterval: timeout)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.setValue("application/json", forHTTPHeaderField: "Accept")
        if !key.isEmpty { request.setValue(key, forHTTPHeaderField: "x-goog-api-key") }
        request.httpBody = try encoder.encode(body)
        return request
    }

    /// The error for an interaction that the server did not complete,
    /// or whose text is missing, with the first error that the interaction lists.
    private static func failure(of interaction: Interaction, in response: HostedResponse)
        -> GeminiSpeechModelError
    {
        let error = interaction.errors.first
        let message: String
        if interaction.status != Interaction.completed {
            message = error?.message ?? "The interaction's status is \(interaction.status)."
        } else {
            let sign =
                error.map { "lists an error" + ($0.message.map { ": \($0)" } ?? ".") }
                ?? "reports \(interaction.outputTokens) output tokens."
            message = "The completed interaction has no text, but it \(sign)"
        }
        return GeminiSpeechModelError(
            kind: .incompleteInteraction,
            statusCode: response.statusCode,
            headerFields: response.headerFields,
            message: response.redactor.text(message),
            code: error?.code.flatMap(response.redactor.text),
            body: response.redactedBody
        )
    }
}

extension GeminiTranscriptionClient {
    /// The body of a request, whose keys are encoded in snake case.
    private struct RequestBody: Encodable {
        struct Audio: Encodable {
            let type = "audio"
            /// The WAV file, which is encoded as base64.
            let data: Data
            let mimeType = "audio/wav"
        }

        struct GenerationConfig: Encodable {
            let transcriptionConfig: TranscriptionConfig
        }

        struct TranscriptionConfig: Encodable {
            let languageCodes: [String]?
            let customVocabulary: [String]?
            let mode: Mode
        }

        struct Mode: Encodable {
            let type = "verbatim"
            let timestampGranularities: [String]?
        }

        let model: String
        let input: [Audio]
        let generationConfig: GenerationConfig
        /// Google stores interactions by default, and the model never reads one again.
        let store = false
    }

    /// The server's answer.
    struct Interaction: Decodable {
        /// The status of an interaction that has its whole output.
        static let completed = "completed"

        struct Failure: Decodable {
            let code: String?
            let message: String?

            /// Reads what it can, so that an error of another form still counts as one.
            init(from decoder: any Decoder) throws {
                let container = try? decoder.container(keyedBy: CodingKeys.self)
                code = try? container?.decode(String.self, forKey: .code)
                message = try? container?.decode(String.self, forKey: .message)
            }

            private enum CodingKeys: String, CodingKey { case code, message }
        }

        struct Usage: Decodable {
            let outputTokens: Int?

            private enum CodingKeys: String, CodingKey { case outputTokens = "total_output_tokens" }
        }

        /// A step, whose content is read only when it is the model's output.
        struct Step: Decodable {
            let content: [Content]

            init(from decoder: any Decoder) throws {
                let container = try decoder.container(keyedBy: CodingKeys.self)
                let isOutput =
                    try container.decode(String.self, forKey: .type) == "model_output"
                content =
                    isOutput
                    ? try container.decodeIfPresent([Content].self, forKey: .content) ?? [] : []
            }

            private enum CodingKeys: String, CodingKey { case type, content }
        }

        struct Content: Decodable {
            let type: String
            /// The text, which a content of the type `text` must have.
            let text: String?
            /// The annotations, or `nil` when there is no array of them.
            let annotations: [Annotation]?

            init(from decoder: any Decoder) throws {
                let container = try decoder.container(keyedBy: CodingKeys.self)
                type = try container.decode(String.self, forKey: .type)
                text =
                    type == "text" ? try container.decode(String.self, forKey: .text) : nil
                annotations = try? container.decode([Annotation].self, forKey: .annotations)
            }

            private enum CodingKeys: String, CodingKey { case type, text, annotations }
        }

        /// An annotation of the text, which has a word when it is a `word_info` that can be read.
        struct Annotation: Decodable {
            let word: HostedTranscription.Word?

            /// Reads a word, each offset that can be read, and the word's place
            /// in the text of its content, in UTF-8 bytes.
            /// An annotation of another type, or without a `text` string or a place, has no word.
            init(from decoder: any Decoder) throws {
                guard let container = try? decoder.container(keyedBy: CodingKeys.self),
                    (try? container.decode(String.self, forKey: .type)) == "word_info"
                else {
                    word = nil
                    return
                }
                let text = try? container.decode(String.self, forKey: .text)
                var place: Range<Int>?
                if let start = try? container.decode(Int.self, forKey: .startIndex),
                    let end = try? container.decode(Int.self, forKey: .endIndex),
                    start >= 0, start < end
                {
                    place = start ..< end
                }
                guard text != nil || place != nil else {
                    word = nil
                    return
                }
                func seconds(_ key: CodingKeys) -> Double? {
                    (try? container.decode(String.self, forKey: key))
                        .flatMap(Interaction.seconds(in:))
                }
                word = HostedTranscription.Word(
                    word: text ?? "",
                    start: seconds(.startOffset),
                    end: seconds(.endOffset),
                    textRange: place
                )
            }

            private enum CodingKeys: String, CodingKey {
                case type, text
                case startOffset = "start_offset"
                case endOffset = "end_offset"
                case startIndex = "start_index"
                case endIndex = "end_index"
            }
        }

        let status: String
        let steps: [Step]
        /// The errors that the interaction lists, also when it is completed.
        let errors: [Failure]
        /// The number of tokens of the model's output, or 0 when the server does not report it.
        let outputTokens: Int

        /// Whether an interaction without text means that the audio has no speech:
        /// it lists no error and reports no output that it does not have.
        var isSilence: Bool { errors.isEmpty && outputTokens == 0 }

        /// Reads the status, and the steps of a completed interaction.
        /// Google leaves the steps out when the audio has no speech.
        init(from decoder: any Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            status = try container.decode(String.self, forKey: .status)
            steps =
                status == Self.completed
                ? try container.decodeIfPresent([Step].self, forKey: .steps) ?? [] : []
            errors =
                try (try? container.decode([Failure].self, forKey: .errors))
                ?? container.decodeIfPresent(Failure.self, forKey: .errors).map { [$0] } ?? []
            outputTokens = (try? container.decode(Usage.self, forKey: .usage))?.outputTokens ?? 0
        }

        private enum CodingKeys: String, CodingKey { case status, steps, errors, usage }

        /// The text contents of the model's output, in order.
        private var output: [Content] {
            steps.flatMap(\.content).filter { $0.type == "text" }
        }

        var text: String { output.compactMap(\.text).joined() }

        /// The words of the output that could be read, in order,
        /// each with its place in ``text`` when its content has that place.
        var words: [HostedTranscription.Word] {
            var words: [HostedTranscription.Word] = []
            var offset = 0
            for content in output {
                let count = content.text?.utf8.count ?? 0
                for var word in (content.annotations ?? []).compactMap(\.word) {
                    word.textRange = word.textRange.flatMap { place in
                        place.upperBound <= count
                            ? place.lowerBound + offset ..< place.upperBound + offset : nil
                    }
                    words.append(word)
                }
                offset += count
            }
            return words
        }

        /// The seconds in an offset such as `0.100s`, or `nil` for text of another form.
        static func seconds(in offset: String) -> Double? {
            guard offset.hasSuffix("s") else { return nil }
            return Double(offset.dropLast())
        }
    }
}
