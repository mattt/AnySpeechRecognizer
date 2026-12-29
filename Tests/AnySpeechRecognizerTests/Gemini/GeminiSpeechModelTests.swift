import AVFoundation
import CoreMedia
import Foundation
import Speech
import Testing

@testable import AnySpeechRecognizer

struct GeminiSpeechModelTests: HostedModelTests {
    static let key = "AIza-synthetic-key-for-tests"

    func model(
        _ server: StubServer,
        apiKey: String = key,
        language: Locale.Language? = nil,
        options: GeminiSpeechModel.Options = .init()
    ) -> GeminiSpeechModel {
        GeminiSpeechModel(
            baseURL: URL(string: "https://\(server.host)")!,
            apiKey: apiKey,
            model: "gemini-transcribe-1",
            language: language,
            options: options,
            session: server.session
        )
    }

    /// A server that answers with the text of each segment, in order.
    func server(_ texts: String...) -> StubServer {
        let server = StubServer()
        for text in texts { server.enqueueJSON(GeminiFixtures.segment(text)) }
        return server
    }

    /// The JSON body of a request.
    func json(_ request: StubServer.Request?) throws -> [String: Any] {
        let body = try #require(request).body
        return try #require(try JSONSerialization.jsonObject(with: body) as? [String: Any])
    }

    /// The `transcription_config` of a request.
    func configuration(_ request: StubServer.Request?) throws -> [String: Any] {
        let generation = try #require(try json(request)["generation_config"] as? [String: Any])
        return try #require(generation["transcription_config"] as? [String: Any])
    }

    /// A context with general contextual strings.
    func context(_ strings: [String]) -> AnalysisContext {
        let context = AnalysisContext()
        context.contextualStrings[.general] = strings
        return context
    }

    // MARK: - Requests

    /// A request has the documented endpoint, headers, and fields,
    /// and the segment as an inline base64 WAV file.
    @Test func sendsInlineAudio() async throws {
        let server = server("Hello.")
        let results = try await transcribe(model(server), [input(frames: 32_000)])
        #expect(texts(results) == ["Hello."])
        #expect(server.requests.count == 1)
        let request = try #require(server.requests.first)
        #expect(request.method == "POST")
        #expect(request.url.absoluteString == "https://\(server.host)/v1beta/interactions")
        #expect(request.headers["x-goog-api-key"] == Self.key)
        #expect(request.headers["Authorization"] == nil)
        #expect(request.headers["Content-Type"] == "application/json")

        let body = try json(request)
        #expect(Set(body.keys) == ["model", "input", "generation_config", "store"])
        #expect(body["model"] as? String == "gemini-transcribe-1")
        #expect(body["store"] as? Bool == false)
        let inputs = try #require(body["input"] as? [[String: String]])
        #expect(inputs.count == 1)
        #expect(Set(inputs[0].keys) == ["type", "data", "mime_type"])
        #expect(inputs[0]["type"] == "audio")
        #expect(inputs[0]["mime_type"] == "audio/wav")
        let wav = try #require(inputs[0]["data"].flatMap { Data(base64Encoded: $0) })
        #expect(wav.count == 44 + 2 * 32_000)
        #expect(wav.prefix(4) == Data("RIFF".utf8))

        let configuration = try configuration(request)
        #expect(Set(configuration.keys) == ["mode"])
        #expect(configuration["mode"] as? [String: String] == ["type": "verbatim"])
    }

    /// The base URL, with or without a trailing slash, and the API version make the endpoint.
    @Test func appendsTheVersionAndEndpointToTheBaseURL() {
        func url(_ base: String, version: String = "v1beta") -> String {
            GeminiSpeechModel(
                baseURL: URL(string: base)!,
                apiKey: "",
                apiVersion: version,
                model: "m"
            ).client.url.absoluteString
        }
        #expect(url("https://example.test") == "https://example.test/v1beta/interactions")
        #expect(url("https://example.test/") == "https://example.test/v1beta/interactions")
        #expect(url("https://example.test/proxy", version: "v1") == "https://example.test/proxy/v1/interactions")
        #expect(
            GeminiSpeechModel(apiKey: "", model: "m").client.url.absoluteString
                == "https://generativelanguage.googleapis.com/v1beta/interactions"
        )
    }

    /// A slow server has five times the longest segment to answer, and at least 60 seconds.
    @Test(arguments: [(10, 60.001), (60, 300), (1800, 9000)])
    func waitsLongerForLongerSegments(segment: Int, timeout: Double) async throws {
        let server = server("Hello.")
        let options = GeminiSpeechModel.Options(maximumSegmentDuration: .seconds(segment))
        _ = try await transcribe(model(server, options: options), [input(frames: 16_000)])
        #expect(server.requests.map(\.timeout) == [timeout])
    }

    /// The caller's timeout applies, and without one, so does a longer timeout of the session.
    /// A timeout outside the limits fails before the model sends audio.
    @Test func usesTheCallersTimeout() async throws {
        let server = server("Hello.")
        let short = GeminiSpeechModel.Options(requestTimeout: .seconds(20))
        _ = try await transcribe(model(server, options: short), [input(frames: 16_000)])
        #expect(server.requests.map(\.timeout) == [20])
        // URLSession ignores a request's timeout of exactly 60 seconds.
        #expect(
            HostedRequestTimeout.seconds(
                .seconds(60),
                maximumSegmentSamples: AudioSegmenter.sampleRate * 60,
                session: server.session
            ) == 60.001
        )

        for timeout in [Duration.zero, .seconds(-1), .seconds(Int64.max)] {
            let error = await #expect(throws: SpeechRecognitionError.self) {
                try await transcribe(
                    model(server, options: .init(requestTimeout: timeout)),
                    [input(frames: 16_000)]
                )
            }
            #expect(error?.kind == .unsupportedConfiguration)
        }
        #expect(server.requests.count == 1)

        let configuration = server.session.configuration
        configuration.timeoutIntervalForRequest = 900
        let patient = URLSession(configuration: configuration)
        let samples = AudioSegmenter.sampleRate * 60
        #expect(HostedRequestTimeout.seconds(nil, maximumSegmentSamples: samples, session: patient) == 900)
    }

    /// A redirect on the same origin is followed with the whole request.
    /// One to another origin fails, and sends that origin nothing.
    @Test func refusesARedirectToAnotherOrigin() async throws {
        let same = server()
        same.enqueue(.redirect(URL(string: "https://\(same.host):443/moved")!))
        same.enqueueJSON(GeminiFixtures.segment("Hello."))
        // This key is also in the content type of a request.
        let results = try await transcribe(model(same, apiKey: "json"), [input(frames: 16_000)])
        #expect(texts(results) == ["Hello."])
        #expect(same.requests.map { $0.headers["x-goog-api-key"] } == ["json", "json"])
        #expect(same.requests.map { $0.headers["Content-Type"] } == Array(repeating: "application/json", count: 2))

        let other = server("Hello.")
        let server = server()
        server.enqueue(.redirect(URL(string: "https://\(other.host)/?key=\(Self.key)")!))
        let failure = try await #require(throws: GeminiSpeechModelError.self) {
            try await transcribe(model(server), [input(frames: 16_000)])
        }
        #expect(failure.kind == .httpError)
        #expect(failure.statusCode == 307)
        #expect(failure.message?.contains("https://\(other.host)") == true)
        #expect(!String(describing: failure).contains(Self.key))
        #expect(!failure.headerFields.values.contains { $0.contains(Self.key) })
        #expect(server.requests.count == 1)
        #expect(other.requests.isEmpty)
    }

    @Test func sendsNoKeyHeaderForAnEmptyKey() async throws {
        let server = server("Hello.")
        _ = try await transcribe(model(server, apiKey: ""), [input(frames: 16_000)])
        let request = try #require(server.requests.first)
        #expect(request.headers["x-goog-api-key"] == nil)
    }

    /// The language is sent as a BCP-47 code, with a script only when the caller named one.
    @Test(arguments: [
        ("de", "de"), ("en-US", "en-US"), ("en_US", "en-US"), ("es-419", "es-419"),
        ("ja-JP", "ja-JP"), ("sd-Arab-IN", "sd-Arab-IN"), ("sr-Latn-RS", "sr-Latn-RS"),
        ("cmn-Hans-CN", "cmn-Hans-CN"), ("yue-Hant-HK", "yue-Hant-HK"), ("ceb", "ceb"),
        ("pa-Guru-IN", "pa-Guru-IN"), ("pa-IN", "pa-IN"), ("zh", "zh"), ("yue-HK", "yue-HK"),
    ])
    func sendsTheLanguageCode(identifier: String, code: String) async throws {
        let server = server("Hello.")
        let language = Locale.Language(identifier: identifier)
        _ = try await transcribe(model(server, language: language), [input(frames: 16_000)])
        #expect(try configuration(server.requests.first)["language_codes"] as? [String] == [code])
    }

    @Test func sendsContextualStringsAsCustomVocabulary() async throws {
        let server = server("Hello.")
        _ = try await transcribe(
            model(server),
            context: context(["Gemini", "", "Kubernetes, BigQuery"]),
            [input(frames: 16_000)]
        )
        let vocabulary = try configuration(server.requests.first)["custom_vocabulary"]
        #expect(vocabulary as? [String] == ["Gemini", "Kubernetes, BigQuery"])
    }

    /// As many contextual strings as Google accepts are sent, and one more fails before a request.
    @Test func limitsContextualStrings() async throws {
        let limit = GeminiSpeechModel.maximumContextualStrings
        #expect(limit == 1_000)
        let strings = (0 ... limit).map { "term \($0)" }
        let server = server("Hello.")
        _ = try await transcribe(
            model(server),
            context: context(Array(strings.dropLast())),
            [input(frames: 16_000)]
        )
        let vocabulary = try configuration(server.requests.first)["custom_vocabulary"]
        #expect((vocabulary as? [String])?.count == limit)

        let error = await #expect(throws: SpeechRecognitionError.self) {
            try await transcribe(model(server), context: context(strings), [input(frames: 16_000)])
        }
        #expect(error?.kind == .unsupportedConfiguration)
        #expect(server.requests.count == 1)
    }

    /// A later context with too many strings fails and keeps the earlier strings.
    @Test func keepsTheContextualStringsWhenANewContextFails() async throws {
        let executor = HostedTranscriptionExecutor(model: model(StubServer()))
        try await executor.prepare(
            .init(
                request: .transcription(.init()),
                audioFormat: AudioFormats.monoFloat16k,
                context: context(["first"])
            )
        )
        let error = await #expect(throws: SpeechRecognitionError.self) {
            try await executor.setContext(context((0 ... 1_000).map { "term \($0)" }))
        }
        #expect(error?.kind == .unsupportedConfiguration)
        #expect(await executor.contextualStrings == ["first"])
        try await executor.setContext(context(["second"]))
        #expect(await executor.contextualStrings == ["second"])
    }

    // MARK: - Responses

    /// With `audioTimeRange`, a request asks for word timestamps in verbatim mode,
    /// and each word's time is on its run, on the source timeline.
    @Test func timesWords() async throws {
        let server = StubServer()
        server.enqueueJSON(GeminiFixtures.words)
        let results = try await transcribe(
            model(server),
            attributeOptions: [.audioTimeRange],
            [input(frames: 16_000, start: seconds(2))]
        )
        let mode = try #require(try configuration(server.requests.first)["mode"] as? [String: Any])
        #expect(Set(mode.keys) == ["type", "timestamp_granularities"])
        #expect(mode["type"] as? String == "verbatim")
        #expect(mode["timestamp_granularities"] as? [String] == ["word"])
        #expect(texts(results) == ["Hello world"])
        let words = timedWords(results[0].text)
        #expect(words.map(\.text) == ["Hello", "world"])
        #expect(words[0].range == CMTimeRange(start: seconds(2.1), end: seconds(2.4)))
        #expect(words[1].range == CMTimeRange(start: seconds(2.5), end: seconds(2.8)))
        #expect(results[0].range == CMTimeRange(start: seconds(2), end: seconds(3)))
    }

    /// Without `audioTimeRange`, words in the answer are ignored.
    @Test func ignoresWordsWithoutTimes() async throws {
        let server = StubServer()
        server.enqueueJSON(GeminiFixtures.words)
        let results = try await transcribe(model(server), [input(frames: 16_000)])
        #expect(texts(results) == ["Hello world"])
        #expect(timedWords(results[0].text).isEmpty)
    }

    /// An annotation of another type, or one that cannot be read, is skipped,
    /// and a word whose offset cannot be read keeps its place without a time.
    @Test func skipsWordsThatCannotBeRead() async throws {
        let server = StubServer()
        server.enqueueJSON(
            #"""
            {"status": "completed", "steps": [{"type": "model_output", "content": [
              {"type": "text", "text": "go go stop now", "annotations": [
                {"type": "url_citation", "text": "stop", "start_offset": "0.1s", "end_offset": "0.2s"},
                {"type": "word_info", "start_offset": "0.1s", "end_offset": "0.2s"},
                {"type": "word_info", "text": "go", "start_offset": "soon", "end_offset": "0.2s"},
                {"type": "word_info", "text": "go", "start_offset": "0.3s", "end_offset": "0.4s"},
                {"type": "word_info", "text": "stop", "start_offset": 0.5, "end_offset": "0.6s"},
                {"type": "word_info", "text": "now", "start_offset": "0.7s", "end_offset": "1s"}
              ]}
            ]}]}
            """#,
            #"""
            {"status": "completed", "steps": [{"type": "model_output", "content": [
              {"type": "text", "text": "Again.", "annotations": "none"}
            ]}]}
            """#
        )
        let results = try await transcribe(
            model(server),
            attributeOptions: [.audioTimeRange],
            [input(frames: 16_000, start: seconds(0)), input(frames: 16_000, start: seconds(5))]
        )
        #expect(texts(results) == ["go go stop now", " Again."])
        let words = timedWords(results[0].text)
        #expect(words.map(\.text) == ["go", "now"])
        #expect(words.map(\.range.start) == [seconds(0.3), seconds(0.7)])
        #expect(timedWords(results[1].text).isEmpty)
    }

    /// Google's byte indices place a word in its text block, whatever its spelling,
    /// and a word without usable indices is found by its spelling.
    @Test func placesWordsByTheirByteIndices() async throws {
        func word(_ text: String, _ time: Int, _ indices: String = "") -> String {
            #"{"type": "word_info", "text": "\#(text)", "start_offset": "0.\#(time)s", "end_offset": "0.\#(time)5s"\#(indices)}"#
        }
        func indices(_ start: Int, _ end: Int) -> String {
            #", "start_index": \#(start), "end_index": \#(end)"#
        }
        func block(_ text: String, _ words: String...) -> String {
            #"{"type": "text", "text": "\#(text)", "annotations": [\#(words.joined(separator: ","))]}"#
        }
        func timed(_ blocks: String...) async throws -> [String] {
            let server = StubServer()
            server.enqueueJSON(
                #"{"status": "completed", "steps": [{"type": "model_output", "content": [\#(blocks.joined(separator: ","))]}]}"#
            )
            let results = try await transcribe(
                model(server),
                attributeOptions: [.audioTimeRange],
                [input(frames: 16_000)]
            )
            let text = try #require(results.first).text
            return text.runs.compactMap { run in
                run[AttributeScopes.SpeechAttributes.TimeRangeAttribute.self].map {
                    let start = text.characters.distance(
                        from: text.startIndex,
                        to: run.range.lowerBound
                    )
                    return "\(start) \(String(text[run.range].characters)) \($0.start.seconds)"
                }
            }
        }
        #expect(try await timed(block("go go", word("go", 3, indices(3, 5)))) == ["3 go 0.3"])
        // Leading spaces are trimmed, "é" has two bytes, and "ten" is written "10".
        #expect(
            try await timed(
                block("  é go ", word("go", 1, indices(5, 7))),
                block("go 10 go", word("ten", 2, indices(3, 5)), word("go", 3, indices(6, 8)))
            ) == ["2 go 0.1", "8 10 0.2", "11 go 0.3"]
        )
        // A word without usable indices does not take the place of a later word that has them.
        #expect(
            try await timed(
                block(
                    "2 to two",
                    word("two", 1, #", "end_index": 1"#),
                    word("to", 3, indices(2, 4)),
                    word("two", 5, indices(5, 8))
                )
            ) == ["2 to 0.3", "5 two 0.5"]
        )
        // Indices outside the text, inside a character, or in the wrong order are not used.
        #expect(
            try await timed(
                block("é a b", word("a", 1, indices(3, 90)), word("b", 2, indices(1, 3)))
            ) == ["2 a 0.1", "4 b 0.2"]
        )
    }

    /// The transcript is the text of the model's output, in order;
    /// other steps and other content are not part of it.
    @Test func readsOnlyTheTextOfTheModelsOutput() async throws {
        let server = StubServer()
        server.enqueueJSON(
            #"""
            {"status": "completed", "steps": [
              {"type": "user_input", "content": "audio"},
              {"type": "model_output", "content": [
                {"type": "text", "text": "One "}, {"type": "image"}, {"type": "text", "text": "two."}
              ]},
              {"type": "model_output", "content": [{"type": "text", "text": " Three."}]}
            ]}
            """#
        )
        let results = try await transcribe(model(server), [input(frames: 16_000)])
        #expect(texts(results) == ["One two. Three."])
    }

    /// Silence, for which the model gives no text or no steps, gives no result,
    /// and the segments around it keep theirs.
    @Test(arguments: [
        GeminiFixtures.segment(""),
        #"{"status": "completed", "steps": []}"#,
        #"{"status": "completed", "steps": null}"#,
        #"{"status": "completed", "usage": {"total_output_tokens": 0}}"#,
        #"{"status": "completed", "errors": [], "usage": {"total_input_tokens": 25}}"#,
        #"{"status": "completed", "steps": [{"type": "thought", "signature": "c2ln"}]}"#,
    ])
    func givesNoResultWithoutText(silence: String) async throws {
        let server = server("First.")
        server.enqueueJSON(silence, GeminiFixtures.segment("Third."))
        let results = try await transcribe(
            model(server),
            [0, 5, 10].map { input(frames: 16_000, start: seconds($0)) }
        )
        #expect(server.requests.count == 3)
        #expect(texts(results) == ["First.", " Third."])
        #expect(results.map(\.range.start) == [seconds(0), seconds(10)])
    }

    /// Each segment has its own request, and results are spaced and stay in source order.
    @Test func sendsOneRequestPerSegment() async throws {
        let server = server("First.", "Second.")
        let results = try await transcribe(
            model(server),
            [input(frames: 16_000, start: seconds(0)), input(frames: 32_000, start: seconds(5))]
        )
        #expect(server.requests.count == 2)
        #expect(texts(results) == ["First.", " Second."])
        #expect(results.map(\.range.start) == [seconds(0), seconds(5)])
        #expect(results.map(\.range.end) == [seconds(1), seconds(7)])
    }

    // MARK: - Errors

    /// An error status fails the session with the server's status, message, and code.
    /// The codes and statuses are documented; the messages are written for the test.
    @Test(arguments: [
        (400, "invalid_request"), (401, "authentication"), (429, "rate_limit_exceeded"),
        (503, "service_unavailable"),
    ])
    func reportsErrorStatuses(status: Int, code: String) async throws {
        let server = StubServer()
        let body = GeminiFixtures.error(code: code, message: "Rejected \(Self.key).")
        server.enqueueJSON(body, status: status)
        let failure = try await #require(throws: GeminiSpeechModelError.self) {
            try await transcribe(
                model(server),
                [input(frames: 16_000, start: seconds(0)), input(frames: 16_000, start: seconds(5))]
            )
        }
        #expect(failure.kind == .httpError)
        #expect(failure.statusCode == status)
        #expect(failure.code == code)
        #expect(failure.message == "Rejected [redacted].")
        #expect(!String(decoding: try #require(failure.body), as: UTF8.self).contains(Self.key))
        #expect(!String(describing: failure).contains(Self.key))
        #expect(failure.localizedDescription.contains("status \(status)"))
        #expect(server.requests.count == 1)
    }

    /// An interaction that is not completed fails instead of giving a partial transcript.
    @Test func rejectsAnInteractionThatIsNotCompleted() async throws {
        func failure(_ body: String) async throws -> GeminiSpeechModelError {
            let server = StubServer()
            server.enqueueJSON(body)
            return try await #require(throws: GeminiSpeechModelError.self) {
                try await transcribe(model(server), [input(frames: 16_000)])
            }
        }
        let incomplete = try await failure(
            GeminiFixtures.segment("Hello").replacing("completed", with: "incomplete")
        )
        #expect(incomplete.kind == .incompleteInteraction)
        #expect(incomplete.statusCode == 200)
        #expect(incomplete.message == "The interaction's status is incomplete.")
        #expect(incomplete.body != nil)

        let failed = try await failure(
            #"{"status": "failed", "errors": [{"code": "api_error", "message": "Bad \#(Self.key)"}]}"#
        )
        #expect(failed.kind == .incompleteInteraction)
        #expect(failed.message == "Bad [redacted]")
        #expect(failed.code == "api_error")
        #expect(!String(decoding: try #require(failed.body), as: UTF8.self).contains(Self.key))
    }

    /// A completed answer without text is not silence
    /// when it lists an error or reports tokens for text that it does not have.
    @Test(arguments: [
        "", #""steps": [], "#, #""steps": [{"type": "thought", "signature": "c2ln"}], "#,
        #""steps": [{"type": "model_output", "content": [{"type": "text", "text": ""}]}], "#,
    ])
    func rejectsACompletedInteractionWithoutItsText(steps: String) async throws {
        for (rest, message, code) in [
            (
                #""usage": {"total_output_tokens": 12}"#,
                "The completed interaction has no text, but it reports 12 output tokens.", nil
            ),
            (
                #""errors": [{"code": "api_error", "message": "Bad \#(Self.key)"}]"#,
                "The completed interaction has no text, but it lists an error: Bad [redacted]",
                "api_error"
            ),
            (
                #""errors": [{"code": 13}]"#,
                "The completed interaction has no text, but it lists an error.", nil
            ),
            (
                #""errors": "Bad""#,
                "The completed interaction has no text, but it lists an error.", nil
            ),
        ] as [(String, String, String?)] {
            let server = StubServer()
            server.enqueueJSON(#"{"status": "completed", \#(steps)\#(rest)}"#)
            let failure = await #expect(throws: GeminiSpeechModelError.self) {
                try await transcribe(model(server), [input(frames: 16_000)])
            }
            #expect(failure?.kind == .incompleteInteraction)
            #expect(failure?.statusCode == 200)
            #expect(failure?.message == message)
            #expect(failure?.code == code)
            #expect(failure?.body != nil)
        }
    }

    @Test(arguments: [
        #"{"text": "Hello."}"#, #"{"status": "completed", "steps": "none"}"#, "Hello.",
        #"{"status": "completed", "steps": [{"type": "model_output", "content": [{"type": "text"}]}]}"#,
    ])
    func reportsAnUnreadableAnswer(body: String) async throws {
        let server = StubServer()
        server.enqueueJSON(body)
        let failure = try await #require(throws: GeminiSpeechModelError.self) {
            try await transcribe(model(server), [input(frames: 16_000)])
        }
        #expect(failure.kind == .decodingError)
        #expect(failure.statusCode == 200)
        #expect(failure.underlyingError is DecodingError)
    }

    @Test func passesNetworkErrorsThrough() async throws {
        let server = StubServer()
        server.enqueue(.failure(.cannotConnectToHost))
        let error = try await #require(throws: URLError.self) {
            try await transcribe(model(server), [input(frames: 16_000)])
        }
        #expect(error.code == .cannotConnectToHost)
    }

    // MARK: - Capabilities

    /// Requests that the model's capabilities exclude fail before a request.
    @Test func rejectsUnsupportedRequestsWithoutSending() async throws {
        let server = StubServer()
        let model = model(server)
        #expect(model.capabilities.dictation == nil)
        #expect(!model.capabilities.liveInput)
        // Google calls the language codes hints.
        #expect(!model.capabilities.languageControl)
        for configuration in [
            SpeechRecognitionConfiguration(reportingOptions: [.volatileResults]),
            SpeechRecognitionConfiguration(reportingOptions: [.fastResults]),
            SpeechRecognitionConfiguration(attributeOptions: [.transcriptionConfidence]),
            SpeechRecognitionConfiguration(transcriptionOptions: [.etiquetteReplacements]),
        ] {
            let transcriber = SpeechTranscriber(
                model: model,
                transcriptionOptions: configuration.transcriptionOptions,
                reportingOptions: configuration.reportingOptions,
                attributeOptions: configuration.attributeOptions
            )
            let analyzer = SpeechAnalyzer(modules: [transcriber])
            let error = await #expect(throws: SpeechRecognitionError.self) {
                try await analyzer.prepareToAnalyze(in: nil)
            }
            #expect(error?.kind == .unsupportedConfiguration)
            await analyzer.cancelAndFinishNow()
        }
        let dictation = await #expect(throws: SpeechRecognitionError.self) {
            try await model.makeExecutor().prepare(
                .init(request: .dictation(.init()), audioFormat: AudioFormats.monoFloat16k)
            )
        }
        #expect(dictation?.message == "GeminiSpeechModel does not support DictationTranscriber.")
        #expect(server.requests.isEmpty)
    }

    @Test(arguments: [.zero, .seconds(5), .seconds(1_801), .seconds(Int64.max)] as [Duration])
    func rejectsInvalidSegmentLengths(duration: Duration) async throws {
        let server = StubServer()
        let model = model(server, options: .init(maximumSegmentDuration: duration))
        #expect(await model.diagnostics().computeConfiguration.contains("unusable options"))
        let error = await #expect(throws: SpeechRecognitionError.self) {
            try await transcribe(model, [input(frames: 16_000)])
        }
        #expect(error?.kind == .unsupportedConfiguration)
        #expect(server.requests.isEmpty)
    }

    /// The request for the longest segment is smaller than the 100 MB that Google accepts,
    /// with a full vocabulary of long terms.
    @Test func fitsTheLongestSegmentInOneRequest() throws {
        let options = GeminiSpeechModel.Options(
            maximumSegmentDuration: GeminiSpeechModel.Options.supportedSegmentDurations.upperBound
        )
        let model = model(StubServer(), options: options)
        #expect(model.maximumSegmentSamples == 1_800 * 16_000)
        // The size of the body grows by a constant for each sample.
        func size(seconds: Int, terms: Int) throws -> Int {
            let request = try model.client.makeRequest(
                [Float](repeating: 0.25, count: seconds * 16_000),
                vocabulary: Array(repeating: String(repeating: "x", count: 100), count: terms),
                timesWords: true,
                key: Self.key
            )
            return try #require(request.httpBody).count
        }
        let short = try size(seconds: 3, terms: 1_000)
        let perSecond = try (size(seconds: 6, terms: 1_000) - short) / 3
        #expect(short + 1_797 * perSecond < 78_000_000)
    }

    @Test func describesTheServerWithoutCredentials() async throws {
        let model = GeminiSpeechModel(
            baseURL: URL(string: "https://user:secret@example.com/?key=secret")!,
            apiKey: Self.key,
            model: "gemini-transcribe-1",
            language: Locale.Language(identifier: "fr-CA")
        )
        let request = SpeechRecognitionRequest.transcription(.init(attributeOptions: [.audioTimeRange]))
        #expect(await model.availability(for: request) == .available)
        #expect(await model.assetStatus(for: request) == .installed)
        #expect(await model.assetStatus(for: .dictation(.init())) == .unsupported)
        let diagnostics = await model.diagnostics()
        #expect(diagnostics.modelID == "gemini-transcribe-1")
        #expect(diagnostics.modelRepository == "https://example.com/")
        // Google can answer in another language, so the hint is not the language in effect.
        #expect(diagnostics.effectiveLocale == nil)
        let encoded = String(decoding: try JSONEncoder().encode(diagnostics), as: UTF8.self)
        #expect(!encoded.contains("secret"))
        #expect(!encoded.contains(Self.key))
        #expect(!String(reflecting: model).contains(Self.key))
    }
}
