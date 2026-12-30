import AVFoundation
import CoreMedia
import Foundation
import Speech
import Synchronization
import Testing

@testable import AnySpeechRecognizer

struct OpenAISpeechModelTests: HostedModelTests {
    static let key = "sk-test-0123456789abcdef"

    func model(
        _ server: StubServer,
        apiKey: String? = nil,
        model: String = "whisper-1",
        language: Locale.Language? = nil,
        options: OpenAISpeechModel.Options = .init()
    ) -> OpenAISpeechModel {
        OpenAISpeechModel(
            baseURL: server.baseURL,
            apiKey: apiKey,
            model: model,
            language: language,
            options: options,
            session: server.session
        )
    }

    // MARK: - Requests

    /// A request is multipart form data with the model, the response format,
    /// and the segment as a 16 kHz mono 16-bit WAV file.
    @Test func sendsAMultipartRequest() async throws {
        let server = StubServer()
        let results = try await transcribe(model(server), [input(frames: 32_000)])
        #expect(texts(results) == ["Hello."])
        let request = try #require(server.requests.first)
        #expect(server.requests.count == 1)
        #expect(request.method == "POST")
        #expect(request.url.absoluteString == "https://\(server.host)/v1/audio/transcriptions")
        #expect(request.headers["Accept"] == "application/json")
        #expect(request.headers["Content-Type"]?.hasPrefix("multipart/form-data; boundary=") == true)
        #expect(request.fields.map(\.name) == ["model", "response_format", "file"])
        #expect(request.field("model") == "whisper-1")
        #expect(request.field("response_format") == "json")
        let file = try #require(request.fields.last)
        #expect(file.filename == "audio.wav")
        #expect(file.contentType == "audio/wav")
        let wav = file.data
        #expect(wav.count == 44 + 2 * 32_000)
        #expect(String(decoding: wav[0 ..< 4], as: UTF8.self) == "RIFF")
        #expect(String(decoding: wav[8 ..< 16], as: UTF8.self) == "WAVEfmt ")
        func integer<T: FixedWidthInteger>(_ type: T.Type, at offset: Int) -> T {
            wav[offset ..< offset + MemoryLayout<T>.size].withUnsafeBytes {
                T(littleEndian: $0.loadUnaligned(as: T.self))
            }
        }
        #expect(integer(UInt16.self, at: 20) == 1)  // PCM
        #expect(integer(UInt16.self, at: 22) == 1)  // mono
        #expect(integer(UInt32.self, at: 24) == 16_000)
        #expect(integer(UInt16.self, at: 34) == 16)
        #expect(integer(UInt32.self, at: 40) == 2 * 32_000)
        // The input's Int16 value 8192 is a quarter of full scale.
        #expect(abs(Int(integer(Int16.self, at: 44)) - 8_192) <= 1)
    }

    /// The whole body of a request, up to the audio, for a model that is not OpenAI's `gpt-transcribe`:
    /// the fields' names, order, values, and line breaks do not change.
    /// `languages[]` and `keywords[]` are extra fields for these models.
    @Test(arguments: [
        ("whisper-1", true), ("gpt-4o-transcribe", false), ("microsoft/mai-transcribe-2.5", true),
        ("gpt-transcribe/other", true), ("my-gpt-transcribe", true), ("openai/gpt-transcribe", false),
    ])
    func keepsTheBodyForOtherModels(identifier: String, timesWords: Bool) async throws {
        let server = StubServer()
        let model = OpenAISpeechModel(
            baseURL: server.baseURL,
            model: identifier,
            language: Locale.Language(identifier: "zh-Hant-HK"),
            options: .init(temperature: 0.2, extraFields: ["languages[]": "fr", "keywords[]": "<k>"]),
            session: server.session
        )
        let context = AnalysisContext()
        context.contextualStrings[.general] = ["a<b>", "", "c\r\nd"]
        _ = try await transcribe(
            model,
            attributeOptions: timesWords ? [.audioTimeRange] : [],
            context: context,
            [input(frames: 16_000)]
        )
        let request = try #require(server.requests.first)
        let boundary = try #require(request.headers["Content-Type"]?.split(separator: "=").last)
        var fields = [
            ("model", identifier), ("language", "zh"), ("prompt", "a<b>, c\r\nd"),
            ("response_format", timesWords ? "verbose_json" : "json"),
        ]
        if timesWords { fields.append(("timestamp_granularities[]", "word")) }
        fields += [("temperature", "0.2"), ("keywords[]", "<k>"), ("languages[]", "fr")]
        var expected = fields.map { name, value in
            "--\(boundary)\r\nContent-Disposition: form-data; name=\"\(name)\"\r\n\r\n\(value)\r\n"
        }.joined()
        expected += "--\(boundary)\r\nContent-Disposition: form-data; name=\"file\"; filename=\"audio.wav\"\r\n"
        expected += "Content-Type: audio/wav\r\n\r\nRIFF"
        #expect(request.body.starts(with: Data(expected.utf8)))
    }

    /// A base URL with or without a trailing slash reaches the same endpoint.
    @Test func appendsTheEndpointToTheBaseURL() {
        let withSlash = OpenAISpeechModel(baseURL: URL(string: "http://localhost:8080/v1/")!, model: "m")
        let without = OpenAISpeechModel(baseURL: URL(string: "http://localhost:8080/v1")!, model: "m")
        #expect(withSlash.client.url.absoluteString == "http://localhost:8080/v1/audio/transcriptions")
        #expect(without.client.url == withSlash.client.url)
        #expect(OpenAISpeechModel(model: "m").baseURL == OpenAISpeechModel.defaultBaseURL)
    }

    @Test func sendsTheAPIKeyAsABearerToken() async throws {
        let server = StubServer()
        _ = try await transcribe(model(server, apiKey: Self.key), [input(frames: 16_000)])
        #expect(server.requests.first?.headers["Authorization"] == "Bearer \(Self.key)")
    }

    /// A local server needs no key: `nil` and an empty key send no `Authorization` header.
    @Test(arguments: [nil, ""] as [String?])
    func sendsNoAuthorizationWithoutAKey(key: String?) async throws {
        let server = StubServer()
        _ = try await transcribe(model(server, apiKey: key), [input(frames: 16_000)])
        let request = try #require(server.requests.first)
        #expect(request.headers["Authorization"] == nil)
    }

    /// The model evaluates the key for each request, so a caller can supply a new one
    /// between two requests of one session.
    @Test func evaluatesTheKeyForEachRequest() async throws {
        let server = StubServer()
        let keys = Mutex(["first", "second"])
        let model = OpenAISpeechModel(
            baseURL: server.baseURL,
            apiKey: keys.withLock { $0.removeFirst() },
            model: "m",
            session: server.session
        )
        // A gap ends the first segment, so one executor sends two requests.
        let results = try await transcribe(
            model,
            [input(frames: 16_000, start: seconds(0)), input(frames: 16_000, start: seconds(5))]
        )
        #expect(results.count == 2)
        #expect(server.requests.map { $0.headers["Authorization"] } == ["Bearer first", "Bearer second"])
    }

    /// The language is sent as its ISO 639-1 code.
    @Test(arguments: [("de", "de"), ("en-US", "en"), ("deu", "de"), ("yue", "yue")])
    func sendsTheLanguageCode(identifier: String, code: String) async throws {
        let server = StubServer()
        let language = Locale.Language(identifier: identifier)
        _ = try await transcribe(model(server, language: language), [input(frames: 16_000)])
        #expect(server.requests.first?.field("language") == code)
    }

    @Test func omitsTheLanguageForDetection() async throws {
        let server = StubServer()
        _ = try await transcribe(model(server), [input(frames: 16_000)])
        let request = try #require(server.requests.first)
        #expect(request.field("model") == "whisper-1")
        #expect(request.field("language") == nil)
    }

    /// The analysis context's contextual strings become the prompt.
    @Test func sendsContextualStringsAsThePrompt() async throws {
        let server = StubServer()
        let context = AnalysisContext()
        context.contextualStrings[.general] = ["AnySpeechRecognizer", "Parakeet"]
        _ = try await transcribe(model(server), context: context, [input(frames: 16_000)])
        #expect(server.requests.first?.field("prompt") == "AnySpeechRecognizer, Parakeet")
    }

    /// `setContext(_:)` changes the prompt of later requests.
    @Test func updatesThePromptWithTheContext() async throws {
        let server = StubServer()
        let executor = HostedTranscriptionExecutor(model: model(server))
        let first = AnalysisContext()
        first.contextualStrings[.general] = ["first"]
        try await executor.prepare(
            .init(
                request: .transcription(.init()),
                audioFormat: AudioFormats.monoFloat16k,
                context: first
            )
        )
        #expect(await executor.contextualStrings == ["first"])
        let second = AnalysisContext()
        second.contextualStrings[.general] = ["second"]
        try await executor.setContext(second)
        _ = try await run(executor, [try buffer(count: 16_000, start: 0)])
        #expect(server.requests.map { $0.field("prompt") } == ["second"])
        try await executor.setContext(AnalysisContext())
        #expect(await executor.contextualStrings.isEmpty)
    }

    @Test func sendsTemperatureAndExtraFields() async throws {
        let server = StubServer()
        let options = OpenAISpeechModel.Options(
            temperature: 0.2,
            extraFields: ["provider": "fast", "chunking_strategy": "auto"]
        )
        _ = try await transcribe(model(server, options: options), [input(frames: 16_000)])
        let request = try #require(server.requests.first)
        #expect(request.field("temperature") == "0.2")
        #expect(request.field("provider") == "fast")
        #expect(request.field("chunking_strategy") == "auto")
        #expect(request.fields.last?.name == "file")
    }

    /// Accepted extra field names reach the server exactly as written, each in its own field.
    @Test func sendsExtraFieldNamesExactly() async throws {
        let server = StubServer()
        let names = ["vendor.option", "x-vendor_mode", "list[]", "list[0]", "Mode", "mode", "A1"]
        let fields = Dictionary(uniqueKeysWithValues: names.map { ($0, "value of \($0)") })
        _ = try await transcribe(
            model(server, options: .init(extraFields: fields)),
            [input(frames: 16_000)]
        )
        let request = try #require(server.requests.first)
        let body = String(decoding: request.body, as: UTF8.self)
        for name in names {
            #expect(body.contains("Content-Disposition: form-data; name=\"\(name)\"\r\n\r\n"))
            #expect(request.fields.filter { $0.name == name }.count == 1)
            #expect(request.field(name) == "value of \(name)")
        }
    }

    // MARK: - gpt-transcribe

    /// `gpt-transcribe` takes `languages[]` and a `keywords[]` field for each contextual string,
    /// and an extra field can add a `prompt`.
    @Test(arguments: ["gpt-transcribe", "gpt-transcribe-2027-01-15"])
    func sendsTheFieldsOfGPTTranscribe(identifier: String) async throws {
        let server = StubServer()
        server.enqueueJSON(#"{"text":"Bonjour.","languages":[{"code":"fr"}]}"#)
        let context = AnalysisContext()
        context.contextualStrings[.general] = ["AC-42", "premium plan, billing"]
        let results = try await transcribe(
            model(
                server,
                model: identifier,
                language: Locale.Language(identifier: "fr-CA"),
                options: .init(temperature: 0.2, extraFields: ["prompt": "A support call."])
            ),
            context: context,
            [input(frames: 16_000)]
        )
        #expect(texts(results) == ["Bonjour."])
        let request = try #require(server.requests.first)
        #expect(
            request.fields.dropLast().map { [$0.name, String(decoding: $0.data, as: UTF8.self)] } == [
                ["model", identifier], ["languages[]", "fr"], ["keywords[]", "AC-42"],
                ["keywords[]", "premium plan, billing"], ["response_format", "json"],
                ["temperature", "0.2"], ["prompt", "A support call."],
            ]
        )
        #expect(request.fields.last?.name == "file")
    }

    /// Without a language and contextual strings, `gpt-transcribe` gets no field for them.
    @Test func omitsTheContextOfGPTTranscribe() async throws {
        let server = StubServer()
        _ = try await transcribe(model(server, model: "gpt-transcribe"), [input(frames: 16_000)])
        #expect(server.requests.first?.fields.map(\.name) == ["model", "response_format", "file"])
    }

    /// `gpt-transcribe` takes ISO 639-1 codes, some ISO 639-3 codes such as `yue`,
    /// and `zh-cn`, `zh-tw`, and `zh-hk`, but no code with a script.
    @Test(arguments: [
        ("en-US", "en"), ("deu", "de"), ("yue", "yue"), ("yue-Hant-HK", "yue"), ("zh-yue", "yue"),
        ("zh", "zh"), ("cmn", "cmn"), ("zh-Latn", "zh"),
        ("zh-min-nan", "zh"), ("zh-cmn-Hant", "zh"),
        ("zh-CN", "zh-cn"), ("zh-Hans", "zh-cn"), ("zh-SG", "zh-cn"), ("zh-Hans-HK", "zh-cn"),
        ("cmn-Hans-CN", "zh-cn"),
        ("zh-TW", "zh-tw"), ("zh-Hant", "zh-tw"), ("zh_Hant_TW", "zh-tw"), ("cmn-TW", "zh-tw"),
        ("zh-HK", "zh-hk"), ("zh-Hant-HK", "zh-hk"), ("zh-MO", "zh-hk"),
    ])
    func sendsTheLanguageCodeOfGPTTranscribe(identifier: String, code: String) async throws {
        let server = StubServer()
        let model = model(
            server,
            model: "gpt-transcribe",
            language: Locale.Language(identifier: identifier)
        )
        _ = try await transcribe(model, [input(frames: 16_000)])
        let request = try #require(server.requests.first)
        #expect(request.field("languages[]") == code)
        #expect(request.field("language") == nil)
        #expect(await model.diagnostics().effectiveLocale == code)
    }

    /// OpenAI rejects a request with `<`, `>`, or a line break in a keyword,
    /// so a space takes their place, and a string without anything else is not sent.
    @Test(arguments: [
        ("a<b", "a b"), ("vector<int>", "vector int"), ("<name>", "name"), ("two\r\nlines", "two lines"),
        ("a\rb\nc", "a b c"), ("a\u{2028}b", "a b"), ("Zoë & Søn, \"x\"", "Zoë & Søn, \"x\""),
        ("two  spaces", "two  spaces"), ("", nil), ("<>\r\n", nil), (" ", nil), ("< >", nil),
    ])
    func correctsKeywords(string: String, keyword: String?) async throws {
        let server = StubServer()
        let context = AnalysisContext()
        context.contextualStrings[.general] = [string, "last"]
        _ = try await transcribe(
            model(server, model: "gpt-transcribe"),
            context: context,
            [input(frames: 16_000)]
        )
        let keywords = server.requests.first?.fields.filter { $0.name == "keywords[]" }
            .map { String(decoding: $0.data, as: UTF8.self) }
        #expect(keywords == [keyword, "last"].compactMap(\.self))
        #expect(server.requests.first?.field("prompt") == nil)
    }

    /// An extra `languages[]` or `keywords[]` field adds a value to the list, exactly as written,
    /// and it is the only value without a language or contextual strings.
    @Test func addsExtraValuesToTheListsOfGPTTranscribe() async throws {
        let server = StubServer()
        let options = OpenAISpeechModel.Options(
            extraFields: ["languages[]": "zh-Hant", "keywords[]": "a<b>"]
        )
        let context = AnalysisContext()
        context.contextualStrings[.general] = ["AC-42"]
        _ = try await transcribe(
            model(
                server,
                model: "gpt-transcribe",
                language: Locale.Language(identifier: "fr"),
                options: options
            ),
            context: context,
            [input(frames: 16_000)]
        )
        _ = try await transcribe(
            model(server, model: "gpt-transcribe", options: options),
            [input(frames: 16_000)]
        )
        let values = server.requests.map { request in
            ["languages[]", "keywords[]"].map { name in
                request.fields.filter { $0.name == name }.map { String(decoding: $0.data, as: UTF8.self) }
            }
        }
        #expect(values == [[["fr", "zh-Hant"], ["AC-42", "a<b>"]], [["zh-Hant"], ["a<b>"]]])
    }

    /// Only `gpt-transcribe` leaves `prompt` to the caller.
    /// Every model takes `languages[]` and `keywords[]` as extra fields, and none takes `language`.
    @Test func reservesTheFieldsOfEachModel() async throws {
        let server = StubServer()
        let shared = ["file", "model", "language", "response_format", "timestamp_granularities[]", "temperature"]
        let lists = ["languages[]", "keywords[]"]
        for (identifier, reserved, free) in [
            ("gpt-transcribe", shared, lists + ["prompt"]),
            ("openai/gpt-transcribe", shared + ["prompt"], lists),
            ("gpt-4o-transcribe", shared + ["prompt"], lists),
            ("whisper-1", shared + ["prompt"], lists),
        ] {
            for name in reserved {
                let model = model(server, model: identifier, options: .init(extraFields: [name: "value"]))
                let error = await #expect(throws: SpeechRecognitionError.self, "\(identifier) \(name)") {
                    try await transcribe(model, [input(frames: 16_000)])
                }
                #expect(error?.kind == .unsupportedConfiguration)
                let message =
                    identifier == "gpt-transcribe" && name == "language"
                    ? "Set the model's `language` instead of the extra field `language`."
                    : "Extra fields cannot replace the fields that the model sends: \(name)."
                #expect(error?.localizedDescription.contains(message) == true, "\(identifier) \(name)")
            }
            #expect(server.requests.isEmpty)
            for name in free {
                let server = StubServer()
                let model = model(server, model: identifier, options: .init(extraFields: [name: "value"]))
                _ = try await transcribe(model, [input(frames: 16_000)])
                #expect(server.requests.first?.field(name) == "value", "\(identifier) \(name)")
            }
        }
    }

    // MARK: - Responses

    /// Without `audioTimeRange`, requests ask for `json` and results have no times.
    @Test func asksForJSONWithoutTimes() async throws {
        let server = StubServer()
        server.enqueueJSON(#"{"text":" Hello, world."}"#)
        let results = try await transcribe(model(server), [input(frames: 32_000, start: seconds(3))])
        let request = try #require(server.requests.first)
        #expect(request.field("response_format") == "json")
        #expect(request.field("timestamp_granularities[]") == nil)
        #expect(texts(results) == ["Hello, world."])
        #expect(timedWords(results[0].text).isEmpty)
        #expect(results[0].range == CMTimeRange(start: seconds(3), end: seconds(5)))
        #expect(results[0].isFinal)
    }

    /// With `audioTimeRange`, requests ask for `verbose_json` with word times,
    /// and each word's time is on its run, on the source timeline.
    @Test func timesWordsFromVerboseJSON() async throws {
        let server = StubServer()
        server.enqueueJSON(
            #"""
            {"text": "Hello, world! It's 10 o'clock.", "words": [
              {"word": "Hello", "start": 0.1, "end": 0.4},
              {"word": "world", "start": 0.5, "end": 0.9},
              {"word": "it's", "start": 1.0, "end": 1.2},
              {"word": "ten", "start": 1.2, "end": 1.4},
              {"word": "o'clock", "start": 1.4, "end": 1.9}
            ]}
            """#
        )
        let results = try await transcribe(
            model(server),
            attributeOptions: [.audioTimeRange],
            [input(frames: 32_000, start: seconds(2))]
        )
        let request = try #require(server.requests.first)
        #expect(request.field("response_format") == "verbose_json")
        #expect(request.field("timestamp_granularities[]") == "word")
        #expect(texts(results) == ["Hello, world! It's 10 o'clock."])
        let words = timedWords(results[0].text)
        // "ten" does not match "10", so "10" keeps its text without a time.
        #expect(words.map(\.text) == ["Hello", "world", "It's", "o'clock"])
        #expect(words[0].range == CMTimeRange(start: seconds(2.1), end: seconds(2.4)))
        #expect(words[3].range == CMTimeRange(start: seconds(3.4), end: seconds(3.9)))
        #expect(results[0].range == CMTimeRange(start: seconds(2), end: seconds(4)))
    }

    /// A server that answers `verbose_json` without words gives results with the segment's range.
    @Test func keepsTheSegmentRangeWithoutWords() async throws {
        let server = StubServer()
        server.enqueueJSON(#"{"text":"Hello.","duration":1.0,"segments":[]}"#)
        let results = try await transcribe(
            model(server),
            attributeOptions: [.audioTimeRange],
            [input(frames: 16_000, start: seconds(1))]
        )
        #expect(texts(results) == ["Hello."])
        #expect(timedWords(results[0].text).isEmpty)
        #expect(results[0].range == CMTimeRange(start: seconds(1), end: seconds(2)))
    }

    /// Times are clamped to the segment, and a word that starts before the one before it,
    /// or ends before it starts, has no time.
    @Test func dropsInvalidWordTimes() {
        let range = CMTimeRange(start: seconds(10), end: seconds(12))
        let text = HostedWordTiming.attributedText(
            "one two three four",
            words: [
                .init(word: "one", start: -0.5, end: 0.2),
                .init(word: "two", start: 1.0, end: 0.5),
                .init(word: "three", start: 1.5, end: 3.0),
                .init(word: "four", start: 1.0, end: 1.1),
            ],
            range: range
        )
        #expect(String(text.characters) == "one two three four")
        let words = timedWords(text)
        #expect(words.map(\.text) == ["one", "three"])
        #expect(words[0].range == CMTimeRange(start: seconds(10), end: seconds(10.2)))
        #expect(words[1].range == CMTimeRange(start: seconds(11.5), end: seconds(12)))
        #expect(throws: Never.self) { try validateTiming(in: text, range: range) }
    }

    /// Matching ignores case, punctuation, and diacritics, does not match inside a word,
    /// and skips at most three words of the text.
    @Test func matchesWordsToText() {
        let text = "Café — the cat's hat; a cathedral, ok?"
        let matches = HostedWordTiming.matches(
            of: ["cafe", "the", "cat's", "at", "a", "cathedral", "OK"],
            in: text
        )
        let matched = matches.map { $0.map { String(text[$0]) } }
        #expect(matched == ["Café", "the", "cat's", nil, "a", "cathedral", "ok"])

        let far = "one two three four five six"
        #expect(HostedWordTiming.matches(of: ["six"], in: far) == [nil])
        #expect(HostedWordTiming.matches(of: ["four"], in: far).map { $0.map { String(far[$0]) } } == ["four"])
    }

    /// Words of unspaced scripts match inside the text.
    @Test func matchesWordsOfUnspacedScripts() {
        let text = "今日は、いい天気です。"
        let matches = HostedWordTiming.matches(of: ["今日", "は", "いい", "天気", "です"], in: text)
        #expect(matches.map { $0.map { String(text[$0]) } } == ["今日", "は", "いい", "天気", "です"])
    }

    /// Text that the server ends or starts with spaces is trimmed,
    /// and results after the first are separated with a space.
    @Test func spacesResults() async throws {
        let server = StubServer()
        server.enqueueJSON(#"{"text":" First. "}"#, #"{"text":"  "}"#, #"{"text":"Second."}"#)
        let results = try await transcribe(
            model(server),
            [
                input(frames: 16_000, start: seconds(0)),
                input(frames: 16_000, start: seconds(5)),
                input(frames: 16_000, start: seconds(10)),
            ]
        )
        #expect(server.requests.count == 3)
        #expect(texts(results) == ["First.", " Second."])
    }

    /// The combined transcript of three responses.
    func combinedTranscript(_ responses: [String]) async throws -> String {
        let server = StubServer()
        for text in responses {
            server.enqueueJSON(String(decoding: try JSONEncoder().encode(["text": text]), as: UTF8.self))
        }
        let results = try await transcribe(
            model(server),
            responses.indices.map { input(frames: 16_000, start: seconds(5 * Double($0))) }
        )
        #expect(server.requests.count == responses.count)
        return texts(results).joined()
    }

    /// A space that a response sends at the boundary separates the words around it,
    /// and without one, words are separated unless the boundary is in a script
    /// that writes words without spaces. Full-width Latin letters are spaced.
    @Test func separatesWordsBetweenResponses() async throws {
        #expect(try await combinedTranscript(["ＦＯＯ ", " ＢＡＲ", "ＢＡＺ"]) == "ＦＯＯ ＢＡＲ ＢＡＺ")
        #expect(try await combinedTranscript(["one ", "two", "three."]) == "one two three.")
        #expect(try await combinedTranscript(["今日は", "いい天気", "です。"]) == "今日はいい天気です。")
        #expect(try await combinedTranscript(["สวัสดี", "ครับ", " ok"]) == "สวัสดีครับ ok")
        #expect(try await combinedTranscript(["ｺﾝﾆﾁﾊ", "ｾｶｲ", "你好！"]) == "ｺﾝﾆﾁﾊｾｶｲ你好！")
        #expect(try await combinedTranscript(["你好！", "Hello", "world"]) == "你好！Hello world")
        // A full-width symbol between words is spaced as a Latin symbol is.
        #expect(try await combinedTranscript(["Ａ", "＋", "Ｂ"]) == "Ａ ＋ Ｂ")
        #expect(try await combinedTranscript(["１", "＝", "１"]) == "１ ＝ １")
    }

    // MARK: - Segments

    /// Long input is cut at quiet points into one request and one result per segment,
    /// and times stay on the source timeline across segments, gaps, and the input's start.
    @Test func keepsSegmentsOnTheSourceTimeline() async throws {
        let server = StubServer()
        for index in 0 ..< 4 {
            server.enqueueJSON(#"{"text":"Part \#(index).","words":[{"word":"Part","start":0.5,"end":1.0}]}"#)
        }
        let options = OpenAISpeechModel.Options(maximumSegmentDuration: .seconds(10))
        let executor = HostedTranscriptionExecutor(model: model(server, options: options))
        try await executor.prepare(
            .init(
                request: .transcription(.init(attributeOptions: [.audioTimeRange])),
                audioFormat: AudioFormats.monoFloat16k
            )
        )
        // Loud audio with quiet windows 8 and 16 seconds after its start, at 2 seconds,
        // and then 3 seconds after a gap.
        var samples = [Float](repeating: 0.5, count: 25 * 16_000)
        for start in [8 * 16_000, 16 * 16_000] {
            samples.replaceSubrange(start ..< start + 1_600, with: repeatElement(0, count: 1_600))
        }
        let received = try await run(
            executor,
            [
                try buffer(samples[..<(12 * 16_000)], start: 2),
                try buffer(samples[(12 * 16_000)...], start: 14),
                try buffer(repeatElement(Float(0.5), count: 3 * 16_000), start: 42),
            ]
        )
        #expect(received.map { String($0.text.characters) } == ["Part 0.", " Part 1.", " Part 2.", " Part 3."])
        #expect(received.map(\.range.start.seconds) == [2, 10, 18, 42])
        #expect(received.map(\.range.end.seconds) == [10, 18, 27, 45])
        #expect(received.allSatisfy { $0.isFinal })
        let starts = received.flatMap { timedWords($0.text) }.map(\.range.start.seconds)
        #expect(starts == [2.5, 10.5, 18.5, 42.5])
        let sizes = server.requests.compactMap { $0.fields.last?.data.count }
        #expect(sizes == [8, 8, 9, 3].map { 44 + 2 * 16_000 * $0 })
    }

    /// A segment shorter than 0.1 seconds is not sent.
    @Test func skipsVeryShortSegments() async throws {
        let server = StubServer()
        let results = try await transcribe(model(server), [input(frames: 800)])
        #expect(results.isEmpty)
        #expect(server.requests.isEmpty)
    }

    // MARK: - Errors

    /// An error status becomes a backend failure with the server's status and message.
    @Test(
        arguments: [
            (
                400,
                #"{"error":{"message":"Unsupported value: 'verbose_json'","type":"invalid_request_error","code":"unsupported_value"}}"#,
                "Unsupported value: 'verbose_json'", "unsupported_value"
            ),
            (
                401,
                #"{"error":{"message":"Incorrect API key provided.","type":"invalid_request_error","code":"invalid_api_key"}}"#,
                "Incorrect API key provided.", "invalid_api_key"
            ),
            (
                413,
                #"{"error":{"message":"Maximum content size limit exceeded.","type":"invalid_request_error","code":null}}"#,
                "Maximum content size limit exceeded.", "invalid_request_error"
            ),
            (
                429, #"{"error":{"message":"Rate limit reached.","type":"requests","code":"rate_limit_exceeded"}}"#,
                "Rate limit reached.", "rate_limit_exceeded"
            ),
            (500, "<html>Internal Server Error</html>", "<html>Internal Server Error</html>", nil),
            (502, #"{"detail":"Upstream timed out"}"#, "Upstream timed out", nil),
        ] as [(Int, String, String, String?)]
    )
    func reportsErrorStatuses(status: Int, body: String, message: String, code: String?) async throws {
        let server = StubServer()
        server.enqueue(.http(status: status, headers: ["Retry-After": "7"], body: Data(body.utf8)))
        let failure = try await #require(throws: OpenAISpeechModelError.self) {
            try await transcribe(model(server, apiKey: Self.key), [input(frames: 16_000)])
        }
        #expect(failure.kind == .httpError)
        #expect(failure.statusCode == status)
        #expect(failure.message == message)
        #expect(failure.code == code)
        #expect(failure.headerFields["Retry-After"] == "7")
        #expect(failure.body == Data(body.utf8))
        #expect(failure.localizedDescription.contains("status \(status)"))
        #expect(failure.localizedDescription.contains(message))
        #expect(server.requests.count == 1)
    }

    /// A response larger than the limit is not read to its end or kept in the error.
    @Test(arguments: [500, 200]) func doesNotKeepAnOversizedResponse(status: Int) async throws {
        let limit = HostedResponse.maximumResponseBytes
        let failure = try await failure(
            from: .http(
                status: status,
                headers: ["Retry-After": "7"],
                body: Data(repeating: UInt8(ascii: "a"), count: limit + 1)
            )
        )
        #expect(failure.kind == (status == 200 ? .decodingError : .httpError))
        #expect(failure.statusCode == status)
        #expect(failure.headerFields["Retry-After"] == "7")
        #expect(failure.body == nil)
        #expect(failure.message == "The response is larger than \(limit) bytes.")
    }

    /// The client stops a response at the first byte over the limit.
    /// It does not wait for the end of a body that the server never ends.
    @Test(.timeLimit(.minutes(1))) func stopsAnOversizedResponseThatNeverEnds() async throws {
        let limit = HostedResponse.maximumResponseBytes
        let server = StubServer()
        server.enqueue(
            .unfinished(
                status: 500,
                headers: [:],
                body: Data(repeating: UInt8(ascii: "a"), count: limit + 1)
            )
        )
        let model = model(server, apiKey: Self.secret)
        let outcome = await finishing(within: .seconds(30)) {
            try await self.transcribe(model, [input(frames: 16_000)])
        }
        guard let outcome else {
            Issue.record("The client waited for the end of an oversized response.")
            return
        }
        let failure = try #require(throws: OpenAISpeechModelError.self) { try outcome.get() }
        #expect(failure.kind == .httpError)
        #expect(failure.statusCode == 500)
        #expect(failure.body == nil)
        await eventually { server.stoppedCount == 1 }
    }

    /// Replacing a key that the server repeats can make a body or a message
    /// larger than the limit; the error then leaves it out.
    @Test(arguments: [false, true]) func doesNotKeepARedactedBodyOverTheLimit(json: Bool)
        async throws
    {
        let limit = HostedResponse.maximumResponseBytes
        let key = "sk"
        #expect(key.count < SecretRedactor.replacement.count)
        let repeated = String(repeating: key, count: limit / key.count - 32)
        // The plain text starts with a word, because a body that starts as JSON must parse.
        let body = Data(
            (json ? #"{"error":{"message":"\#(repeated)"}}"# : "Rejected: \(repeated)").utf8
        )
        #expect(body.count <= limit)
        let server = StubServer()
        server.enqueue(.http(status: 500, headers: [:], body: body))
        let failure = try await #require(throws: OpenAISpeechModelError.self) {
            try await transcribe(model(server, apiKey: key), [input(frames: 16_000)])
        }
        #expect(failure.kind == .httpError)
        #expect(failure.statusCode == 500)
        #expect(failure.body == nil)
        #expect((failure.message ?? "").utf8.count <= 500 * SecretRedactor.replacement.count)
    }

    /// A response of exactly the limit is read and kept.
    @Test func keepsAResponseOfTheLargestSize() async throws {
        let body = Data(
            repeating: UInt8(ascii: "a"),
            count: HostedResponse.maximumResponseBytes
        )
        let failure = try await failure(from: .http(status: 500, headers: [:], body: body))
        #expect(failure.kind == .httpError)
        #expect(failure.body == body)
    }

    /// The error never contains the key, even when the server repeats it.
    @Test func redactsTheKeyFromErrors() async throws {
        let server = StubServer()
        server.enqueueJSON(
            #"{"error":{"message":"Incorrect API key provided: \#(Self.key)."}}"#,
            status: 401
        )
        let failure = try await #require(throws: OpenAISpeechModelError.self) {
            try await transcribe(model(server, apiKey: Self.key), [input(frames: 16_000)])
        }
        #expect(failure.message == "Incorrect API key provided: [redacted].")
        #expect(!String(decoding: try #require(failure.body), as: UTF8.self).contains(Self.key))
        #expect(!failure.localizedDescription.contains(Self.key))
        #expect(!String(describing: failure).contains(Self.key))
        #expect(!String(reflecting: model(server, apiKey: Self.key)).contains(Self.key))
        #expect(!(await model(server, apiKey: Self.key).diagnostics().computeConfiguration.contains(Self.key)))
    }

    @Test func reportsAnUnreadableAnswer() async throws {
        let server = StubServer()
        server.enqueueJSON(#"{"transcript":"Hello."}"#)
        let failure = try await #require(throws: OpenAISpeechModelError.self) {
            try await transcribe(model(server), [input(frames: 16_000)])
        }
        #expect(failure.kind == .decodingError)
        #expect(failure.statusCode == 200)
        #expect(failure.underlyingError is DecodingError)
    }

    /// A request that fails on the way fails the session with the session's `URLError`.
    @Test func passesNetworkErrorsThrough() async throws {
        let server = StubServer()
        server.enqueue(.failure(.cannotConnectToHost))
        let error = try await #require(throws: URLError.self) {
            try await transcribe(model(server), [input(frames: 16_000)])
        }
        #expect(error.code == .cannotConnectToHost)
        #expect(server.requests.count == 1)
    }

    /// Cancelling the analyzer cancels the request in flight.
    @Test func cancelsTheRequestInFlight() async throws {
        let server = StubServer()
        server.enqueue(.hold)
        let transcriber = SpeechTranscriber(model: model(server))
        let analyzer = SpeechAnalyzer(modules: [transcriber])
        let results = Task { try await collect(transcriber) }
        let analysis = Task {
            let (stream, continuation) = AsyncStream<AnalyzerInput>.makeStream()
            continuation.yield(input(frames: 16_000))
            continuation.finish()
            _ = try await analyzer.analyzeSequence(stream)
            try await analyzer.finalizeAndFinishThroughEndOfInput()
        }
        await eventually { server.requests.count == 1 }
        await analyzer.cancelAndFinishNow()
        await #expect(throws: CancellationError.self) { try await analysis.value }
        _ = await results.result
        await eventually { server.stoppedCount == 1 }
        #expect(server.requests.count == 1)
    }

    // MARK: - Capabilities

    /// Requests that the model's capabilities exclude fail at preparation and send nothing.
    /// Without explicit preparation, they fail before the analyzer reads input.
    @Test func rejectsUnsupportedRequestsWithoutSending() async throws {
        let server = StubServer()
        let model = model(server)
        for (reporting, attributes) in [
            ([.volatileResults], []),
            ([.fastResults], []),
            ([], [.transcriptionConfidence]),
        ] as [(Set<SpeechTranscriber.ReportingOption>, Set<SpeechTranscriber.ResultAttributeOption>)] {
            let transcriber = SpeechTranscriber(
                model: model,
                reportingOptions: reporting,
                attributeOptions: attributes
            )
            let analyzer = SpeechAnalyzer(modules: [transcriber])
            let error = await #expect(throws: SpeechRecognitionError.self) {
                try await analyzer.prepareToAnalyze(in: nil)
            }
            #expect(error?.kind == .unsupportedConfiguration)
            await analyzer.cancelAndFinishNow()
        }
        let executor = HostedTranscriptionExecutor(model: model)
        let dictation = await #expect(throws: SpeechRecognitionError.self) {
            try await executor.prepare(
                .init(request: .dictation(.init()), audioFormat: AudioFormats.monoFloat16k)
            )
        }
        #expect(dictation?.kind == .unsupportedConfiguration)
        #expect(server.requests.isEmpty)
    }

    /// Options that the model cannot send fail when the executor prepares,
    /// which for automatic preparation happens at the first buffer, before any request,
    /// and creating an executor or diagnostics with them does not trap.
    @Test(arguments: [
        OpenAISpeechModel.Options(maximumSegmentDuration: .seconds(5)),
        OpenAISpeechModel.Options(maximumSegmentDuration: .seconds(781)),
        OpenAISpeechModel.Options(maximumSegmentDuration: .seconds(Int64.max)),
        OpenAISpeechModel.Options(maximumSegmentDuration: .seconds(Int64.min)),
        OpenAISpeechModel.Options(maximumSegmentDuration: .zero),
        OpenAISpeechModel.Options(temperature: .nan),
        OpenAISpeechModel.Options(temperature: .infinity),
        OpenAISpeechModel.Options(temperature: -0.1),
        OpenAISpeechModel.Options(temperature: 1.5),
        OpenAISpeechModel.Options(extraFields: ["response_format": "text"]),
        OpenAISpeechModel.Options(extraFields: ["name\u{0}": "value"]),
        OpenAISpeechModel.Options(extraFields: ["a\r\nX-Header: b": "value"]),
        OpenAISpeechModel.Options(extraFields: ["name\u{7F}": "value"]),
        OpenAISpeechModel.Options(extraFields: ["vendor\\field": "value"]),
        OpenAISpeechModel.Options(extraFields: ["name\\": "value"]),
        OpenAISpeechModel.Options(extraFields: ["a\"b": "value"]),
        OpenAISpeechModel.Options(extraFields: ["a%22b": "value"]),
        OpenAISpeechModel.Options(extraFields: ["": "value"]),
        OpenAISpeechModel.Options(extraFields: ["two words": "value"]),
        OpenAISpeechModel.Options(extraFields: ["café": "value"]),
    ])
    func rejectsInvalidOptionsWithoutSending(options: OpenAISpeechModel.Options) async throws {
        let server = StubServer()
        let model = model(server, options: options)
        _ = model.makeExecutor()
        let diagnostics = await model.diagnostics()
        #expect(diagnostics.computeConfiguration.contains("unusable options"))
        let error = await #expect(throws: SpeechRecognitionError.self) {
            try await transcribe(model, [input(frames: 16_000)])
        }
        #expect(error?.kind == .unsupportedConfiguration)
        #expect(server.requests.isEmpty)
    }

    /// The limits of the options are valid.
    @Test(arguments: [
        OpenAISpeechModel.Options(temperature: 0, maximumSegmentDuration: .seconds(10)),
        OpenAISpeechModel.Options(temperature: 1, maximumSegmentDuration: .seconds(780)),
    ])
    func acceptsTheLimitsOfTheOptions(options: OpenAISpeechModel.Options) async throws {
        let server = StubServer()
        let results = try await transcribe(model(server, options: options), [input(frames: 16_000)])
        #expect(results.count == 1)
    }

    /// OpenAI's `gpt-transcribe` and `gpt-4o-transcribe` models answer `json` only,
    /// so a request for word times from one fails at preparation and sends nothing.
    @Test func excludesWordTimesForModelsThatDoNotReturnThem() async throws {
        let server = StubServer()
        func model(_ identifier: String) -> OpenAISpeechModel {
            OpenAISpeechModel(baseURL: server.baseURL, model: identifier, session: server.session)
        }
        let timed = SpeechRecognitionRequest.transcription(.init(attributeOptions: [.audioTimeRange]))
        for identifier in [
            "gpt-4o-transcribe", "gpt-4o-mini-transcribe", "gpt-4o-mini-transcribe-2025-12-15",
            "gpt-4o-transcribe-diarize", "openai/gpt-4o-transcribe",
            "gpt-transcribe", "openai/gpt-transcribe",
        ] {
            let model = model(identifier)
            #expect(model.capabilities.transcription?.attributeOptions == [], "\(identifier)")
            #expect(await model.assetStatus(for: timed) == .unsupported)
            #expect(await model.assetStatus(for: .transcription(.init())) == .installed)
            let analyzer = SpeechAnalyzer(
                modules: [SpeechTranscriber(model: model, attributeOptions: [.audioTimeRange])]
            )
            let error = await #expect(throws: SpeechRecognitionError.self) {
                try await analyzer.prepareToAnalyze(in: nil)
            }
            #expect(error?.kind == .unsupportedConfiguration)
            await analyzer.cancelAndFinishNow()
        }
        for identifier in ["whisper-1", "whisper-large-v3", "microsoft/mai-transcribe-2.5"] {
            #expect(
                model(identifier).capabilities.transcription?.attributeOptions == [.audioTimeRange],
                "\(identifier)"
            )
        }
        #expect(server.requests.isEmpty)
    }

    /// Availability and asset status make no request, and the model has no assets.
    @Test func reportsAvailabilityWithoutRequests() async throws {
        let server = StubServer()
        let model = model(server)
        let transcription = SpeechRecognitionRequest.transcription(.init(attributeOptions: [.audioTimeRange]))
        #expect(await model.availability(for: transcription) == .available)
        #expect(await model.availability(for: .transcription(.init())) == .available)
        #expect(await model.assetStatus(for: transcription) == .installed)
        #expect(
            await model.assetStatus(for: .transcription(.init(reportingOptions: [.volatileResults]))) == .unsupported
        )
        #expect(await model.assetStatus(for: .dictation(.init())) == .unsupported)
        #expect(try await model.assetInstallationRequest(supporting: [transcription]) == nil)
        let transcriber = SpeechTranscriber(model: model, attributeOptions: [.audioTimeRange])
        #expect(try await AssetInventory.assetInstallationRequest(supporting: [transcriber]) == nil)
        #expect(await AssetInventory.status(forModules: [transcriber]) == .installed)
        #expect(model.modelID == "whisper-1")
        #expect(server.requests.isEmpty)
    }

    @Test func describesTheServerWithoutCredentials() async {
        let model = OpenAISpeechModel(
            baseURL: URL(string: "https://user:secret@example.com/v1?key=secret")!,
            apiKey: Self.key,
            model: "whisper-1",
            language: Locale.Language(identifier: "fr-CA")
        )
        let diagnostics = await model.diagnostics()
        #expect(diagnostics.modelID == "whisper-1")
        #expect(diagnostics.modelRepository == "https://example.com/v1/")
        #expect(diagnostics.effectiveLocale == "fr")
        #expect(diagnostics.computeConfiguration.contains("segments of up to 60.0 seconds"))
        #expect(!diagnostics.computeConfiguration.contains("unusable"))
        let encoded = String(decoding: try! JSONEncoder().encode(diagnostics), as: UTF8.self)
        #expect(!encoded.contains("secret"))
        #expect(!encoded.contains(Self.key))
    }

    // MARK: - Finalization

    /// An analyzer that reads live input in 100 ms blocks, and collects its results.
    final class LiveSession: Sendable {
        let analyzer: SpeechAnalyzer
        let continuation: AsyncStream<AnalyzerInput>.Continuation
        private let received = Received()
        let analysis: Task<Void, any Error>
        let consumer: Task<Void, any Error>
        /// Reads the results of a sibling module, when the session has one.
        let siblingConsumer: Task<Void, any Error>?
        /// Whether the OpenAI module's results and the sibling's results have ended.
        let resultsEnded = Completion()
        let siblingResultsEnded = Completion()

        init(_ model: OpenAISpeechModel, sibling: SpeechTranscriber? = nil) {
            let transcriber = SpeechTranscriber(model: model)
            let analyzer = SpeechAnalyzer(modules: [transcriber] + (sibling.map { [$0] } ?? []))
            let (stream, continuation) = AsyncStream<AnalyzerInput>.makeStream()
            self.analyzer = analyzer
            self.continuation = continuation
            analysis = Task { _ = try await analyzer.analyzeSequence(stream) }
            let received = received
            let resultsEnded = resultsEnded
            consumer = Task {
                defer { resultsEnded.finish() }
                for try await result in transcriber.results { received.append(result) }
            }
            let siblingResultsEnded = siblingResultsEnded
            siblingConsumer = sibling.map { sibling in
                Task {
                    defer { siblingResultsEnded.finish() }
                    for try await _ in sibling.results {}
                }
            }
        }

        /// Sends blocks of 100 ms.
        func send(seconds: Int) { send(blocks: seconds * 10) }

        func send(blocks: Int) {
            for _ in 0 ..< blocks { continuation.yield(input(frames: 1_600)) }
        }

        var results: [SpeechTranscriber.Result] { received.all }
    }

    final class Received: Sendable {
        private let values = Mutex<[SpeechTranscriber.Result]>([])
        func append(_ result: SpeechTranscriber.Result) { values.withLock { $0.append(result) } }
        var all: [SpeechTranscriber.Result] { values.withLock { $0 } }
    }

    /// The model with a 10-second longest segment, whose cut in constant audio is at 5 seconds.
    func shortSegmentModel(_ server: StubServer) -> OpenAISpeechModel {
        model(server, options: .init(maximumSegmentDuration: .seconds(10)))
    }

    /// A task's completion, recorded so that a test can tell that it is still waiting.
    final class Completion: Sendable {
        private let value = Mutex(false)
        var isDone: Bool { value.withLock { $0 } }
        func finish() { value.withLock { $0 = true } }
    }

    /// `finalize(through:)` waits for the segment that contains its time
    /// when the segment's request is already in flight.
    @Test func finalizeWaitsForAnUploadInFlight() async throws {
        let server = StubServer()
        server.enqueue(.hold)
        let session = LiveSession(shortSegmentModel(server))
        // 15 seconds of input cut the first segment, [0, 5), whose request is held.
        session.send(seconds: 15)
        await eventually { server.heldCount == 1 }
        let completion = Completion()
        let finalization = Task {
            try await session.analyzer.finalize(through: seconds(3))
            completion.finish()
        }
        try await Task.sleep(for: .milliseconds(200))
        #expect(!completion.isDone)
        server.release(.http(status: 200, headers: [:], body: Data(#"{"text":"First."}"#.utf8)))
        try await finalization.value
        await eventually { session.results.count == 1 }
        #expect(texts(session.results) == ["First."])
        #expect(session.results.first?.range.start == .zero)
        session.continuation.finish()
        try await session.analyzer.finalizeAndFinishThroughEndOfInput()
        try await session.consumer.value
        #expect(server.requests.count == 2)
    }

    /// `finalizeAndFinish(through:)` publishes the segment in flight before it finishes.
    ///
    /// The input ends before the call, because the analyzer can fail as cancelled
    /// when it finishes after a time while an input operation still runs.
    @Test func finalizeAndFinishKeepsAnUploadInFlight() async throws {
        let server = StubServer()
        server.enqueue(.hold)
        let session = LiveSession(shortSegmentModel(server))
        // 14.1 seconds of input are the least that cut the first segment.
        session.send(blocks: 141)
        session.continuation.finish()
        await eventually { server.heldCount == 1 }
        try await session.analysis.value
        let completion = Completion()
        let finish = Task {
            try await session.analyzer.finalizeAndFinish(through: seconds(3))
            completion.finish()
        }
        try await Task.sleep(for: .milliseconds(200))
        #expect(!completion.isDone)
        server.release(.http(status: 200, headers: [:], body: Data(#"{"text":"First."}"#.utf8)))
        try await finish.value
        try await session.consumer.value
        #expect(texts(session.results) == ["First."])
        #expect(server.stoppedCount == 0)
    }

    /// Cancelling a finalization ends its wait, but its upload continues and publishes,
    /// later segments still send, and each sample is sent exactly once.
    @Test func cancellingAFinalizationKeepsItsUpload() async throws {
        let server = StubServer()
        server.enqueue(.hold)
        let session = LiveSession(model(server))
        // 8 seconds of input are not cut, so the finalization sends [0, 3).
        session.send(seconds: 8)
        let finalization = Task { try await session.analyzer.finalize(through: seconds(3)) }
        await eventually { server.heldCount == 1 }
        finalization.cancel()
        await #expect(throws: CancellationError.self) { try await finalization.value }
        #expect(server.stoppedCount == 0)
        server.release(.http(status: 200, headers: [:], body: Data(#"{"text":"First."}"#.utf8)))
        session.send(seconds: 5)
        session.continuation.finish()
        try await session.analyzer.finalizeAndFinishThroughEndOfInput()
        try await session.consumer.value
        #expect(texts(session.results) == ["First.", " Hello."])
        let sent = server.requests.compactMap { $0.fields.last?.data.count }.map { ($0 - 44) / 2 }
        #expect(sent.count == 2)
        #expect(sent.reduce(0, +) == 13 * 16_000)
        #expect(session.results.map(\.range.start) == [.zero, session.results[0].range.end])
        #expect(session.results.last?.range.end == seconds(13))
        #expect(server.stoppedCount == 0)
    }

    /// What starts the upload that fails.
    enum UploadStart: CaseIterable, Sendable { case analysis, finalization }

    /// A failed upload fails the session when the upload ends:
    /// every module's results end with the error without more input or another call,
    /// whether analysis or a finalization whose wait was cancelled started the upload,
    /// and whether the input is still open or has ended.
    /// Later input and calls report the failure and send nothing.
    @Test(arguments: UploadStart.allCases, [false, true])
    func aFailedUploadFailsTheSession(start: UploadStart, inputEnds: Bool) async throws {
        let server = StubServer()
        server.enqueue(.hold)
        let sibling = SpeechTranscriber(model: FakeModel(executor: FakeExecutor()))
        let session = LiveSession(shortSegmentModel(server), sibling: sibling)
        switch start {
        case .analysis:
            // 15 seconds of input cut the first segment, [0, 5), whose upload analysis waits for.
            session.send(seconds: 15)
            await eventually { server.heldCount == 1 }
        case .finalization:
            // 8 seconds of input are not cut, so the finalization sends [0, 3).
            session.send(seconds: 8)
            let finalization = Task { try await session.analyzer.finalize(through: seconds(3)) }
            await eventually { server.heldCount == 1 }
            finalization.cancel()
            await #expect(throws: CancellationError.self) { try await finalization.value }
        }
        if inputEnds { session.continuation.finish() }
        try await Task.sleep(for: .milliseconds(100))
        server.release(
            .http(
                status: 500,
                headers: [:],
                body: Data(#"{"error":{"message":"The server failed."}}"#.utf8)
            )
        )

        await eventually { session.resultsEnded.isDone && session.siblingResultsEnded.isDone }
        guard session.resultsEnded.isDone, session.siblingResultsEnded.isDone else {
            // The results stayed open; end the session so that the test does not hang.
            session.continuation.finish()
            await session.analyzer.cancelAndFinishNow()
            return
        }
        let error = await #expect(throws: OpenAISpeechModelError.self) {
            try await session.consumer.value
        }
        #expect(error?.statusCode == 500)
        await #expect(throws: OpenAISpeechModelError.self) {
            try await session.siblingConsumer?.value
        }

        if !inputEnds {
            session.send(seconds: 15)
            session.continuation.finish()
        }
        await #expect(throws: (any Error).self) {
            try await session.analyzer.finalizeAndFinishThroughEndOfInput()
        }
        _ = try? await session.analysis.value
        #expect(server.requests.count == 1)
        #expect(session.results.isEmpty)
    }

    /// A finalization whose cutoff rounds to no sample past the buffered audio ends,
    /// and the rest of the audio is sent once at the next finalization.
    @Test(.timeLimit(.minutes(1)))
    func endsAFinalizationThatRoundsToNoSample() async throws {
        typealias P = PartialFinalization
        let server = StubServer()
        let executor = HostedTranscriptionExecutor(model: model(server))
        try await executor.prepare(
            .init(request: .transcription(.init()), audioFormat: AudioFormats.monoFloat16k)
        )
        let input = try buffer(count: P.count, start: P.start.seconds)
        let start = TimedAudioBuffer(buffer: input.buffer, startTime: P.start)
        let received = Mutex<[SpeechRecognitionResult]>([])
        let sink = SpeechRecognitionResultSink(
            publish: { result in received.withLock { $0.append(result) } },
            volatile: { _ in }
        )
        let branch = AudioBranch(format: AudioFormats.monoFloat16k)
        let analysis = Task {
            try await executor.analyze(SpeechAnalysisInput(branch: branch), results: sink)
        }
        try await branch.send(.init(audio: start, sourceEnd: start.endTime))
        await eventually { await executor.inputEnd == start.endTime }
        let partial = await finishing(within: .seconds(5)) {
            try await executor.finalize(through: P.time)
        }
        guard let partial else {
            Issue.record("The partial finalization did not end.")
            return
        }
        try partial.get()
        try await executor.finalize(through: start.endTime)
        branch.finish()
        try await analysis.value
        let results = received.withLock { $0 }
        #expect(server.requests.count == 2)
        #expect(results.map(\.range.start) == [P.start, P.start + SegmentedAudio.time(16_000)])
        #expect(results.last?.range.end == start.endTime)
    }

    /// After a failed request, finalization and later input report the failure
    /// and send nothing more.
    @Test func sendsNothingAfterAFailure() async throws {
        let server = StubServer()
        let executor = HostedTranscriptionExecutor(model: model(server))
        try await executor.prepare(
            .init(request: .transcription(.init()), audioFormat: AudioFormats.monoFloat16k)
        )
        server.enqueue(.failure(.networkConnectionLost))
        await #expect(throws: URLError.self) {
            _ = try await run(executor, [try buffer(count: 16_000, start: 0)])
        }
        await #expect(throws: URLError.self) { try await executor.finalize(through: seconds(1)) }
        #expect(server.requests.count == 1)
    }

    // MARK: - Secrets

    static let secret = "sk-synthetic-0000-secret-key-for-tests"

    func failure(
        from response: StubServer.Response
    ) async throws -> OpenAISpeechModelError {
        let server = StubServer()
        server.enqueue(response)
        return try await #require(throws: OpenAISpeechModelError.self) {
            try await transcribe(model(server, apiKey: Self.secret), [input(frames: 16_000)])
        }
    }

    /// Checks that no public text of an error contains the secret:
    /// as it is, percent-decoded, or with JSON `\u` escapes decoded.
    func expectNoSecret(_ failure: OpenAISpeechModelError) {
        var texts = [String(describing: failure), failure.errorDescription ?? ""]
        texts += [failure.localizedDescription, failure.message ?? "", failure.code ?? ""]
        for (key, value) in failure.headerFields { texts += [key, value] }
        if let body = failure.body { texts.append(String(decoding: body, as: UTF8.self)) }
        for text in texts {
            #expect(!text.contains(Self.secret))
            #expect(!(text.removingPercentEncoding ?? "").contains(Self.secret))
            #expect(!Self.decodingUnicodeEscapes(text).contains(Self.secret))
        }
    }

    /// Text with each `\uXXXX` escape replaced by its character.
    static func decodingUnicodeEscapes(_ text: String) -> String {
        text.replacing(/\\u([0-9A-Fa-f]{4})/) { match in
            UInt32(match.1, radix: 16).flatMap(Unicode.Scalar.init).map { String($0) } ?? ""
        }
    }

    /// Headers that repeat the key keep their other text, and an encoded copy is left out.
    @Test func redactsTheKeyFromHeaders() async throws {
        let encoded = Self.secret.replacingOccurrences(of: "-", with: "%2D")
        let failure = try await failure(
            from: .http(
                status: 401,
                headers: ["X-Echo": "Bearer \(Self.secret)", "X-Encoded": encoded, "X-Other": "kept"],
                body: Data(#"{"error":{"message":"Unauthorized"}}"#.utf8)
            )
        )
        #expect(failure.headerFields["X-Echo"] == "Bearer [redacted]")
        #expect(failure.headerFields["X-Encoded"] == nil)
        #expect(failure.headerFields["X-Other"] == "kept")
        expectNoSecret(failure)
    }

    /// A percent sign that starts no escape does not hide an encoded key after it.
    @Test func redactsAnEncodedKeyAfterAPercentSign() async throws {
        let encoded = Self.secret.replacingOccurrences(of: "-", with: "%2D")
        let text = "100% used for \(encoded), 5%"
        let failure = try await failure(
            from: .http(
                status: 429,
                headers: ["X-Encoded": text],
                body: Data(#"{"error":{"message":"\#(text)"}}"#.utf8)
            )
        )
        #expect(failure.message == nil)
        #expect(failure.body == nil)
        #expect(failure.headerFields["X-Encoded"] == nil)
        let kept = SecretRedactor(secret: Self.secret).text("100% used, 5%2 é%C3")
        #expect(kept == "100% used, 5%2 é%C3")
    }

    /// A slow server has five times the longest segment to answer, and at least 60 seconds.
    @Test(arguments: [(10, 60.001), (60, 300), (780, 3900)])
    func waitsLongerForLongerSegments(segment: Int, timeout: Double) async throws {
        let server = StubServer()
        let options = OpenAISpeechModel.Options(maximumSegmentDuration: .seconds(segment))
        _ = try await transcribe(model(server, options: options), [input(frames: 16_000)])
        #expect(server.requests.map(\.timeout) == [timeout])
    }

    /// The caller's timeout applies, and without one, so does a longer timeout of the session.
    /// A timeout outside the limits fails before the model sends audio.
    @Test func usesTheCallersTimeout() async throws {
        let server = StubServer()
        let short = OpenAISpeechModel.Options(requestTimeout: .seconds(20))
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

    /// The audio does not follow a redirect to another origin.
    @Test func refusesARedirectToAnotherOrigin() async throws {
        let other = StubServer()
        let server = StubServer()
        server.enqueue(.redirect(other.baseURL))
        let failure = try await #require(throws: OpenAISpeechModelError.self) {
            // The placeholder key is also in the content type of a request.
            try await transcribe(model(server, apiKey: "data"), [input(frames: 16_000)])
        }
        #expect(failure.kind == .httpError)
        #expect(failure.statusCode == 307)
        #expect(failure.message?.contains("https://\(other.host)") == true)
        #expect(other.requests.isEmpty)
    }

    /// A body that is not UTF-8 is left out, and its message has the key replaced.
    @Test func redactsTheKeyFromABodyThatIsNotUTF8() async throws {
        let body = Data([0xFF, 0xFE]) + Data("bad key \(Self.secret)".utf8)
        let failure = try await failure(from: .http(status: 401, headers: [:], body: body))
        #expect(failure.body == nil)
        #expect(failure.message?.hasSuffix("bad key [redacted]") == true)
        expectNoSecret(failure)
    }

    /// A key behind JSON escapes is replaced in the decoded message, and the body is left out.
    @Test func redactsAnEscapedKeyFromJSON() async throws {
        let escaped = Self.secret.replacingOccurrences(of: "-", with: "\\u002d")
        let body = #"{"error":{"message":"Bad key \#(escaped)","code":"\#(escaped)"}}"#
        let failure = try await failure(
            from: .http(status: 401, headers: [:], body: Data(body.utf8))
        )
        #expect(failure.message == "Bad key [redacted]")
        #expect(failure.code == "[redacted]")
        #expect(failure.body == nil)
        expectNoSecret(failure)
    }

    /// The shapes of error bodies that keep the key behind a JSON escape.
    enum EscapedKeyBody: CaseIterable, Sendable {
        /// A complete body of an unfamiliar shape.
        case unfamiliar
        /// A body that ends before its JSON document is complete.
        case truncated
        /// A complete body whose recognized message is safe, with the key in another field.
        case recognizedMessage

        var text: String {
            let key = OpenAISpeechModelTests.secret.replacingOccurrences(of: "-", with: "\\u002d")
            return switch self {
            case .unfamiliar:
                #"{"detail":[{"loc":["header","authorization"],"msg":"Bad key \#(key)"}]}"#
            case .truncated: #"{"detail":[{"loc":["header"],"msg":"Bad key \#(key)"#
            case .recognizedMessage: #"{"error":{"message":"Unauthorized","param":"\#(key)"}}"#
            }
        }
    }

    /// A body that keeps the key behind a JSON escape, whether or not it parses,
    /// is left out with its preview; the status and a safely decoded message remain.
    @Test(arguments: EscapedKeyBody.allCases)
    func leavesOutABodyThatKeepsTheKey(body: EscapedKeyBody) async throws {
        let failure = try await failure(
            from: .http(status: 422, headers: [:], body: Data(body.text.utf8))
        )
        #expect(failure.statusCode == 422)
        #expect(failure.message == (body == .recognizedMessage ? "Unauthorized" : nil))
        #expect(failure.body == nil)
        expectNoSecret(failure)
    }

    /// A body of an unfamiliar shape without the key is the message.
    @Test func showsAnUnfamiliarBodyWithoutTheKey() async throws {
        let body = #"{"detail":[{"msg":"Field required"}]}"#
        let failure = try await failure(
            from: .http(status: 422, headers: [:], body: Data(body.utf8))
        )
        #expect(failure.message == body)
        #expect(failure.localizedDescription.contains("Field required"))
    }

    /// The key is redacted from a long body before its message is shortened.
    @Test func redactsTheKeyBeforeShortening() async throws {
        let body = String(repeating: "x", count: 490) + Self.secret
        let failure = try await failure(
            from: .http(status: 500, headers: [:], body: Data(body.utf8))
        )
        #expect(failure.message?.contains("sk-synth") == false)
        expectNoSecret(failure)
    }

    // MARK: - Lenient words

    /// A word that cannot be read is skipped, and the text and the other words remain.
    @Test func skipsWordsThatCannotBeRead() async throws {
        let server = StubServer()
        server.enqueueJSON(
            #"{"text":"Hello there.","words":[{"word":"Hello","start":"0.1"},{"word":"there","start":0.5,"end":0.9}]}"#,
            #"{"text":"Again.","words":"none"}"#
        )
        let results = try await transcribe(
            model(server),
            attributeOptions: [.audioTimeRange],
            [input(frames: 16_000, start: seconds(0)), input(frames: 16_000, start: seconds(5))]
        )
        #expect(texts(results) == ["Hello there.", " Again."])
        #expect(timedWords(results[0].text).map(\.text) == ["there"])
        #expect(timedWords(results[1].text).isEmpty)
    }

    /// A word whose time cannot be used keeps its place in the text,
    /// so that the next word's time goes to the next word.
    @Test func keepsThePlaceOfAWordWithoutATime() async throws {
        let server = StubServer()
        server.enqueueJSON(
            #"{"text":"go go","words":[{"word":"go","start":"bad","end":0.4},{"word":"go","start":0.5,"end":0.9}]}"#
        )
        let results = try await transcribe(
            model(server),
            attributeOptions: [.audioTimeRange],
            [input(frames: 16_000)]
        )
        #expect(texts(results) == ["go go"])
        let words = timedWords(results[0].text)
        #expect(words.map(\.text) == ["go"])
        #expect(words.first?.range.start == seconds(0.5))
        let text = results[0].text
        let second = try #require(text.characters.lastIndex(of: "g"))
        #expect(text.runs[second].audioTimeRange?.start == seconds(0.5))
    }

    /// Full-width Latin letters and digits separate words with spaces,
    /// so a word does not match inside them.
    @Test func matchesFullWidthLatinWordsWhole() {
        func matched(_ words: [String], in text: String) -> [String?] {
            HostedWordTiming.matches(of: words, in: text).map { $0.map { String(text[$0]) } }
        }
        #expect(matched(["at"], in: "ＣＡＴ") == [nil])
        #expect(matched(["23"], in: "１２３") == [nil])
        #expect(matched(["cat", "at", "123"], in: "ＣＡＴ ａｔ １２３") == ["ＣＡＴ", "ａｔ", "１２３"])
    }

    /// Without `audioTimeRange`, words in the answer are ignored, even unreadable ones.
    @Test func ignoresWordsWithoutTimes() async throws {
        let server = StubServer()
        server.enqueueJSON(#"{"text":"Hello.","words":[{"word":"Hello","start":0,"end":0.5}]}"#)
        let results = try await transcribe(model(server), [input(frames: 16_000)])
        #expect(texts(results) == ["Hello."])
        #expect(timedWords(results[0].text).isEmpty)
    }

    /// After a run of words that do not match, matching catches up with later exact words.
    @Test func resynchronizesAfterUnmatchedWords() {
        let text = "a b c d e f g h i j"
        let words = ["v", "w", "x", "y", "z", "g", "h"]
        let matched = HostedWordTiming.matches(of: words, in: text).map { $0.map { String(text[$0]) } }
        #expect(matched == [nil, nil, nil, nil, nil, "g", "h"])
    }

    /// Words of Thai, which has no spaces between words, match inside the text.
    @Test func matchesThaiWords() {
        let text = "สวัสดีครับ วันนี้อากาศดี"
        let words = ["สวัสดี", "ครับ", "วันนี้", "อากาศ", "ดี"]
        let matched = HostedWordTiming.matches(of: words, in: text).map { $0.map { String(text[$0]) } }
        #expect(matched == words)
    }

    // MARK: - Support

    func buffer(_ samples: some Collection<Float>, start: Double) throws -> TimedAudioBuffer {
        let buffer = try #require(
            AVAudioPCMBuffer(
                pcmFormat: AudioFormats.monoFloat16k,
                frameCapacity: AVAudioFrameCount(samples.count)
            )
        )
        buffer.frameLength = AVAudioFrameCount(samples.count)
        for (index, sample) in samples.enumerated() { buffer.floatChannelData![0][index] = sample }
        return TimedAudioBuffer(buffer: buffer, startTime: seconds(start))
    }

    func buffer(count: Int, start: Double) throws -> TimedAudioBuffer {
        try buffer(repeatElement(Float(0.25), count: count), start: start)
    }

    /// Runs the executor over buffers, then finalizes through the end of the last one.
    func run(_ executor: HostedTranscriptionExecutor<OpenAISpeechModel>, _ buffers: [TimedAudioBuffer]) async throws
        -> [SpeechRecognitionResult]
    {
        let received = Mutex<[SpeechRecognitionResult]>([])
        let sink = SpeechRecognitionResultSink(
            publish: { result in
                try validateTiming(in: result.text, range: result.range)
                received.withLock { $0.append(result) }
            },
            volatile: { _ in Issue.record("OpenAISpeechModel reported a volatile range.") }
        )
        let branch = AudioBranch(format: AudioFormats.monoFloat16k)
        let analysis = Task {
            try await executor.analyze(SpeechAnalysisInput(branch: branch), results: sink)
        }
        for buffer in buffers {
            try await branch.send(.init(audio: buffer, sourceEnd: buffer.endTime))
        }
        let end = try #require(buffers.last).endTime
        await eventually { await executor.inputEnd == end }
        do {
            try await executor.finalize(through: end)
        } catch {
            // Close the input and join analysis on both paths.
            branch.finish()
            _ = try? await analysis.value
            throw error
        }
        branch.finish()
        try await analysis.value
        return received.withLock { $0 }
    }
}
