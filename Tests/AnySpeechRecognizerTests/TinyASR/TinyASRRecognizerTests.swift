import Foundation
import Testing

@testable import AnySpeechRecognizer

struct TinyASRRecognizerTests {
    typealias T = TinyASRTestSupport

    /// The segments of audio that arrives in buffers of a size, or at once.
    func segments(
        _ samples: [Float],
        _ networks: TinyASRRecognizer.Networks,
        buffer: Int? = nil
    ) throws -> [TinyASRRecognizer.Segment] {
        let recognizer = TinyASRRecognizer(networks: networks)
        var segments: [TinyASRRecognizer.Segment] = []
        for start in stride(from: 0, to: samples.count, by: buffer ?? max(samples.count, 1)) {
            recognizer.append(samples[start ..< min(start + (buffer ?? samples.count), samples.count)])
            if buffer != nil { while let segment = try recognizer.next() { segments.append(segment) } }
        }
        recognizer.finish()
        while let segment = try recognizer.next() { segments.append(segment) }
        #expect(recognizer.sampleCount == samples.count)
        return segments
    }

    func texts(_ segments: [TinyASRRecognizer.Segment]) -> [String] {
        segments.map { $0.words.map(\.text).joined(separator: " ") }
    }

    /// The head ends a sentence at a pause, which closes its last word and capitalizes the next one.
    @Test func endsAPieceWhereTheSpeakerFinishes() throws {
        let samples = T.speech([(0.5, 0), (0.1, 1), (1, 2), (0.1, 3)], tail: 1)
        let segments = try segments(samples, T.networks())
        #expect(texts(segments) == ["One two.", "Three end."])
        for (segment, starts) in zip(segments, [[0.5, 1.2], [2.8, 3.5]]) {
            for (word, start) in zip(segment.words, starts) {
                let tone = Int(start * 16_000) ..< Int((start + 0.6) * 16_000)
                #expect(tone.contains(word.samples.lowerBound))
                #expect(word.samples.upperBound <= tone.upperBound + 1_280)
            }
        }
    }

    /// Reading the open piece shows its words as they arrive, and does not change the segments.
    @Test(arguments: [true, false]) func readsTheOpenPiece(endsTurns: Bool) throws {
        let samples = T.speech([(0.5, 0), (0.1, 1), (0.8, 2), (4, 0), (0.1, 3)], tail: 1)
        let recognizer = TinyASRRecognizer(networks: try T.networks(endsTurns: endsTurns))
        var segments: [TinyASRRecognizer.Segment] = []
        var open: [String] = []
        for start in stride(from: 0, to: samples.count, by: 1_600) {
            recognizer.append(samples[start ..< min(start + 1_600, samples.count)])
            while let segment = try recognizer.next() { segments.append(segment) }
            guard let segment = try recognizer.openSegment() else { continue }
            #expect(segment.samples.lowerBound >= segments.last?.samples.upperBound ?? 0)
            #expect(segment.samples.upperBound <= recognizer.sampleCount)
            open += texts([segment])
            #expect(try recognizer.openSegment() == nil)
        }
        recognizer.finish()
        #expect(try recognizer.openSegment() == nil)
        while let segment = try recognizer.next() { segments.append(segment) }
        #expect(try segments == self.segments(samples, T.networks(endsTurns: endsTurns)))
        #expect(open.starts(with: ["One"]) && open.contains("One two"))
        #expect(open.contains(endsTurns ? "Three" : "One two three"))
    }

    /// The open piece is not decoded for silence, for the start of a sound, or for little new audio.
    @Test func decodesTheOpenPieceOnlyForNewSpeech() throws {
        let encoder = FakeTinyASREncoder()
        let recognizer = TinyASRRecognizer(networks: try T.networks(encoder, endsTurns: nil))
        recognizer.append(T.speech([], tail: 2))
        #expect(try recognizer.next() == nil)
        #expect(try recognizer.openSegment() == nil)
        let tone = T.tone(T.words[0].frequency, count: 16_000)
        recognizer.append(tone[..<1_920])
        #expect(try recognizer.openSegment() == nil)
        #expect(encoder.calls.isEmpty)
        recognizer.append(tone[1_920 ..< 9_600])
        #expect(try recognizer.openSegment() != nil)
        recognizer.append(tone[9_600 ..< 12_800])
        #expect(try recognizer.openSegment() == nil)
        #expect(encoder.calls.count == 1)
    }

    /// Without the head's agreement, a pause does not end a piece, but 3 seconds of silence do.
    @Test(arguments: [false, nil] as [Bool?])
    func endsAPieceAfterSilence(endsTurns: Bool?) throws {
        let samples = T.speech([(0.5, 0), (1, 1), (4, 2)], tail: 1)
        let segments = try segments(samples, T.networks(endsTurns: endsTurns))
        // The head also decides how the last word ends. Without it, the word stays as it is.
        #expect(texts(segments) == ["One two.", endsTurns == nil ? "Three" : "Three..."])
    }

    /// A piece ends 20 seconds after its first speech. It keeps its words up to the last sentence end,
    /// or up to the longest pause, and every word is written once.
    @Test(arguments: [3, 1]) func cutsLongSpeech(word: Int) throws {
        var script = [(silence: Double, word: Int)](repeating: (0.12, 0), count: 48)
        script[20].word = word
        if word == 1 { script[21].silence = 0.4 }
        let encoder = FakeTinyASREncoder()
        let networks = try T.networks(encoder, endsTurns: false)
        let segments = try segments(T.speech(script, tail: 1), networks)
        #expect(segments[0].words.count == 21)
        #expect(segments.flatMap(\.words).count == 48)
        #expect(segments[1].words[0].text == (word == 3 ? "One" : "one"))
        #expect(encoder.calls.allSatisfy { $0 <= 2 * 1536 + 8 })
    }

    /// The transcript and its times do not depend on how the audio is divided into buffers.
    @Test(arguments: [1_001, 48_000]) func ignoresTheSizeOfBuffers(buffer: Int) throws {
        var script: [(silence: Double, word: Int)] = [(3.1, 0), (0.1, 1), (0.9, 2), (7.3, 3), (2, 0)]
        script += [(silence: Double, word: Int)](repeating: (0.12, 1), count: 34)
        let samples = T.speech(script, tail: 0.33)
        for endsTurns in [true, false] {
            let networks = try T.networks(endsTurns: endsTurns)
            let whole = try segments(samples, networks)
            #expect(whole.flatMap(\.words).count == 39)
            #expect(try segments(samples, networks, buffer: buffer) == whole)
        }
    }

    @Test func ordersSegmentsAndWords() throws {
        let script = (0 ..< 60).map { (silence: $0 % 7 == 0 ? 1.2 : 0.1, word: $0 % 4) }
        let samples = T.speech(script)
        var end = 0
        for segment in try segments(samples, T.networks()) {
            #expect(segment.samples.lowerBound >= end)
            end = segment.samples.lowerBound
            for word in segment.words {
                #expect(word.samples.lowerBound >= end)
                #expect(!word.samples.isEmpty)
                end = word.samples.upperBound
            }
            #expect(segment.samples.upperBound == end)
        }
        #expect(end <= samples.count)
    }

    /// Silence reaches the voice detector only, and the recognizer does not keep it.
    @Test func ignoresSilence() throws {
        let encoder = FakeTinyASREncoder()
        let silence = [Float](repeating: 0, count: 100_000)
        #expect(try segments(silence, T.networks(encoder)).isEmpty)
        #expect(try segments([], T.networks(encoder)).isEmpty)
        #expect(encoder.calls.isEmpty)
    }

    @Test func endsTheAudioAtASample() throws {
        let networks = try T.networks()
        let samples = T.speech([(0.5, 0), (0.5, 1)], tail: 2)
        let recognizer = TinyASRRecognizer(networks: networks)
        recognizer.append(samples)
        let rest = try #require(recognizer.finish(at: 20_001))
        #expect(rest == Array(samples[20_001...]))
        #expect(texts([try #require(try recognizer.next())]) == ["One."])
        #expect(try recognizer.next() == nil)
        #expect(recognizer.sampleCount == 20_001)
        // Nothing before the point is left to read.
        let other = TinyASRRecognizer(networks: networks)
        other.append(samples)
        #expect(try other.next() != nil)
        #expect(other.finish(at: 8_000) == nil)
        #expect(!other.isFinished)
    }

    /// A failed piece leaves the recognizer as it was, so the next call decodes the piece again.
    @Test func decodesAFailedPieceAgain() throws {
        let encoder = FakeTinyASREncoder()
        let recognizer = TinyASRRecognizer(networks: try T.networks(encoder))
        recognizer.append(T.speech([(0.5, 0)], tail: 2))
        recognizer.finish()
        encoder.willEncode = { throw TestFailure.backend }
        #expect(throws: TestFailure.backend) { try recognizer.next() }
        encoder.willEncode = nil
        #expect(try recognizer.next()?.words.map(\.text) == ["One."])
    }

    /// A turn check that is cancelled is repeated, so the sentences do not run together.
    @Test func repeatsACancelledTurnCheck() throws {
        let encoder = FakeTinyASREncoder()
        let recognizer = TinyASRRecognizer(networks: try T.networks(encoder))
        recognizer.append(T.speech([(0.5, 0), (1, 1)], tail: 2))
        encoder.willEncode = { throw CancellationError() }
        #expect(throws: CancellationError.self) { try recognizer.next() }
        encoder.willEncode = nil
        #expect(texts([try #require(try recognizer.next())]) == ["One."])
        #expect(texts([try #require(try recognizer.next())]) == ["Two."])
    }

    /// The model writes a word after its sound, so the sound of the first word after a cut is before
    /// the cut. The word does not start before a point up to which the caller has asked for the words.
    @Test func startsLaterWordsAfterARequestedPoint() throws {
        let encoder = ScriptedTinyASREncoder([[490: 0, 492: 1], [101: 1]])
        let recognizer = TinyASRRecognizer(networks: try T.networks(encoder, endsTurns: nil))
        recognizer.append(T.tone(T.words[0].frequency, count: 23 * 16_000))
        #expect(texts([try #require(try recognizer.next())]) == ["One"])
        #expect(try recognizer.next() == nil)
        let count = 490 * 640 + 1
        #expect(recognizer.finish(at: count) == nil)
        recognizer.finish()
        let segment = try #require(try recognizer.next())
        #expect(texts([segment]) == ["two"])
        #expect(segment.samples.lowerBound >= count)
        #expect(segment.words.allSatisfy { $0.samples.lowerBound >= count && !$0.samples.isEmpty })
    }

    /// The voice detector hears nothing of the audio after a cut, even when it has read it before.
    @Test func cutsSilenceBeforeSpeech() throws {
        let encoder = FakeTinyASREncoder()
        let recognizer = TinyASRRecognizer(networks: try T.networks(encoder))
        let silence = [Float](repeating: 0, count: 6_001)
        let tone = T.tone(T.words[0].frequency, count: 16_000)
        recognizer.append(silence + tone)
        #expect(try recognizer.next() == nil)
        #expect(recognizer.finish(at: silence.count) == tone)
        #expect(try recognizer.next() == nil)
        #expect(encoder.calls.isEmpty)
    }

    /// A piece can reach its limit in silence. It then keeps all of its words,
    /// and the silence that follows does not stay in memory.
    @Test func discardsSilenceAfterACut() throws {
        let encoder = ScriptedTinyASREncoder([[470: 0, 490: 1]])
        let recognizer = TinyASRRecognizer(networks: try T.networks(encoder, endsTurns: nil))
        recognizer.append(T.tone(T.words[0].frequency, count: 19 * 16_000))
        var found: [TinyASRRecognizer.Segment] = []
        for _ in 0 ..< 4 {
            recognizer.append([Float](repeating: 0, count: 10 * 16_000))
            while let segment = try recognizer.next() { found.append(segment) }
            #expect(recognizer.retainedSampleCount <= 6 * 16_000)
        }
        recognizer.finish()
        while let segment = try recognizer.next() { found.append(segment) }
        #expect(texts(found) == ["One two"])
    }

    /// The words after a cut are written also when the audio ends before the speech that follows them.
    @Test func keepsTheWordsBetweenACutAndTheEnd() throws {
        let encoder = ScriptedTinyASREncoder([[468: 0, 484: 1], [108: 1]])
        let recognizer = TinyASRRecognizer(networks: try T.networks(encoder, endsTurns: nil))
        let tone = T.tone(T.words[0].frequency, count: 474 * 640)
        recognizer.append(tone)
        recognizer.append([Float](repeating: 0, count: 16 * 640))
        recognizer.append(tone[..<(100 * 640)])
        #expect(texts([try #require(try recognizer.next())]) == ["One"])
        #expect(recognizer.finish(at: 486 * 640) != nil)
        #expect(texts([try #require(try recognizer.next())]) == ["two"])
        #expect(try recognizer.next() == nil)
    }

    @Test func shortensLongPauses() {
        func kept(_ speech: Range<Int>..., count: Int) -> [Int] {
            TinyASRRecognizer.framesToKeep(count: count) { frame in
                speech.contains { $0.contains(frame) }
            }
        }
        #expect(kept(0 ..< 10, 50 ..< 60, count: 60) == Array(0 ..< 60))
        #expect(kept(40 ..< 60, count: 60) == Array(15 ..< 60))
        #expect(kept(0 ..< 10, 100 ..< 110, count: 110) == Array(0 ..< 30) + Array(80 ..< 110))
    }
}

/// The parts of the runtime against values that `Tools/TinyASRConversion/fixtures.py` computed.
struct TinyASRReferenceTests {
    struct Fixture: Decodable {
        struct Features: Decodable {
            let samples: Int
            let frames: Int
            let bins: [Int]
            let values: [[Float]]
        }
        struct Search: Decodable {
            let configuration: TinyASRConfiguration
            let weights: Data
            let encoded: [Float]
            let tokens: [[[Int]]]
        }
        let features: Features
        let searches: [Search]
    }

    static let fixture = Result {
        let url = Bundle.module.url(
            forResource: "reference",
            withExtension: "json",
            subdirectory: "TinyASRFixtures"
        )
        return try JSONDecoder().decode(Fixture.self, from: Data(contentsOf: #require(url)))
    }

    @Test func computesTheFeatures() throws {
        let expected = try Self.fixture.get().features
        let samples = (0 ..< expected.samples).map { index in
            let time = Double(index) / 16_000
            return Float(0.4 * sin(2 * .pi * (200 + 1_500 * time) * time) + 0.05)
        }
        let features = TinyASRFeatures().compute(samples)
        #expect(features.count == expected.frames * 80)
        for (frame, row) in expected.values.enumerated() {
            for (bin, value) in zip(expected.bins, row) {
                #expect(abs(features[frame * 80 + bin] - value) < 0.02, "frame \(frame), bin \(bin)")
            }
        }
    }

    /// An RNN transducer, one with a second convolution and an LSTM, and one with durations.
    @Test(arguments: 0 ..< 3, 0 ..< 2) func findsTheTokens(search: Int, language: Int) throws {
        let search = try Self.fixture.get().searches[search]
        try search.configuration.validate()
        let transducer = try TinyASRTransducer(
            weights: TinyASRWeights(data: search.weights),
            configuration: search.configuration,
            language: language
        )
        let tokens = try transducer.search(search.encoded, beamWidth: 1)
        #expect(tokens.map { [$0.id, $0.frame] } == search.tokens[language])
        // The other language's block and the token with its character are never written.
        let other = language == 0 ? Set(28 ..< 40).union([15]) : Set(16 ..< 28).union([14])
        for width in [1, 4] {
            let found = try transducer.search(search.encoded, beamWidth: width)
            #expect(!found.isEmpty && other.isDisjoint(with: found.map(\.id)))
            #expect(zip(found, found.dropFirst()).allSatisfy { $0.frame <= $1.frame })
        }
    }

    @Test func rejectsBadWeights() throws {
        let data = try TinyASRTestSupport.weights()
        #expect(throws: SpeechRecognitionError.self) { try TinyASRWeights(data: Data()) }
        #expect(throws: SpeechRecognitionError.self) { try TinyASRWeights(data: data.prefix(100)) }
        #expect(throws: SpeechRecognitionError.self) { try TinyASRWeights(data: data.dropLast(4)) }
        let weights = try TinyASRWeights(data: data)
        #expect(throws: SpeechRecognitionError.self) { try weights.values("absent", shape: [1]) }
        #expect(throws: SpeechRecognitionError.self) { try weights.values("eou_head.pos", shape: [1]) }
    }

    /// Dimensions that do not fit together are an error before anything is computed with them.
    @Test(
        arguments: [
            ("decoder.lstm.weight_hh_l0", [12, 2]), ("decoder.lstm.weight_ih_l0", [4, 4]),
            ("decoder.lstm.bias_hh_l0", [4]), ("decoder.lstm_proj.weight", [4, 3]),
            ("lang_dec.weight", [1, 4]), ("lang_dec.weight", [2, 3]),
            ("decoder.embedding.weight", [20, 6]), ("decoder.embedding.weight", [19, 4]),
            ("decoder.conv.weight", [4, 4, 3]), ("joiner.encoder_proj.bias", [3]),
            ("joiner.decoder_proj.weight", [20, 5]), ("joiner.output_linear.weight", [20, 19]),
            ("joiner.output_linear.bias", [21]), ("joiner.duration_linear.weight", [1, 20]),
            ("eou_head.e.0.weight", [1, 19]), ("eou_head.pos", [49, 1]), ("eou_head.d.0.weight", [1, 5]),
            ("eou_head.out.0.weight", [1, 4]), ("vad.decoder.rnn.weight_hh", [256, 256]),
        ] as [(String, [Int])]
    )
    func rejectsWeightsThatDoNotFit(name: String, shape: [Int]) throws {
        func networks(_ change: (inout TinyASRTestSupport.Tensors) -> Void) throws {
            let data = try TinyASRTestSupport.weights { tensors in
                // A decoder with a language vector, an LSTM, and durations.
                for (name, shape) in [
                    ("lang_dec.weight", [2, 4]), ("decoder.lstm.weight_ih_l0", [8, 4]),
                    ("decoder.lstm.weight_hh_l0", [8, 2]), ("decoder.lstm.bias_ih_l0", [8]),
                    ("decoder.lstm.bias_hh_l0", [8]), ("decoder.lstm_proj.weight", [4, 2]),
                    ("decoder.lstm_gate_m.g", [1]), ("joiner.duration_linear.weight", [3, 20]),
                    ("joiner.duration_linear.bias", [3]),
                ] { tensors[name] = (shape, [Float](repeating: 0, count: shape.reduce(1, *))) }
                change(&tensors)
            }
            _ = try TinyASRRecognizer.Networks(
                encoder: FakeTinyASREncoder(),
                weights: TinyASRWeights(data: data),
                configuration: TinyASRTestSupport.configuration,
                language: 1
            )
        }
        try networks { _ in }
        let error = #expect(throws: SpeechRecognitionError.self) {
            try networks { $0[name] = (shape, [Float](repeating: 0, count: shape.reduce(1, *))) }
        }
        #expect(error?.kind == .missingAssets)
    }

    /// The header cannot make the file need far more memory than it has.
    @Test func rejectsBadHeaders() throws {
        func weights(_ header: String, body: Int) throws -> TinyASRWeights {
            let size = withUnsafeBytes(of: UInt64(header.utf8.count).littleEndian) { Data($0) }
            return try TinyASRWeights(data: size + Data(header.utf8) + Data(count: body))
        }
        func entry(_ type: String, _ shape: [Int], _ start: Int, _ end: Int) -> String {
            #"{"dtype":"\#(type)","shape":\#(shape),"data_offsets":[\#(start),\#(end)]}"#
        }
        _ = try weights(#"{"a":\#(entry("F32", [2], 0, 8)),"b":\#(entry("F32", [2], 8, 16))}"#, body: 16)
        let scales = entry("F32", [2, 1], 4, 12)
        _ = try weights(#"{"a":\#(entry("I8", [2, 2], 0, 4)),"a.scales":\#(scales)}"#, body: 12)
        for (header, body) in [
            (#"{"a":\#(entry("F32", [2], 0, 8)),"b":\#(entry("F32", [2], 4, 12))}"#, 12),
            (#"{"a":\#(entry("F32", [2], 0, 8)),"b":\#(entry("F32", [2], 0, 8))}"#, 8),
            (#"{"a":\#(entry("I8", [4, 1], 0, 4)),"a.scales":\#(scales)}"#, 12),
            (#"{"a":\#(entry("I8", [2, 2], 0, 4)),"a.scales":\#(entry("F32", [2, 3], 4, 28))}"#, 28),
            (#"{"a":\#(entry("F32", [2], 0, 8))}"# + String(repeating: " ", count: 1 << 20), 8),
        ] {
            let error = #expect(throws: SpeechRecognitionError.self) { try weights(header, body: body) }
            #expect(error?.kind == .missingAssets)
        }
    }

    @Test func rejectsBadConfigurations() throws {
        try TinyASRTestSupport.configuration.validate()
        let changes: [(inout TinyASRConfiguration) -> Void] = [
            { $0.contractVersion = 2 }, { $0.windows = [] }, { $0.windows = [512, 256] },
            { $0.windows = [100] }, { $0.languages = [] }, { $0.sharedTokens = 1_000 },
            { $0.languageTokens = .max }, { $0.context = 0 }, { $0.secondConvolution = 3 },
            {
                $0.context = 1; $0.secondConvolution = 1
            },
            {
                $0.context = 1; $0.secondConvolution = 2
            },
            { $0.secondConvolution = -1 }, { $0.tokens[3] = String(repeating: "a", count: 129) },
            { $0.tokens += [String](repeating: "a", count: 1 << 16) },
            { $0.languages = [TinyASRConfiguration.Language](repeating: .init(code: "en"), count: 65) },
            { $0.speechEnd = 0.9 }, { $0.languages[0].fullStop = "" }, { $0.languages[0].quotes = ["«"] },
        ]
        for change in changes {
            var configuration = TinyASRTestSupport.configuration
            change(&configuration)
            #expect(throws: SpeechRecognitionError.self) { try configuration.validate() }
        }
    }
}

/// The rules of the text, with the examples of the reference's own tests.
struct TinyASRTextTests {
    typealias Text = TinyASRText

    func word(_ text: String) -> Text.Word {
        .init(text: Array(text.unicodeScalars), start: 0, end: 0, soundEnd: 0, tokens: [(0, 0)])
    }
    func string(_ text: [Unicode.Scalar]) -> String { String(String.UnicodeScalarView(text)) }
    func scalars(_ text: String) -> [Unicode.Scalar] { Array(text.unicodeScalars) }

    @Test(arguments: [
        ("Проект «Кто сверху", "Проект Кто сверху"),
        ("Фильм Одиссея» собрал", "Фильм Одиссея собрал"),
        ("фильм »Одиссея« собрал", "фильм «Одиссея» собрал"),
        ("«Да», сказал он", "«Да», сказал он"),
        ("сказал « да", "сказал да"),
    ])
    func balancesQuotationMarks(text: String, expected: String) {
        let words = Text.balancingQuotes(text.split(separator: " ").map { word(String($0)) })
        #expect(words.map(\.string).joined(separator: " ") == expected)
    }

    @Test func capitalizesTheFirstLetter() {
        #expect(string(Text.capitalized(scalars("20th"))) == "20th")
        #expect(string(Text.capitalized(scalars("«привет»"))) == "«Привет»")
    }

    @Test func closesSentences() {
        let russian = Text.Language(code: "ru")
        for text in ["идея", "идея.", "идея,", "идея;"] {
            #expect(Text.isOpen(scalars(text), russian))
            #expect(string(Text.closed(scalars(text), finished: false, russian)) == "идея...")
            #expect(string(Text.closed(scalars(text), finished: true, russian)) == "идея.")
        }
        for text in ["идея?", "идея!", "идея...", "идея…", "«идея?»"] {
            #expect(!Text.isOpen(scalars(text), russian))
        }
        let khmer = Text.Language(code: "km", fullStop: "។", units: .khmer)
        for text in ["ទៅ", "ទៅ។"] { #expect(!Text.isOpen(scalars(text), khmer)) }
        #expect(Text.endsSentence(scalars("конец.»"), russian))
        #expect(!Text.endsSentence(scalars("так,"), russian))
        let chinese = Text.Language(code: "zh", fullStop: "。", ends: "。？！", trim: "，、；：")
        #expect(Text.endsSentence(scalars("好的。"), chinese))
        #expect(!Text.endsSentence(scalars("好的。"), russian))
        #expect(string(Text.closed(scalars("然后，"), chinese)) == "然后。")
    }

    @Test func showsTheQuotationMarksOfALanguage() {
        let polish = Text.Language(code: "pl", quotes: ["„", "”"])
        #expect(string(Text.showingQuotes(scalars("«tak»"), polish)) == "„tak”")
        #expect(string(Text.showingQuotes(scalars("«да»"), .init(code: "ru"))) == "«да»")
    }

    @Test func dividesChineseIntoCharacters() {
        let chinese = Text.Language(code: "zh-Hans", units: .char)
        let units = Text.units(of: [word("我有3.5个“苹果”。"), word("OK")], chinese)
        #expect(units.map(\.string) == ["我", "有", "3.5", "个", "“苹", "果”。", "OK"])
        #expect(units.map(\.joinsPrevious) == [false, true, true, true, true, true, false])
    }
}
