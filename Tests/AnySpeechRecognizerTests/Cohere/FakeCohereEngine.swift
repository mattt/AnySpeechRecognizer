import Foundation

@testable import AnySpeechRecognizer

/// A Cohere Transcribe engine whose decoder replies with scripted tokens.
///
/// Each encoded segment receives the next script in `scripts`, or the last script again when
/// they run out. The decoder returns a script's tokens after the prompt, then the end token.
/// With `endless`, segments of more than that many frames never end.
/// The alignment heads score every class and frame the same.
/// Tests read its records after the executor that uses it finishes, so it is unchecked `Sendable`.
final class FakeCohereEngine: CohereInferenceEngine, @unchecked Sendable {
    let configuration: CohereModelConfiguration
    let scripts: [[Int]]
    var endless: Int?
    /// Runs before each prediction, such as to cancel the task that decodes.
    var willPredict: (() -> Void)?
    /// The tokens of each segment's sequence.
    private(set) var sequences: [[Int]] = []
    /// The valid frame count of each segment.
    private(set) var frameCounts: [Int] = []
    /// The features of the latest segment.
    private(set) var features: [Float] = []
    private(set) var alignmentCount = 0

    init(configuration: CohereModelConfiguration, scripts: [[Int]]) {
        self.configuration = configuration
        self.scripts = scripts
    }

    func encode(_ features: UnsafeBufferPointer<Float>, validFrameCount: Int) throws {
        self.features = Array(features)
        frameCounts.append(validFrameCount)
        sequences.append([])
    }

    func predict(after token: Int) throws -> Int {
        willPredict?()
        sequences[sequences.count - 1].append(token)
        let sequence = sequences.last!
        precondition(sequence.count <= configuration.contextLength)
        let script = scripts[min(sequences.count, scripts.count) - 1]
        let index = sequence.count - CohereTestSupport.promptCount
        if let endless, frameCounts.last! > endless { return script[0] }
        return script.indices.contains(index) ? script[index] : configuration.endToken
    }

    func alignmentLogits(classes: [Int]) throws -> CohereAlignmentLogits {
        alignmentCount += 1
        let audio = configuration.audio
        return CohereAlignmentLogits(
            labels: .init(repeating: 0, count: audio.tokens * classes.count),
            boundaries: .init(repeating: 0, count: audio.frames * 2)
        )
    }
}

/// The fixture that `Tools/CohereConversion/alignment_reference.py` writes.
struct CohereAlignmentFixture: Decodable {
    struct Words: Decodable {
        struct Word: Decodable, Equatable {
            let text: String
            let labels: [Int]
        }
        let language: String?
        let text: String
        let words: [Word]
    }
    struct Decoding: Decodable {
        let tokens: [Int]
        let text: String
    }
    struct Times: Decodable {
        let language: String?
        let text: String
        let seed: UInt32
        let isFlat: Bool
        let frameCount: Int
        let error: String?
        let frames: [Int]
    }
    struct Boundaries: Decodable {
        let seed: UInt32
        let count: Int
        let anchors: [Int]
        let window: Int
        let frames: [Int]?
    }
    let tokenizers: CohereTokenizers
    let blank: Int
    let words: [Words]
    let decoding: [Decoding]
    let times: [Times]
    let boundaries: [Boundaries]
}

/// The fixture that `Tools/CohereConversion/mel_reference.py` writes.
struct CohereAudioFixture: Decodable {
    struct Features: Decodable {
        let sampleCount: Int
        let frameCount: Int
        let bins: [Int]
        let frames: [Int]
        let values: [[Float]]
        let firstNoise: [Float]
        let lastNoise: [Float]
    }
    struct Segments: Decodable {
        let seconds: Int
        let lengths: [Int]
    }
    let features: [Features]
    let segments: [Segments]
}

enum CohereTestSupport {
    static let alignment: CohereAlignmentFixture = fixture("alignment")
    static let audio: CohereAudioFixture = fixture("audio")
    static var tokenizers: CohereTokenizers { alignment.tokenizers }
    static let promptCount = 3
    static let endToken = 1_000_000

    private static func fixture<Fixture: Decodable>(_ name: String) -> Fixture {
        let url = Bundle.module.url(
            forResource: name,
            withExtension: "json",
            subdirectory: "Fixtures"
        )!
        return try! JSONDecoder().decode(Fixture.self, from: Data(contentsOf: url))
    }

    /// The real audio and alignment settings, with the fixture's tokenizers.
    static func configuration(
        context: Int = 512,
        windows: [Int] = [501, 1501, 3501],
        encoderHiddenSize: Int = 768,
        classes: Int = tokenizers.alignment.pieces.count
    ) -> CohereModelConfiguration {
        try! CohereModelConfiguration(
            data: Data(
                configurationJSON(
                    context: context,
                    windows: windows,
                    encoderHiddenSize: encoderHiddenSize,
                    classes: classes
                ).utf8
            )
        )
    }

    static func configurationJSON(
        context: Int = 512,
        windows: [Int] = [501, 1501, 3501],
        encoderHiddenSize: Int = 768,
        classes: Int = tokenizers.alignment.pieces.count
    ) -> String {
        let windowsJSON = windows.map(String.init).joined(separator: ", ")
        return """
            {
              "contract_version": 2, "context_length": \(context), "decoder_layers": 4, "attention_heads": 8,
              "head_size": 128, "encoder_hidden_size": \(encoderHiddenSize),
              "vocabulary_size": \(endToken + 1), "end_token": \(endToken),
              "prompt": {"prefix": [100], "modes": {"verbatim": 101, "clean": 102},
                "languages": {"en": 103, "ja": 104}, "automatic_language": 105},
              "audio": {"sample_rate": 16000, "mel_bins": 128, "frames": 3501, "tokens": 438,
                "windows": [\(windowsJSON)], "subsampling_factor": 8, "dither": 1e-05},
              "alignment": {"classes": \(classes),
                "blank": \(alignment.blank), "window_frames": 48, "penalty": 0.05,
                "minimum_frames": 6}
            }
            """
    }

    /// The tokens of a text that the fixture's tokenizer can write.
    static func tokens(_ text: String) -> [Int] {
        guard !text.isEmpty else { return [] }
        let marked = [CohereBPE.wordStart] + text.unicodeScalars.map { $0 == " " ? CohereBPE.wordStart : $0 }
        return tokenizers.text.encode(marked).map(\.id)
    }

    static func engine(_ texts: String..., context: Int = 512) -> FakeCohereEngine {
        FakeCohereEngine(configuration: configuration(context: context), scripts: texts.map(tokens))
    }

    /// The signal of `Tools/CohereConversion/mel_reference.py`.
    static func noise(count: Int) -> [Float] {
        var generator = Generator(state: 1)
        return [Float](unsafeUninitializedCapacity: count) { values, initialized in
            for index in 0 ..< count { values[index] = Float(generator.next()) / 65_536 - 0.5 }
            initialized = count
        }
    }

    /// The generator of `Tools/CohereConversion/alignment_reference.py`.
    struct Generator {
        var state: UInt32

        mutating func next() -> UInt32 {
            state = state &* 1_664_525 &+ 1_013_904_223
            return state >> 16
        }

        mutating func next(_ bound: Int) -> Int { Int(next()) % bound }

        mutating func values(_ count: Int) -> [Float] {
            (0 ..< count).map { _ in Float(next(65_536)) / 8_192 - 4 }
        }
    }
}
