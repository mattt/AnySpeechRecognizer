import Foundation

/// Transcribes one segment of audio with a Cohere Transcribe engine and greedy decoding,
/// as the processor and `generate()` in transformers transcribe one clip.
final class CohereRecognizer {
    /// A word of a transcript and its samples in the segment.
    struct Word: Sendable, Equatable {
        let range: Range<String.Index>
        let samples: Range<Int>
    }

    struct Transcript: Sendable, Equatable {
        var text: String
        /// The words that have a time, in order; empty unless the recognizer times words.
        var words: [Word]
        /// Whether decoding stopped at the end of the decoder's context instead of at an end token.
        var reachedContextLimit: Bool
    }

    let engine: any CohereInferenceEngine
    let tokenizers: CohereTokenizers
    /// The tokens before each transcript.
    let prompt: [Int]
    /// The language code of every transcript, or `nil` if the model identifies it.
    let language: String?
    /// The aligner that times words, or `nil` to time none.
    private let aligner: CohereWordAligner?
    private let frontend = ParakeetMelFrontend(windowSamples: CohereSegmenter.maximumSamples)
    private var features: [Float]

    init(
        engine: any CohereInferenceEngine,
        tokenizers: CohereTokenizers,
        mode: CohereSpeechModel.TranscriptMode = .verbatim,
        language: String? = nil,
        timesWords: Bool
    ) throws {
        let configuration = engine.configuration
        self.engine = engine
        self.tokenizers = tokenizers
        self.language = language
        prompt = try configuration.prompt(mode: mode, language: language)
        aligner =
            timesWords
            ? CohereWordAligner(tokenizers: tokenizers, configuration: configuration) : nil
        features = [Float](
            repeating: 0,
            count: ParakeetMelFrontend.melBinCount * frontend.frameCount
        )
    }

    /// Transcribes up to 35 seconds of 16 kHz samples.
    /// A segment of less than 0.1 seconds, which holds no word, has an empty transcript.
    func transcribe(_ samples: [Float]) throws -> Transcript {
        precondition(samples.count <= CohereSegmenter.maximumSamples)
        guard samples.count >= CohereSegmenter.windowSamples else {
            return Transcript(text: "", words: [], reachedContextLimit: false)
        }
        let configuration = engine.configuration
        let dithered = CohereDither.add(to: samples, scale: configuration.audio.dither)
        let frameCount = dithered.withUnsafeBufferPointer { samples in
            features.withUnsafeMutableBufferPointer {
                frontend.compute(samples, validSampleCount: samples.count, into: $0)
            }
        }
        try features.withUnsafeBufferPointer {
            try engine.encode($0, validFrameCount: frameCount)
        }
        var next = configuration.endToken
        for token in prompt { next = try engine.predict(after: token) }
        var tokens: [Int] = []
        var reachedContextLimit = false
        while next != configuration.endToken {
            try Task.checkCancellation()
            tokens.append(next)
            guard prompt.count + tokens.count <= configuration.contextLength else {
                reachedContextLimit = true
                break
            }
            next = try engine.predict(after: next)
        }
        let text = tokenizers.text.decode(tokens)
        var words: [Word] = []
        if let aligner, !text.isEmpty, !reachedContextLimit || samples.count < CohereSegmenter.splitSamples {
            words = aligner.align(
                text,
                language: language,
                logits: try engine.alignmentLogits(),
                frameCount: frameCount
            ).map {
                let hop = ParakeetMelFrontend.hopLength
                return Word(
                    range: $0.range,
                    samples: $0.frames.lowerBound * hop ..< $0.frames.upperBound * hop
                )
            }
        }
        return Transcript(text: text, words: words, reachedContextLimit: reachedContextLimit)
    }
}

/// Chooses where to split long audio into segments, as the feature extractor in transformers
/// does: where the quietest 100 ms of the last 5 of 35 seconds starts.
enum CohereSegmenter {
    static let sampleRate = 16_000
    /// The longest segment.
    static let maximumSamples = 35 * sampleRate
    /// How much of the end of the longest segment is searched for a quiet point.
    static let searchSamples = 5 * sampleRate
    /// The length of the windows whose loudness is compared.
    static let windowSamples = sampleRate / 10
    /// The shortest segment that a cut leaves. The model card advises against automatic
    /// language identification on shorter clips.
    static let minimumSamples = 4 * sampleRate
    /// The shortest segment that is split when its transcript does not fit the context.
    static let splitSamples = 2 * minimumSamples

    /// The sample at which to end the first segment of audio that is longer than one segment.
    static func boundary(in samples: UnsafeBufferPointer<Float>) -> Int {
        let end = min(maximumSamples, samples.count - minimumSamples)
        return quietest(in: samples, range: end - searchSamples ..< end)
    }

    /// The sample at which to split a segment of at least `splitSamples` in two: a quiet point
    /// in the middle half that leaves `minimumSamples` on both sides.
    static func middle(of samples: UnsafeBufferPointer<Float>) -> Int {
        let start = max(samples.count / 4, minimumSamples)
        let end = min(samples.count * 3 / 4, samples.count - minimumSamples)
        return quietest(in: samples, range: start ..< end)
    }

    /// The start of the window with the least energy in a range, or the middle of a short range.
    static func quietest(in samples: UnsafeBufferPointer<Float>, range: Range<Int>) -> Int {
        guard range.count > windowSamples else { return (range.lowerBound + range.upperBound) / 2 }
        var quietest = range.lowerBound
        var least = Float.infinity
        for start in stride(
            from: range.lowerBound,
            to: range.upperBound - windowSamples,
            by: windowSamples
        ) {
            let energy = samples[start ..< start + windowSamples].reduce(0) { $0 + $1 * $1 }
            if energy < least {
                least = energy
                quietest = start
            }
        }
        return quietest
    }
}

/// The noise that the feature extractor in transformers adds to samples: PyTorch's normally
/// distributed numbers from a Mersenne Twister whose seed is the number of samples.
enum CohereDither {
    static func add(to samples: [Float], scale: Float) -> [Float] {
        guard scale > 0 else { return samples }
        return zip(samples, noise(count: samples.count)).map { $0 + scale * $1 }
    }

    /// `torch.randn(count)` on the CPU with a generator seeded with `count`, which is at least 16.
    static func noise(count: Int) -> [Float] {
        precondition(count >= 16)
        var generator = MersenneTwister(seed: UInt32(truncatingIfNeeded: count))
        func uniform() -> Float { Float(generator.next() & 0xFF_FFFF) * 0x1p-24 }
        var values = (0 ..< count).map { _ in uniform() }
        /// Transforms 16 uniform values into normally distributed ones (Box and Muller).
        func transform(_ start: Int) {
            for index in start ..< start + 8 {
                let radius = (-2 * log(1 - values[index])).squareRoot()
                let angle = 2 * Float.pi * values[index + 8]
                values[index] = radius * cos(angle)
                values[index + 8] = radius * sin(angle)
            }
        }
        for start in stride(from: 0, through: count - 16, by: 16) { transform(start) }
        if !count.isMultiple(of: 16) {
            for index in count - 16 ..< count { values[index] = uniform() }
            transform(count - 16)
        }
        return values
    }

    /// The MT19937 generator.
    private struct MersenneTwister {
        private var state: [UInt32]
        private var index = 624

        init(seed: UInt32) {
            state = [seed]
            for index in 1 ..< 624 {
                let last = state[index - 1]
                state.append(1_812_433_253 &* (last ^ (last >> 30)) &+ UInt32(index))
            }
        }

        mutating func next() -> UInt32 {
            if index == 624 {
                for index in 0 ..< 624 {
                    let bits =
                        (state[index] & 0x8000_0000) | (state[(index + 1) % 624] & 0x7FFF_FFFF)
                    let twisted = (bits >> 1) ^ (bits & 1 == 1 ? 0x9908_B0DF : 0)
                    state[index] = state[(index + 397) % 624] ^ twisted
                }
                index = 0
            }
            var value = state[index]
            index += 1
            value ^= value >> 11
            value ^= (value << 7) & 0x9D2C_5680
            value ^= (value << 15) & 0xEFC6_0000
            return value ^ (value >> 18)
        }
    }
}
