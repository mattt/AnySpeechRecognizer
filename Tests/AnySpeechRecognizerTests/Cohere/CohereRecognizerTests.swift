import Foundation
import Testing

@testable import AnySpeechRecognizer

struct CohereRecognizerTests {
    typealias T = CohereTestSupport

    /// The engine receives the features that transformers computes, including its noise.
    @Test(arguments: T.audio.features.indices)
    func computesFeatures(index: Int) throws {
        let reference = T.audio.features[index]
        let engine = T.engine("")
        let recognizer = try CohereRecognizer(
            engine: engine,
            tokenizers: T.tokenizers,
            timesWords: false
        )
        _ = try recognizer.transcribe(T.noise(count: reference.sampleCount))
        #expect(engine.frameCounts == [reference.frameCount])
        let frames = engine.configuration.audio.frames
        var largest: Float = 0
        for (row, frame) in reference.frames.enumerated() {
            for (column, bin) in reference.bins.enumerated() {
                let value = engine.features[bin * frames + frame]
                largest = max(largest, abs(value - reference.values[row][column]))
            }
        }
        #expect(largest < 1e-3, "largest difference \(largest)")
        let noise = CohereDither.noise(count: reference.sampleCount)
        let ends: [Float] = Array(noise.prefix(20)) + Array(noise.suffix(20))
        let expected: [Float] = reference.firstNoise + reference.lastNoise
        try #require(ends.count == expected.count)
        let differences: [Float] = zip(ends, expected).map { abs($0 - $1) }
        #expect(differences.max()! < 1e-5)
    }

    /// Long audio is cut where transformers cuts it while 39 seconds or more remain.
    /// A shorter remainder is cut so that at least 4 seconds follow.
    @Test(arguments: T.audio.segments.indices)
    func cutsLongAudio(index: Int) {
        let reference = T.audio.segments[index]
        var samples = T.noise(count: reference.seconds * CohereSegmenter.sampleRate)[...]
        var lengths: [Int] = []
        while samples.count > CohereSegmenter.maximumSamples {
            lengths.append(samples.withUnsafeBufferPointer { CohereSegmenter.segmenter.boundary(in: $0) })
            samples = samples.dropFirst(lengths.last!)
        }
        #expect(lengths + [samples.count] == reference.lengths)
    }

    @Test func leavesNoShortSegment() {
        for seconds in [35.1, 36, 38, 39] {
            let samples = T.noise(count: Int(seconds * 16_000))
            let cut = samples.withUnsafeBufferPointer { CohereSegmenter.segmenter.boundary(in: $0) }
            #expect(cut <= CohereSegmenter.maximumSamples)
            #expect(samples.count - cut >= CohereSegmenter.minimumSamples)
        }
    }

    /// A split of a dense segment leaves at least 4 seconds on both sides.
    @Test(arguments: [8, 9, 12, 35])
    func splitsIntoLongParts(seconds: Int) {
        // Equal energies, of which the first is the quietest.
        let samples = [Float](repeating: 0, count: seconds * 16_000)
        let middle = samples.withUnsafeBufferPointer { CohereSegmenter.segmenter.middle(of: $0) }
        #expect(middle >= CohereSegmenter.minimumSamples)
        #expect(samples.count - middle >= CohereSegmenter.minimumSamples)
    }

    /// The prompt holds the transcript mode and the language.
    @Test func promptsWithModeAndLanguage() throws {
        for (mode, language, prompt) in [
            (CohereSpeechModel.TranscriptMode.verbatim, String?.none, [100, 101, 105]),
            (.clean, "ja", [100, 102, 104]),
        ] {
            let engine = T.engine("")
            let recognizer = try CohereRecognizer(
                engine: engine,
                tokenizers: T.tokenizers,
                mode: mode,
                language: language,
                timesWords: false
            )
            #expect(try recognizer.transcribe(T.noise(count: 16_000)).text.isEmpty)
            #expect(engine.sequences == [prompt])
        }
        #expect(throws: SpeechRecognitionError.self) {
            try T.configuration().prompt(mode: .verbatim, language: "sv")
        }
    }

    @Test func timesWordsOnlyOnRequest() throws {
        for timesWords in [false, true] {
            let engine = T.engine("Well um don't stop")
            let recognizer = try CohereRecognizer(
                engine: engine,
                tokenizers: T.tokenizers,
                timesWords: timesWords
            )
            let transcript = try recognizer.transcribe(T.noise(count: 80_000))
            #expect(transcript.text == "Well um don't stop")
            let words: [String] = transcript.words.map { String(transcript.text[$0.range]) }
            let expected: [String] = timesWords ? ["Well", "um", "don't", "stop"] : []
            #expect(words == expected)
            #expect(engine.alignmentCount == (timesWords ? 1 : 0))
        }
    }

    /// Decoding stops at the end of the context.
    @Test func stopsAtTheContextLimit() throws {
        let engine = T.engine("Well", context: 16)
        engine.endless = 0
        let recognizer = try CohereRecognizer(
            engine: engine,
            tokenizers: T.tokenizers,
            timesWords: false
        )
        let transcript = try recognizer.transcribe(T.noise(count: 16_000))
        #expect(transcript.reachedContextLimit)
        #expect(engine.sequences[0].count == 16)
    }

    /// Less than 0.1 seconds of audio has no transcript.
    @Test func skipsVeryShortAudio() throws {
        let engine = T.engine("Well")
        let recognizer = try CohereRecognizer(
            engine: engine,
            tokenizers: T.tokenizers,
            timesWords: true
        )
        #expect(try recognizer.transcribe([0.1, 0.2]).text.isEmpty)
        #expect(engine.frameCounts.isEmpty)
    }
}
