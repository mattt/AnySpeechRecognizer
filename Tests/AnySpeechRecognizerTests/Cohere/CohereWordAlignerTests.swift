import Foundation
import Testing

@testable import AnySpeechRecognizer

/// Word times against transformers' `CohereAsrV2Processor`, step by step.
struct CohereWordAlignerTests {
    typealias T = CohereTestSupport

    let aligner = CohereWordAligner(
        tokenizers: T.tokenizers,
        configuration: T.configuration()
    )

    /// Texts in 14 languages split into the same words, with the same labels.
    @Test(arguments: T.alignment.words.indices)
    func findsWordsAndLabels(index: Int) {
        let reference = T.alignment.words[index]
        let words = aligner.words(in: reference.text, language: reference.language)
        let actual = words.filter { !$0.labels.isEmpty }.map {
            CohereAlignmentFixture.Words.Word(
                text: T.tokenizers.characters.normalize(String(reference.text[$0.range]))
                    .reduce(into: "") { $0.unicodeScalars.append($1.scalar) }
                    .trimmingCharacters(in: .whitespaces),
                labels: $0.labels
            )
        }
        #expect(actual.map(\.labels) == reference.words.map(\.labels), "\(reference.text)")
        // A Japanese token can end inside a character, such as a kana and its voicing mark,
        // where the runtime's word has the whole character.
        if reference.language != "ja" {
            #expect(
                actual.map { Array($0.text.unicodeScalars) }
                    == reference.words.map {
                        Array($0.text.trimmingCharacters(in: .whitespaces).unicodeScalars)
                    }
            )
        }
        // Words are in order and do not overlap.
        #expect(
            zip(words, words.dropFirst()).allSatisfy { $0.range.upperBound <= $1.range.lowerBound }
        )
    }

    @Test func decodesTokens() {
        for reference in T.alignment.decoding {
            let text = T.tokenizers.text.decode(reference.tokens)
            #expect(Array(text.unicodeScalars) == Array(reference.text.unicodeScalars))
        }
    }

    /// Texts are timed from logits as transformers times them: with enough tokens, with barely
    /// enough, with each token split in two, with CTC times where no boundary placement is
    /// possible, and not at all where there are too few tokens.
    @Test(arguments: T.alignment.times.indices)
    func timesWords(index: Int) {
        let reference = T.alignment.times[index]
        let alignment = aligner.configuration.alignment
        let tokens = aligner.configuration.tokenCount(frames: reference.frameCount)
        let words = aligner.words(in: reference.text, language: reference.language)
        let used = Set(words.flatMap(\.labels) + [alignment.blank]).sorted()
        var logits = [Float](repeating: -200, count: tokens * alignment.classes)
        var boundaries = [Float](repeating: 0, count: reference.frameCount * 2)
        var generator = T.Generator(state: reference.seed)
        for token in 0 ..< tokens {
            for label in used {
                let value = generator.values(1)[0]
                logits[token * alignment.classes + label] = reference.isFlat ? 0 : value
            }
        }
        if !reference.isFlat { boundaries = generator.values(boundaries.count) }
        // The aligner reads the logits of the classes that it uses, without normalization.
        let timed = aligner.align(
            reference.text,
            language: reference.language,
            frameCount: reference.frameCount
        ) { classes in
            #expect(classes == used)
            return .init(
                labels: (0 ..< tokens).flatMap { token in
                    classes.map { logits[token * alignment.classes + $0] }
                },
                boundaries: boundaries
            )
        }
        #expect(
            timed.flatMap { [$0.frames.lowerBound, $0.frames.upperBound] } == reference.frames,
            "\(reference.text), \(reference.frameCount) frames"
        )
    }

    @Test(arguments: T.alignment.boundaries.indices)
    func placesBoundaries(index: Int) {
        let reference = T.alignment.boundaries[index]
        var generator = T.Generator(state: reference.seed)
        _ = generator.next()
        let starts = generator.values(reference.count + 1).map(Double.init)
        let ends = generator.values(reference.count + 1).map(Double.init)
        let placed = CohereWordAligner.placeBoundaries(
            starts: starts,
            ends: ends,
            anchors: stride(from: 0, to: reference.anchors.count, by: 2).map {
                reference.anchors[$0] ..< reference.anchors[$0 + 1]
            },
            window: reference.window,
            penalty: 0.05,
            minimum: 6
        )
        #expect(placed?.flatMap { [$0.lowerBound, $0.upperBound] } == reference.frames)
    }

    /// A word without a time, here a dash, keeps its place in the text.
    @Test func skipsPunctuation() {
        let words = aligner.words(in: "Well — um… don't", language: "en")
        #expect(words.filter { !$0.labels.isEmpty }.count == 3)
        #expect(words.count == 4)
    }

    /// A punctuation-only transcript has no labels and does not call the logits closure.
    @Test func skipsLogitsForPunctuationOnlyTranscript() {
        let timed = aligner.align("— … !?", language: "en", frameCount: 100) { _ in
            Issue.record("The word aligner requested logits for a punctuation-only transcript.")
            return .init(labels: [], boundaries: [])
        }
        #expect(timed.isEmpty)
    }
}
