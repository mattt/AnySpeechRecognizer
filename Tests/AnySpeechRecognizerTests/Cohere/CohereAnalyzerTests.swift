import AVFoundation
import CoreMedia
import Foundation
import Speech
import Testing

@testable import AnySpeechRecognizer

enum CohereFixtures {
    static var environment: [String: String] { ProcessInfo.processInfo.environment }
    static var modelDirectory: URL? {
        environment["ANYSPEECH_COHERE_MODELS"].map { URL(fileURLWithPath: $0) }
    }
    static var audio: URL? {
        environment["ANYSPEECH_COHERE_AUDIO"].map { URL(fileURLWithPath: $0) }
    }
}

/// Opt-in tests of the Cohere Transcribe backend through the public analyzer.
/// Set `ANYSPEECH_COHERE_MODELS` to a directory that `Tools/CohereConversion/convert.py` wrote
/// and `ANYSPEECH_COHERE_AUDIO` to a speech recording.
@Suite(
    .enabled(if: CohereFixtures.modelDirectory != nil && CohereFixtures.audio != nil),
    .serialized
)
struct CohereAnalyzer {
    let audio = CohereFixtures.audio!
    var model: CohereSpeechModel {
        CohereSpeechModel(assets: .directory(CohereFixtures.modelDirectory!))
    }

    @Test func timesTheWordsOfAFile() async throws {
        #expect(await model.availability(for: .transcription(.init())) == .available)
        let transcriber = SpeechTranscriber(model: model, attributeOptions: [.audioTimeRange])
        let analyzer = SpeechAnalyzer(modules: [transcriber])
        async let results = collect(transcriber)
        let file = try AVAudioFile(forReading: audio)
        let time = try #require(try await analyzer.analyzeSequence(from: file))
        try await analyzer.finalizeAndFinish(through: time)
        let values = try await results
        #expect(!values.isEmpty)
        #expect(values.allSatisfy { $0.isFinal })
        #expect(zip(values, values.dropFirst()).allSatisfy { $0.range.end <= $1.range.start })
        for value in values {
            let times = value.text.runs.compactMap {
                $0[AttributeScopes.SpeechAttributes.TimeRangeAttribute.self]
            }
            #expect(!times.isEmpty)
            #expect(times.allSatisfy { $0.duration > .zero })
            #expect(times.allSatisfy { value.range.start <= $0.start && $0.end <= value.range.end })
            #expect(zip(times, times.dropFirst()).allSatisfy { $0.end <= $1.start })
        }
    }

    /// Without the attribute option, results have the same text and no times.
    @Test func omitsTimesUnlessRequested() async throws {
        func transcribe(_ options: Set<SpeechTranscriber.ResultAttributeOption>) async throws
            -> [AttributedString]
        {
            let transcriber = SpeechTranscriber(model: model, attributeOptions: options)
            let analyzer = SpeechAnalyzer(modules: [transcriber])
            async let results = collect(transcriber)
            let file = try AVAudioFile(forReading: audio)
            let time = try #require(try await analyzer.analyzeSequence(from: file))
            try await analyzer.finalizeAndFinish(through: time)
            return try await results.map(\.text)
        }
        let plain = try await transcribe([])
        let timed = try await transcribe([.audioTimeRange])
        #expect(plain.map { String($0.characters) } == timed.map { String($0.characters) })
        #expect(
            plain.allSatisfy { text in
                text.runs.allSatisfy {
                    $0[AttributeScopes.SpeechAttributes.TimeRangeAttribute.self] == nil
                }
            }
        )
    }

    @Test func volatileResultsFailBeforeAnalysis() async throws {
        let transcriber = SpeechTranscriber(model: model, reportingOptions: [.volatileResults])
        let analyzer = SpeechAnalyzer(modules: [transcriber])
        await #expect(throws: SpeechRecognitionError.self) {
            try await analyzer.prepareToAnalyze(in: nil)
        }
        await analyzer.cancelAndFinishNow()
    }
}
