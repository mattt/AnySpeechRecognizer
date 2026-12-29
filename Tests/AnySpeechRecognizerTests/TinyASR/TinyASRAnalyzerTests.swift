import AVFoundation
import CoreML
import CoreMedia
import Foundation
import Speech
import Testing

@testable import AnySpeechRecognizer

enum TinyASRFixtures {
    static var environment: [String: String] { ProcessInfo.processInfo.environment }
    static var modelDirectory: URL? {
        environment["ANYSPEECH_TINYASR_MODELS"].map { URL(fileURLWithPath: $0) }
    }
    static var audio: URL? {
        environment["ANYSPEECH_TINYASR_AUDIO"].map { URL(fileURLWithPath: $0) }
    }
    static var language: Locale.Language {
        .init(identifier: environment["ANYSPEECH_TINYASR_LANGUAGE"] ?? "en")
    }
}

/// Opt-in tests of the TinyASR backend through the public analyzer.
/// Set `ANYSPEECH_TINYASR_MODELS` to a directory that `Tools/TinyASRConversion/convert.py` wrote,
/// `ANYSPEECH_TINYASR_AUDIO` to a speech recording, and `ANYSPEECH_TINYASR_LANGUAGE` to its language
/// unless that is English. The recording must have sentences of several words,
/// in a language that writes spaces between words.
@Suite(
    .enabled(if: TinyASRFixtures.modelDirectory != nil && TinyASRFixtures.audio != nil),
    .serialized
)
struct TinyASRAnalyzer {
    let audio = TinyASRFixtures.audio!

    func model(_ computeUnits: MLComputeUnits = .cpuAndGPU) -> TinyASRSpeechModel {
        TinyASRSpeechModel(
            language: TinyASRFixtures.language,
            assets: .directory(TinyASRFixtures.modelDirectory!),
            encoderComputeUnits: computeUnits
        )
    }

    func transcribe(
        _ model: TinyASRSpeechModel,
        _ options: Set<SpeechTranscriber.ResultAttributeOption> = [],
        reporting: Set<SpeechTranscriber.ReportingOption> = []
    ) async throws -> [SpeechTranscriber.Result] {
        let transcriber = SpeechTranscriber(
            model: model,
            reportingOptions: reporting,
            attributeOptions: options
        )
        let analyzer = SpeechAnalyzer(modules: [transcriber])
        async let results = collect(transcriber)
        let file = try AVAudioFile(forReading: audio)
        let time = try #require(try await analyzer.analyzeSequence(from: file))
        try await analyzer.finalizeAndFinish(through: time)
        return try await results
    }

    @Test(arguments: [MLComputeUnits.cpuAndGPU, .cpuOnly])
    func timesTheWordsOfAFile(computeUnits: MLComputeUnits) async throws {
        let model = model(computeUnits)
        #expect(await model.availability(for: .transcription(.init())) == .available)
        let values = try await transcribe(model, [.audioTimeRange])
        #expect(!values.isEmpty)
        #expect(values.allSatisfy { $0.isFinal })
        #expect(zip(values, values.dropFirst()).allSatisfy { $0.range.end <= $1.range.start })
        var count = 0
        for value in values {
            let times = value.text.runs.compactMap {
                $0[AttributeScopes.SpeechAttributes.TimeRangeAttribute.self]
            }
            // Each word has its own time.
            #expect(times.count == value.text.characters.split(whereSeparator: \.isWhitespace).count)
            #expect(times.allSatisfy { $0.duration > .zero })
            count += times.count
            #expect(times.allSatisfy { value.range.start <= $0.start && $0.end <= value.range.end })
            #expect(zip(times, times.dropFirst()).allSatisfy { $0.end <= $1.start })
        }
        #expect(count > values.count)
    }

    /// Volatile results do not change the final ones.
    @Test func publishesVolatileResults() async throws {
        let final = try await transcribe(model(), [.audioTimeRange])
        let all = try await transcribe(model(), [.audioTimeRange], reporting: [.volatileResults])
        #expect(all.contains { !$0.isFinal })
        #expect(all.filter(\.isFinal).map(\.text) == final.map(\.text))
    }

    /// Without the attribute option, results have the same text and no times.
    @Test func omitsTimesUnlessRequested() async throws {
        let plain = try await transcribe(model()).map(\.text)
        let timed = try await transcribe(model(), [.audioTimeRange]).map(\.text)
        #expect(plain.map { String($0.characters) } == timed.map { String($0.characters) })
        #expect(
            plain.allSatisfy { text in
                text.runs.allSatisfy {
                    $0[AttributeScopes.SpeechAttributes.TimeRangeAttribute.self] == nil
                }
            }
        )
    }
}
