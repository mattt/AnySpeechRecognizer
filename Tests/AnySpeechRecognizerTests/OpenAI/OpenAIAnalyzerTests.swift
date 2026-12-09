import AVFoundation
import CoreMedia
import Foundation
import Speech
import Testing

@testable import AnySpeechRecognizer

enum OpenAIFixtures {
    static var environment: [String: String] { ProcessInfo.processInfo.environment }
    static var baseURL: URL? { environment["ANYSPEECH_OPENAI_BASE_URL"].flatMap(URL.init(string:)) }
    static var model: String? { environment["ANYSPEECH_OPENAI_MODEL"] }
    static var audio: URL? {
        environment["ANYSPEECH_OPENAI_AUDIO"].map { URL(fileURLWithPath: $0) }
    }
    static var isEnabled: Bool { baseURL != nil && model != nil && audio != nil }
}

/// Opt-in tests of an OpenAI-compatible server through the public analyzer.
/// Set `ANYSPEECH_OPENAI_BASE_URL` to the server's base URL, such as `http://127.0.0.1:8080/v1`,
/// `ANYSPEECH_OPENAI_MODEL` to its model, and `ANYSPEECH_OPENAI_AUDIO` to a speech recording.
/// The tests send `OPENAI_API_KEY` when it is set.
/// They send the recording to the server, so a hosted server charges for them.
@Suite(.enabled(if: OpenAIFixtures.isEnabled), .serialized)
struct OpenAIAnalyzer {
    let audio = OpenAIFixtures.audio!
    var model: OpenAISpeechModel {
        OpenAISpeechModel(
            baseURL: OpenAIFixtures.baseURL!,
            apiKey: OpenAIFixtures.environment["OPENAI_API_KEY"],
            model: OpenAIFixtures.model!
        )
    }

    @Test func timesTheWordsOfAFile() async throws {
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
            #expect(times.allSatisfy { value.range.start <= $0.start && $0.end <= value.range.end })
        }
    }

    /// Live input in 100 ms blocks gives final results.
    @Test func transcribesLiveInput() async throws {
        let transcriber = SpeechTranscriber(model: model)
        let (stream, continuation) = AsyncStream<AnalyzerInput>.makeStream()
        let analyzer = SpeechAnalyzer(inputSequence: stream, modules: [transcriber])
        async let results = collect(transcriber)
        let file = try AVAudioFile(
            forReading: audio,
            commonFormat: .pcmFormatInt16,
            interleaved: true
        )
        let frames = AVAudioFrameCount(file.processingFormat.sampleRate / 10)
        while file.framePosition < file.length {
            let buffer = try #require(
                AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: frames)
            )
            try file.read(into: buffer, frameCount: frames)
            continuation.yield(AnalyzerInput(buffer: buffer))
        }
        continuation.finish()
        try await analyzer.finalizeAndFinishThroughEndOfInput()
        let values = try await results
        #expect(!values.isEmpty)
        #expect(values.allSatisfy { $0.isFinal })
    }
}
