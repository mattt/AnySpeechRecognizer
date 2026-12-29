import AVFoundation
import CoreMedia
import Foundation
import Speech

@testable import AnySpeechRecognizer

/// Tests of a model that sends audio to a server, with the helpers that they share.
protocol HostedModelTests {}

extension HostedModelTests {
    /// Transcribes inputs through the public analyzer.
    func transcribe(
        _ model: some SpeechRecognitionModel,
        attributeOptions: Set<SpeechTranscriber.ResultAttributeOption> = [],
        context: AnalysisContext? = nil,
        _ inputs: [AnalyzerInput]
    ) async throws -> [SpeechTranscriber.Result] {
        let transcriber = SpeechTranscriber(model: model, attributeOptions: attributeOptions)
        let analyzer = SpeechAnalyzer(modules: [transcriber])
        if let context { try await analyzer.setContext(context) }
        async let results = collect(transcriber)
        do {
            let (stream, continuation) = AsyncStream<AnalyzerInput>.makeStream()
            for input in inputs { continuation.yield(input) }
            continuation.finish()
            _ = try await analyzer.analyzeSequence(stream)
            try await analyzer.finalizeAndFinishThroughEndOfInput()
        } catch {
            await analyzer.cancelAndFinishNow()
            _ = try? await results
            throw error
        }
        return try await results
    }

    func timedWords(_ text: AttributedString) -> [(text: String, range: CMTimeRange)] {
        text.runs.compactMap { run in
            run[AttributeScopes.SpeechAttributes.TimeRangeAttribute.self].map {
                (String(text[run.range].characters), $0)
            }
        }
    }

    func seconds(_ value: Double) -> CMTime {
        CMTime(seconds: value, preferredTimescale: 16_000)
    }
}
