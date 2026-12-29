import AVFoundation
import CoreMedia
import Foundation
import Synchronization
import Testing

@testable import AnySpeechRecognizer

/// The Parakeet executor with tone "speech"; see ``FakeParakeetEngine``.
struct ParakeetExecutorTests {
    /// Results that a sink received, in order.
    final class Received: Sendable {
        let results = Mutex<[SpeechRecognitionResult]>([])
        var finals: [SpeechRecognitionResult] { results.withLock { $0.filter(\.isFinal) } }
    }

    /// Runs an executor over blocks of audio, and finalizes through a time after each block
    /// that has one.
    private func results(
        of engine: sending FakeParakeetEngine,
        reportingOptions: Set<SpeechTranscriber.ReportingOption>,
        configuration: ParakeetRecognizer.Configuration,
        _ blocks: [(samples: ArraySlice<Float>, finalizeThrough: CMTime?)]
    ) async throws -> [SpeechRecognitionResult] {
        let executor = ParakeetExecutor(model: ParakeetSpeechModel())
        await executor.use(
            engine,
            vocabulary: ToneSpeech.vocabulary,
            request: .transcription(.init(reportingOptions: reportingOptions)),
            configuration: configuration
        )
        let received = Received()
        let sink = SpeechRecognitionResultSink(
            publish: { result in received.results.withLock { $0.append(result) } },
            volatile: { _ in }
        )
        let format = AudioFormats.monoFloat16k
        for block in blocks {
            let count = AVAudioFrameCount(block.samples.count)
            let buffer = try #require(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: count))
            buffer.frameLength = count
            for (index, sample) in block.samples.enumerated() {
                buffer.floatChannelData![0][index] = sample
            }
            let start = CMTime(value: CMTimeValue(block.samples.startIndex), timescale: 16_000)
            let audio = TimedAudioBuffer(buffer: buffer, startTime: start)
            let branch = AudioBranch(format: format)
            let analysis = Task {
                try await executor.analyze(SpeechAnalysisInput(branch: branch), results: sink)
            }
            try await branch.send(.init(audio: audio, sourceEnd: audio.endTime))
            branch.finish()
            try await analysis.value
            if let time = block.finalizeThrough { try await executor.finalize(through: time) }
        }
        return received.results.withLock { $0 }
    }

    /// Fast results are final unless the request also asks for volatile results,
    /// and the final text is the same.
    @Test func fastResultsAreFinalWithoutVolatileResults() async throws {
        let script = ToneSpeech.script(count: 12)
        let end = CMTime(value: CMTimeValue(script.samples.count), timescale: 16_000)
        let blocks = stride(from: 0, to: script.samples.count, by: 1_280).map { start in
            let stop = min(start + 1_280, script.samples.count)
            return (script.samples[start ..< stop], stop == script.samples.count ? end : nil)
        }
        let fast = try await results(
            of: FakeParakeetEngine(),
            reportingOptions: [.fastResults],
            configuration: ParakeetRecognizerTests.live,
            blocks
        )
        #expect(!fast.isEmpty)
        #expect(fast.allSatisfy { $0.isFinal })
        let both = try await results(
            of: FakeParakeetEngine(),
            reportingOptions: [.fastResults, .volatileResults],
            configuration: ParakeetRecognizerTests.live,
            blocks
        )
        #expect(both.contains { !$0.isFinal })
        func finalText(_ results: [SpeechRecognitionResult]) -> String {
            results.filter(\.isFinal).map { String($0.text.characters) }.joined()
        }
        #expect(finalText(fast) == finalText(both))
    }

    /// A finalization can end inside the duration of the last committed token.
    /// A preview then decodes the frames inside that duration, and a word that it finds there
    /// ends before the finalized time. The word is final only when it is committed.
    @Test func aPreviewInsideTheLastTokenIsNotFinal() async throws {
        // "one" starts at frame 10 and lasts four frames; "two" is inside it.
        var samples = [Float](repeating: 0, count: 40 * 1280)
        ToneSpeech.write(token: 1, frames: 10 ..< 11, into: &samples, offset: 0)
        ToneSpeech.write(token: 2, frames: 11 ..< 12, into: &samples, offset: 0)
        let received = try await results(
            of: FakeParakeetEngine(tokenDurations: [1: 4]),
            reportingOptions: [.volatileResults],
            configuration: ParakeetRecognizerTests.live,
            [
                // Finalize through the end of frame 10.
                (samples[..<(15 * 1280)], CMTime(value: 11 * 1280 - 1, timescale: 16_000)),
                (samples[(15 * 1280) ..< (19 * 1280)], nil),
                (samples[(19 * 1280)...], CMTime(value: 40 * 1280, timescale: 16_000)),
            ]
        )
        let finals = received.filter(\.isFinal).map { String($0.text.characters) }
        #expect(finals == ["one", " two"])
    }

    /// A finalization can run while the executor waits to emit the results of an append.
    /// The results of both must still arrive in source order.
    @Test func finalizationDuringEmissionKeepsResultsInOrder() async throws {
        // Each word is its own phrase, because the pauses between words are 11 frames.
        let script = ToneSpeech.script(count: 9, spacing: 12)
        let executor = ParakeetExecutor(model: ParakeetSpeechModel())
        await executor.use(
            FakeParakeetEngine(),
            vocabulary: ToneSpeech.vocabulary,
            request: .transcription(.init(attributeOptions: [.audioTimeRange])),
            configuration: ParakeetRecognizerTests.file
        )
        let received = Received()
        let firstEmitted = Gate()
        let release = Gate()
        let sink = SpeechRecognitionResultSink(
            publish: { result in
                let count = received.results.withLock {
                    $0.append(result)
                    return $0.count
                }
                if count == 1 {
                    await firstEmitted.open()
                    await release.wait()
                }
            },
            volatile: { _ in }
        )

        let format = AudioFormats.monoFloat16k
        let buffer = try #require(
            AVAudioPCMBuffer(
                pcmFormat: format,
                frameCapacity: AVAudioFrameCount(script.samples.count)
            )
        )
        buffer.frameLength = AVAudioFrameCount(script.samples.count)
        for (index, sample) in script.samples.enumerated() {
            buffer.floatChannelData![0][index] = sample
        }
        let audio = TimedAudioBuffer(buffer: buffer, startTime: .zero)
        let branch = AudioBranch(format: format)
        let analysis = Task {
            try await executor.analyze(SpeechAnalysisInput(branch: branch), results: sink)
        }
        try await branch.send(.init(audio: audio, sourceEnd: audio.endTime))

        // The append commits every token and emits all but the last word, which waits.
        // While the first emission waits, finalize through the end of the audio.
        await firstEmitted.wait()
        let finalization = Task { try await executor.finalize(through: audio.endTime) }
        // Give a finalization that does not wait for the emission time to emit its result.
        for _ in 0 ..< 100 where received.finals.count == 1 {
            try await Task.sleep(for: .milliseconds(1))
        }
        await release.open()
        try await finalization.value
        branch.finish()
        try await analysis.value

        let finals = received.finals
        #expect(finals.count == 6)
        var finalized = CMTime.zero
        for result in finals {
            #expect(result.range.start >= finalized)
            finalized = result.resultsFinalizationTime
        }
        #expect(finals.last.map { String($0.text.characters) } == " two.")
    }

    /// A staged directory for Unified, prepared as v3, fails before the encoder loads.
    @Test func preparationRejectsTheVocabularyOfAnotherVariant() async throws {
        try await withTemporaryModelRoot { directory in
            try FileManager.default.createDirectory(
                at: directory,
                withIntermediateDirectories: true
            )
            let pieces = (0 ..< 1024).map { "▁\($0)" }
            try JSONSerialization.data(withJSONObject: pieces).write(
                to: directory.appending(path: "parakeet_vocab.json")
            )
            let executor = ParakeetExecutor(
                model: ParakeetSpeechModel(variant: .v3, assets: .directory(directory))
            )
            let error = await #expect(throws: SpeechRecognitionError.self) {
                try await executor.prepare(
                    .init(request: .transcription(.init()), audioFormat: AudioFormats.monoFloat16k)
                )
            }
            #expect(error?.kind == .unsupportedConfiguration)
            #expect(error?.message.contains("has 1024 tokens, but the v3 variant has 8192") == true)
        }
    }
}
