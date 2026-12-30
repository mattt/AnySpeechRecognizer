import AVFoundation
import CoreMedia
import Foundation
import Testing

@testable import AnySpeechRecognizer

/// What each executor promises about the delivery of its results; see ``ResultDelivery``.
/// `TinyASRExecutorTests` has the tests for TinyASR, whose fake encoder needs other audio.
@Suite(.timeLimit(.minutes(1)))
struct ExecutorDeliveryTests {
    enum Backend: CaseIterable {
        case cohere, qwen, parakeet, sortformer

        static let volatile: [Backend] = [.parakeet, .sortformer]
    }

    /// An executor with a fake engine that analyzes audio for a sink.
    ///
    /// Each word is a tone. Words are 0.4 seconds apart, so that they are one phrase for Parakeet,
    /// and the last one ends with the audio, so that analysis leaves it to finalization.
    struct Session: Sendable {
        static let words = ToneSpeech.script(count: 6)
        static let audio = words.samples[..<((words.tokens.last!.frame + 3) * 1_280)]
        /// The last sample before the last word.
        static let middle = SegmentedAudio.time(words.tokens.last!.frame * 1_280 - 1)
        /// The last sample.
        static let end = SegmentedAudio.time(audio.count - 1)

        let sink = HeldSink()
        let branch = AudioBranch(format: AudioFormats.monoFloat16k)
        let analysis: Task<Void, any Error>
        let finalize: @Sendable (CMTime) async throws -> Void
        let cancel: @Sendable () async -> Void
        let waiterCount: @Sendable () async -> Int

        /// Starts an analysis, which publishes volatile results if the model supports them.
        init(_ backend: Backend, reportsVolatileResults: Bool = true) async throws {
            switch backend {
            case .cohere:
                let engine = CohereTestSupport.engine("Well um", "don't stop")
                self.init(try await CohereExecutorTests().executor(engine))
            case .qwen:
                let scripts = [QwenTestSupport.englishReply, QwenTestSupport.chineseReply]
                self.init(await QwenExecutorTests().executor(scripts: scripts).0)
            case .parakeet:
                let executor = ParakeetExecutor(model: ParakeetSpeechModel())
                await executor.use(
                    FakeParakeetEngine(),
                    vocabulary: ToneSpeech.vocabulary,
                    request: .transcription(
                        .init(reportingOptions: reportsVolatileResults ? [.volatileResults] : [])
                    ),
                    configuration: ParakeetRecognizerTests.live
                )
                self.init(executor)
            case .sortformer:
                let executor = SortformerExecutor(model: try toneModel())
                try await executor.prepare(
                    .init(
                        request: .init(
                            reportingOptions: reportsVolatileResults ? [.volatileResults] : []
                        ),
                        audioFormat: AudioFormats.monoFloat16k
                    )
                )
                self.init(executor)
            }
        }

        private init(_ executor: some SpeechRecognitionExecutor & DeliveringExecutor) {
            let (sink, input) = (sink, SpeechAnalysisInput(branch: branch))
            analysis = Task { try await executor.analyze(input, results: sink.speech) }
            finalize = { try await executor.finalize(through: $0) }
            cancel = { await executor.cancel() }
            waiterCount = { await executor.deliveryWaiterCount }
        }

        private init(_ executor: SortformerExecutor) {
            let (sink, input) = (sink, SpeechAnalysisInput(branch: branch))
            analysis = Task { try await executor.analyze(input, results: sink.diarization) }
            finalize = { try await executor.finalize(through: $0) }
            cancel = { await executor.cancel() }
            waiterCount = { await executor.deliveryWaiterCount }
        }

        /// Sends the audio, with its first sample at a time.
        func send(at start: CMTime = .zero) async throws {
            let buffer = pcmBuffer(frames: Self.audio.count)
            for (index, sample) in Self.audio.enumerated() {
                buffer.floatChannelData![0][index] = sample
            }
            let audio = TimedAudioBuffer(buffer: buffer, startTime: start)
            try await branch.send(.init(audio: audio, sourceEnd: audio.endTime))
        }

        /// Sends the audio, and waits until the executor has processed it.
        func analyze(at start: CMTime = .zero) async throws {
            try await send(at: start)
            try await branch.waitUntilProcessed(mark: branch.sent)
        }

        /// Makes the sink hold what it receives, and waits until an operation sends a result to it.
        func holdResult<T: Sendable>(
            of operation: @escaping @Sendable () async throws -> T
        ) async -> Task<T, any Error> {
            let count = sink.attempts.count
            sink.setAnswer(.hold)
            let task = Task { try await operation() }
            await eventually { sink.attempts.count > count }
            return task
        }

        func finish() async throws {
            branch.finish()
            try await analysis.value
        }
    }

    /// The gap before the second buffer makes analysis publish the rest of the first one.
    /// A finalization of the first one has no audio left, but it waits until the sink has the result.
    @Test(arguments: Backend.allCases)
    func finalizationWaitsForEarlierResults(backend: Backend) async throws {
        let session = try await Session(backend)
        let sink = session.sink
        try await session.analyze()
        let sending = await session.holdResult { try await session.send(at: seconds(10)) }
        try await sending.value
        let attempts = sink.attempts
        let returned = Gate()
        let finalization = Task {
            try await session.finalize(Session.end)
            let results = sink.results
            await returned.open()
            return results
        }
        await eventually {
            if await returned.isOpen { return true }
            return await session.waiterCount() == 1
        }
        await sink.gate.open()
        let results = try await finalization.value
        #expect(results.starts(with: attempts))
        try await session.finish()
    }

    /// A final result that the sink refused stays, and the next finalization delivers it once,
    /// before the results of later audio.
    @Test(arguments: Backend.allCases, [false, true])
    func deliversARefusedResult(backend: Backend, beforeLaterAudio: Bool) async throws {
        func results(refusing: Bool) async throws -> [HeldSink.Output] {
            let session = try await Session(backend)
            try await session.analyze()
            if refusing {
                session.sink.setAnswer(.refuse)
                let count = session.sink.attempts.count
                await #expect(throws: CancellationError.self) {
                    try await session.finalize(Session.end)
                }
                #expect(session.sink.attempts.count == count + 1)
                session.sink.setAnswer(.accept)
            }
            if beforeLaterAudio {
                try await session.analyze(at: seconds(10))
                try await session.finalize(seconds(10) + Session.end)
            }
            for _ in 0 ..< 2 { try await session.finalize(Session.end) }
            try await session.finish()
            return session.sink.results.filter(\.isFinal)
        }
        let expected = try await results(refusing: false)
        let delivered = try await results(refusing: true)
        #expect(!expected.isEmpty)
        #expect(delivered == expected)
    }

    /// Analysis delivers a refused final result with its next buffer, also when no segment ends there.
    @Test(arguments: Backend.allCases)
    func analysisDeliversARefusedResult(backend: Backend) async throws {
        let session = try await Session(backend)
        try await session.analyze()
        session.sink.setAnswer(.refuse)
        await #expect(throws: CancellationError.self) { try await session.finalize(Session.end) }
        let refused = try #require(session.sink.attempts.last)
        #expect(refused.isFinal)
        session.sink.setAnswer(.accept)
        try await session.analyze(at: Session.end + SegmentedAudio.time(1))
        #expect(session.sink.results.count { $0 == refused } == 1)
        try await session.finish()
    }

    /// A finalization that is cancelled after its decoding has used its audio, and no input or
    /// finalization may follow, so it still delivers what the analyzer's sink accepts.
    @Test(arguments: Backend.volatile, [false, true])
    func aCancelledFinalizationDelivers(backend: Backend, whileTheSinkHolds: Bool) async throws {
        let expected = try await Session(backend)
        try await expected.analyze()
        try await expected.finalize(Session.end)

        let session = try await Session(backend)
        try await session.analyze()
        if whileTheSinkHolds {
            let finalization = await session.holdResult { try await session.finalize(Session.end) }
            finalization.cancel()
            await session.sink.gate.open()
            _ = await finalization.result
        } else {
            let finalization = Task {
                withUnsafeCurrentTask { $0?.cancel() }
                try await session.finalize(Session.end)
            }
            _ = await finalization.result
        }
        #expect(session.sink.events == expected.sink.events)
        #expect(session.sink.results.last?.isFinal == true)
        #expect(session.sink.volatileRanges.last == .some(nil))
        try await session.finish()
        try await expected.finish()
    }

    /// While the sink holds the result of one call and another call waits,
    /// the results and the ranges keep the order that they have without the overlap.
    @Test(arguments: Backend.allCases)
    func keepsTheOrderOfOverlappingCalls(backend: Backend) async throws {
        let expected = try await Session(backend)
        try await expected.analyze()
        try await expected.finalize(Session.middle)
        try await expected.finalize(Session.end)
        try await expected.finish()

        let session = try await Session(backend)
        try await session.analyze()
        let first = await session.holdResult { try await session.finalize(Session.middle) }
        let second = Task { try await session.finalize(Session.end) }
        await eventually { await session.waiterCount() == 1 }
        await session.sink.gate.open()
        try await first.value
        try await second.value
        try await session.finish()
        #expect(session.sink.events == expected.sink.events)
        #expect(session.sink.results.count { $0.isFinal } >= 2)
    }

    /// After cancellation, the sink receives nothing: no result of the call that waits,
    /// and no range for the result that it accepts late.
    @Test(arguments: Backend.allCases)
    func sendsNothingAfterCancellation(backend: Backend) async throws {
        let session = try await Session(backend)
        let sink = session.sink
        try await session.analyze()
        let ranges = sink.volatileRanges.count
        let first = await session.holdResult { try await session.finalize(Session.middle) }
        let second = Task { try await session.finalize(Session.end) }
        await eventually { await session.waiterCount() == 1 }
        let attempts = sink.attempts
        await session.cancel()
        await sink.gate.open()
        _ = await first.result
        _ = await second.result
        try await session.finalize(Session.end)
        session.branch.finish()
        _ = await session.analysis.result
        #expect(sink.attempts == attempts)
        #expect(sink.volatileRanges.count == ranges)
    }

    /// One update can have final results and then a volatile one. When the sink refuses the volatile
    /// one, it receives neither of them again, and no range for the volatile one.
    @Test(arguments: Backend.volatile)
    func dropsARefusedVolatileResult(backend: Backend) async throws {
        let session = try await Session(backend)
        let sink = session.sink
        try await session.analyze()
        let count = (attempts: sink.attempts.count, events: sink.events.count)
        sink.setAnswer { $0.isFinal ? .accept : .refuse }
        await #expect(throws: CancellationError.self) { try await session.finalize(Session.middle) }
        #expect(sink.attempts[count.attempts...].map(\.isFinal) == [true, false])
        sink.setAnswer(.accept)
        for _ in 0 ..< 2 { try await session.finalize(Session.end) }
        try await session.finish()
        #expect(sink.attempts[count.attempts...].map(\.isFinal) == [true, false, true])
        let finals = sink.results[count.attempts...].map { HeldSink.Event.result($0) }
        #expect(sink.events[count.events...] == finals + [.volatileRange(nil), .volatileRange(nil)])
    }

    /// The range of a volatile result follows the result.
    @Test(arguments: Backend.volatile)
    func reportsTheRangeAfterTheVolatileResult(backend: Backend) async throws {
        let session = try await Session(backend)
        try await session.analyze()
        try await session.finalize(Session.middle)
        try await session.finalize(Session.end)
        try await session.finish()
        var volatile: CMTimeRange?
        for event in session.sink.events {
            switch event {
            case .result(let output): volatile = output.isFinal ? nil : output.range
            case .volatileRange(let range): #expect(range == volatile)
            }
        }
        #expect(session.sink.volatileRanges.contains { $0 != nil })
        #expect(session.sink.volatileRanges.last == .some(nil))
    }

    @Test(arguments: Backend.allCases)
    func reportsNoRangeWithoutVolatileResults(backend: Backend) async throws {
        let session = try await Session(backend, reportsVolatileResults: false)
        try await session.analyze()
        try await session.finalize(Session.middle)
        try await session.finalize(Session.end)
        try await session.finish()
        #expect(session.sink.results.count >= 2)
        #expect(session.sink.volatileRanges.isEmpty)
    }
}
