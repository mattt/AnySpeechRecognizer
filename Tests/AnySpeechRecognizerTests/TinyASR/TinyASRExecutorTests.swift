import AVFoundation
import CoreML
import CoreMedia
import Foundation
import Speech
import Synchronization
import Testing

@testable import AnySpeechRecognizer

struct TinyASRExecutorTests {
    typealias T = TinyASRTestSupport

    final class Received: Sendable {
        let results = Mutex<[SpeechRecognitionResult]>([])
        let volatileRanges = Mutex<[CMTimeRange?]>([])
        var all: [SpeechRecognitionResult] { results.withLock { $0 } }
        var texts: [String] { all.map { String($0.text.characters) } }
        var sink: SpeechRecognitionResultSink {
            .init(
                publish: { result in
                    try validateTiming(in: result.text, range: result.range)
                    self.results.withLock { $0.append(result) }
                },
                volatile: { range in self.volatileRanges.withLock { $0.append(range) } }
            )
        }
    }

    static let model = TinyASRSpeechModel(
        language: .init(identifier: "en"),
        assets: .directory(URL(fileURLWithPath: "/nonexistent/tinyasr"))
    )

    func executor(_ encoder: FakeTinyASREncoder = .init(), timesWords: Bool = true) async throws
        -> TinyASRExecutor
    {
        let executor = TinyASRExecutor(model: Self.model)
        try await executor.use(T.networks(encoder), timesWords: timesWords)
        return executor
    }

    static func buffer(_ samples: some Collection<Float>, start: Double) throws -> TimedAudioBuffer {
        let buffer = try #require(
            AVAudioPCMBuffer(
                pcmFormat: AudioFormats.monoFloat16k,
                frameCapacity: AVAudioFrameCount(samples.count)
            )
        )
        buffer.frameLength = AVAudioFrameCount(samples.count)
        for (index, sample) in samples.enumerated() { buffer.floatChannelData![0][index] = sample }
        return TimedAudioBuffer(
            buffer: buffer,
            startTime: CMTime(seconds: start, preferredTimescale: 16_000)
        )
    }

    /// Feeds buffers to the executor, and runs an operation after it has appended all of them.
    func run(
        _ executor: TinyASRExecutor,
        _ buffers: [TimedAudioBuffer],
        then operation: (Received) async throws -> Void = { _ in }
    ) async throws -> Received {
        let received = Received()
        let branch = AudioBranch(format: AudioFormats.monoFloat16k)
        let analysis = Task {
            try await executor.analyze(SpeechAnalysisInput(branch: branch), results: received.sink)
        }
        for buffer in buffers {
            try await branch.send(.init(audio: buffer, sourceEnd: buffer.endTime))
        }
        let end = try #require(buffers.last).endTime
        await eventually { await executor.inputEnd == end }
        try await operation(received)
        try await executor.finalize(through: end)
        branch.finish()
        try await analysis.value
        return received
    }

    func timedWords(_ text: AttributedString) -> [(text: String, range: CMTimeRange)] {
        text.runs.compactMap { run in
            run[AttributeScopes.SpeechAttributes.TimeRangeAttribute.self].map {
                (String(text[run.range].characters), $0)
            }
        }
    }

    /// Each sentence is one final result, and times are on the source timeline.
    @Test func publishesOneFinalResultPerPiece() async throws {
        let samples = T.speech([(0.5, 0), (0.1, 1), (1, 2), (0.1, 3)], tail: 1)
        let received = try await run(
            executor(),
            [
                try Self.buffer(samples[..<20_000], start: 2),
                try Self.buffer(samples[20_000...], start: 3.25),
            ]
        )
        #expect(received.texts == ["One two.", " Three end."])
        #expect(received.volatileRanges.withLock { $0.isEmpty })
        #expect(
            received.all.allSatisfy { $0.isFinal && $0.resultsFinalizationTime == $0.range.end }
        )
        #expect(received.all[0].range.end <= received.all[1].range.start)
        let words = received.all.flatMap { timedWords($0.text) }
        #expect(words.map(\.text) == ["One", "two.", "Three", "end."])
        for (word, start) in zip(words, [2.5, 3.2, 4.8, 5.5]) {
            #expect(word.range.start.seconds >= start)
            #expect(word.range.end.seconds <= start + 0.68)
        }
    }

    /// Volatile results precede each final result, start after the last one, and do not change it.
    @Test func publishesVolatileResults() async throws {
        let samples = T.speech([(0.5, 0), (0.1, 1), (1, 2), (0.1, 3)], tail: 1.6)
        let buffers = try stride(from: 0, to: samples.count, by: 1_600).map {
            try Self.buffer(
                samples[$0 ..< min($0 + 1_600, samples.count)],
                start: 2 + Double($0) / 16_000
            )
        }
        let executor = TinyASRExecutor(model: Self.model)
        try await executor.use(T.networks(), reportsVolatileResults: true)
        let received = try await run(executor, buffers)
        let results = received.all
        #expect(results.filter(\.isFinal).map { String($0.text.characters) } == ["One two.", " Three end."])
        #expect(results.first?.isFinal == false && results.last?.isFinal == true)
        #expect(received.texts.contains("One"))
        #expect(received.texts.contains(" Three"))
        var finalized = CMTime(seconds: 2, preferredTimescale: 16_000)
        for result in results {
            #expect(result.range.start >= finalized)
            if result.isFinal {
                finalized = result.range.end
            } else {
                #expect(result.resultsFinalizationTime == finalized)
                #expect(!timedWords(result.text).isEmpty)
            }
        }
        let ranges = received.volatileRanges.withLock { $0 }
        #expect(ranges == results.map { $0.isFinal ? nil : $0.range })
    }

    /// The volatile range ends when its words are gone, in the silence that follows and at a gap.
    @Test(arguments: [0, 10]) func clearsTheRangeOfWordsThatAreGone(gap: Double) async throws {
        let audio = T.speech([(0.2, 0)])
        let executor = TinyASRExecutor(model: Self.model)
        try await executor.use(
            T.networks(ScriptedTinyASREncoder([[15: 0]]), endsTurns: nil),
            reportsVolatileResults: true
        )
        let silence = [Float](repeating: 0, count: 6 * 16_000)
        let buffers = [
            try Self.buffer(audio, start: 0),
            try Self.buffer(silence, start: Double(audio.count) / 16_000 + gap),
        ]
        let received = try await run(executor, buffers) { received in
            // The second buffer is decoded after the executor has appended it.
            await eventually { received.volatileRanges.withLock { $0.count } == 2 }
        }
        #expect(received.texts == ["One"])
        let ranges = received.volatileRanges.withLock { $0 }
        #expect(ranges == [received.all[0].range, nil])
    }

    /// Volatile results after a finalization report that the audio before its time is final,
    /// also when that audio had no words.
    @Test func reportsTheTimeOfAFinalizationWithoutWords() async throws {
        let executor = TinyASRExecutor(model: Self.model)
        try await executor.use(T.networks(), reportsVolatileResults: true)
        let received = Received()
        let branch = AudioBranch(format: AudioFormats.monoFloat16k)
        let analysis = Task {
            try await executor.analyze(SpeechAnalysisInput(branch: branch), results: received.sink)
        }
        let silence = try Self.buffer([Float](repeating: 0, count: 32_000), start: 0)
        try await branch.send(.init(audio: silence, sourceEnd: silence.endTime))
        await eventually { await executor.inputEnd == silence.endTime }
        let time = CMTime(value: 8_000, timescale: 16_000)
        try await executor.finalize(through: time)
        let speech = try Self.buffer(T.speech([(0, 0)]), start: 2)
        try await branch.send(.init(audio: speech, sourceEnd: speech.endTime))
        await eventually { !received.all.isEmpty }
        #expect(received.all.first?.isFinal == false)
        #expect(try #require(received.all.first).resultsFinalizationTime >= time)
        branch.finish()
        try await analysis.value
    }

    @Test func omitsTimesUnlessRequested() async throws {
        let received = try await run(
            executor(timesWords: false),
            [try Self.buffer(T.speech([(0.5, 0)], tail: 1), start: 0)]
        )
        #expect(received.texts == ["One."])
        #expect(timedWords(received.all[0].text).isEmpty)
    }

    /// A gap in the input ends a sentence, and times continue after the gap.
    @Test func endsAPieceAtAGap() async throws {
        let received = try await run(
            executor(),
            [
                try Self.buffer(T.speech([(0.2, 0)]), start: 0),
                try Self.buffer(T.speech([(0.2, 1)]), start: 10),
            ]
        )
        #expect(received.texts == ["One.", " Two."])
        #expect(try #require(received.all.last).range.start.seconds >= 10)
        #expect(received.all[0].range.end.seconds <= 0.8)
    }

    /// Finalization publishes the words up to its time once, and later audio goes on from there.
    @Test func finalizesThroughATime() async throws {
        let samples = T.speech([(0.2, 0), (0.1, 1), (0.1, 2)])
        let received = try await run(executor(), [try Self.buffer(samples, start: 0)]) { received in
            #expect(received.all.isEmpty)
        }
        #expect(received.texts == ["One two three."])

        let executor = try await executor()
        let parts = try await run(executor, [try Self.buffer(samples, start: 0)]) { received in
            let time = CMTime(value: 14_000, timescale: 16_000)
            try await executor.finalize(through: time)
            #expect(received.texts == ["One."])
            #expect(received.all[0].range.end <= time + SegmentedAudio.time(1))
            try await executor.finalize(through: time)
            #expect(received.all.count == 1)
        }
        #expect(parts.texts == ["One.", " Two three."])
        #expect(parts.all[1].range.start.seconds >= 0.87)
    }

    /// A finalization that fails keeps its audio, so that the next one publishes the words once.
    @Test func keepsTheAudioOfAFailedDecoding() async throws {
        let encoder = FakeTinyASREncoder()
        let executor = try await executor(encoder)
        encoder.willEncode = { throw TestFailure.backend }
        let audio = try Self.buffer(T.speech([(0.2, 0)]), start: 0)
        let received = try await run(executor, [audio]) { received in
            await #expect(throws: SpeechRecognitionError.self) {
                try await executor.finalize(through: audio.endTime)
            }
            #expect(received.all.isEmpty)
            encoder.willEncode = nil
        }
        #expect(received.texts == ["One."])
    }

    /// A sink that a test holds back. It accepts a result also when its task is cancelled.
    final class HeldSink: Sendable {
        let received = Received()
        let gate = Gate()
        let attempts = Mutex(0)
        /// The attempts that fail before the sink accepts a result.
        let failures: Int

        init(failures: Int = 0) { self.failures = failures }

        var sink: SpeechRecognitionResultSink {
            let accepted = received.sink
            return .init(
                publish: { result in
                    let attempt = self.attempts.withLock {
                        $0 += 1
                        return $0
                    }
                    if attempt <= self.failures { throw CancellationError() }
                    await self.gate.wait()
                    try await accepted.emit(result)
                },
                volatile: { accepted.setVolatileRange($0) }
            )
        }
    }

    /// Starts an analysis of audio, and waits until its sink has a result.
    func analyze(
        _ executor: TinyASRExecutor,
        _ audio: TimedAudioBuffer,
        _ held: HeldSink
    ) async throws -> (branch: AudioBranch, task: Task<Void, any Error>) {
        let branch = AudioBranch(format: AudioFormats.monoFloat16k)
        let task = Task {
            try await executor.analyze(SpeechAnalysisInput(branch: branch), results: held.sink)
        }
        try await branch.send(.init(audio: audio, sourceEnd: audio.endTime))
        await eventually { held.attempts.withLock { $0 } > 0 }
        return (branch, task)
    }

    /// Finalization returns after the sink has accepted a result that the analysis is publishing.
    /// A finalization that is cancelled does not wait, and does not cancel the analysis's result.
    @Test func finalizationWaitsForEarlierResults() async throws {
        let executor = try await executor()
        let audio = try Self.buffer(T.speech([(0.2, 0)], tail: 2), start: 0)
        let held = HeldSink()
        let analysis = try await analyze(executor, audio, held)
        let time = CMTime(value: 4_000, timescale: 16_000)
        let finalization = Task {
            try await executor.finalize(through: time)
            return held.received.texts
        }
        let cancelled = Task { try await executor.finalize(through: time) }
        cancelled.cancel()
        await #expect(throws: CancellationError.self) { try await cancelled.value }
        try await Task.sleep(for: .milliseconds(50))
        #expect(held.received.all.isEmpty)
        await held.gate.open()
        #expect(try await finalization.value == ["One."])
        analysis.branch.finish()
        try await analysis.task.value
        #expect(held.attempts.withLock { $0 } == 1)
    }

    /// A result that the sink did not accept is published by the next finalization, once.
    @Test func publishesAnUnacceptedResultAgain() async throws {
        let executor = try await executor()
        let held = HeldSink(failures: 1)
        await held.gate.open()
        let audio = try Self.buffer(T.speech([(0.2, 0)]), start: 0)
        let branch = AudioBranch(format: AudioFormats.monoFloat16k)
        let analysis = Task {
            try await executor.analyze(SpeechAnalysisInput(branch: branch), results: held.sink)
        }
        try await branch.send(.init(audio: audio, sourceEnd: audio.endTime))
        await eventually { await executor.inputEnd == audio.endTime }
        await #expect(throws: CancellationError.self) {
            try await executor.finalize(through: audio.endTime)
        }
        #expect(held.received.all.isEmpty)
        for _ in 0 ..< 2 { try await executor.finalize(through: audio.endTime) }
        #expect(held.received.texts == ["One."])
        #expect(held.attempts.withLock { $0 } == 2)
        branch.finish()
        try await analysis.value
    }

    /// After cancellation, a sink that accepts its result late receives no range and no other result.
    @Test func reportsNoRangeAfterCancellation() async throws {
        let executor = TinyASRExecutor(model: Self.model)
        try await executor.use(T.networks(), reportsVolatileResults: true)
        let held = HeldSink()
        let audio = try Self.buffer(T.speech([(0.2, 0), (1, 1)], tail: 2), start: 0)
        let analysis = try await analyze(executor, audio, held)
        let finalization = Task { try await executor.finalize(through: audio.endTime) }
        try await Task.sleep(for: .milliseconds(20))
        await executor.cancel()
        await held.gate.open()
        analysis.branch.finish()
        _ = await analysis.task.result
        _ = await finalization.result
        #expect(held.attempts.withLock { $0 } == 1)
        #expect(held.received.volatileRanges.withLock { $0.isEmpty })
    }

    @Test func stopsAfterCancellation() async throws {
        let executor = try await executor()
        let audio = try Self.buffer(T.speech([(0.2, 0)]), start: 0)
        let received = Received()
        let branch = AudioBranch(format: AudioFormats.monoFloat16k)
        let analysis = Task {
            try await executor.analyze(SpeechAnalysisInput(branch: branch), results: received.sink)
        }
        try await branch.send(.init(audio: audio, sourceEnd: audio.endTime))
        await eventually { await executor.inputEnd == audio.endTime }
        await executor.cancel()
        try await executor.finalize(through: audio.endTime)
        branch.finish()
        _ = await analysis.result
        #expect(received.all.isEmpty)
    }

    /// Unsupported requests and languages fail before the model loads a file.
    @Test func rejectsRequestsBeforeLoading() async throws {
        func kind(
            _ language: String,
            _ request: SpeechRecognitionRequest,
            _ units: MLComputeUnits = .cpuAndGPU
        ) async -> SpeechRecognitionError.Kind? {
            let model = TinyASRSpeechModel(
                language: .init(identifier: language),
                assets: .directory(URL(fileURLWithPath: "/nonexistent/tinyasr")),
                encoderComputeUnits: units
            )
            let error = await #expect(throws: SpeechRecognitionError.self) {
                try await model.makeExecutor().prepare(
                    .init(request: request, audioFormat: AudioFormats.monoFloat16k)
                )
            }
            return error?.kind
        }
        let plain = SpeechRecognitionRequest.transcription(.init())
        #expect(await kind("en", .dictation(.init())) == .unsupportedConfiguration)
        #expect(await kind("sw", plain) == .unsupportedLanguage)
        #expect(await kind("en", plain, .cpuAndNeuralEngine) == .unsupportedConfiguration)
        #expect(await kind("en", plain, .all) == .missingAssets)
        #expect(await kind("en", plain) == .missingAssets)
    }
}

/// The choice of windows and compute units, with fake windows.
struct CoreMLTinyASREncoderTests {
    final class Log {
        var loads: [String] = []
        var runs: [String] = []
        var failing: [String: any Error] = [:]
        var failsToLoad: Set<String> = []
    }

    struct Window: CoreMLTinyASREncoder.Window {
        let name: String
        let log: Log
        func encode(_ features: [Float], frames: Int) throws -> [Float] {
            log.runs.append(name)
            if let error = log.failing[name] { throw error }
            return [Float(frames)]
        }
    }

    func encoder(_ log: Log, _ computeUnits: MLComputeUnits = .cpuAndGPU) -> CoreMLTinyASREncoder {
        CoreMLTinyASREncoder(windows: [256, 512, 1088], computeUnits: computeUnits) { frames, units in
            let name = "\(units.name) \(frames)"
            log.loads.append(name)
            if log.failsToLoad.contains(name) { throw TestFailure.backend }
            return Window(name: name, log: log)
        }
    }

    func features(frames: Int) -> [Float] { [Float](repeating: 0, count: (2 * frames + 7) * 80) }

    @Test func usesTheShortestWindowAndLoadsItOnce() throws {
        let log = Log()
        let encoder = encoder(log)
        for frames in [100, 256, 257, 512, 1_088, 100] {
            #expect(try encoder.encode(features(frames: frames)) == [Float(frames)])
        }
        #expect(log.loads == ["cpuAndGPU 256", "cpuAndGPU 512", "cpuAndGPU 1088"])
        #expect(log.runs.map { $0.split(separator: " ")[1] } == ["256", "256", "512", "512", "1088", "256"])
        // One more feature frame makes no frame.
        #expect(try encoder.encode([Float](repeating: 0, count: (2 * 256 + 8) * 80)) == [256])
        #expect(throws: SpeechRecognitionError.self) { try encoder.encode(features(frames: 1_089)) }
    }

    @Test func loadsEveryWindowForLiveInput() throws {
        let log = Log()
        let encoder = encoder(log)
        try encoder.loadWindows()
        #expect(try encoder.encode(features(frames: 300)) == [300])
        #expect(log.loads == ["cpuAndGPU 256", "cpuAndGPU 512", "cpuAndGPU 1088"])
    }

    /// Preparation goes on with the CPU when the GPU does not load a window, as inference does.
    @Test func loadsWindowsOnTheCPUWhenTheGPUFails() throws {
        let log = Log()
        log.failsToLoad = ["cpuAndGPU 256"]
        let encoder = encoder(log)
        try encoder.loadWindows()
        #expect(log.loads == ["cpuAndGPU 256", "cpuOnly 256", "cpuOnly 512", "cpuOnly 1088"])
        #expect(try encoder.encode(features(frames: 300)) == [300])
    }

    /// After a failure of the GPU, some pieces run on the CPU before the GPU is tried again.
    @Test func runsOnTheCPUWhileTheGPUFails() throws {
        let log = Log()
        let encoder = encoder(log)
        func units(_ count: Int) throws -> String {
            log.runs = []
            for _ in 0 ..< count { #expect(try encoder.encode(features(frames: 100)) == [100]) }
            return log.runs.map { $0.hasPrefix("cpuOnly") ? "C" : "G" }.joined()
        }
        #expect(try units(2) == "GG")
        log.failing = ["cpuAndGPU 256": TestFailure.backend]
        #expect(try units(8) == "GCCCGCCCCC")
        log.failing = [:]
        #expect(try units(2) == "GG")
        #expect(log.loads == ["cpuAndGPU 256", "cpuOnly 256"])
        // A lasting fault costs few attempts.
        log.failing = ["cpuAndGPU 256": TestFailure.backend]
        #expect(try units(1_000).count { $0 == "G" } == 34)
    }

    @Test func runsOnTheCPUWhenTheGPUWindowDoesNotLoad() throws {
        let log = Log()
        log.failsToLoad = ["cpuAndGPU 512"]
        #expect(try encoder(log).encode(features(frames: 300)) == [300])
    }

    /// The CPU cannot help with a cancellation or with a model that does not match its pack.
    @Test func doesNotRepeatOtherErrorsOnTheCPU() {
        let log = Log()
        log.failing = ["cpuAndGPU 256": CancellationError()]
        #expect(throws: CancellationError.self) { try encoder(log).encode(features(frames: 100)) }
        log.failing = ["cpuAndGPU 256": SpeechRecognitionError.missingAssets("")]
        let error = #expect(throws: SpeechRecognitionError.self) {
            try encoder(log).encode(features(frames: 100))
        }
        #expect(error?.kind == .missingAssets)
        #expect(log.runs == ["cpuAndGPU 256", "cpuAndGPU 256"])
    }

    /// When the CPU fails too, the error is that of the selected compute units.
    @Test func reportsAFailureOfBoth() {
        struct Failure: Error, Equatable { let units: String }
        let log = Log()
        log.failing = [
            "cpuAndGPU 256": Failure(units: "GPU"), "cpuOnly 256": Failure(units: "CPU"),
        ]
        #expect(throws: Failure(units: "GPU")) { try encoder(log).encode(features(frames: 100)) }
        #expect(log.runs == ["cpuAndGPU 256", "cpuOnly 256"])
        log.runs = []
        #expect(throws: Failure(units: "CPU")) {
            try encoder(log, .cpuOnly).encode(features(frames: 100))
        }
        #expect(log.runs == ["cpuOnly 256"])
    }

    /// The output must have the type, the shape, and the layout that the token search reads.
    @Test func checksTheOutput() throws {
        func array(
            _ shape: [Int] = [1, 4, 3],
            strides: [Int]? = nil,
            type: MLMultiArrayDataType = .float16
        ) throws -> MLMultiArray {
            guard let strides else {
                let array = try MLMultiArray(shape: shape.map { $0 as NSNumber }, dataType: type)
                for index in 0 ..< array.count { array[index] = index as NSNumber }
                return array
            }
            let memory = UnsafeMutableRawPointer.allocate(byteCount: 256, alignment: 64)
            memory.initializeMemory(as: UInt8.self, repeating: 0, count: 256)
            return try MLMultiArray(
                dataPointer: memory,
                shape: shape.map { $0 as NSNumber },
                dataType: type,
                strides: strides.map { $0 as NSNumber },
                deallocator: { $0.deallocate() }
            )
        }
        func rows(_ array: MLMultiArray, count: Int = 2) throws -> [Float] {
            try CoreMLTinyASREncoder.rows(count, of: array, rows: 4, width: 3)
        }
        #expect(try rows(array()) == [0, 1, 2, 3, 4, 5])
        #expect(try rows(array(strides: [32, 8, 1])).count == 6)
        for bad in [
            try array([1, 5, 3]), try array([1, 4, 2]), try array([2, 4, 3]), try array([4, 3]),
            try array(type: .float32), try array(strides: [8, 2, 1]), try array(strides: [1, 4, 16]),
        ] {
            let error = #expect(throws: SpeechRecognitionError.self) { try rows(bad) }
            #expect(error?.kind == .missingAssets)
        }
        #expect(throws: SpeechRecognitionError.self) { try rows(array(), count: 5) }
    }
}
