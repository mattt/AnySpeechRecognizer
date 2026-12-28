import AVFoundation
import CoreMedia
import Foundation
import Synchronization
import Testing

@testable import AnySpeechRecognizer

/// Records how much audio its loop has handled when the analyzer finalizes it,
/// and stops in the middle of handling one buffer until a test releases it.
private actor SteppingExecutor: SpeechRecognitionExecutor, SpeakerDiarizationExecutor {
    /// What the executor does with the held buffer after its release.
    enum Ending { case resume, returnEarly, throwError, throwCancellation }

    let held = Gate()
    let release = Gate()
    /// Opens when the analysis loop has returned or thrown.
    let exited = Gate()
    private let heldBuffer: Int
    private let ending: Ending
    private let releasesOnCancel: Bool
    /// Holds each `cancel()` call open, after it has released the held buffer.
    private let cancellationGate: Gate?
    /// Opens when a finalization has reached the executor.
    let finalizing = Gate()
    /// Holds each finalization open.
    private let finalizationGate: Gate?
    private let finalizationError: TestFailure?
    private(set) var branch: AudioBranch?
    private(set) var handledThrough = CMTime.zero
    /// The audio handled at the start of each finalization, by time.
    private(set) var finalizations: [(time: CMTime, handled: CMTime)] = []

    init(
        holding heldBuffer: Int,
        then ending: Ending = .resume,
        releasesOnCancel: Bool = true,
        holdingCancellation cancellationGate: Gate? = nil,
        holdingFinalization finalizationGate: Gate? = nil,
        finalizationError: TestFailure? = nil
    ) {
        self.heldBuffer = heldBuffer
        self.ending = ending
        self.releasesOnCancel = releasesOnCancel
        self.cancellationGate = cancellationGate
        self.finalizationGate = finalizationGate
        self.finalizationError = finalizationError
    }

    func prepare(_ preparation: SpeechRecognitionPreparation) async throws {}
    func prepare(_ preparation: SpeakerDiarizationPreparation) async throws {}

    func analyze(_ input: SpeechAnalysisInput, results: SpeechRecognitionResultSink) async throws {
        try await read(input)
    }

    func analyze(_ input: SpeechAnalysisInput, results: SpeakerDiarizationResultSink) async throws {
        try await read(input)
    }

    private func read(_ input: SpeechAnalysisInput) async throws {
        do {
            try await handle(input)
        } catch {
            await exited.open()
            throw error
        }
        await exited.open()
    }

    private func handle(_ input: SpeechAnalysisInput) async throws {
        branch = input.branch
        var count = 0
        for try await buffer in input {
            count += 1
            if count == heldBuffer {
                await held.open()
                await release.wait()
                switch ending {
                case .resume: break
                case .returnEarly: return
                case .throwError: throw TestFailure.backend
                case .throwCancellation: throw CancellationError()
                }
            }
            handledThrough = buffer.endTime
        }
    }

    func finalize(through time: CMTime) async throws {
        finalizations.append((time, handledThrough))
        await finalizing.open()
        await finalizationGate?.wait()
        if let finalizationError { throw finalizationError }
    }

    func cancelAnalysis(before time: CMTime) async {}

    func cancel() async {
        if releasesOnCancel { await release.open() }
        await cancellationGate?.wait()
    }

    var finalizedTimes: [CMTime] { finalizations.map(\.time) }

    /// Waits until a finalization either waits for this executor or has reached it,
    /// so that releasing the held buffer cannot come too early to show a premature finalization.
    func finalizationArrives(count: Int = 1) async {
        await eventually {
            await self.finalizations.count + (self.branch?.waiterCount ?? 0)
                + (self.branch?.markWaiterCount ?? 0) >= count
        }
    }
}

private struct SteppingModel: SpeechRecognitionModel {
    let modelID = "test/stepping"
    let capabilities = SpeechRecognitionCapabilities(transcription: .init(), liveInput: true)
    let executor: any SpeechRecognitionExecutor
    func makeExecutor() -> any SpeechRecognitionExecutor { executor }
}

private struct SteppingDiarizationModel: SpeakerDiarizationModel {
    let modelID = "test/stepping-diarization"
    let capabilities = SpeakerDiarizationCapabilities(
        maximumSpeakerCount: 4,
        overlappingSpeech: true,
        liveInput: true,
        reportingOptions: []
    )
    let executor: SteppingExecutor
    func makeExecutor() -> any SpeakerDiarizationExecutor { executor }
}

/// Finalization waits until an executor has handled the audio, not only pulled it.
struct FinalizationTests {
    /// Starts live input of one-second buffers, and waits until the executor holds one of them.
    private func start(
        _ executor: SteppingExecutor,
        modules: [any SpeechModule]? = nil,
        seconds count: Int = 2
    ) async throws -> (SpeechAnalyzer, AsyncStream<AnalyzerInput>.Continuation) {
        let analyzer = SpeechAnalyzer(
            modules: modules ?? [SpeechTranscriber(model: SteppingModel(executor: executor))]
        )
        let (stream, continuation) = liveInput()
        try await analyzer.start(inputSequence: stream)
        for _ in 0 ..< count { continuation.yield(input(frames: 16_000)) }
        await executor.held.wait()
        return (analyzer, continuation)
    }

    private func expectHandled(
        _ executor: SteppingExecutor,
        _ expected: [(CMTime, CMTime)],
        sourceLocation: SourceLocation = #_sourceLocation
    ) async {
        let actual = await executor.finalizations
        #expect(actual.map(\.time) == expected.map(\.0), sourceLocation: sourceLocation)
        #expect(actual.map(\.handled) == expected.map(\.1), sourceLocation: sourceLocation)
    }

    @Test(arguments: [false, true])
    func finishFinalizesTheBufferInProgress(diarizes: Bool) async throws {
        let executor = SteppingExecutor(holding: 2)
        let module: any SpeechModule =
            diarizes
            ? SpeakerDiarizer(model: SteppingDiarizationModel(executor: executor))
            : SpeechTranscriber(model: SteppingModel(executor: executor))
        let (analyzer, continuation) = try await start(executor, modules: [module])
        continuation.finish()
        let finish = Task { try await analyzer.finalizeAndFinishThroughEndOfInput() }
        await executor.finalizationArrives()
        await executor.release.open()
        try await finish.value
        await expectHandled(executor, [(seconds(2), seconds(2))])
        #expect(await analyzer.state == .finished)
    }

    @Test func removingAModuleFinalizesTheBufferInProgress() async throws {
        let executor = SteppingExecutor(holding: 2)
        let (analyzer, continuation) = try await start(executor)
        let removal = Task { try await analyzer.setModules([]) }
        await executor.finalizationArrives()
        await executor.release.open()
        try await removal.value
        await expectHandled(executor, [(seconds(2), seconds(2))])
        continuation.finish()
        await analyzer.cancelAndFinishNow()
    }

    /// While input stays open, a time that the executor has handled needs no wait,
    /// and a time in or at the end of the buffer in progress waits for that buffer only.
    @Test func finalizationDuringLiveInputWaitsForItsBuffer() async throws {
        let executor = SteppingExecutor(holding: 2)
        let (analyzer, continuation) = try await start(executor)
        try await analyzer.finalize(through: seconds(0.5))
        try await analyzer.finalize(through: seconds(1))
        let inside = Task { try await analyzer.finalize(through: seconds(1.5)) }
        await executor.finalizationArrives(count: 3)
        let end = Task { try await analyzer.finalize(through: nil) }
        await executor.release.open()
        try await inside.value
        try await end.value
        let times = await executor.finalizations
        // The buffer completes both waits. If the later time reaches the executor first,
        // the earlier one is already final.
        #expect((3 ... 4).contains(times.count))
        #expect(times.last?.time == seconds(2))
        #expect(times.prefix(2).allSatisfy { $0.handled == seconds(1) })
        #expect(times.dropFirst(2).allSatisfy { $0.handled == seconds(2) })
        #expect(await analyzer.state == .analyzing)

        // Audio that has not arrived.
        let later = Task { try await analyzer.finalize(through: seconds(3)) }
        await executor.finalizationArrives(count: times.count + 1)
        #expect(await executor.finalizations.count == times.count)
        continuation.yield(input(frames: 16_000))
        try await later.value
        #expect(await executor.finalizations.last?.handled == seconds(3))
        continuation.finish()
        try await analyzer.finalizeAndFinishThroughEndOfInput()
    }

    /// A slow module delays the finalization as a whole, and not another module's part of it.
    @Test func aSlowModuleDoesNotDelayAnotherModule() async throws {
        let slow = SteppingExecutor(holding: 2)
        let fast = SteppingExecutor(holding: 0)
        let (analyzer, continuation) = try await start(
            slow,
            modules: [slow, fast].map { SpeechTranscriber(model: SteppingModel(executor: $0)) }
        )
        continuation.finish()
        let finish = Task { try await analyzer.finalizeAndFinishThroughEndOfInput() }
        await eventually { await fast.finalizations.count == 1 }
        await slow.finalizationArrives()
        await slow.release.open()
        try await finish.value
        await expectHandled(slow, [(seconds(2), seconds(2))])
        await expectHandled(fast, [(seconds(2), seconds(2))])
    }

    /// The session fails when an executor returns before input ends; a waiting finalization ends.
    @Test func anExecutorThatReturnsEndsTheWait() async throws {
        let executor = SteppingExecutor(holding: 2, then: .returnEarly)
        let (analyzer, continuation) = try await start(executor)
        let finalization = Task { try await analyzer.finalize(through: seconds(2)) }
        await executor.finalizationArrives()
        await executor.release.open()
        _ = await finalization.result
        await eventually { await analyzer.state == .failed }
        continuation.finish()
    }

    @Test func anExecutorThatFailsFailsTheWait() async throws {
        let executor = SteppingExecutor(holding: 2, then: .throwError)
        let (analyzer, continuation) = try await start(executor)
        let finalization = Task { try await analyzer.finalize(through: seconds(2)) }
        await executor.finalizationArrives()
        await executor.release.open()
        await #expect(throws: TestFailure.backend) {
            try await finalization.value
        }
        #expect(await executor.finalizations.isEmpty)
        continuation.finish()
    }

    /// An executor's error from finalization fails the session unchanged,
    /// as the same error from analysis does, and ends the module's results with it.
    @Test func aFinalizationErrorFailsTheSession() async throws {
        let executor = FakeExecutor(finalizationError: .backend)
        let transcriber = SpeechTranscriber(model: FakeModel(executor: executor))
        let analyzer = SpeechAnalyzer(modules: [transcriber])
        let results = Task { try await collect(transcriber) }
        let (_, file) = try audioFile(frames: 16_000)
        let time = try #require(try await analyzer.analyzeSequence(from: file))
        await #expect(throws: TestFailure.backend) {
            try await analyzer.finalizeAndFinish(through: time)
        }
        await #expect(throws: TestFailure.backend) {
            try await results.value
        }
        #expect(await analyzer.state == .failed)
    }

    /// A finalization error fails the session and ends every module's results
    /// while another module's finalization is still running.
    @Test func aFinalizationErrorDoesNotWaitForAnotherModule() async throws {
        let failing = FakeExecutor(finalizationError: .backend)
        let gate = Gate()
        let blocked = FakeExecutor(finalizeGate: gate)
        let transcribers = [failing, blocked].map { SpeechTranscriber(model: FakeModel(executor: $0)) }
        let analyzer = SpeechAnalyzer(modules: transcribers)
        let results = transcribers.map { transcriber in Task { try await collect(transcriber) } }
        let (_, file) = try audioFile(frames: 16_000)
        let time = try #require(try await analyzer.analyzeSequence(from: file))
        let finalization = Task { try await analyzer.finalize(through: time) }
        await blocked.finalizeEntered.wait()
        for result in results {
            await #expect(throws: TestFailure.backend) { try await result.value }
        }
        #expect(await analyzer.state == .failed)
        #expect(await !gate.isOpen)
        await gate.open()
        await #expect(throws: TestFailure.backend) {
            try await finalization.value
        }
    }

    /// Cancelling the session or the caller's task ends the wait, even when the executor is slow
    /// to stop.
    @Test(arguments: [false, true])
    func cancellationEndsTheWait(ofCallerOnly: Bool) async throws {
        let executor = SteppingExecutor(holding: 2, releasesOnCancel: false)
        let (analyzer, continuation) = try await start(executor)
        let finalization = Task { try await analyzer.finalize(through: seconds(2)) }
        await executor.finalizationArrives()
        let cancellation = Task {
            if ofCallerOnly { finalization.cancel() } else { await analyzer.cancelAndFinishNow() }
        }
        await #expect(throws: CancellationError.self) { try await finalization.value }
        #expect(await executor.finalizations.isEmpty)
        await executor.release.open()
        await cancellation.value
        continuation.finish()
        await analyzer.cancelAndFinishNow()
    }

    /// Finishing without finalization overtakes finalizations of the buffer in progress and of
    /// a queued buffer, which end without reaching the cancelled executor,
    /// however the executor leaves the buffer in progress.
    @Test(arguments: [
        SteppingExecutor.Ending.resume, .returnEarly, .throwError, .throwCancellation,
    ])
    private func finishEndsTheWait(ending: SteppingExecutor.Ending) async throws {
        let executor = SteppingExecutor(holding: 2, then: ending, releasesOnCancel: false)
        let (analyzer, continuation) = try await start(executor, seconds: 3)
        let inProgress = Task { try await analyzer.finalize(through: seconds(2)) }
        await executor.finalizationArrives()
        let queued = Task { try await analyzer.finalize(through: seconds(3)) }
        let branch = try #require(await executor.branch)
        await eventually { branch.waiterCount == 2 }
        // Release the buffer only after the finish has closed the branch.
        let finish = Task { try await analyzer.finish(after: seconds(1)) }
        await eventually { branch.isFinished }
        await executor.release.open()

        let results = [await inProgress.result, await queued.result]
        for result in results {
            switch ending {
            case .throwError:
                #expect(throws: TestFailure.backend) { try result.get() }
            case .resume, .returnEarly, .throwCancellation:
                #expect(throws: CancellationError.self) { try result.get() }
            }
        }
        #expect(await executor.finalizations.isEmpty)
        switch ending {
        // The finish cancels the executor, so cancellation of its analysis is not a failure.
        case .resume, .returnEarly, .throwCancellation:
            try await finish.value
            #expect(await analyzer.state == .finished)
        case .throwError:
            await #expect(throws: TestFailure.backend) { try await finish.value }
        }
        continuation.finish()
    }

    /// Finishing after a time ends the session as finished while an input operation still
    /// feeds live audio, however the cancelled executor leaves the buffer in progress.
    /// The finish ends the module's input, so the input operation throws `CancellationError`.
    @Test(arguments: [SteppingExecutor.Ending.resume, .returnEarly, .throwCancellation])
    private func finishingAfterATimeDoesNotCancelASessionThatIsFed(
        ending: SteppingExecutor.Ending
    ) async throws {
        let executor = SteppingExecutor(holding: 2, then: ending)
        let transcriber = SpeechTranscriber(model: SteppingModel(executor: executor))
        let analyzer = SpeechAnalyzer(modules: [transcriber])
        let (stream, continuation) = liveInput()
        let feeding = Task { try await analyzer.analyzeSequence(stream) }
        // The executor holds the second buffer, eight wait in the queue,
        // and the input operation waits to send the eleventh.
        for _ in 0 ..< 11 { continuation.yield(input(frames: 16_000)) }
        // Every wait has a limit, so that a session that does not finish cannot stall the test.
        try await completing { await executor.held.wait() }
        let branch = try #require(await executor.branch)
        await eventually { branch.producerCount == 1 }

        await #expect(throws: Never.self) {
            try await completing { try await analyzer.finalizeAndFinish(through: seconds(1)) }
        }
        #expect(await analyzer.state == .finished)
        await #expect(throws: CancellationError.self) {
            try await completing { try await feeding.value }
        }
        let results = try await completing { try await collect(transcriber) }
        #expect(results.isEmpty)
        #expect(await executor.finalizedTimes == [seconds(1)])
        continuation.finish()
        await analyzer.cancelAndFinishNow()
    }

    /// Finishing after a time ends a module's input before it waits for the executor
    /// to cancel. An executor whose analysis returns while its `cancel()` call is still
    /// in progress has then stopped at the end of input, which is not a failure.
    @Test(.timeLimit(.minutes(1)), arguments: [false, true])
    func finishingAfterATimeDoesNotFailWhileTheExecutorCancels(diarization: Bool) async throws {
        let cancellation = Gate()
        let executor = SteppingExecutor(
            holding: 1,
            then: .returnEarly,
            holdingCancellation: cancellation
        )
        let module: any SpeechModule =
            diarization
            ? SpeakerDiarizer(model: SteppingDiarizationModel(executor: executor))
            : SpeechTranscriber(model: SteppingModel(executor: executor))
        let analyzer = SpeechAnalyzer(modules: [module])
        let (stream, continuation) = liveInput()
        try await analyzer.start(inputSequence: stream)
        continuation.yield(input(frames: 16_000))
        try await completing { await executor.held.wait() }

        let finish = Task { try await analyzer.finish(after: seconds(1)) }
        // The analysis returns while the executor's cancellation is still in progress.
        try await completing { await executor.exited.wait() }
        // The input has already ended, whatever the schedule of the tasks that follow.
        #expect(try #require(await executor.branch).isFinished)
        await cancellation.open()
        await #expect(throws: Never.self) { try await completing { try await finish.value } }
        #expect(await analyzer.state == .finished)
        continuation.finish()
        await analyzer.cancelAndFinishNow()
    }

    /// Cancelling a finalization ends the caller's wait at once, but the executor's work continues.
    /// When that work then fails, no caller waits for its error, so the work fails the session.
    @Test(.timeLimit(.minutes(1)), arguments: [false, true])
    func aCancelledFinalizationStillReportsABackendFailure(diarization: Bool) async throws {
        let gate = Gate()
        let executor = SteppingExecutor(
            holding: 0,
            holdingFinalization: gate,
            finalizationError: .backend
        )
        let module: any SpeechModule
        let results: Task<Void, any Error>
        if diarization {
            let diarizer = SpeakerDiarizer(model: SteppingDiarizationModel(executor: executor))
            module = diarizer
            results = Task { for try await _ in diarizer.results {} }
        } else {
            let transcriber = SpeechTranscriber(model: SteppingModel(executor: executor))
            module = transcriber
            results = Task { for try await _ in transcriber.results {} }
        }
        let analyzer = SpeechAnalyzer(modules: [module])
        let (stream, continuation) = liveInput()
        try await analyzer.start(inputSequence: stream)
        continuation.yield(input(frames: 16_000))
        let finalization = Task { try await analyzer.finalize(through: seconds(1)) }
        try await completing { await executor.finalizing.wait() }

        finalization.cancel()
        await #expect(throws: CancellationError.self) {
            try await completing { try await finalization.value }
        }
        #expect(await analyzer.state == .analyzing)
        #expect(await !gate.isOpen)

        await gate.open()
        await #expect(throws: TestFailure.backend) {
            try await completing { try await results.value }
        }
        #expect(await analyzer.state == .failed)
        continuation.finish()
        await analyzer.cancelAndFinishNow()
    }

    /// Cancelling a finalization that is queued behind another ends its wait at once.
    /// The earlier finalization continues, and the cancelled one does not reach the executor.
    @Test(.timeLimit(.minutes(1))) func cancellingAQueuedFinalizationDoesNotWaitForItsPredecessor()
        async throws
    {
        let gate = Gate()
        let executor = FakeExecutor(finalizeGate: gate)
        let analyzer = SpeechAnalyzer(
            modules: [SpeechTranscriber(model: FakeModel(executor: executor))]
        )
        let (stream, continuation) = liveInput()
        try await analyzer.start(inputSequence: stream)
        for _ in 0 ..< 2 { continuation.yield(input(frames: 16_000)) }
        let first = Task { try await analyzer.finalize(through: seconds(1)) }
        await executor.finalizeEntered.wait()
        let engine = try #require(await analyzer.engines.first as? ExecutorEngine)
        let second = Task { try await analyzer.finalize(through: seconds(2)) }
        await eventually { await engine.queue.count == 2 }

        second.cancel()
        let cancelled = await finishing(within: .seconds(5)) { try await second.value }
        #expect(throws: CancellationError.self) { try #require(cancelled).get() }
        #expect(await !gate.isOpen)
        #expect(await analyzer.state == .analyzing)

        await gate.open()
        try await first.value
        try await analyzer.finalize(through: seconds(2))
        #expect(await executor.finalizeTimes == [seconds(1), seconds(2)])
        continuation.finish()
        try await analyzer.finalizeAndFinishThroughEndOfInput()
    }

    /// An executor can return from a finalization without results when a finish stops it.
    /// The finalization then does not report success.
    @Test(.timeLimit(.minutes(1))) func aFinishThatOvertakesAFinalizationEndsItWithAnError()
        async throws
    {
        let gate = Gate()
        let executor = FakeExecutor(finalizeGate: gate)
        let analyzer = SpeechAnalyzer(
            modules: [SpeechTranscriber(model: FakeModel(executor: executor))]
        )
        let (stream, continuation) = liveInput()
        defer { continuation.finish() }
        try await analyzer.start(inputSequence: stream)
        continuation.yield(input(frames: 16_000))
        let finalization = Task { try await analyzer.finalize(through: seconds(1)) }
        try await completing { await executor.finalizeEntered.wait() }
        try await completing { try await analyzer.finish(after: seconds(1)) }
        #expect(await analyzer.state == .finished)
        await gate.open()
        await #expect(throws: CancellationError.self) {
            try await completing { try await finalization.value }
        }
    }

    /// During a finish, a module that read no input and has closed
    /// completes a finalization, for which it has nothing to do.
    @Test(.timeLimit(.minutes(1))) func aClosedModuleWithoutInputCompletesAFinalization()
        async throws
    {
        let gate = Gate()
        let slowExecutor = FakeExecutor(finalizeGate: gate)
        let slow = SpeechTranscriber(model: FakeModel(executor: slowExecutor))
        let late = SpeechTranscriber(model: FakeModel(executor: FakeExecutor()))
        let analyzer = SpeechAnalyzer(modules: [slow])
        let (url, file) = try audioFile()
        defer { try? FileManager.default.removeItem(at: url) }
        nonisolated(unsafe) let audio = file
        _ = try await analyzer.analyzeSequence(from: audio)
        try await completing { try await analyzer.setModules([slow, late]) }
        let finish = Task { try await analyzer.finalizeAndFinishThroughEndOfInput() }
        try await completing { await slowExecutor.finalizeEntered.wait() }
        // The results of the module close when its part of the finish ends.
        #expect(try await completing { try await collect(late) }.isEmpty)
        let finalization = Task { try await analyzer.finalize(through: seconds(0.5)) }
        let engine = try #require(await analyzer.engines.first as? ExecutorEngine)
        await eventually { await engine.queue.count == 2 }
        await gate.open()
        try await completing { try await finalization.value }
        try await completing { try await finish.value }
    }

    /// A cancelled request keeps its place in the queue:
    /// the request after it still waits for the request before it.
    @Test(.timeLimit(.minutes(1))) func aCancelledRequestDoesNotReorderTheQueue() async throws {
        var queue = FinalizationQueue()
        let gate = Gate()
        let order = Mutex<[String]>([])
        let first = queue.enqueue {
            await gate.wait()
            order.withLock { $0.append("first") }
        }
        let second = queue.enqueue { order.withLock { $0.append("second") } }
        let third = queue.enqueue { order.withLock { $0.append("third") } }
        second.cancel()
        for _ in 0 ..< 100 { await Task.yield() }
        #expect(order.withLock { $0 }.isEmpty)
        await gate.open()
        try await first.value
        await #expect(throws: CancellationError.self) { try await second.value }
        try await third.value
        #expect(order.withLock { $0 } == ["first", "third"])
    }

    /// An executor whose own task reads ahead has asked for more input, so finalization does
    /// not wait for the buffer that it has not handled.
    @Test func anExecutorThatReadsAheadIsNotWaitedFor() async throws {
        let executor = ForwardingExecutor()
        let analyzer = SpeechAnalyzer(
            modules: [SpeechTranscriber(model: SteppingModel(executor: executor))]
        )
        let (stream, continuation) = liveInput()
        try await analyzer.start(inputSequence: stream)
        continuation.yield(input(frames: 16_000))
        await executor.held.wait()
        try await analyzer.finalize(through: seconds(1))
        #expect(await executor.finalizeCount == 1)
        #expect(await !executor.release.isOpen)
        await executor.release.open()
        continuation.finish()
        try await analyzer.finalizeAndFinishThroughEndOfInput()
    }
}

/// Reads input in a task that forwards each buffer to a slower loop.
private actor ForwardingExecutor: SpeechRecognitionExecutor {
    let held = Gate()
    let release = Gate()
    private(set) var finalizeCount = 0

    func prepare(_ preparation: SpeechRecognitionPreparation) async throws {}

    func analyze(_ input: SpeechAnalysisInput, results: SpeechRecognitionResultSink) async throws {
        let (stream, continuation) = AsyncStream<TimedAudioBuffer>.makeStream()
        async let forwarding: Void = {
            defer { continuation.finish() }
            for try await buffer in input { continuation.yield(buffer) }
        }()
        for await _ in stream {
            await held.open()
            await release.wait()
        }
        try await forwarding
    }

    func finalize(through time: CMTime) async throws { finalizeCount += 1 }
    func cancel() async { await release.open() }
}

/// What counts as processed audio in one module's input queue.
struct AudioBranchProcessingTests {
    let branch = AudioBranch(format: AudioFormats.monoFloat16k)

    private func item(_ start: Double, sourceEnd: Double? = nil) -> AudioBranch.Item {
        let audio = TimedAudioBuffer(buffer: pcmBuffer(frames: 16_000), startTime: seconds(start))
        return .init(audio: audio, sourceEnd: sourceEnd.map(seconds) ?? audio.endTime)
    }

    /// Starts a wait, and returns when the branch has registered it.
    private func wait(through time: Double) async -> Task<Void, any Error> {
        let count = branch.waiterCount
        let branch = branch
        let task = Task { try await branch.waitUntilProcessed(through: seconds(time)) }
        await eventually { branch.waiterCount == count + 1 }
        return task
    }

    /// Conversion latency can move the source end past the buffer's end, with or without
    /// another buffer. Asking for more input covers it, although no more input comes.
    @Test(arguments: [false, true])
    func askingForInputCoversConversionLatency(advances: Bool) async throws {
        try await branch.send(item(0, sourceEnd: advances ? nil : 1.25))
        _ = try await branch.next()
        if advances { branch.advance(sourceEnd: seconds(1.25)) }
        #expect(branch.pulledThrough == seconds(1.25))
        let wait = await wait(through: 1.25)
        let branch = branch
        let pull = Task { try await branch.next() }
        try await wait.value
        // Input without output needs no processing while the consumer waits for a buffer.
        branch.advance(sourceEnd: seconds(1.5))
        try await branch.waitUntilProcessed(through: seconds(1.5))
        branch.finish()
        #expect(try await pull.value == nil)
    }

    /// Input that has ended reaches no time after its last buffer,
    /// so a wait for one ends at once, also while buffers are queued.
    @Test func aWaitThatStartsAfterTheEndOfInputDoesNotWaitForLaterInput() async throws {
        try await branch.send(item(0))
        try await branch.send(item(1, sourceEnd: 2.25))
        branch.finish()
        let branch = branch
        for time in [2.5, 3] {
            await #expect(throws: CancellationError.self) {
                try await completing(within: .seconds(2)) {
                    try await branch.waitUntilProcessed(through: seconds(time))
                }
            }
            await #expect(throws: CancellationError.self) {
                try await completing(within: .seconds(2)) {
                    try await branch.waitUntilPulled(through: seconds(time))
                }
            }
        }
        // The queued buffers still complete a wait for their own time.
        let last = await wait(through: 2.25)
        while try await branch.next() != nil {}
        try await completing { try await last.value }
    }

    /// A pull that returns the next buffer or a boundary completes only the buffer before it.
    @Test func aPullCompletesThePreviousBuffer() async throws {
        try await branch.send(item(0))
        branch.sendBoundary()
        try await branch.send(item(1))
        _ = try await branch.pull(observingBoundaries: true)
        let first = await wait(through: 1)
        let second = await wait(through: 2)
        guard case .boundary = try await branch.pull(observingBoundaries: true) else {
            Issue.record("Expected a boundary.")
            return
        }
        try await first.value
        _ = try await branch.pull(observingBoundaries: true)
        #expect(branch.waiterCount == 1)
        // The end of input does not complete the buffer; asking for more does.
        branch.finish()
        #expect(branch.waiterCount == 1)
        _ = try await branch.next()
        try await second.value
    }

    @Test func aConsumerThatStopsCompletesItsBuffer() async throws {
        try await branch.send(item(0))
        try await branch.send(item(1))
        _ = try await branch.next()
        let pulled = await wait(through: 1)
        let queued = await wait(through: 2)
        branch.finish()
        branch.consumerStopped()
        try await pulled.value
        await #expect(throws: CancellationError.self) { try await queued.value }
        await #expect(throws: CancellationError.self) {
            try await branch.waitUntilProcessed(through: seconds(2))
        }
    }
}
