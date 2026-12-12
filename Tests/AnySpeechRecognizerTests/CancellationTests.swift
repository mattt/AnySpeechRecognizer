import CoreMedia
import Foundation
import Synchronization
import Testing

@testable import AnySpeechRecognizer

@Test(arguments: [true, false]) func cancellationSettlesActiveWork(duringPreparation: Bool)
    async throws
{
    let (url, file) = try audioFile()
    defer { try? FileManager.default.removeItem(at: url) }
    let gate = Gate()
    let executor = FakeExecutor(
        snapshots: [snapshot()],
        prepareGate: duringPreparation ? gate : nil,
        analyzeGate: duringPreparation ? nil : gate
    )
    let transcriber = SpeechTranscriber(model: FakeModel(executor: executor))
    let analyzer = SpeechAnalyzer(modules: [transcriber])
    let input = Task { try await analyzer.analyzeSequence(from: file) }
    if duringPreparation {
        await executor.prepareEntered.wait()
    } else {
        await executor.analyzeEntered.wait()
    }
    await analyzer.cancelAndFinishNow()
    await analyzer.cancelAndFinishNow()
    await #expect(throws: CancellationError.self) { try await input.value }
    #expect(try await collect(transcriber).isEmpty)
    #expect(await executor.cancelCount == 1)
    #expect(await analyzer.state == .cancelled)
}

@Test func consumerCancellationDoesNotCancelAnotherSession() async throws {
    let (firstURL, firstFile) = try audioFile()
    let (secondURL, secondFile) = try audioFile()
    defer {
        try? FileManager.default.removeItem(at: firstURL)
        try? FileManager.default.removeItem(at: secondURL)
    }
    let gate = Gate()
    let firstExecutor = FakeExecutor(analyzeGate: gate)
    let firstTranscriber = SpeechTranscriber(model: FakeModel(executor: firstExecutor))
    let first = SpeechAnalyzer(modules: [firstTranscriber])
    let secondTranscriber = SpeechTranscriber(
        model: FakeModel(executor: FakeExecutor(snapshots: [snapshot("Second.")]))
    )
    let second = SpeechAnalyzer(modules: [secondTranscriber])
    let firstInput = Task { try await first.analyzeSequence(from: firstFile) }
    await firstExecutor.analyzeEntered.wait()
    let firstConsumer = Task { try await collect(firstTranscriber) }
    firstConsumer.cancel()
    await #expect(throws: CancellationError.self) { try await firstConsumer.value }
    await first.cancelAndFinishNow()
    await #expect(throws: CancellationError.self) { try await firstInput.value }
    async let otherResults = collect(secondTranscriber)
    _ = try await second.analyzeSequence(from: secondFile)
    try await second.finalizeAndFinishThroughEndOfInput()
    #expect(try await otherResults.map { String($0.text.characters) } == ["Second."])
    #expect(await second.state == .finished)
}

@Test func sharedPreparationKeepsOtherWaiterAlive() async throws {
    let work = SharedPreparation<Int>(retainValue: true)
    let entered = Gate()
    let finish = Gate()
    let operation: @Sendable () async throws -> Int = {
        await entered.open()
        await finish.wait()
        try Task.checkCancellation()
        return 42
    }
    let first = Task { try await work.value(operation: operation) }
    await entered.wait()
    // Register the second waiter before cancelling the first.
    let second = Task {
        return try await work.value(operation: operation)
    }
    while work.waiterCount < 2 { await Task.yield() }
    first.cancel()
    await #expect(throws: CancellationError.self) { try await first.value }
    #expect(work.isRunning)
    await finish.open()
    #expect(try await second.value == 42)
    #expect(try await work.value { throw TestFailure.backend } == 42)
}

@Test(arguments: [true, false]) func taskCancellationRequestsBackendCleanup(duringPreparation: Bool)
    async throws
{
    let (url, file) = try audioFile()
    defer { try? FileManager.default.removeItem(at: url) }
    let gate = Gate()
    let executor = FakeExecutor(
        prepareGate: duringPreparation ? gate : nil,
        analyzeGate: duringPreparation ? nil : gate
    )
    let transcriber = SpeechTranscriber(model: FakeModel(executor: executor))
    let analyzer = SpeechAnalyzer(modules: [transcriber])
    let input = Task { try await analyzer.analyzeSequence(from: file) }
    if duringPreparation {
        await executor.prepareEntered.wait()
    } else {
        await executor.analyzeEntered.wait()
    }
    input.cancel()
    await #expect(throws: CancellationError.self) { try await input.value }
    // The cancellation starts cleanup in a task of its own, so the input operation
    // can return before cleanup has cancelled the executor.
    await eventually { await executor.cancelCount == 1 }
    #expect(await analyzer.state == .cancelled)
    #expect(try await collect(transcriber).isEmpty)
}

// Each of these races resumes a waiting task from one thread while another thread cancels it.
// Cancellation holds the task's status record lock while its handler waits for a lock,
// so resuming a continuation while that lock is held deadlocks.

@Test(.timeLimit(.minutes(1))) func branchEndRacingCancellationOfAWaitingPullDoesNotDeadlock() async {
    await expectNoDeadlock {
        let branch = AudioBranch(format: AudioFormats.monoFloat16k)
        let pulling = Task { try await branch.pull(observingBoundaries: true) }
        while !branch.hasConsumer { await Task.yield() }
        await race({ pulling.cancel() }, { branch.finish(throwing: TestFailure.backend) })
        _ = await pulling.result
    }
}

@Test(.timeLimit(.minutes(1))) func branchEndRacingCancellationOfAProgressWaitDoesNotDeadlock() async {
    await expectNoDeadlock {
        let branch = AudioBranch(format: AudioFormats.monoFloat16k)
        let waiting = Task { try await branch.waitUntilPulled(through: CMTime(value: 1, timescale: 1)) }
        while branch.waiterCount == 0 { await Task.yield() }
        await race({ waiting.cancel() }, { branch.finish(throwing: TestFailure.backend) })
        _ = await waiting.result
    }
}

@Test(.timeLimit(.minutes(1))) func sharedPreparationCompletionRacingCancellationDoesNotDeadlock()
    async
{
    await expectNoDeadlock {
        let work = SharedPreparation<Int>(retainValue: false)
        // The work waits suspended, so that it holds no cooperative thread
        // while the test starts the race.
        let release = Latch()
        let waiting = Task {
            try await work.value {
                await release.wait()
                return 42
            }
        }
        while work.waiterCount == 0 || !release.hasWaiter { await Task.yield() }
        // Completion takes longer to reach the lock than cancellation does,
        // so cancellation starts after a short delay of a random length.
        let delay = Int.random(in: 0 ..< 4_000)
        await race(
            {
                for _ in 0 ..< delay { _ = release.hasWaiter }
                waiting.cancel()
            },
            { release.open() }
        )
        _ = await waiting.result
    }
}

/// A wait on a signal that already failed completes at once,
/// and a wait on an idle signal suspends until cancellation ends it.
/// Cancellation that arrives at the same time as either wait must not deadlock with it.
@Test(.timeLimit(.minutes(1)), arguments: [false, true])
func failureSignalWaitRacingCancellationDoesNotDeadlock(failedFirst: Bool) async {
    await expectNoDeadlock {
        let signal = FailureSignal()
        if failedFirst { signal.fail(TestFailure.backend) }
        // The task waits suspended, so that it holds no cooperative thread
        // while the test starts the race.
        let release = Latch()
        let waiting = Task {
            await release.wait()
            try await signal.wait()
        }
        while !release.hasWaiter { await Task.yield() }
        // The released task takes longer to reach the signal than cancellation does,
        // so cancellation starts after a short delay of a random length.
        let delay = Int.random(in: 0 ..< 4_000)
        await race(
            {
                for _ in 0 ..< delay { _ = release.hasWaiter }
                waiting.cancel()
            },
            { release.open() }
        )
        _ = await waiting.result
    }
}

/// When the session is cancelled, a finish stops its work on a module
/// whose finalization waits behind an earlier finalization that does not return.
@Test func aCancelledSessionStopsTheWorkOfAFinish() async throws {
    let (url, file) = try audioFile()
    defer { try? FileManager.default.removeItem(at: url) }
    let gate = Gate()
    let executor = FakeExecutor(finalizeGate: gate)
    let analyzer = SpeechAnalyzer(modules: [SpeechTranscriber(model: FakeModel(executor: executor))])
    let time = try #require(try await analyzer.analyzeSequence(from: file))
    let finalization = Task { try await analyzer.finalize(through: time) }
    try await completing { await executor.finalizeEntered.wait() }
    let finish = Task { try await analyzer.finalizeAndFinishThroughEndOfInput() }
    await eventually { await analyzer.lastFinishWork != nil }
    let work = try #require(await analyzer.lastFinishWork)
    try await completing { await analyzer.cancelAndFinishNow() }
    await #expect(throws: CancellationError.self) {
        try await completing(within: .seconds(2)) { try await finish.value }
    }
    let ended = await finishing(within: .seconds(2)) {
        _ = await work.result
        return true
    }
    #expect(ended != nil)
    await gate.open()
    _ = await finishing(within: .seconds(2)) { try await finalization.value }
}

/// A weak reference to an analyzer, for tests of its lifetime.
private final class WeakAnalyzer: @unchecked Sendable {
    weak var value: SpeechAnalyzer?
}

/// A finish that the session's cleanup ends does not keep the analyzer alive
/// while a module is still stopping.
@Test func aFinishEndedByCleanupReleasesTheAnalyzer() async throws {
    let (url, file) = try audioFile()
    defer { try? FileManager.default.removeItem(at: url) }
    let gate = Gate()
    let executor = FakeExecutor(cancelGate: gate)
    let reference = WeakAnalyzer()
    do {
        let analyzer = SpeechAnalyzer(
            modules: [SpeechTranscriber(model: FakeModel(executor: executor))]
        )
        reference.value = analyzer
        let time = try #require(try await analyzer.analyzeSequence(from: file))
        let finish = Task { try await analyzer.finish(after: time) }
        await eventually { await executor.cancelCount == 1 }
        try await completing { await analyzer.cancelAndFinishNow() }
        await #expect(throws: CancellationError.self) {
            try await completing(within: .seconds(2)) { try await finish.value }
        }
    }
    await eventually { reference.value == nil }
    await gate.open()
}

/// Releasing an analyzer right after a finish fails does not hide the error
/// from the module's results.
@Test func releasingAnAnalyzerAfterAFailedFinishKeepsTheError() async throws {
    let (url, file) = try audioFile()
    defer { try? FileManager.default.removeItem(at: url) }
    for _ in 0 ..< 50 {
        let module = SpeechTranscriber(
            model: FakeModel(executor: FakeExecutor(finalizationError: .backend))
        )
        let results = Task { try await collect(module) }
        do {
            let analyzer = SpeechAnalyzer(modules: [module])
            file.framePosition = 0
            _ = try await analyzer.analyzeSequence(from: file)
            await #expect(throws: TestFailure.backend) {
                try await analyzer.finalizeAndFinishThroughEndOfInput()
            }
        }
        await #expect(throws: TestFailure.backend) {
            try await completing { try await results.value }
        }
    }
}

/// A model whose availability check waits for a gate.
private struct GatedAvailabilityModel: SpeechRecognitionModel {
    let modelID = "test/gated-availability"
    let capabilities = SpeechRecognitionCapabilities(
        transcription: .init(reportingOptions: [.volatileResults]),
        liveInput: true
    )
    let executor: FakeExecutor
    let entered = Gate()
    let gate = Gate()

    func makeExecutor() -> any SpeechRecognitionExecutor { executor }
    func availability(for request: SpeechRecognitionRequest) async
        -> SpeechRecognitionAvailability
    {
        await entered.open()
        await gate.wait()
        return .available
    }
}

@Test func cancellationDuringTheAvailabilityCheckSkipsPreparation() async throws {
    let (url, file) = try audioFile()
    defer { try? FileManager.default.removeItem(at: url) }
    let executor = FakeExecutor()
    let model = GatedAvailabilityModel(executor: executor)
    let transcriber = SpeechTranscriber(model: model)
    let analyzer = SpeechAnalyzer(modules: [transcriber])
    let input = Task { try await analyzer.analyzeSequence(from: file) }
    await model.entered.wait()
    input.cancel()
    // The input's cancellation cleans up the session in another task.
    // That cleanup cancels the preparation before it cancels the executor,
    // so the check stays waiting until the preparation is cancelled.
    await executor.cancelEntered.wait()
    await model.gate.open()
    await #expect(throws: CancellationError.self) { try await input.value }
    #expect(await executor.prepareCount == 0)
    #expect(await analyzer.state == .cancelled)
}
