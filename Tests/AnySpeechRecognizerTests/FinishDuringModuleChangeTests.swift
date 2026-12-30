import AVFoundation
import CoreMedia
import Foundation
import Testing

@testable import AnySpeechRecognizer

/// A finish that overlaps a module change closes the results of the modules that it adds.
@Suite(.timeLimit(.minutes(1))) struct FinishDuringModuleChangeTests {
    enum Finish: CaseIterable {
        case throughEndOfInput, through, after

        func callAsFunction(_ analyzer: SpeechAnalyzer, _ time: CMTime) async throws {
            switch self {
            case .throughEndOfInput: try await analyzer.finalizeAndFinishThroughEndOfInput()
            case .through: try await analyzer.finalizeAndFinish(through: time)
            case .after: try await analyzer.finish(after: time)
            }
        }
    }

    private func module(_ executor: FakeExecutor) -> SpeechTranscriber {
        SpeechTranscriber(model: FakeModel(executor: executor))
    }

    /// The finish does not wait for the preparation of an added module.
    /// The module's results end, and the finish cancels the module's executor,
    /// whose preparation returns only then, so the change throws.
    @Test(arguments: Finish.allCases)
    func aFinishClosesAModuleThatIsPreparing(finish: Finish) async throws {
        let gate = Gate()
        let cancelGate = Gate()
        let late = FakeExecutor(prepareGate: gate, cancelGate: cancelGate)
        let (kept, added) = (module(FakeExecutor()), module(late))
        let analyzer = SpeechAnalyzer(modules: [kept])
        let (_, file) = try audioFile()
        _ = try await analyzer.analyzeSequence(from: file)
        let change = Task { try await analyzer.setModules([kept, added]) }
        try await completing { await late.prepareEntered.wait() }
        try await completing { try await finish(analyzer, seconds(1)) }
        #expect(await analyzer.state == .finished)
        #expect(await !gate.isOpen)
        #expect(try await completing { try await collect(added) }.isEmpty)
        await cancelGate.open()
        await #expect(throws: CancellationError.self) {
            try await completing(within: .seconds(5)) { try await change.value }
        }
        #expect(await late.cancelCount == 1)
        #expect(await analyzer.preparingEngineCount == 0)
        // This ends a preparation that nothing has cancelled.
        await gate.open()
        #expect(await late.analyzeCount == 0)
        #expect(await analyzer.state == .finished)
    }

    /// A finish that completes while a change still finalizes a removed module
    /// also ends that module.
    /// ``SpeechAnalyzer/finish(after:)`` stops it, as it stops the other modules,
    /// and ``SpeechAnalyzer/finalizeAndFinish(through:)`` first waits for its final results.
    @Test(arguments: [Finish.through, .after])
    func aFinishEndsAModuleThatAChangeRemoves(finish: Finish) async throws {
        let gate = Gate()
        let slow = FakeExecutor(deferred: [snapshot("Removed.")], finalizeGate: gate)
        let fast = FakeExecutor()
        let (removed, kept) = (module(slow), module(fast))
        let analyzer = SpeechAnalyzer(modules: [removed, kept])
        let (stream, continuation) = liveInput()
        defer { continuation.finish() }
        try await analyzer.start(inputSequence: stream)
        continuation.yield(input(frames: 16_000))
        for executor in [slow, fast] { await eventually { await executor.pulledFrames == 16_000 } }
        let keptBranch = try #require(await analyzer.inputs.last).branch
        let change = Task { try await analyzer.setModules([kept]) }
        try await completing { await slow.finalizeEntered.wait() }
        let finishing = Task { try await finish(analyzer, seconds(2)) }
        await eventually { keptBranch.waiterCount == 1 }
        continuation.yield(input(frames: 16_000))
        if finish == .through {
            await eventually { await fast.finalizeTimes == [seconds(2)] }
            #expect(await analyzer.state != .finished)
            await gate.open()
        }
        try await completing { try await finishing.value }
        #expect(await analyzer.state == .finished)
        let results = try await completing { try await collect(removed) }
        #expect(texts(results) == (finish == .through ? ["Removed."] : []))
        if finish == .after { await eventually { await slow.cancelCount == 1 } }
        await gate.open()
        _ = try await completing { await change.result }
        #expect(await analyzer.state == .finished)
    }

    /// An executor whose analysis goes on after the end of its input and after a cancellation,
    /// until a test opens the gate.
    private actor UnstoppableExecutor: SpeechRecognitionExecutor {
        let gate = Gate()
        let inputEnded = Gate()

        func prepare(_ preparation: SpeechRecognitionPreparation) async throws {}
        func analyze(
            _ input: SpeechAnalysisInput,
            results: SpeechRecognitionResultSink
        ) async throws {
            for try await _ in input {}
            await inputEnded.open()
            await gate.wait()
        }
        func finalize(through time: CMTime) async throws {}
        func cancel() async {}
    }

    private struct UnstoppableModel: SpeechRecognitionModel {
        let modelID = "test/unstoppable"
        let capabilities = SpeechRecognitionCapabilities(transcription: .init(), liveInput: true)
        let executor: UnstoppableExecutor
        func makeExecutor() -> any SpeechRecognitionExecutor { executor }
    }

    /// The ways to end a session while a finish waits for a removal.
    enum Ending: CaseIterable { case cancellation, inputError, cancelledCaller }

    /// ``SpeechAnalyzer/finalizeAndFinish(through:)`` waits for a removal
    /// only until the session ends, also if the removed module does not stop.
    /// A cancelled caller cancels the session.
    @Test(arguments: Ending.allCases)
    func theEndOfTheSessionEndsTheWaitForARemoval(ending: Ending) async throws {
        let slow = UnstoppableExecutor()
        let fast = FakeExecutor()
        let removed = SpeechTranscriber(model: UnstoppableModel(executor: slow))
        let kept = module(fast)
        let analyzer = SpeechAnalyzer(modules: [removed, kept])
        let (stream, continuation) = AsyncThrowingStream<AnalyzerInput, any Error>.makeStream()
        defer { continuation.finish() }
        try await analyzer.start(inputSequence: stream)
        continuation.yield(input(frames: 16_000))
        await eventually { await analyzer.inputs.count == 2 }
        for input in await analyzer.inputs { await eventually { input.branch.processed == 1 } }
        let change = Task { try await analyzer.setModules([kept]) }
        try await completing { await slow.inputEnded.wait() }
        let finish = Task { try await analyzer.finalizeAndFinish(through: seconds(0.5)) }
        // The finish has finalized the kept module, and then waits for the removal.
        await eventually { await analyzer.removalWaitCount == 1 }
        #expect(await fast.finalizeTimes.count == 1)
        var cancellation: Task<Void, Never>?
        switch ending {
        case .cancellation: cancellation = Task { await analyzer.cancelAndFinishNow() }
        case .inputError: continuation.finish(throwing: TestFailure.backend)
        case .cancelledCaller: finish.cancel()
        }
        let outcome = await finishing(within: .seconds(5)) { try await finish.value }
        #expect(await !slow.gate.isOpen)
        if ending == .inputError {
            #expect(throws: TestFailure.backend) { try #require(outcome).get() }
            #expect(await analyzer.state == .failed)
        } else {
            #expect(throws: CancellationError.self) { try #require(outcome).get() }
            #expect(await analyzer.state == .cancelled)
        }
        await slow.gate.open()
        _ = try await completing { await change.result }
        await cancellation?.value
        await analyzer.cancelAndFinishNow()
    }

    /// What a second caller does while the session's finish runs.
    enum SecondCall: CaseIterable { case duringTheFinish, cancelled, beforeTheFinish }

    /// ``SpeechAnalyzer/finalizeAndFinish(through:)`` does not wait for a removal
    /// that another caller's finish overtakes, and its cancellation does not cancel that finish.
    @Test(arguments: SecondCall.allCases)
    func anotherFinishEndsTheWaitForARemoval(call: SecondCall) async throws {
        let slow = UnstoppableExecutor()
        let kept = module(FakeExecutor())
        let late = SpeechTranscriber(model: UnstoppableModel(executor: slow))
        let analyzer = SpeechAnalyzer(modules: [kept])
        let (stream, continuation) = liveInput()
        defer { continuation.finish() }
        try await analyzer.start(inputSequence: stream)
        continuation.yield(input(frames: 16_000))
        await eventually { await analyzer.inputs.first?.branch.processed == 1 }
        let branch = try #require(await analyzer.inputs.first).branch
        var first: Task<Void, any Error>?
        if call != .beforeTheFinish {
            // This finish chooses its modules before the late module is installed.
            first = Task { try await analyzer.finish(after: seconds(3)) }
            await eventually { branch.waiterCount == 1 }
        }
        try await completing { try await analyzer.setModules([kept, late]) }
        continuation.yield(input(frames: 16_000))
        await eventually { await analyzer.inputs.last?.branch.processed == 1 }
        let change = Task { try await analyzer.setModules([kept]) }
        try await completing { await slow.inputEnded.wait() }
        let second = Task { try await analyzer.finalizeAndFinish(through: seconds(0.5)) }
        if call == .cancelled { second.cancel() }
        if call == .beforeTheFinish {
            await eventually { await analyzer.removalWaitCount == 1 }
            first = Task { try await analyzer.finish(after: seconds(3)) }
            await eventually { branch.waiterCount == 1 }
        } else {
            let outcome = await finishing(within: .seconds(5)) { try await second.value }
            #expect(throws: (any Error).self) { try #require(outcome).get() }
            #expect(await analyzer.state == .analyzing)
        }
        continuation.yield(input(frames: 16_000))
        let finish = try #require(first)
        try await completing { try await finish.value }
        #expect(await analyzer.state == .finished)
        if call == .beforeTheFinish {
            try await completing(within: .seconds(5)) { try await second.value }
        }
        #expect(await !slow.gate.isOpen)
        await slow.gate.open()
        _ = try await completing { await change.result }
    }

    /// A module that runs code on the analyzer's actor while a change claims it.
    private final class HookedModule: AnalyzerModule, SpeechModule {
        private let base: SpeechTranscriber
        private let hook: @Sendable () -> Void

        init(_ base: SpeechTranscriber, hook: @escaping @Sendable () -> Void) {
            self.base = base
            self.hook = hook
        }

        var results: SpeechTranscriber.Results { base.results }
        var availableCompatibleAudioFormats: [AVAudioFormat] {
            get async { await base.availableCompatibleAudioFormats }
        }
        var binding: ModuleBinding {
            let (binding, hook) = (base.binding, hook)
            return ModuleBinding(
                id: ObjectIdentifier(self),
                backend: binding.backend,
                attach: {
                    hook()
                    return binding.attach()
                },
                detach: binding.detach,
                deliver: binding.deliver,
                close: binding.close
            )
        }
    }

    /// A finish can end after a change has started and before the change removes its module.
    /// The finish does not wait for that module, which joined later, but it still ends it.
    @Test func aFinishThatEndsJustBeforeARemovalEndsTheModule() async throws {
        let stop = Gate()
        let first = FakeExecutor(cancelGate: stop)
        let late = FakeExecutor()
        let (kept, removed) = (module(first), module(late))
        let analyzer = SpeechAnalyzer(modules: [kept])
        let (stream, continuation) = liveInput()
        defer { continuation.finish() }
        try await analyzer.start(inputSequence: stream)
        continuation.yield(input(frames: 16_000))
        await eventually { await analyzer.inputs.first?.branch.processed == 1 }
        let branch = try #require(await analyzer.inputs.first?.branch)
        let finish = Task { try await analyzer.finish(after: seconds(2)) }
        await eventually { branch.waiterCount == 1 }
        try await completing { try await analyzer.setModules([kept, removed]) }
        continuation.yield(input(frames: 16_000))
        await eventually { await late.pulledFrames == 16_000 }
        // The finish has its audio, and waits for the first module to stop.
        try await completing { await first.cancelEntered.wait() }
        let added = HookedModule(module(FakeExecutor())) {
            // The finish becomes ready while the change holds the analyzer's actor.
            Task.detached { await stop.open() }
            Thread.sleep(forTimeInterval: 0.3)
        }
        let change = Task { try await analyzer.setModules([kept, added]) }
        try await completing { try await finish.value }
        #expect(await analyzer.state == .finished)
        _ = try await completing { try await collect(removed) }
        await eventually { await late.cancelCount == 1 }
        _ = try await completing { await change.result }
    }

    /// A module that is installed after the finish has chosen its modules also ends.
    @Test(arguments: [Finish.throughEndOfInput, .after])
    func aFinishClosesAModuleThatIsInstalledDuringIt(finish: Finish) async throws {
        let gate = Gate()
        let first = FakeExecutor(finalizeGate: gate)
        let late = FakeExecutor()
        let (kept, added) = (module(first), module(late))
        let analyzer = SpeechAnalyzer(modules: [kept])
        let (stream, continuation) = liveInput()
        defer { continuation.finish() }
        try await analyzer.start(inputSequence: stream)
        continuation.yield(input(frames: 16_000))
        await eventually { await analyzer.inputs.first?.branch.processed == 1 }
        let branch = try #require(await analyzer.inputs.first?.branch)
        if finish == .throughEndOfInput { continuation.finish() }
        let finishing = Task { try await finish(analyzer, seconds(2)) }
        // One finish waits for a finalization, and the other for the second buffer.
        if finish == .throughEndOfInput {
            try await completing { await first.finalizeEntered.wait() }
        } else {
            await eventually { branch.waiterCount == 1 }
        }
        try await completing { try await analyzer.setModules([kept, added]) }
        await gate.open()
        continuation.yield(input(frames: 16_000))
        try await completing { try await finishing.value }
        #expect(await analyzer.state == .finished)
        #expect(try await completing { try await collect(added) }.isEmpty)
        #expect(await late.finalizeTimes.isEmpty)
        #expect(await analyzer.inputs.map(\.branch.isFinished) == [true, true])
    }

    /// ``SpeechAnalyzer/finish(after:)`` waits only for the modules that it chose,
    /// also when a change is removing a module that was installed later.
    /// That module can take long to stop, and its results still end.
    @Test func aFinishDoesNotWaitForALateModuleThatAChangeRemoves() async throws {
        let (stop, finalize) = (Gate(), Gate())
        let first = FakeExecutor()
        let late = FakeExecutor(finalizeGate: finalize, cancelGate: stop)
        let (kept, added) = (module(first), module(late))
        let analyzer = SpeechAnalyzer(modules: [kept])
        let (stream, continuation) = liveInput()
        defer { continuation.finish() }
        try await analyzer.start(inputSequence: stream)
        continuation.yield(input(frames: 16_000))
        await eventually { await first.pulledFrames == 16_000 }
        let branch = try #require(await analyzer.inputs.first?.branch)
        let finish = Task { try await analyzer.finish(after: seconds(3)) }
        await eventually { branch.waiterCount == 1 }
        try await completing { try await analyzer.setModules([kept, added]) }
        continuation.yield(input(frames: 16_000))
        await eventually { await late.pulledFrames == 16_000 }
        let removal = Task { try await analyzer.setModules([kept]) }
        try await completing { await late.finalizeEntered.wait() }
        continuation.yield(input(frames: 16_000))
        let finished = await finishing(within: .seconds(5)) { try await finish.value }
        #expect(throws: Never.self) { try #require(finished).get() }
        #expect(await analyzer.state == .finished)
        #expect(try await completing { try await collect(added) }.isEmpty)
        for gate in [stop, finalize] { await gate.open() }
        _ = try await completing { await removal.result }
        // The finish stops the module in another task,
        // and the change can end before that task calls `cancel()`.
        await eventually { await late.cancelCount == 1 }
    }

    /// A module that is installed after the finish has chosen its modules loses a result
    /// that it publishes after the finish, although the module has read the audio
    /// and the change has returned.
    @Test func aLateModuleLosesTheResultsThatItHasNotPublished() async throws {
        let late = FakeExecutor()
        let (kept, added) = (module(FakeExecutor()), module(late))
        let analyzer = SpeechAnalyzer(modules: [kept])
        let (stream, continuation) = liveInput()
        defer { continuation.finish() }
        try await analyzer.start(inputSequence: stream)
        continuation.yield(input(frames: 16_000))
        await eventually { await analyzer.inputs.first?.branch.processed == 1 }
        let branch = try #require(await analyzer.inputs.first?.branch)
        let finishing = Task { try await analyzer.finish(after: seconds(3)) }
        await eventually { branch.waiterCount == 1 }
        try await completing { try await analyzer.setModules([kept, added]) }
        continuation.yield(input(frames: 16_000))
        await eventually { await late.pulledFrames == 16_000 }
        continuation.yield(input(frames: 16_000))
        try await completing { try await finishing.value }
        await #expect(throws: CancellationError.self) {
            try await late.publishLater(snapshot(start: 16_000, end: 32_000))
        }
        #expect(try await completing { try await collect(added) }.isEmpty)
    }
}
