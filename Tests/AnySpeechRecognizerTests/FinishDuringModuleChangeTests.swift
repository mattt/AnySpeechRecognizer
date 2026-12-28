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
