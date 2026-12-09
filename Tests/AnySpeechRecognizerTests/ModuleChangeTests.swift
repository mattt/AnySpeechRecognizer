import CoreMedia
import Foundation
import Testing

@testable import AnySpeechRecognizer

/// A module that `setModules` adds while the first preparation is suspended
/// is prepared and receives input, and a module that it removes receives none.
@Test(.timeLimit(.minutes(1))) func modulesChangedDuringPreparationArePrepared() async throws {
    let (url, file) = try audioFile()
    defer { try? FileManager.default.removeItem(at: url) }
    let gate = Gate()
    let kept = FakeExecutor(snapshots: [snapshot("Kept.")], prepareGate: gate)
    let removed = FakeExecutor(snapshots: [snapshot("Removed.")])
    let added = FakeExecutor(snapshots: [snapshot("Added.")])
    let transcribers = [kept, removed, added].map {
        SpeechTranscriber(model: FakeModel(executor: $0))
    }
    let analyzer = SpeechAnalyzer(modules: [transcribers[0], transcribers[1]])
    let preparation = Task { try await analyzer.prepareToAnalyze(in: nil) }
    await kept.prepareEntered.wait()
    let change = Task { try await analyzer.setModules([transcribers[0], transcribers[2]]) }
    // The change either returns or waits for the preparation; it must not be lost.
    for _ in 0 ..< 100 { await Task.yield() }
    await gate.open()
    try await preparation.value
    try await change.value

    let session = await finishing(within: .seconds(10)) {
        async let results = (
            collect(transcribers[0]), collect(transcribers[1]), collect(transcribers[2])
        )
        _ = try await analyzer.analyzeSequence(from: file)
        try await analyzer.finalizeAndFinishThroughEndOfInput()
        return try await results
    }
    #expect(await added.prepareCount == 1)
    #expect(await added.pulledFrames == 16_000)
    #expect(await removed.pulledFrames == 0)
    guard let session else {
        Issue.record("The session did not finish.")
        await analyzer.cancelAndFinishNow()
        return
    }
    let results = try session.get()
    #expect(texts(results.0) == ["Kept."])
    #expect(results.1.isEmpty)
    #expect(texts(results.2) == ["Added."])
    #expect(await analyzer.state == .finished)
}

/// When one module fails to prepare, cleanup cancels every executor of the session:
/// one that prepared without an error, and one that is still preparing
/// and returns only when it is cancelled.
/// The failure waits until the other executors have entered preparation,
/// so that the order of the three preparations cannot change the result.
@Test(.timeLimit(.minutes(1))) func aPreparationFailureCancelsEveryExecutor() async throws {
    let prepared = FakeExecutor()
    let preparing = FakeExecutor(prepareGate: Gate())
    let failure = Gate()
    let failing = FakeExecutor(prepareGate: failure, preparationError: .backend)
    let analyzer = SpeechAnalyzer(
        modules: [prepared, preparing, failing].map {
            SpeechTranscriber(model: FakeModel(executor: $0))
        }
    )
    let preparation = Task { try await analyzer.prepareToAnalyze(in: nil) }
    for executor in [prepared, preparing, failing] {
        try await completing { await executor.prepareEntered.wait() }
    }
    await failure.open()
    let error = await #expect(throws: SpeechRecognitionError.self) {
        try await completing { try await preparation.value }
    }
    #expect(error?.underlyingError as? TestFailure == .backend)
    #expect(await analyzer.state == .failed)
    try await completing { await analyzer.cancelAndFinishNow() }
    for executor in [prepared, preparing, failing] {
        #expect(await executor.prepareCount == 1)
        #expect(await executor.cancelCount == 1)
    }
}

/// The same holds when a module that `setModules` adds to a prepared session fails to prepare.
@Test(.timeLimit(.minutes(1))) func aFailureToPrepareAnAddedModuleCancelsItsExecutor() async throws {
    let first = FakeExecutor()
    let failing = FakeExecutor(preparationError: .backend)
    let transcribers = [first, failing].map { SpeechTranscriber(model: FakeModel(executor: $0)) }
    let analyzer = SpeechAnalyzer(modules: [transcribers[0]])
    try await analyzer.prepareToAnalyze(in: nil)
    await #expect(throws: SpeechRecognitionError.self) {
        try await analyzer.setModules(transcribers)
    }
    await analyzer.cancelAndFinishNow()
    #expect(await first.cancelCount == 1)
    #expect(await failing.cancelCount == 1)
}
