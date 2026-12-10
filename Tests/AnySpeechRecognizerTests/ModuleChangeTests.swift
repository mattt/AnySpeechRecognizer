import AVFoundation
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
    // The change has reached the analyzer while the preparation is still suspended.
    await eventually { await analyzer.moduleChangeCount == 1 }
    #expect(await !gate.isOpen)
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

/// A module that one change adds and the next change removes, while the module is still
/// preparing, is installed and then removed: it receives no input, and its results end.
@Test(.timeLimit(.minutes(1))) func aModuleRemovedWhileItPreparesReceivesNoInput() async throws {
    let (url, file) = try audioFile()
    defer { try? FileManager.default.removeItem(at: url) }
    let gate = Gate()
    let kept = FakeExecutor(snapshots: [snapshot("Kept.")])
    let removed = FakeExecutor(snapshots: [snapshot("Removed.")], prepareGate: gate)
    let transcribers = [kept, removed].map { SpeechTranscriber(model: FakeModel(executor: $0)) }
    let analyzer = SpeechAnalyzer(modules: [transcribers[0]])
    try await analyzer.prepareToAnalyze(in: nil)

    let addition = Task { try await analyzer.setModules(transcribers) }
    try await completing { await removed.prepareEntered.wait() }
    let removal = Task { try await analyzer.setModules([transcribers[0]]) }
    await eventually { await analyzer.moduleChangeCount == 2 }
    #expect(await !gate.isOpen)
    await gate.open()
    try await completing { try await addition.value }
    try await completing { try await removal.value }
    #expect(await analyzer.modules.count == 1)

    let results = try await completing {
        async let results = (collect(transcribers[0]), collect(transcribers[1]))
        _ = try await analyzer.analyzeSequence(from: file)
        try await analyzer.finalizeAndFinishThroughEndOfInput()
        return try await results
    }
    #expect(texts(results.0) == ["Kept."])
    #expect(results.1.isEmpty)
    #expect(await removed.prepareCount == 1)
    #expect(await removed.pulledFrames == 0)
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
    // Cleanup took the engines, so the failed analyzer does not keep them.
    #expect(await analyzer.preparingEngineCount == 0)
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
    #expect(await analyzer.preparingEngineCount == 0)
}

/// A model whose format lookup waits until a test opens its gate.
/// Cancellation of the lookup also opens the gate, unless the model ignores cancellation.
private struct SlowFormatModel: SpeechRecognitionModel {
    let modelID = "test/slow-format"
    let capabilities = SpeechRecognitionCapabilities(transcription: .init(), liveInput: true)
    let executor: FakeExecutor
    var ignoresCancellation = false
    let lookupEntered = Gate()
    let lookup = Gate()
    func makeExecutor() -> any SpeechRecognitionExecutor { executor }
    func compatibleAudioFormats(for request: SpeechRecognitionRequest) async -> [AVAudioFormat] {
        await lookupEntered.open()
        let lookup = lookup
        if ignoresCancellation {
            await lookup.wait()
        } else {
            await withTaskCancellationHandler {
                await lookup.wait()
            } onCancel: {
                Task { await lookup.open() }
            }
        }
        return [AudioFormats.monoFloat16k]
    }
}

/// Cleanup cancels the module change that is running, and the changes queued behind it.
/// Cancelling a caller while its change waits for a format lookup ends every call,
/// and the added module's executor does not prepare after cleanup has cancelled it.
@Test(.timeLimit(.minutes(1)), arguments: [false, true])
func cancellingAModuleChangeEndsEveryChange(cancellingQueuedCaller: Bool) async throws {
    let kept = FakeExecutor()
    let added = FakeExecutor()
    let model = SlowFormatModel(executor: added)
    let transcribers = [
        SpeechTranscriber(model: FakeModel(executor: kept)), SpeechTranscriber(model: model),
    ]
    let analyzer = SpeechAnalyzer(modules: [transcribers[0]])
    try await analyzer.prepareToAnalyze(in: nil)

    let addition = Task { try await analyzer.setModules(transcribers) }
    try await completing { await model.lookupEntered.wait() }
    let removal = Task { try await analyzer.setModules([transcribers[0]]) }
    await eventually { await analyzer.moduleChangeCount == 2 }

    (cancellingQueuedCaller ? removal : addition).cancel()
    await eventually { await analyzer.state == .cancelled }
    try await completing { await analyzer.cancelAndFinishNow() }
    await #expect(throws: CancellationError.self) {
        try await completing { try await addition.value }
    }
    await #expect(throws: CancellationError.self) {
        try await completing { try await removal.value }
    }
    // A lookup that returns late finds its change cancelled.
    await model.lookup.open()
    for _ in 0 ..< 100 { await Task.yield() }
    #expect(await added.prepareCount == 0)
    #expect(await analyzer.preparingEngineCount == 0)
}

/// A change that waits behind another change does not wait for it after cleanup.
/// The format lookup of the first change stays held, and cancellation does not end it,
/// but cleanup and the queued caller still return.
@Test(.timeLimit(.minutes(1)))
func aQueuedModuleChangeReturnsWhileTheChangeBeforeItIsHeld() async throws {
    let added = FakeExecutor()
    let model = SlowFormatModel(executor: added, ignoresCancellation: true)
    let transcribers = [
        SpeechTranscriber(model: FakeModel(executor: FakeExecutor())),
        SpeechTranscriber(model: model),
    ]
    let analyzer = SpeechAnalyzer(modules: [transcribers[0]])
    try await analyzer.prepareToAnalyze(in: nil)

    let addition = Task { try await analyzer.setModules(transcribers) }
    try await completing { await model.lookupEntered.wait() }
    let removal = Task { try await analyzer.setModules([transcribers[0]]) }
    await eventually { await analyzer.moduleChangeCount == 2 }

    removal.cancel()
    await eventually { await analyzer.state == .cancelled }
    try await completing { await analyzer.cancelAndFinishNow() }
    await #expect(throws: CancellationError.self) {
        try await completing { try await removal.value }
    }
    #expect(await !model.lookup.isOpen)

    // The first change ends when its lookup returns, and its executor does not prepare.
    await model.lookup.open()
    await #expect(throws: CancellationError.self) {
        try await completing { try await addition.value }
    }
    #expect(await added.prepareCount == 0)
    #expect(await analyzer.preparingEngineCount == 0)
}

/// A change that waits for the first preparation does not wait for it after cleanup.
@Test(.timeLimit(.minutes(1)))
func aModuleChangeReturnsWhileTheFirstPreparationIsHeld() async throws {
    let executor = FakeExecutor()
    let model = SlowFormatModel(executor: executor, ignoresCancellation: true)
    let transcribers = [
        SpeechTranscriber(model: model),
        SpeechTranscriber(model: FakeModel(executor: FakeExecutor())),
    ]
    let analyzer = SpeechAnalyzer(modules: [transcribers[0]])
    let preparation = Task { try await analyzer.prepareToAnalyze(in: nil) }
    try await completing { await model.lookupEntered.wait() }
    let change = Task { try await analyzer.setModules(transcribers) }
    // The change has passed its check of the session and waits for the preparation.
    // A cancellation before that check would end the change without the wait.
    await eventually { await analyzer.preparationWaitCount == 1 }
    #expect(await analyzer.state != .cancelled)

    change.cancel()
    await eventually { await analyzer.state == .cancelled }
    try await completing { await analyzer.cancelAndFinishNow() }
    await #expect(throws: CancellationError.self) {
        try await completing { try await change.value }
    }
    // The lookup stayed held until the caller returned.
    #expect(await !model.lookup.isOpen)

    await model.lookup.open()
    await #expect(throws: CancellationError.self) {
        try await completing { try await preparation.value }
    }
    #expect(await executor.prepareCount == 0)
}

/// A failed change does not stop the change after it when the session is still usable:
/// a change that the analyzer rejects for its configuration leaves the session as it was.
@Test(.timeLimit(.minutes(1))) func aChangeProceedsAfterARejectedChange() async throws {
    let first = SpeechTranscriber(model: FakeModel(executor: FakeExecutor()))
    let second = SpeechTranscriber(model: FakeModel(executor: FakeExecutor()))
    let foreign = SpeechTranscriber(model: FakeModel(executor: FakeExecutor()))
    let other = SpeechAnalyzer(modules: [foreign])
    let analyzer = SpeechAnalyzer(modules: [first])
    try await analyzer.prepareToAnalyze(in: nil)
    // A module of another analyzer cannot be added.
    await #expect(throws: SpeechRecognitionError.self) {
        try await completing { try await analyzer.setModules([first, foreign]) }
    }
    #expect(await analyzer.state != .failed)
    try await completing { try await analyzer.setModules([first, second]) }
    #expect(await analyzer.modules.count == 2)
    await analyzer.cancelAndFinishNow()
    await other.cancelAndFinishNow()
}

/// A module that the analyzer does not accept.
private final class UnsupportedModule: SpeechModule {
    struct Result: SpeechModuleResult, Sendable {
        let range: CMTimeRange
        let resultsFinalizationTime: CMTime
    }
    var results: AsyncThrowingStream<Result, any Error> { AsyncThrowingStream { $0.finish() } }
    var availableCompatibleAudioFormats: [AVAudioFormat] { [] }
}

/// A reason for which the analyzer rejects a module change after it has claimed a module.
enum ModuleRejection: CaseIterable, Sendable {
    /// The change names one module twice.
    case duplicate
    /// The change names a module twice that the analyzer already has.
    case installedDuplicate
    /// The change names a module of another analyzer.
    case otherAnalyzer
    /// The change names a module that is not a package module.
    case unsupported
}

/// A rejected change leaves every module as it was.
/// A module that the change named before the one that caused the rejection is not claimed,
/// so a later change can add it, and its results are still open.
@Test(.timeLimit(.minutes(1)), arguments: ModuleRejection.allCases, [false, true])
func aRejectedChangeClaimsNoModule(rejection: ModuleRejection, prepared: Bool) async throws {
    let (url, file) = try audioFile()
    defer { try? FileManager.default.removeItem(at: url) }
    let executors = [
        FakeExecutor(snapshots: [snapshot("First.")]),
        FakeExecutor(snapshots: [snapshot("Second.")]),
    ]
    let first = SpeechTranscriber(model: FakeModel(executor: executors[0]))
    let second = SpeechTranscriber(model: FakeModel(executor: executors[1]))
    let foreign = SpeechTranscriber(model: FakeModel(executor: FakeExecutor()))
    let other = SpeechAnalyzer(modules: [foreign])
    let analyzer = SpeechAnalyzer(modules: [first])
    if prepared { try await analyzer.prepareToAnalyze(in: nil) }

    let rejected: [any SpeechModule] =
        switch rejection {
        case .duplicate: [first, second, second]
        case .installedDuplicate: [first, second, first]
        case .otherAnalyzer: [first, second, foreign]
        case .unsupported: [first, second, UnsupportedModule()]
        }
    await #expect(throws: SpeechRecognitionError.self) {
        try await completing { try await analyzer.setModules(rejected) }
    }
    #expect(await analyzer.state != .failed)
    #expect(await analyzer.modules.count == 1)

    let change = await finishing(within: .seconds(10)) {
        try await analyzer.setModules([first, second])
    }
    #expect(throws: Never.self) { try #require(change).get() }
    let session = await finishing(within: .seconds(10)) {
        async let results = (collect(first), collect(second))
        _ = try await analyzer.analyzeSequence(from: file)
        try await analyzer.finalizeAndFinishThroughEndOfInput()
        return try await results
    }
    await other.cancelAndFinishNow()
    guard let session else {
        Issue.record("The session did not finish.")
        await analyzer.cancelAndFinishNow()
        return
    }
    #expect(throws: Never.self) {
        let results = try session.get()
        #expect(texts(results.0) == ["First."])
        #expect(texts(results.1) == ["Second."])
    }
}

/// A replacement that is removing a module when the session is cancelled adds no module.
/// The removal waits for the removed module's analysis, cleanup ends that analysis,
/// and the replacement then finds the session cancelled before it creates an engine,
/// so that no engine is registered after cleanup has taken the engines to cancel.
@Test(.timeLimit(.minutes(1))) func aReplacementCancelledDuringRemovalAddsNoEngine() async throws {
    let removed = FakeExecutor(analyzeGate: Gate())
    let added = FakeExecutor()
    let transcribers = [removed, added].map { SpeechTranscriber(model: FakeModel(executor: $0)) }
    let analyzer = SpeechAnalyzer(modules: [transcribers[0]])
    try await analyzer.prepareToAnalyze(in: nil)
    try await completing { await removed.analyzeEntered.wait() }

    let replacement = Task { try await analyzer.setModules([transcribers[1]]) }
    // The removal has ended the module's input and waits for its analysis to return.
    await eventually { await removed.branch?.isFinished == true }
    try await completing { await analyzer.cancelAndFinishNow() }
    await #expect(throws: CancellationError.self) {
        try await completing { try await replacement.value }
    }
    #expect(await analyzer.preparingEngineCount == 0)
    #expect(await added.prepareCount == 0)
    #expect(await removed.cancelCount == 1)
}
