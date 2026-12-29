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
    await #expect(throws: TestFailure.backend) {
        try await completing { try await preparation.value }
    }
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
    await #expect(throws: TestFailure.backend) {
        try await analyzer.setModules(transcribers)
    }
    await analyzer.cancelAndFinishNow()
    #expect(await first.cancelCount == 1)
    #expect(await failing.cancelCount == 1)
    #expect(await analyzer.preparingEngineCount == 0)
}

/// Cancelling a call that waits for a preparation that the input has started
/// ends only that call. The input operation still needs the preparation.
@Test(.timeLimit(.minutes(1))) func cancellingACallThatJoinsAPreparationKeepsTheSession()
    async throws
{
    let gate = Gate()
    let executor = FakeExecutor(prepareGate: gate)
    let analyzer = SpeechAnalyzer(modules: [SpeechTranscriber(model: FakeModel(executor: executor))])
    let (stream, continuation) = liveInput()
    try await analyzer.start(inputSequence: stream)
    continuation.yield(input(frames: 16_000))
    try await completing { await executor.prepareEntered.wait() }
    let joined = Task { try await analyzer.prepareToAnalyze(in: nil) }
    try await Task.sleep(for: .milliseconds(20))
    joined.cancel()
    await #expect(throws: CancellationError.self) {
        try await completing(within: .seconds(5)) { try await joined.value }
    }
    #expect(await analyzer.state == .preparing)
    await gate.open()
    await eventually { await executor.pulledFrames == 16_000 }
    continuation.finish()
    try await completing { try await analyzer.finalizeAndFinishThroughEndOfInput() }
    #expect(await analyzer.state == .finished)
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

/// A native engine without a module, as after the removal of the last Apple-backed module,
/// has no results to finalize. A finalization reports that at once,
/// and a finish through the end of input closes the engine.
/// Neither calls Speech's analyzer, whose finalization does not return without a module.
/// The engine holds an analyzer of Speech that has no module, which needs no assets.
@Test(.enabled(if: SpeechTranscriber.isAvailable), .timeLimit(.minutes(1)))
func aNativeEngineWithoutModulesFinalizesWithoutSpeech() async throws {
    let engine = NativeEngine(
        members: [],
        options: nil,
        events: .init(fail: { _ in }, volatileRangeChanged: { _, _ in })
    )
    let format = AudioFormats.monoFloat16k
    try await engine.prepare(format: format, context: AnalysisContext())
    // These stand for Speech's finalization, which does not return without a module.
    let entered = Gate()
    let release = Gate()
    await engine.use(
        finalize: { _, _ in
            await entered.open()
            await release.wait()
        },
        finishThroughEndOfInput: { _ in
            await entered.open()
            await release.wait()
        }
    )
    let branch = AudioBranch(format: format)
    let run = Task<Void, Never> { _ = try? await engine.run(branch) }
    let end = CMTime(value: 16_000, timescale: 16_000)
    await #expect(throws: ModulesRemoved.self) {
        try await completing { try await engine.finalize(through: end, branch: branch) }
    }
    let finish = await finishing(within: .seconds(5)) {
        try await engine.finishThroughEndOfInput(end: end, branch: branch, run: run)
    }
    #expect(finish != nil)
    #expect(await !entered.isOpen)
    #expect(await engine.closed)
    // A call that did not return ends here, so that the test leaves no task behind.
    await release.open()
    await engine.cancel(error: nil)
    await run.value
}

/// A 48 kHz input buffer of one second, which a 16 kHz module receives through a converter
/// that holds the last frames until it is flushed.
private func highRateInput() throws -> AnalyzerInput {
    let format = try #require(
        AVAudioFormat(
            commonFormat: .pcmFormatInt16,
            sampleRate: 48_000,
            channels: 1,
            interleaved: true
        )
    )
    let buffer = try #require(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 48_000))
    buffer.frameLength = 48_000
    let samples = try #require(buffer.int16ChannelData)[0]
    for frame in 0 ..< 48_000 { samples[frame] = 8_192 }
    return AnalyzerInput(buffer: buffer)
}

/// A module that a change removes receives the last frames that its converter holds.
@Test(.timeLimit(.minutes(1))) func aRemovedModuleReceivesTheFramesThatItsConverterHolds()
    async throws
{
    let removed = FakeExecutor()
    let kept = FakeExecutor()
    let transcribers = [removed, kept].map { SpeechTranscriber(model: FakeModel(executor: $0)) }
    let analyzer = SpeechAnalyzer(modules: transcribers)
    let (stream, continuation) = liveInput()
    try await analyzer.start(inputSequence: stream)
    continuation.yield(try highRateInput())
    await eventually {
        let inputs = await analyzer.inputs
        return inputs.count == 2 && inputs.allSatisfy { $0.assignments == 1 && $0.pending == 0 }
    }
    try await completing { try await analyzer.setModules([transcribers[1]]) }
    #expect(await removed.pulledFrames == 16_000)
    // The other module's converter still holds its frames, and its input goes on without a gap.
    #expect(await kept.pulledFrames < 16_000)
    continuation.yield(try highRateInput())
    continuation.finish()
    try await completing { try await analyzer.finalizeAndFinishThroughEndOfInput() }
    #expect(await kept.pulledFrames == 32_000)
    #expect(await removed.pulledFrames == 16_000)
}

/// A removal during the delivery of a buffer waits until the module has the buffer,
/// and then gives the module the frames that its converter holds.
@Test(.timeLimit(.minutes(1))) func aModuleRemovedDuringADeliveryReceivesTheWholeBuffer()
    async throws
{
    let gate = Gate()
    // The first module does not read, so that its full queue holds the delivery
    // before the buffer reaches the module to remove.
    let held = FakeExecutor(analyzeGate: gate)
    let removed = FakeExecutor()
    let transcribers = [held, removed].map { SpeechTranscriber(model: FakeModel(executor: $0)) }
    let analyzer = SpeechAnalyzer(modules: transcribers)
    let (stream, continuation) = liveInput()
    try await analyzer.start(inputSequence: stream)
    // The first module's queue holds eight buffers.
    for _ in 0 ..< 9 { continuation.yield(try highRateInput()) }
    await eventually {
        guard let input = await analyzer.inputs.last else { return false }
        return input.pending == 1 && input.assignments == 9
    }
    let change = Task { try await analyzer.setModules([transcribers[0]]) }
    await eventually { await analyzer.moduleChangeCount == 1 }
    await gate.open()
    try await completing { try await change.value }
    #expect(await removed.pulledFrames == 9 * 16_000)
    continuation.finish()
    try await completing { try await analyzer.finalizeAndFinishThroughEndOfInput() }
    #expect(await held.pulledFrames == 9 * 16_000)
}

/// An executor that takes time to process each buffer
/// and records how much audio it has processed when it finalizes.
private actor SlowExecutor: SpeechRecognitionExecutor {
    private var processed = 0
    private(set) var processedAtFinalization: [Int] = []

    func prepare(_ preparation: SpeechRecognitionPreparation) async throws {}
    func analyze(_ input: SpeechAnalysisInput, results: SpeechRecognitionResultSink) async throws {
        for try await buffer in input {
            let frames = Int(buffer.buffer.frameLength)
            try await Task.sleep(for: .milliseconds(50))
            processed += frames
        }
    }
    func finalize(through time: CMTime) async throws { processedAtFinalization.append(processed) }
    func cancel() async {}
}

private struct SlowModel: SpeechRecognitionModel {
    let modelID = "test/slow"
    let capabilities = SpeechRecognitionCapabilities(transcription: .init(), liveInput: true)
    let executor: SlowExecutor
    func makeExecutor() -> any SpeechRecognitionExecutor { executor }
}

/// A removed module processes the frames that its converter held before it finalizes.
@Test(.timeLimit(.minutes(1))) func aRemovedModuleFinalizesAfterTheFramesThatItsConverterHolds()
    async throws
{
    let executor = SlowExecutor()
    let removed = SpeechTranscriber(model: SlowModel(executor: executor), attributeOptions: [])
    let kept = SpeechTranscriber(model: FakeModel(executor: FakeExecutor()))
    let analyzer = SpeechAnalyzer(modules: [removed, kept])
    let (stream, continuation) = liveInput()
    try await analyzer.start(inputSequence: stream)
    continuation.yield(try highRateInput())
    await eventually {
        guard let input = await analyzer.inputs.first else { return false }
        return input.assignments == 1 && input.pending == 0
            && input.branch.processed == input.branch.sent
    }
    try await completing { try await analyzer.setModules([kept]) }
    #expect(await executor.processedAtFinalization == [16_000])
    await analyzer.cancelAndFinishNow()
}

/// A finish through the end of input finalizes after a module has processed the frames
/// that its converter held.
@Test(.timeLimit(.minutes(1))) func aFinishFinalizesAfterTheFramesThatTheConverterHolds()
    async throws
{
    let executor = SlowExecutor()
    let module = SpeechTranscriber(model: SlowModel(executor: executor), attributeOptions: [])
    let analyzer = SpeechAnalyzer(modules: [module])
    let (stream, continuation) = liveInput()
    try await analyzer.start(inputSequence: stream)
    continuation.yield(try highRateInput())
    continuation.finish()
    try await completing { try await analyzer.finalizeAndFinishThroughEndOfInput() }
    #expect(await executor.processedAtFinalization == [16_000])
}

/// An executor that holds the short buffer that a converter's flush gives it.
private actor TailHoldingExecutor: SpeechRecognitionExecutor {
    let entered = Gate()
    let gate = Gate()

    func prepare(_ preparation: SpeechRecognitionPreparation) async throws {}
    func analyze(_ input: SpeechAnalysisInput, results: SpeechRecognitionResultSink) async throws {
        for try await buffer in input where buffer.buffer.frameLength < 1_000 {
            await entered.open()
            await gate.wait()
        }
    }
    func finalize(through time: CMTime) async throws {}
    func cancel() async {}
}

private struct TailHoldingModel: SpeechRecognitionModel {
    let modelID = "test/tail"
    let capabilities = SpeechRecognitionCapabilities(transcription: .init(), liveInput: true)
    let executor: TailHoldingExecutor
    func makeExecutor() -> any SpeechRecognitionExecutor { executor }
}

/// A finish that closes a module while a change removes it does not cancel the session.
@Test(.timeLimit(.minutes(1))) func aFinishThatClosesARemovedModuleKeepsTheSession() async throws {
    let executor = TailHoldingExecutor()
    let hold = Gate()
    let behind = FakeExecutor(snapshots: [snapshot("Kept.")], analyzeGate: hold)
    let removed = SpeechTranscriber(model: TailHoldingModel(executor: executor), attributeOptions: [])
    let kept = SpeechTranscriber(model: FakeModel(executor: behind))
    let analyzer = SpeechAnalyzer(modules: [removed, kept])
    let (stream, continuation) = liveInput()
    try await analyzer.start(inputSequence: stream)
    continuation.yield(try highRateInput())
    await eventually {
        guard let input = await analyzer.inputs.first else { return false }
        return input.assignments == 1 && input.pending == 0
            && input.branch.processed == input.branch.sent
    }
    let branch = try #require(await analyzer.inputs.first).branch
    let change = Task { try await analyzer.setModules([kept]) }
    try await completing { await executor.entered.wait() }
    let finish = Task { try await analyzer.finish(after: CMTime(value: 1, timescale: 1)) }
    // The finish has closed the removed module, and still waits for the other one.
    await eventually { branch.isFinished }
    await executor.gate.open()
    try await completing { try await change.value }
    await hold.open()
    try await completing { try await finish.value }
    #expect(await analyzer.state == .finished)
    await analyzer.cancelAndFinishNow()
}

/// How a test feeds audio while it removes a module.
enum Feed: CaseIterable, Sendable { case analyzeSequence, start }

/// Removing a module while the analyzer reads input does not end the input:
/// the module that stays receives all of the audio.
@Test(.timeLimit(.minutes(1)), arguments: Feed.allCases)
func aRemovalWhileInputIsReadKeepsTheInput(feed: Feed) async throws {
    let hold = Gate()
    // The first module does not read, so its full queue suspends the delivery of a buffer
    // before the buffer reaches the module to remove.
    let kept = FakeExecutor(analyzeGate: hold)
    let finalize = Gate()
    let removed = FakeExecutor(finalizeGate: finalize)
    let transcribers = [kept, removed].map { SpeechTranscriber(model: FakeModel(executor: $0)) }
    let analyzer = SpeechAnalyzer(modules: transcribers)
    let (stream, continuation) = liveInput()
    var analysis: Task<CMTime?, any Error>?
    switch feed {
    case .analyzeSequence: analysis = Task { try await analyzer.analyzeSequence(stream) }
    case .start: try await analyzer.start(inputSequence: stream)
    }
    for _ in 0 ..< 8 { continuation.yield(input(frames: 1_600)) }
    await eventually { await removed.pulled.count == 8 }
    let change = Task { try await analyzer.setModules([transcribers[0]]) }
    try await completing { await removed.finalizeEntered.wait() }
    // The analyzer assigns this buffer to both modules while the removal waits.
    for _ in 0 ..< 4 { continuation.yield(input(frames: 1_600)) }
    continuation.finish()
    await eventually { await analyzer.inputs.last?.assignments == 9 }
    await finalize.open()
    try await completing { try await change.value }
    await hold.open()
    if let analysis { _ = try await completing { try await analysis.value } }
    try await completing { try await analyzer.finalizeAndFinishThroughEndOfInput() }
    #expect(await analyzer.state == .finished)
    #expect(await kept.pulledFrames == 12 * 1_600)
    await analyzer.cancelAndFinishNow()
}

/// Audio of one second that two modules have read, and more audio to come.
private func sessionWithReadInput(
    _ executors: [FakeExecutor]
) async throws -> (SpeechAnalyzer, [SpeechTranscriber], AsyncStream<AnalyzerInput>.Continuation) {
    let transcribers = executors.map { SpeechTranscriber(model: FakeModel(executor: $0)) }
    let analyzer = SpeechAnalyzer(modules: transcribers)
    let (stream, continuation) = liveInput()
    try await analyzer.start(inputSequence: stream)
    continuation.yield(input(frames: 16_000))
    for executor in executors { await eventually { await executor.pulled.count == 1 } }
    return (analyzer, transcribers, continuation)
}

/// A finish that waits for later audio goes on with the modules that a change keeps.
@Test(.timeLimit(.minutes(1))) func aRemovalDuringAWaitingFinishKeepsTheSession() async throws {
    let kept = FakeExecutor(snapshots: [snapshot("Kept.")])
    let (analyzer, transcribers, continuation) = try await sessionWithReadInput(
        [kept, FakeExecutor()]
    )
    let branches = await analyzer.inputs.map(\.branch)
    let finish = Task { try await analyzer.finish(after: CMTime(value: 2, timescale: 1)) }
    // The finish waits in both modules.
    await eventually { branches.allSatisfy { $0.waiterCount == 1 } }
    try await completing { try await analyzer.setModules([transcribers[0]]) }
    #expect(await analyzer.state == .analyzing)
    continuation.yield(input(frames: 16_000))
    try await completing { try await finish.value }
    #expect(await analyzer.state == .finished)
    #expect(texts(try await completing { try await collect(transcribers[0]) }) == ["Kept."])
    await analyzer.cancelAndFinishNow()
}

/// A finalization that waits for later audio goes on with the modules that a change keeps.
@Test(.timeLimit(.minutes(1))) func aRemovalDuringAWaitingFinalizationKeepsTheFinalization()
    async throws
{
    let kept = FakeExecutor()
    let (analyzer, transcribers, continuation) = try await sessionWithReadInput(
        [kept, FakeExecutor()]
    )
    let branches = await analyzer.inputs.map(\.branch)
    let end = CMTime(value: 2, timescale: 1)
    let finish = Task { try await analyzer.finalizeAndFinish(through: end) }
    await eventually { branches.allSatisfy { $0.waiterCount == 1 } }
    try await completing { try await analyzer.setModules([transcribers[0]]) }
    continuation.yield(input(frames: 16_000))
    // The fake executor processes a buffer when it asks for the next one.
    try await completing { try await finish.value }
    #expect(await kept.finalizeTimes == [end])
    #expect(await analyzer.state == .finished)
    await analyzer.cancelAndFinishNow()
}

/// Replacing the only module ends a finalization that waits for later audio with an error,
/// because no module reached the time, and the session goes on with the new module.
@Test(.timeLimit(.minutes(1))) func replacingTheOnlyModuleDoesNotCompleteAFinalization()
    async throws
{
    let (analyzer, _, continuation) = try await sessionWithReadInput([FakeExecutor()])
    let branch = try #require(await analyzer.inputs.first).branch
    let end = CMTime(value: 2, timescale: 1)
    let finish = Task { try await analyzer.finalizeAndFinish(through: end) }
    await eventually { branch.waiterCount == 1 }
    let executor = FakeExecutor()
    let added = SpeechTranscriber(model: FakeModel(executor: executor))
    try await completing { try await analyzer.setModules([added]) }
    await #expect(throws: CancellationError.self) {
        try await completing { try await finish.value }
    }
    #expect(await analyzer.state == .analyzing)
    continuation.yield(input(frames: 16_000))
    continuation.finish()
    try await completing { try await analyzer.finalizeAndFinishThroughEndOfInput() }
    #expect(await executor.pulledFrames == 16_000)
    #expect(await analyzer.state == .finished)
}

/// While a change that replaces every module prepares the new one, no module can reach
/// a later time, so a finalization through it ends with an error and the session goes on.
@Test(.timeLimit(.minutes(1)), arguments: [TimedCall.finalize, .finalizeAndFinish])
func aFinalizationOfLaterAudioFailsWhileAChangeReplacesEveryModule(call: TimedCall) async throws {
    let (analyzer, _, continuation) = try await sessionWithReadInput([FakeExecutor()])
    let gate = Gate()
    let executor = FakeExecutor(prepareGate: gate)
    let added = SpeechTranscriber(model: FakeModel(executor: executor))
    let change = Task { try await analyzer.setModules([added]) }
    await executor.prepareEntered.wait()
    // The removed module has finalized the input that it read.
    try await completing { try await analyzer.finalize(through: seconds(1)) }
    await #expect(throws: CancellationError.self) {
        try await completing {
            if call == .finalize {
                try await analyzer.finalize(through: seconds(2))
            } else {
                try await analyzer.finalizeAndFinish(through: seconds(2))
            }
        }
    }
    #expect(await analyzer.state == .analyzing)
    await gate.open()
    try await completing { try await change.value }
    continuation.yield(input(frames: 16_000))
    continuation.finish()
    try await completing { try await analyzer.finalizeAndFinishThroughEndOfInput() }
    #expect(await executor.pulledFrames == 16_000)
    #expect(await analyzer.state == .finished)
}

/// A finish after a time that no module reached does not succeed.
@Test(.timeLimit(.minutes(1))) func removingTheOnlyModuleDoesNotCompleteAFinishAfterATime()
    async throws
{
    let (analyzer, _, _) = try await sessionWithReadInput([FakeExecutor()])
    let branch = try #require(await analyzer.inputs.first).branch
    let finish = Task { try await analyzer.finish(after: CMTime(value: 2, timescale: 1)) }
    await eventually { branch.waiterCount == 1 }
    _ = try? await completing { try await analyzer.setModules([]) }
    await #expect(throws: CancellationError.self) {
        try await completing { try await finish.value }
    }
    #expect(await analyzer.state == .cancelled)
}

/// Calls that wait for a source time.
enum TimedCall: CaseIterable, Sendable { case finalizeAll, finalize, finish, finalizeAndFinish }

/// A module that is added after the last buffer gets no more input,
/// so a call for a time that the input has passed does not wait for it,
/// and its executor finalizes nothing.
@Test(.timeLimit(.minutes(1)), arguments: TimedCall.allCases)
func aModuleAddedAfterTheLastBufferDoesNotWaitForInput(call: TimedCall) async throws {
    let executor = FakeExecutor()
    let first = SpeechTranscriber(model: FakeModel(executor: FakeExecutor()))
    let added = SpeechTranscriber(model: FakeModel(executor: executor))
    let analyzer = SpeechAnalyzer(modules: [first])
    let (url, file) = try audioFile()
    defer { try? FileManager.default.removeItem(at: url) }
    nonisolated(unsafe) let audio = file
    _ = try await analyzer.analyzeSequence(from: audio)
    try await analyzer.setModules([first, added])
    let end = seconds(1)
    switch call {
    case .finalizeAll: try await completing { try await analyzer.finalize(through: nil) }
    case .finalize: try await completing { try await analyzer.finalize(through: end) }
    case .finish: try await completing { try await analyzer.finish(after: end) }
    case .finalizeAndFinish:
        try await completing { try await analyzer.finalizeAndFinish(through: end) }
    }
    // The removal of such a module does not wait for input either.
    if await analyzer.state != .finished {
        try await completing { try await analyzer.setModules([first]) }
        try await completing { try await analyzer.finalizeAndFinishThroughEndOfInput() }
    }
    #expect(await analyzer.state == .finished)
    #expect(await executor.finalizeTimes.isEmpty)
    await analyzer.cancelAndFinishNow()
}

/// A module that is added while the end of an input operation waits for a slow module
/// gets no end of input, so the operation and the finish do not wait for it.
@Test(.timeLimit(.minutes(1))) func aModuleAddedDuringTheLastFlushDoesNotStallTheInput() async throws {
    let gate = Gate()
    let slow = SpeechTranscriber(model: FakeModel(executor: FakeExecutor(analyzeGate: gate)))
    let added = SpeechTranscriber(model: FakeModel(executor: FakeExecutor()))
    let analyzer = SpeechAnalyzer(modules: [slow])
    let (stream, continuation) = liveInput()
    let analysis = Task { try await analyzer.analyzeSequence(stream) }
    // The converted buffers fill the module's queue, so the flush of the converter waits.
    for _ in 0 ..< 8 { continuation.yield(input(frames: 4_800, sampleRate: 48_000)) }
    continuation.finish()
    await eventually { await analyzer.inputs.first?.branch.producerCount == 1 }
    try await completing { try await analyzer.setModules([slow, added]) }
    await gate.open()
    _ = try await completing { try await analysis.value }
    try await completing { try await analyzer.finalizeAndFinishThroughEndOfInput() }
    #expect(await analyzer.state == .finished)
}
