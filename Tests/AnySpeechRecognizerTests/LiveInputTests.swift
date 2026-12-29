import AVFoundation
import CoreMedia
import Foundation
import Testing

@testable import AnySpeechRecognizer

private func time(_ frames: Int64) -> CMTime { CMTime(value: frames, timescale: 16_000) }

@Test func finalizeWaitsUntilInputReachesTheTarget() async throws {
    let executor = FakeExecutor()
    let transcriber = SpeechTranscriber(model: FakeModel(executor: executor))
    let analyzer = SpeechAnalyzer(modules: [transcriber])
    let (stream, continuation) = liveInput()
    try await analyzer.start(inputSequence: stream)
    continuation.yield(input(frames: 8_000))
    let finalized = Task { try await analyzer.finalize(through: time(12_000)) }
    await eventually { await executor.pulledFrames == 8_000 }
    // The control arrived before its audio; the executor must not finalize yet.
    #expect(await executor.finalizeTimes.isEmpty)
    continuation.yield(input(frames: 8_000))
    try await finalized.value
    #expect(await executor.finalizeTimes == [time(12_000)])
    continuation.finish()
    try await analyzer.finalizeAndFinishThroughEndOfInput()
}

@Test func finalizeAfterConsumptionRunsImmediately() async throws {
    let executor = FakeExecutor(deferred: [snapshot("Late.", start: 0, end: 8_000)])
    let transcriber = SpeechTranscriber(model: FakeModel(executor: executor))
    let analyzer = SpeechAnalyzer(modules: [transcriber])
    let audio = AsyncStream<AnalyzerInput> { continuation in
        continuation.yield(input(frames: 16_000))
        continuation.finish()
    }
    async let results = collect(transcriber)
    _ = try await analyzer.analyzeSequence(audio)
    try await analyzer.finalize(through: nil)
    #expect(await executor.finalizeTimes == [time(16_000)])
    try await analyzer.finalizeAndFinishThroughEndOfInput()
    #expect(texts(try await results) == ["Late."])
}

@Test func finalizeWithoutInputDoesNothing() async throws {
    let executor = FakeExecutor()
    let analyzer = SpeechAnalyzer(modules: [SpeechTranscriber(model: FakeModel(executor: executor))]
    )
    try await analyzer.finalize(through: nil)
    #expect(await executor.finalizeTimes.isEmpty)
    await analyzer.cancelAndFinishNow()
}

@Test func pendingFinalizeFailsWhenInputEndsFirst() async throws {
    let executor = FakeExecutor()
    let analyzer = SpeechAnalyzer(modules: [SpeechTranscriber(model: FakeModel(executor: executor))]
    )
    let (stream, continuation) = liveInput()
    try await analyzer.start(inputSequence: stream)
    continuation.yield(input(frames: 1_600))
    let finalized = Task { try await analyzer.finalize(through: time(32_000)) }
    await eventually { await executor.pulledFrames == 1_600 }
    await analyzer.cancelAndFinishNow()
    await #expect(throws: CancellationError.self) { try await finalized.value }
}

@Test func explicitStartTimesKeepGaps() async throws {
    let executor = FakeExecutor()
    let analyzer = SpeechAnalyzer(modules: [SpeechTranscriber(model: FakeModel(executor: executor))]
    )
    let audio = AsyncStream<AnalyzerInput> { continuation in
        continuation.yield(input(frames: 1_600, start: time(16_000)))
        continuation.yield(input(frames: 1_600, start: time(32_000)))
        continuation.yield(input(frames: 1_600))
        continuation.finish()
    }
    let last = try await analyzer.analyzeSequence(audio)
    #expect(last == time(35_199))
    try await analyzer.finalizeAndFinishThroughEndOfInput()
    #expect(await executor.pulled.map(\.startTime) == [time(16_000), time(32_000), time(33_600)])
}

@Test func overlappingStartTimesAreRejected() async throws {
    let analyzer = SpeechAnalyzer(modules: [
        SpeechTranscriber(model: FakeModel(executor: FakeExecutor()))
    ])
    let audio = AsyncStream<AnalyzerInput> { continuation in
        continuation.yield(input(frames: 16_000, start: .zero))
        continuation.yield(input(frames: 1_600, start: time(8_000)))
        continuation.finish()
    }
    await #expect(throws: SpeechRecognitionError.self) { try await analyzer.analyzeSequence(audio) }
    #expect(await analyzer.state == .failed)
}

@Test func volatileResultsAreReplacedAndFinalsKept() async throws {
    let channel = ResultChannel<SpeechTranscriber.Result>()
    let volatile1 = SpeechTranscriber.Result(snapshot("Hel", start: 0, end: 8_000, final: false))
    let volatile2 = SpeechTranscriber.Result(
        snapshot("Hello wor", start: 0, end: 12_000, final: false)
    )
    let final = SpeechTranscriber.Result(snapshot("Hello", start: 0, end: 8_000))
    let volatile3 = SpeechTranscriber.Result(
        snapshot("world", start: 8_000, end: 16_000, final: false)
    )
    for result in [volatile1, volatile2, final, volatile3] { try channel.publish(result) }
    channel.finish()
    var values: [SpeechTranscriber.Result] = []
    while let next = try await channel.next() { values.append(next) }
    #expect(texts(values) == ["Hello wor", "Hello", "world"])
}

@Test func slowConsumerDoesNotOverflowOnVolatileResults() throws {
    let channel = ResultChannel<SpeechTranscriber.Result>()
    for index in 0 ..< (ResultChannel<SpeechTranscriber.Result>.maximumResults * 4) {
        let result = snapshot("partial \(index)", start: 0, end: Int64(index + 1), final: false)
        try channel.publish(SpeechTranscriber.Result(result))
    }
}

@Test func volatileRangeIsReported() async throws {
    let executor = FakeExecutor()
    let transcriber = SpeechTranscriber(
        model: FakeModel(executor: executor),
        reportingOptions: [.volatileResults]
    )
    let ranges = Ranges()
    let (stream, continuation) = liveInput()
    let analyzer = SpeechAnalyzer(
        inputSequence: stream,
        modules: [transcriber],
        volatileRangeChangedHandler: { range, _, _ in Task { await ranges.append(range) } }
    )
    continuation.yield(input(frames: 8_000))
    await eventually { await executor.pulledFrames == 8_000 }
    let range = CMTimeRange(start: .zero, end: time(8_000))
    await executor.reportVolatile(range)
    await eventually { await analyzer.volatileRange == range }
    await executor.reportVolatile(nil)
    await eventually { await analyzer.volatileRange == nil }
    await eventually { await ranges.values.count == 2 }
    continuation.finish()
    try await analyzer.finalizeAndFinishThroughEndOfInput()
}

private actor Ranges {
    var values: [CMTimeRange] = []
    func append(_ range: CMTimeRange) { values.append(range) }
}

@Test func cancelAnalysisReachesExecutor() async throws {
    let executor = FakeExecutor()
    let analyzer = SpeechAnalyzer(modules: [SpeechTranscriber(model: FakeModel(executor: executor))]
    )
    try await analyzer.prepareToAnalyze(in: nil)
    await analyzer.cancelAnalysis(before: time(8_000))
    await eventually { await executor.cancelledBefore == [time(8_000)] }
    await analyzer.cancelAndFinishNow()
}

@Test func contextReachesExecutor() async throws {
    let executor = FakeExecutor()
    let analyzer = SpeechAnalyzer(modules: [SpeechTranscriber(model: FakeModel(executor: executor))]
    )
    try await analyzer.prepareToAnalyze(in: nil)
    let context = AnalysisContext()
    context.contextualStrings[.general] = ["AnySpeechRecognizer"]
    try await analyzer.setContext(context)
    #expect(await analyzer.context === context)
    #expect(await executor.contexts.count == 1)
    await analyzer.cancelAndFinishNow()
}

@Test func finishAfterStopsWithoutFinalizing() async throws {
    let executor = FakeExecutor(deferred: [snapshot("Never.", start: 0, end: 8_000)])
    let transcriber = SpeechTranscriber(model: FakeModel(executor: executor))
    let analyzer = SpeechAnalyzer(modules: [transcriber])
    async let results = collect(transcriber)
    let audio = AsyncStream<AnalyzerInput> { continuation in
        continuation.yield(input(frames: 16_000))
        continuation.finish()
    }
    _ = try await analyzer.analyzeSequence(audio)
    try await analyzer.finish(after: time(8_000))
    #expect(try await results.isEmpty)
    #expect(await executor.finalizeTimes.isEmpty)
    #expect(await analyzer.state == .finished)
}

@Test func addedModuleReceivesLaterInput() async throws {
    let firstExecutor = FakeExecutor()
    let secondExecutor = FakeExecutor()
    let first = SpeechTranscriber(model: FakeModel(executor: firstExecutor))
    let second = SpeechTranscriber(model: FakeModel(executor: secondExecutor))
    let analyzer = SpeechAnalyzer(modules: [first])
    let (stream, continuation) = liveInput()
    try await analyzer.start(inputSequence: stream)
    continuation.yield(input(frames: 1_600))
    await eventually { await firstExecutor.pulledFrames == 1_600 }
    try await analyzer.setModules([first, second])
    continuation.yield(input(frames: 1_600))
    await eventually { await secondExecutor.pulledFrames == 1_600 }
    #expect(await secondExecutor.pulled.first?.startTime == time(1_600))
    try await analyzer.setModules([second])
    await #expect(throws: Never.self) { try await collect(first) }
    continuation.finish()
    try await analyzer.finalizeAndFinishThroughEndOfInput()
    #expect(await analyzer.modules.count == 1)
}

@Test func autonomousFileFinishesAfterFile() async throws {
    let (url, file) = try audioFile(frames: 16_000)
    defer { try? FileManager.default.removeItem(at: url) }
    let executor = FakeExecutor(snapshots: [snapshot("File.", start: 0, end: 16_000)])
    let transcriber = SpeechTranscriber(model: FakeModel(executor: executor))
    async let results = collect(transcriber)
    let analyzer = try await SpeechAnalyzer(
        inputAudioFile: file,
        modules: [transcriber],
        finishAfterFile: true
    )
    #expect(texts(try await results) == ["File."])
    await eventually { await analyzer.state == .finished }
}

@Test func releasingAnAnalyzerEndsResults() async throws {
    let executor = FakeExecutor()
    let transcriber = SpeechTranscriber(model: FakeModel(executor: executor))
    var analyzer: SpeechAnalyzer? = SpeechAnalyzer(modules: [transcriber])
    try await analyzer?.prepareToAnalyze(in: nil)
    let results = Task { try await collect(transcriber) }
    analyzer = nil
    #expect(try await results.value.isEmpty)
    await eventually { await executor.cancelCount == 1 }
}

/// Finishing through the end of input does not wait behind an earlier finalization
/// whose audio never arrives; that finalization ends with `CancellationError`.
@Test(.timeLimit(.minutes(1)), arguments: [false, true])
func finishingThroughEndOfInputEndsAFinalizationOfAudioThatNeverArrives(diarization: Bool)
    async throws
{
    let executor = FakeExecutor()
    let diarizationExecutor = FakeDiarizationExecutor()
    let module: any SpeechModule =
        diarization
        ? SpeakerDiarizer(model: FakeDiarizationModel(executor: diarizationExecutor))
        : SpeechTranscriber(model: FakeModel(executor: executor))
    let analyzer = SpeechAnalyzer(modules: [module])
    let (stream, continuation) = liveInput()
    try await analyzer.start(inputSequence: stream)
    continuation.yield(input(frames: 16_000))
    let finalized = Task { try await analyzer.finalize(through: time(32_000)) }
    await eventually { await finalizationWaiterCount(of: analyzer, engine: 0) == 1 }
    continuation.finish()
    let finish = await finishing(within: .seconds(10)) {
        try await analyzer.finalizeAndFinishThroughEndOfInput()
    }
    #expect(throws: Never.self) { try #require(finish).get() }
    // A finish that did not return leaves the earlier finalization waiting,
    // so the session is cancelled before the test waits for that finalization.
    if finish == nil { await analyzer.cancelAndFinishNow() }
    await #expect(throws: CancellationError.self) { try await finalized.value }
    if finish != nil {
        #expect(await analyzer.state == .finished)
        let times = diarization ? await diarizationExecutor.finalizeTimes : await executor.finalizeTimes
        #expect(times == [time(16_000)])
    }
}

/// The finish ends every finalization that waits for audio that never arrives.
@Test(.timeLimit(.minutes(1)), arguments: [false, true])
func finishingThroughEndOfInputEndsEveryFinalizationOfAudioThatNeverArrives(diarization: Bool)
    async throws
{
    let module: any SpeechModule =
        diarization
        ? SpeakerDiarizer(model: FakeDiarizationModel(executor: FakeDiarizationExecutor()))
        : SpeechTranscriber(model: FakeModel(executor: FakeExecutor()))
    let analyzer = SpeechAnalyzer(modules: [module])
    let (stream, continuation) = liveInput()
    try await analyzer.start(inputSequence: stream)
    continuation.yield(input(frames: 16_000))
    let first = Task { try await analyzer.finalize(through: time(32_000)) }
    await eventually { await finalizationWaiterCount(of: analyzer, engine: 0) == 1 }
    let second = Task { try await analyzer.finalize(through: time(48_000)) }
    await eventually { await finalizationWaiterCount(of: analyzer, engine: 0) == 2 }
    continuation.finish()
    let finish = await finishing(within: .seconds(10)) {
        try await analyzer.finalizeAndFinishThroughEndOfInput()
    }
    #expect(throws: Never.self) { try #require(finish).get() }
    if finish == nil { await analyzer.cancelAndFinishNow() }
    await #expect(throws: CancellationError.self) { try await completing { try await first.value } }
    await #expect(throws: CancellationError.self) { try await completing { try await second.value } }
    if finish != nil { #expect(await analyzer.state == .finished) }
}

/// Removing a module ends two finalizations of audio that the module never receives,
/// as finishing does, and does not wait behind them.
@Test(.timeLimit(.minutes(1))) func removingAModuleEndsEveryFinalizationOfAudioThatNeverArrives()
    async throws
{
    let kept = SpeechTranscriber(model: FakeModel(executor: FakeExecutor()))
    let removed = SpeechTranscriber(model: FakeModel(executor: FakeExecutor()))
    let analyzer = SpeechAnalyzer(modules: [kept, removed])
    let (stream, continuation) = liveInput()
    try await analyzer.start(inputSequence: stream)
    continuation.yield(input(frames: 16_000))
    let first = Task { try await analyzer.finalize(through: time(32_000)) }
    await eventually { await finalizationWaiterCount(of: analyzer, engine: 1) == 1 }
    let second = Task { try await analyzer.finalize(through: time(48_000)) }
    await eventually { await finalizationWaiterCount(of: analyzer, engine: 1) == 2 }

    let removal = await finishing(within: .seconds(10)) { try await analyzer.setModules([kept]) }
    #expect(throws: Never.self) { try #require(removal).get() }
    await analyzer.cancelAndFinishNow()
    await #expect(throws: CancellationError.self) { try await completing { try await first.value } }
    await #expect(throws: CancellationError.self) { try await completing { try await second.value } }
    continuation.finish()
}

/// A finalization that waits for the first input ends when the session finishes without input.
@Test(.timeLimit(.minutes(1))) func finishingWithoutInputEndsAFinalizationThatWaitsForInput()
    async throws
{
    let analyzer = SpeechAnalyzer(
        modules: [SpeechTranscriber(model: FakeModel(executor: FakeExecutor()))]
    )
    let finalized = Task { try await analyzer.finalize(through: time(16_000)) }
    await eventually { await analyzer.preparationWaiterCount == 1 }
    try await analyzer.finalizeAndFinishThroughEndOfInput()
    #expect(await analyzer.state == .finished)
    await #expect(throws: CancellationError.self) {
        try await completing(within: .seconds(5)) { try await finalized.value }
    }
}

/// The number of finalizations that wait for the input of one of an analyzer's engines.
private func finalizationWaiterCount(of analyzer: SpeechAnalyzer, engine index: Int) async -> Int {
    let inputs = await analyzer.inputs
    return inputs.indices.contains(index) ? inputs[index].branch.waiterCount : 0
}

/// A finalization of audio that never arrives holds no other finalization,
/// neither in a pause of the input nor after its end.
@Test(.timeLimit(.minutes(1)), arguments: [false, true], [false, true])
func aFinalizationOfLaterAudioHoldsNoOtherFinalization(diarization: Bool, inputEnds: Bool)
    async throws
{
    let executor = FakeExecutor()
    let diarizationExecutor = FakeDiarizationExecutor()
    let module: any SpeechModule =
        diarization
        ? SpeakerDiarizer(model: FakeDiarizationModel(executor: diarizationExecutor))
        : SpeechTranscriber(model: FakeModel(executor: executor))
    let analyzer = SpeechAnalyzer(modules: [module])
    let (stream, continuation) = liveInput()
    defer { continuation.finish() }
    try await analyzer.start(inputSequence: stream)
    continuation.yield(input(frames: 16_000))
    let later = Task { try await analyzer.finalize(through: time(16_016)) }
    await eventually { await finalizationWaiterCount(of: analyzer, engine: 0) == 1 }
    if inputEnds {
        continuation.finish()
        let reader = try #require(await analyzer.input.withLock { $0 })
        _ = try await reader.value
    }
    do {
        try await completing(within: .seconds(5)) { try await analyzer.finalize(through: nil) }
        // This is the finish that Apple documents for a time that analysis returned.
        try await completing(within: .seconds(5)) {
            try await analyzer.finalizeAndFinish(through: time(16_000))
        }
        #expect(await analyzer.state == .finished)
    } catch { Issue.record(error) }
    // This ends the finalizations that a fault leaves behind.
    await analyzer.cancelAndFinishNow()
    await #expect(throws: CancellationError.self) { try await completing { try await later.value } }
    let times = diarization ? await diarizationExecutor.finalizeTimes : await executor.finalizeTimes
    #expect(times == [time(16_000), time(16_000)])
}

/// A live input sequence that reports when the analyzer asks it for an element.
private struct FirstRequestSequence: AsyncSequence, Sendable {
    typealias Element = AnalyzerInput
    let base: AsyncStream<AnalyzerInput>
    /// Opens when the analyzer asks for an element.
    let requested = Gate()

    struct AsyncIterator: AsyncIteratorProtocol {
        var base: AsyncStream<AnalyzerInput>.Iterator
        let requested: Gate
        mutating func next() async throws -> AnalyzerInput? {
            await requested.open()
            return await base.next()
        }
    }

    func makeAsyncIterator() -> AsyncIterator {
        AsyncIterator(base: base.makeAsyncIterator(), requested: requested)
    }
}

/// Finishing after a time, before the first buffer has prepared the modules,
/// ends an input operation that waits for that buffer.
/// The operation throws `CancellationError`, and the session finishes without an error.
@Test(.timeLimit(.minutes(1)))
func finishingAfterATimeBeforeTheFirstBufferEndsTheInputOperation() async throws {
    let executor = FakeExecutor()
    let transcriber = SpeechTranscriber(model: FakeModel(executor: executor))
    let analyzer = SpeechAnalyzer(modules: [transcriber])
    let (stream, continuation) = liveInput()
    // An operation that the finish did not end waits until the stream ends.
    defer { continuation.finish() }
    let sequence = FirstRequestSequence(base: stream)
    let feeding = Task { try await analyzer.analyzeSequence(sequence) }
    // The operation has started to read, so only a buffer, the end of the stream,
    // or its cancellation ends its wait.
    try await completing { await sequence.requested.wait() }

    try await completing { try await analyzer.finish(after: time(16_000)) }
    #expect(await analyzer.state == .finished)
    await #expect(throws: CancellationError.self) {
        try await completing { try await feeding.value }
    }
    // The interrupted operation does not fail the session, and no module was prepared.
    #expect(await analyzer.state == .finished)
    #expect(await !analyzer.isInputReserved)
    #expect(await executor.prepareCount == 0)
    #expect(try await completing { try await collect(transcriber) }.isEmpty)
}

/// The same finish ends input that the analyzer reads by itself:
/// the stream learns that its reader stopped, and the analyzer frees its input slot.
@Test(.timeLimit(.minutes(1)))
func finishingAfterATimeBeforeTheFirstBufferEndsAutonomousInput() async throws {
    let analyzer = SpeechAnalyzer(
        modules: [SpeechTranscriber(model: FakeModel(executor: FakeExecutor()))]
    )
    let (stream, continuation) = liveInput()
    let terminated = Latch()
    continuation.onTermination = { _ in terminated.open() }
    // A reader that the finish did not end waits until the stream ends.
    defer { continuation.finish() }
    let sequence = FirstRequestSequence(base: stream)
    try await analyzer.start(inputSequence: sequence)
    try await completing { await sequence.requested.wait() }

    try await completing { try await analyzer.finish(after: time(16_000)) }
    let stopped = await finishing(within: .seconds(10)) { await terminated.wait() }
    #expect(stopped != nil)
    await eventually { await !analyzer.isInputReserved }
    #expect(await analyzer.state == .finished)
}

/// A caller can wait for the end of a file that the analyzer finishes by itself.
@Test(.timeLimit(.minutes(1)))
func finishingAFileThatFinishesByItselfKeepsItsResults() async throws {
    let (url, file) = try audioFile()
    defer { try? FileManager.default.removeItem(at: url) }
    let gate = Gate()
    let executor = FakeExecutor(snapshots: [snapshot("Kept.")], finalizeGate: gate)
    let transcriber = SpeechTranscriber(model: FakeModel(executor: executor))
    let analyzer = SpeechAnalyzer(modules: [transcriber])
    // The first finish starts before the file ends, and holds its finalization
    // until the automatic finish has started.
    let finish = Task {
        try await analyzer.start(inputAudioFile: file, finishAfterFile: true)
        try await analyzer.finalizeAndFinishThroughEndOfInput()
    }
    try await completing { await executor.finalizeEntered.wait() }
    try await Task.sleep(for: .milliseconds(50))
    await gate.open()
    try await completing { try await finish.value }
    #expect(await analyzer.state == .finished)
    #expect(texts(try await completing { try await collect(transcriber) }) == ["Kept."])
}

/// A module can report a volatile range while the analyzer cancels it.
/// The session has ended, so the analyzer does not show that range.
@Test(.timeLimit(.minutes(1))) func aRangeReportedDuringCancellationIsNotShown() async throws {
    let gate = Gate()
    // The analysis runs, and can report, until the cancellation ends.
    let executor = FakeExecutor(analyzeGate: Gate(), cancelGate: gate)
    let analyzer = SpeechAnalyzer(modules: [SpeechTranscriber(model: FakeModel(executor: executor))])
    let range = CMTimeRange(start: .zero, duration: seconds(1))
    try await analyzer.prepareToAnalyze(in: nil)
    try await completing { await executor.analyzeEntered.wait() }
    await executor.reportVolatile(range)
    await eventually { await analyzer.volatileRange == range }
    let cancellation = Task { await analyzer.cancelAndFinishNow() }
    try await completing { await executor.cancelEntered.wait() }
    #expect(await analyzer.volatileRange == nil)
    await executor.reportVolatile(CMTimeRange(start: .zero, duration: seconds(2)))
    // Give the range time to reach the analyzer.
    try await Task.sleep(for: .milliseconds(50))
    #expect(await analyzer.volatileRange == nil)
    await gate.open()
    try await completing { await cancellation.value }
    #expect(await analyzer.volatileRange == nil)
}

/// The ways in which a caller can finish a session.
enum CallersFinish: CaseIterable, Sendable {
    case throughEndOfInput, finalizeAndFinish, finish

    func callAsFunction(_ analyzer: SpeechAnalyzer, _ time: CMTime) async throws {
        switch self {
        case .throughEndOfInput: try await analyzer.finalizeAndFinishThroughEndOfInput()
        case .finalizeAndFinish: try await analyzer.finalizeAndFinish(through: time)
        case .finish: try await analyzer.finish(after: time)
        }
    }
}

/// A caller's finish that starts during the automatic finish waits for it.
@Test(.timeLimit(.minutes(1)), arguments: CallersFinish.allCases, [1.0, 2.0])
func aFinishDuringTheAutomaticFinishWaitsForIt(call: CallersFinish, time: Double) async throws {
    let (url, file) = try audioFile()
    defer { try? FileManager.default.removeItem(at: url) }
    nonisolated(unsafe) let audio = file
    let gate = Gate()
    let executor = FakeExecutor(snapshots: [snapshot("Kept.")], finalizeGate: gate)
    let transcriber = SpeechTranscriber(model: FakeModel(executor: executor))
    let analyzer = SpeechAnalyzer(modules: [transcriber])
    try await analyzer.start(inputAudioFile: audio, finishAfterFile: true)
    // Only the automatic finish finalizes.
    try await completing { await executor.finalizeEntered.wait() }
    let finish = Task { try await call(analyzer, seconds(time)) }
    try await Task.sleep(for: .milliseconds(20))
    #expect(await analyzer.state != .finished)
    await gate.open()
    try await completing { try await finish.value }
    #expect(await analyzer.state == .finished)
    #expect(texts(try await completing { try await collect(transcriber) }) == ["Kept."])
    // A finish after the end has no effect.
    try await completing { try await call(analyzer, seconds(time)) }
}

/// A caller's finish that waits for the automatic finish throws that finish's error.
@Test(.timeLimit(.minutes(1)), arguments: CallersFinish.allCases)
func aFinishThatWaitsForTheAutomaticFinishThrowsItsError(call: CallersFinish) async throws {
    let (url, file) = try audioFile()
    defer { try? FileManager.default.removeItem(at: url) }
    nonisolated(unsafe) let audio = file
    let gate = Gate()
    let executor = FakeExecutor(finalizeGate: gate, finalizationError: .backend)
    let analyzer = SpeechAnalyzer(modules: [SpeechTranscriber(model: FakeModel(executor: executor))])
    try await analyzer.start(inputAudioFile: audio, finishAfterFile: true)
    try await completing { await executor.finalizeEntered.wait() }
    let finish = Task { try await call(analyzer, seconds(1)) }
    try await Task.sleep(for: .milliseconds(20))
    await gate.open()
    await #expect(throws: TestFailure.backend) { try await completing { try await finish.value } }
    #expect(await analyzer.state == .failed)
}

/// No audio follows the file, so a finish that waits for a later time ends with the file,
/// and the results of the whole file become final.
@Test(.timeLimit(.minutes(1)), arguments: [CallersFinish.finalizeAndFinish, .finish])
func aFinishAfterTheEndOfTheFileEndsWithTheFile(call: CallersFinish) async throws {
    let (url, file) = try audioFile()
    defer { try? FileManager.default.removeItem(at: url) }
    nonisolated(unsafe) let audio = file
    // The module does not read the file until the finish waits for the time.
    let gate = Gate()
    let executor = FakeExecutor(deferred: [snapshot("Kept.")], analyzeGate: gate)
    let transcriber = SpeechTranscriber(model: FakeModel(executor: executor))
    let analyzer = SpeechAnalyzer(modules: [transcriber])
    try await analyzer.prepareToAnalyze(in: nil)
    let branch = try #require(await analyzer.inputs.first).branch
    try await analyzer.start(inputAudioFile: audio, finishAfterFile: true)
    // One millisecond is less than the difference between two measures of a duration.
    let finish = Task { try await call(analyzer, seconds(1.001)) }
    // The input operation and the call wait for the module.
    await eventually { branch.waiterCount == 2 }
    await gate.open()
    try await completing { try await finish.value }
    #expect(await analyzer.state == .finished)
    #expect(texts(try await completing { try await collect(transcriber) }) == ["Kept."])
}

/// A finalization for a time after the end of the file cannot complete.
/// It ends with the file, and a finish that waits for that time does not wait behind it.
@Test(.timeLimit(.minutes(1)), arguments: [false, true])
func aFinalizationAfterTheEndOfTheFileDoesNotHoldTheFinish(finalizationFinishes: Bool) async throws {
    let (url, file) = try audioFile()
    defer { try? FileManager.default.removeItem(at: url) }
    nonisolated(unsafe) let audio = file
    let gate = Gate()
    let executor = FakeExecutor(deferred: [snapshot("Kept.")], analyzeGate: gate)
    let transcriber = SpeechTranscriber(model: FakeModel(executor: executor))
    let analyzer = SpeechAnalyzer(modules: [transcriber])
    try await analyzer.prepareToAnalyze(in: nil)
    let branch = try #require(await analyzer.inputs.first).branch
    try await analyzer.start(inputAudioFile: audio, finishAfterFile: true)
    let finalization = Task {
        if finalizationFinishes {
            try await analyzer.finalizeAndFinish(through: seconds(5))
        } else {
            try await analyzer.finalize(through: seconds(5))
        }
    }
    // The input operation, the finalization, and then the finish wait for the module.
    await eventually { branch.waiterCount == 2 }
    let finish = Task { try await analyzer.finish(after: seconds(5)) }
    await eventually { branch.waiterCount == 3 }
    await gate.open()
    try await completing { try await finish.value }
    #expect(await analyzer.state == .finished)
    #expect(texts(try await completing { try await collect(transcriber) }) == ["Kept."])
    await #expect(throws: CancellationError.self) {
        try await completing { try await finalization.value }
    }
}

/// During a finish, a module that has finalized its results and closed them
/// also completes a finalization that starts later.
@Test(.timeLimit(.minutes(1)), arguments: [false, true])
func aClosedModuleCompletesAFinalizationThroughItsLastTime(diarization: Bool) async throws {
    let (url, file) = try audioFile()
    defer { try? FileManager.default.removeItem(at: url) }
    nonisolated(unsafe) let audio = file
    let gate = Gate()
    let slowExecutor = FakeExecutor(finalizeGate: gate)
    let slow = SpeechTranscriber(model: FakeModel(executor: slowExecutor))
    let fast: any SpeechModule =
        diarization
        ? SpeakerDiarizer(model: FakeDiarizationModel(executor: FakeDiarizationExecutor()))
        : SpeechTranscriber(model: FakeModel(executor: FakeExecutor()))
    let analyzer = SpeechAnalyzer(modules: [slow, fast])
    try await analyzer.start(inputAudioFile: audio, finishAfterFile: true)
    try await completing { await slowExecutor.finalizeEntered.wait() }
    let engines = await analyzer.engines
    await eventually {
        if let engine = engines[1] as? ExecutorEngine { return await engine.closed }
        if let engine = engines[1] as? DiarizationEngine { return await engine.closed }
        return false
    }
    let finalization = Task { try await analyzer.finalize(through: seconds(0.5)) }
    let queue = try #require(engines[0] as? ExecutorEngine)
    await eventually { await queue.queue.count == 2 }
    await gate.open()
    try await completing { try await finalization.value }
    await eventually { await analyzer.state == .finished }
}

/// An input sequence whose iterator does not react to the cancellation of its task.
private struct StubbornInput: AsyncSequence, Sendable {
    typealias Element = AnalyzerInput
    let release: Gate
    let entered = Gate()

    struct AsyncIterator: AsyncIteratorProtocol {
        let input: StubbornInput
        var sent = false
        mutating func next() async throws -> AnalyzerInput? {
            if !sent {
                sent = true
                return AnySpeechRecognizerTests.input(frames: 16_000)
            }
            await input.entered.open()
            await input.release.wait()
            return nil
        }
    }

    func makeAsyncIterator() -> AsyncIterator { AsyncIterator(input: self) }
}

/// Cancelling a finish that waits for the end of open input cancels the session and its input,
/// and the call returns although the input sequence does not react.
@Test(.timeLimit(.minutes(1)), arguments: [false, true])
func cancellingAFinishThatWaitsForOpenInputCancelsTheSession(inputReacts: Bool) async throws {
    let transcriber = SpeechTranscriber(model: FakeModel(executor: FakeExecutor()))
    let analyzer = SpeechAnalyzer(modules: [transcriber])
    let release = Gate()
    let terminated = Gate()
    let (stream, continuation) = liveInput()
    continuation.onTermination = { _ in Task { await terminated.open() } }
    if inputReacts {
        try await analyzer.start(inputSequence: stream)
        continuation.yield(input(frames: 16_000))
    } else {
        try await analyzer.start(inputSequence: StubbornInput(release: release))
    }
    await eventually { await analyzer.inputs.first?.branch.processed == 1 }
    let finish = Task { try await analyzer.finalizeAndFinishThroughEndOfInput() }
    try await Task.sleep(for: .milliseconds(50))
    #expect(await analyzer.state == .analyzing)
    finish.cancel()
    await #expect(throws: CancellationError.self) {
        try await completing(within: .seconds(5)) { try await finish.value }
    }
    #expect(await analyzer.state == .cancelled)
    if inputReacts { try await completing(within: .seconds(5)) { await terminated.wait() } }
    await release.open()
    continuation.finish()
    await #expect(throws: CancellationError.self) {
        try await completing { try await collect(transcriber) }
    }
    await analyzer.cancelAndFinishNow()
}

/// A finish that waits for the preparation of the modules also ends with an empty file.
@Test(.timeLimit(.minutes(1)), arguments: CallersFinish.allCases)
func aFinishOfAnEmptyFileEndsDuringPreparation(call: CallersFinish) async throws {
    let (url, file) = try audioFile(frames: 0)
    defer { try? FileManager.default.removeItem(at: url) }
    nonisolated(unsafe) let audio = file
    let gate = Gate()
    let executor = FakeExecutor(prepareGate: gate)
    let analyzer = SpeechAnalyzer(modules: [SpeechTranscriber(model: FakeModel(executor: executor))])
    let preparation = Task { try await analyzer.prepareToAnalyze(in: nil) }
    try await completing { await executor.prepareEntered.wait() }
    try await analyzer.start(inputAudioFile: audio, finishAfterFile: true)
    let finish = Task { try await call(analyzer, seconds(1)) }
    try await Task.sleep(for: .milliseconds(20))
    await gate.open()
    try await completing { try await finish.value }
    #expect(await analyzer.state == .finished)
    _ = try? await completing { try await preparation.value }
}

/// A context that is set while the modules prepare reaches them when they are prepared.
@Test(.timeLimit(.minutes(1))) func contextSetDuringPreparationReachesTheExecutor() async throws {
    let gate = Gate()
    let executor = FakeExecutor(prepareGate: gate)
    let analyzer = SpeechAnalyzer(
        modules: [SpeechTranscriber(model: FakeModel(executor: executor))]
    )
    let preparation = Task { try await analyzer.prepareToAnalyze(in: nil) }
    try await completing { await executor.prepareEntered.wait() }
    let context = AnalysisContext()
    context.contextualStrings[.general] = ["Zinsser"]
    try await analyzer.setContext(context)
    await gate.open()
    try await completing { try await preparation.value }
    #expect(await executor.contexts.last?.contextualStrings[.general] == ["Zinsser"])
    await analyzer.cancelAndFinishNow()
}

/// Ways that a module with a volatile range can end.
enum VolatileEnd: CaseIterable, Sendable { case finish, cancel, removal }

/// No range stays volatile after the module that reported it has ended.
@Test(.timeLimit(.minutes(1)), arguments: VolatileEnd.allCases)
func theVolatileRangeEndsWithItsModule(end: VolatileEnd) async throws {
    let executor = FakeExecutor()
    let removed = SpeechTranscriber(model: FakeModel(executor: executor))
    let kept = SpeechTranscriber(model: FakeModel(executor: FakeExecutor()))
    let analyzer = SpeechAnalyzer(modules: [removed, kept])
    let (stream, continuation) = liveInput()
    try await analyzer.start(inputSequence: stream)
    continuation.yield(input(frames: 16_000))
    await eventually { await executor.pulled.count == 1 }
    await executor.reportVolatile(CMTimeRange(start: .zero, end: time(16_000)))
    await eventually { await analyzer.volatileRange != nil }
    switch end {
    case .finish: try await completing { try await analyzer.finish(after: time(16_000)) }
    case .cancel: await analyzer.cancelAndFinishNow()
    case .removal: try await completing { try await analyzer.setModules([kept]) }
    }
    #expect(await analyzer.volatileRange == nil)
    await analyzer.cancelAndFinishNow()
}

/// A finalization that is cancelled before the first buffer ends at once,
/// and the session goes on.
@Test(.timeLimit(.minutes(1))) func aFinalizationCancelledBeforeTheFirstBufferEnds() async throws {
    let executor = FakeExecutor()
    let analyzer = SpeechAnalyzer(modules: [SpeechTranscriber(model: FakeModel(executor: executor))])
    let finalization = Task { try await analyzer.finalize(through: seconds(1)) }
    let other = Task { try await analyzer.finalize(through: seconds(1)) }
    await eventually { await analyzer.preparationWaiterCount == 2 }
    finalization.cancel()
    await #expect(throws: CancellationError.self) {
        try await completing { try await finalization.value }
    }
    #expect(await analyzer.preparationWaiterCount == 1)
    let (stream, continuation) = liveInput()
    try await analyzer.start(inputSequence: stream)
    continuation.yield(input(frames: 16_000))
    continuation.finish()
    try await completing { try await other.value }
    try await completing { try await analyzer.finalizeAndFinishThroughEndOfInput() }
    #expect(await analyzer.state == .finished)
}

/// A finalization that is cancelled while the modules prepare ends at once,
/// without cancelling the preparation or the session.
@Test(.timeLimit(.minutes(1))) func aFinalizationCancelledDuringPreparationLeavesTheSession()
    async throws
{
    let gate = Gate()
    let executor = FakeExecutor(prepareGate: gate)
    let analyzer = SpeechAnalyzer(modules: [SpeechTranscriber(model: FakeModel(executor: executor))])
    let (stream, continuation) = liveInput()
    try await analyzer.start(inputSequence: stream)
    continuation.yield(input(frames: 16_000))
    try await completing { await executor.prepareEntered.wait() }
    let finalization = Task { try await analyzer.finalize(through: seconds(1)) }
    // Let the call reach its wait. A cancellation before that has the same result.
    try await Task.sleep(for: .milliseconds(20))
    finalization.cancel()
    await #expect(throws: CancellationError.self) {
        try await completing { try await finalization.value }
    }
    #expect(await analyzer.state == .preparing)
    await gate.open()
    continuation.finish()
    try await completing { try await analyzer.finalizeAndFinishThroughEndOfInput() }
    #expect(await analyzer.state == .finished)
    #expect(await executor.pulledFrames == 16_000)
}
