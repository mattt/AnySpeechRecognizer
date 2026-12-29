import AVFoundation
import CoreMedia
import Foundation
import Synchronization
import Testing

@testable import AnySpeechRecognizer

// An input operation checks the declared capabilities of the provider modules
// that are not prepared before it reads input.
// Availability and the executor's own checks stay in preparation, at the first buffer.
// An input operation that reads no audio starts no preparation,
// so it checks availability when it ends.

/// A transcriber that asks for word times from a model that does not declare them.
private func unsupportedTranscriber() -> (FakeExecutor, SpeechTranscriber) {
    let executor = FakeExecutor(snapshots: [snapshot()])
    var model = FakeModel(executor: executor)
    model.capabilities = SpeechRecognitionCapabilities(transcription: .init(), liveInput: true)
    return (executor, SpeechTranscriber(model: model, attributeOptions: [.audioTimeRange]))
}

/// A diarizer that asks for volatile results from a model that does not declare them.
private func unsupportedDiarizer() -> (FakeDiarizationExecutor, SpeakerDiarizer) {
    let executor = FakeDiarizationExecutor()
    var model = FakeDiarizationModel(executor: executor)
    model.capabilities = SpeakerDiarizationCapabilities(maximumSpeakerCount: 4, liveInput: true)
    return (executor, SpeakerDiarizer(model: model, reportingOptions: [.volatileResults]))
}

/// A model that supports the request but reports that it is unavailable.
private struct UnavailableModel: SpeechRecognitionModel {
    let modelID = "test/unavailable"
    let capabilities = SpeechRecognitionCapabilities(
        transcription: .init(attributeOptions: [.audioTimeRange]),
        liveInput: true
    )
    let executor: FakeExecutor
    func makeExecutor() -> any SpeechRecognitionExecutor { executor }
    func availability(for request: SpeechRecognitionRequest) async
        -> SpeechRecognitionAvailability
    {
        .unavailable(.unsupportedHardware)
    }
}

/// A live input sequence that records whether the analyzer asked it for an element.
private struct RecordingSequence: AsyncSequence, Sendable {
    typealias Element = AnalyzerInput
    let requested = Requested()

    final class Requested: Sendable {
        private let value = Mutex(false)
        var isSet: Bool { value.withLock { $0 } }
        func set() { value.withLock { $0 = true } }
    }

    struct AsyncIterator: AsyncIteratorProtocol {
        let requested: Requested
        var sent = false
        mutating func next() async throws -> AnalyzerInput? {
            requested.set()
            if sent { return nil }
            sent = true
            return input(frames: 1_600)
        }
    }

    func makeAsyncIterator() -> AsyncIterator { AsyncIterator(requested: requested) }
}

private func expectUnsupported(
    _ operation: () async throws -> Void,
    sourceLocation: SourceLocation = #_sourceLocation
) async {
    let error = await #expect(throws: SpeechRecognitionError.self, sourceLocation: sourceLocation) {
        try await operation()
    }
    #expect(error?.kind == .unsupportedConfiguration, sourceLocation: sourceLocation)
}

// MARK: Transcription

@Test func unsupportedOptionFailsBeforeReadingFile() async throws {
    let (executor, module) = unsupportedTranscriber()
    let (url, file) = try audioFile()
    defer { try? FileManager.default.removeItem(at: url) }
    let analyzer = SpeechAnalyzer(modules: [module])
    await expectUnsupported { _ = try await analyzer.analyzeSequence(from: file) }
    #expect(file.framePosition == 0)
    #expect(await analyzer.state == .failed)
    #expect(await executor.prepareCount == 0)
    await expectUnsupported { _ = try await collect(module) }
}

@Test func unsupportedOptionFailsForEmptyFile() async throws {
    let (_, module) = unsupportedTranscriber()
    let (url, file) = try audioFile(frames: 0)
    defer { try? FileManager.default.removeItem(at: url) }
    let analyzer = SpeechAnalyzer(modules: [module])
    await expectUnsupported { _ = try await analyzer.analyzeSequence(from: file) }
    #expect(await analyzer.state == .failed)
}

@Test func unsupportedOptionFailsBeforeLiveSequenceIsRead() async throws {
    let (_, module) = unsupportedTranscriber()
    let sequence = RecordingSequence()
    let analyzer = SpeechAnalyzer(modules: [module])
    await expectUnsupported { _ = try await analyzer.analyzeSequence(sequence) }
    #expect(!sequence.requested.isSet)
}

@Test func unsupportedOptionFailsWhenAutonomousInputStarts() async throws {
    let (_, module) = unsupportedTranscriber()
    let (url, file) = try audioFile()
    defer { try? FileManager.default.removeItem(at: url) }
    let analyzer = SpeechAnalyzer(modules: [module])
    // A start that returned would leave the analyzer reading the file.
    let error = try await #require(throws: SpeechRecognitionError.self) {
        try await analyzer.start(inputAudioFile: file)
    }
    #expect(error.kind == .unsupportedConfiguration)
    #expect(file.framePosition == 0)
    await expectUnsupported { _ = try await collect(module) }
}

@Test func unsupportedOptionFailsSequenceInitializerBeforeReading() async throws {
    let (executor, module) = unsupportedTranscriber()
    let sequence = RecordingSequence()
    let analyzer = SpeechAnalyzer(inputSequence: sequence, modules: [module])
    // The initializer fails the session before it returns, so no reader runs after it.
    try #require(await analyzer.state == .failed)
    #expect(!sequence.requested.isSet)
    // The initializer leaves the input slot free and starts no reader.
    #expect(await !analyzer.isInputReserved)
    #expect(await !analyzer.hasInputTask)
    await expectUnsupported { _ = try await collect(module) }
    // The next input operation reports the session's failure without reading.
    let next = RecordingSequence()
    await expectUnsupported { _ = try await analyzer.analyzeSequence(next) }
    #expect(!next.requested.isSet)
    #expect(await executor.prepareCount == 0)
}

@Test func unsupportedOptionFailsSequenceInitializerForEmptyInput() async throws {
    let (_, module) = unsupportedTranscriber()
    let analyzer = SpeechAnalyzer(
        inputSequence: AsyncStream<AnalyzerInput> { $0.finish() },
        modules: [module]
    )
    try #require(await analyzer.state == .failed)
    await expectUnsupported { _ = try await collect(module) }
    await expectUnsupported { _ = try await analyzer.finalizeAndFinishThroughEndOfInput() }
}

@Test func unsupportedDiarizationOptionFailsSequenceInitializerBeforeReading() async throws {
    let (_, module) = unsupportedDiarizer()
    let sequence = RecordingSequence()
    let analyzer = SpeechAnalyzer(inputSequence: sequence, modules: [module])
    try #require(await analyzer.state == .failed)
    #expect(!sequence.requested.isSet)
    await expectUnsupported { _ = try await collect(module) }
}

@Test func unsupportedOptionFailsFileInitializerBeforeReading() async throws {
    let (_, module) = unsupportedTranscriber()
    let (url, file) = try audioFile()
    defer { try? FileManager.default.removeItem(at: url) }
    let error = try await #require(throws: SpeechRecognitionError.self) {
        _ = try await SpeechAnalyzer(inputAudioFile: file, modules: [module])
    }
    #expect(error.kind == .unsupportedConfiguration)
    #expect(file.framePosition == 0)
    await expectUnsupported { _ = try await collect(module) }
}

// MARK: Diarization

@Test func unsupportedDiarizationOptionFailsBeforeReadingFile() async throws {
    let (executor, module) = unsupportedDiarizer()
    let (url, file) = try audioFile()
    defer { try? FileManager.default.removeItem(at: url) }
    let analyzer = SpeechAnalyzer(modules: [module])
    await expectUnsupported { _ = try await analyzer.analyzeSequence(from: file) }
    #expect(file.framePosition == 0)
    #expect(await executor.prepareCount == 0)
}

@Test func unsupportedDiarizationOptionFailsForEmptyFile() async throws {
    let (_, module) = unsupportedDiarizer()
    let (url, file) = try audioFile(frames: 0)
    defer { try? FileManager.default.removeItem(at: url) }
    let analyzer = SpeechAnalyzer(modules: [module])
    await expectUnsupported { _ = try await analyzer.analyzeSequence(from: file) }
}

@Test func unsupportedDiarizationOptionFailsBeforeLiveSequenceIsRead() async throws {
    let (_, module) = unsupportedDiarizer()
    let sequence = RecordingSequence()
    let analyzer = SpeechAnalyzer(modules: [module])
    await expectUnsupported { _ = try await analyzer.analyzeSequence(sequence) }
    #expect(!sequence.requested.isSet)
}

// MARK: Unchanged behavior

@Test func unavailableModelStillFailsAtFirstBuffer() async throws {
    let executor = FakeExecutor()
    let module = SpeechTranscriber(
        model: UnavailableModel(executor: executor),
        attributeOptions: [.audioTimeRange]
    )
    let (url, file) = try audioFile()
    defer { try? FileManager.default.removeItem(at: url) }
    let analyzer = SpeechAnalyzer(modules: [module])
    let error = await #expect(throws: SpeechRecognitionError.self) {
        try await analyzer.analyzeSequence(from: file)
    }
    #expect(error?.kind == .unavailableProvider)
    // Availability is checked when the first buffer prepares the modules.
    #expect(file.framePosition > 0)
    #expect(await executor.prepareCount == 0)
}

@Test func supportedRequestReadsFile() async throws {
    let executor = FakeExecutor(snapshots: [snapshot()])
    let module = SpeechTranscriber(
        model: FakeModel(executor: executor),
        attributeOptions: [.audioTimeRange]
    )
    let diarization = FakeDiarizationExecutor()
    let diarizer = SpeakerDiarizer(
        model: FakeDiarizationModel(executor: diarization),
        reportingOptions: [.volatileResults]
    )
    let (url, file) = try audioFile()
    defer { try? FileManager.default.removeItem(at: url) }
    let analyzer = SpeechAnalyzer(modules: [module, diarizer])
    let end = try #require(try await analyzer.analyzeSequence(from: file))
    try await analyzer.finalizeAndFinish(through: end)
    #expect(file.framePosition == file.length)
    #expect(await executor.pulledFrames == 16_000)
    #expect(await diarization.pulledFrames == 16_000)
    #expect(texts(try await collect(module)) == ["Hello."])
}

// MARK: Availability after an input without audio

/// A model whose availability check waits for a gate, and then reports that it is unavailable.
private struct GatedUnavailableModel: SpeechRecognitionModel {
    let modelID = "test/gated-unavailable"
    let capabilities = SpeechRecognitionCapabilities(
        transcription: .init(attributeOptions: [.audioTimeRange]),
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
        return .unavailable(.unsupportedHardware)
    }
}

private func expectUnavailable(
    _ operation: () async throws -> Void,
    sourceLocation: SourceLocation = #_sourceLocation
) async {
    let error = await #expect(throws: SpeechRecognitionError.self, sourceLocation: sourceLocation) {
        try await operation()
    }
    #expect(error?.kind == .unavailableProvider, sourceLocation: sourceLocation)
}

/// An input without audio starts no preparation, so its end reports an unavailable model.
@Test(.timeLimit(.minutes(1))) func unavailableModelFailsForEmptyFile() async throws {
    let executor = FakeExecutor()
    let module = SpeechTranscriber(
        model: UnavailableModel(executor: executor),
        attributeOptions: [.audioTimeRange]
    )
    let (url, file) = try audioFile(frames: 0)
    defer { try? FileManager.default.removeItem(at: url) }
    let analyzer = SpeechAnalyzer(modules: [module])
    let error = try #require(
        await #expect(throws: SpeechRecognitionError.self) {
            _ = try await analyzer.analyzeSequence(from: file)
        }
    )
    #expect(error.kind == .unavailableProvider)
    #expect(await analyzer.state == .failed)
    // The check asks the model, and prepares no executor.
    #expect(await executor.prepareCount == 0)
    await expectUnavailable { _ = try await completing { try await collect(module) } }
    await expectUnavailable { try await analyzer.finalizeAndFinishThroughEndOfInput() }
}

/// An analyzer that finishes after its file does not finish an empty file without the error.
@Test(.timeLimit(.minutes(1))) func unavailableModelFailsAnEmptyFileThatFinishesAfterIt()
    async throws
{
    let module = SpeechTranscriber(
        model: UnavailableModel(executor: FakeExecutor()),
        attributeOptions: [.audioTimeRange]
    )
    let (url, file) = try audioFile(frames: 0)
    defer { try? FileManager.default.removeItem(at: url) }
    let analyzer = SpeechAnalyzer(modules: [module])
    try await analyzer.start(inputAudioFile: file, finishAfterFile: true)
    await expectUnavailable { _ = try await completing { try await collect(module) } }
    #expect(await analyzer.state == .failed)
}

/// A finish that follows an empty live input reports the error, as the results do.
@Test(.timeLimit(.minutes(1))) func unavailableModelFailsSequenceInitializerForEmptyInput()
    async throws
{
    let module = SpeechTranscriber(
        model: UnavailableModel(executor: FakeExecutor()),
        attributeOptions: [.audioTimeRange]
    )
    let analyzer = SpeechAnalyzer(
        inputSequence: AsyncStream<AnalyzerInput> { $0.finish() },
        modules: [module]
    )
    await expectUnavailable {
        try await completing { try await analyzer.finalizeAndFinishThroughEndOfInput() }
    }
    #expect(await analyzer.state == .failed)
    await expectUnavailable { _ = try await completing { try await collect(module) } }
}

@Test(.timeLimit(.minutes(1))) func unavailableDiarizationModelFailsForEmptyFile() async throws {
    let executor = FakeDiarizationExecutor()
    var model = FakeDiarizationModel(executor: executor)
    model.availability = .unavailable(.assetsNotInstalled)
    let module = SpeakerDiarizer(model: model)
    let (url, file) = try audioFile(frames: 0)
    defer { try? FileManager.default.removeItem(at: url) }
    let analyzer = SpeechAnalyzer(modules: [module])
    let error = try #require(
        await #expect(throws: SpeechRecognitionError.self) {
            _ = try await analyzer.analyzeSequence(from: file)
        }
    )
    #expect(error.kind == .missingAssets)
    #expect(await analyzer.state == .failed)
    #expect(await executor.prepareCount == 0)
}

/// A finish through the end of input that overlaps the check reports the model's error.
/// The result is the same when the finish starts after the input operation has failed.
@Test(.timeLimit(.minutes(1))) func aFinishDuringTheAvailabilityCheckReportsTheUnavailableModel()
    async throws
{
    let model = GatedUnavailableModel(executor: FakeExecutor())
    let module = SpeechTranscriber(model: model, attributeOptions: [.audioTimeRange])
    let (url, file) = try audioFile(frames: 0)
    defer { try? FileManager.default.removeItem(at: url) }
    let analyzer = SpeechAnalyzer(modules: [module])
    let analysis = Task { try await analyzer.analyzeSequence(from: file) }
    try await completing { await model.entered.wait() }
    let finish = Task { try await analyzer.finalizeAndFinishThroughEndOfInput() }
    await model.gate.open()
    await expectUnavailable { _ = try await completing { try await analysis.value } }
    await expectUnavailable { try await completing { try await finish.value } }
    #expect(await analyzer.state == .failed)
    await expectUnavailable { _ = try await completing { try await collect(module) } }
}

/// A module that a change removes during the check does not fail the session,
/// and the check goes on to the modules that remain.
@Test(.timeLimit(.minutes(1))) func aModuleRemovedDuringTheAvailabilityCheckDoesNotFailTheInput()
    async throws
{
    let model = GatedUnavailableModel(executor: FakeExecutor())
    let removed = SpeechTranscriber(model: model, attributeOptions: [.audioTimeRange])
    let kept = SpeechTranscriber(model: FakeModel(executor: FakeExecutor()))
    let (url, file) = try audioFile(frames: 0)
    defer { try? FileManager.default.removeItem(at: url) }
    let analyzer = SpeechAnalyzer(modules: [removed, kept])
    let analysis = Task { try await analyzer.analyzeSequence(from: file) }
    try await completing { await model.entered.wait() }
    try await completing { try await analyzer.setModules([kept]) }
    await model.gate.open()
    #expect(try await completing { try await analysis.value } == nil)
    #expect(try await completing { try await collect(removed) }.isEmpty)
    try await completing { try await analyzer.finalizeAndFinishThroughEndOfInput() }
    #expect(await analyzer.state == .finished)
    #expect(try await completing { try await collect(kept) }.isEmpty)
}

/// A cancellation during the check ends the input operation with `CancellationError`,
/// and the session does not record the model's error.
@Test(.timeLimit(.minutes(1))) func cancellationDuringTheAvailabilityCheckOfEmptyInputIsACancellation()
    async throws
{
    let executor = FakeExecutor()
    let model = GatedUnavailableModel(executor: executor)
    let module = SpeechTranscriber(model: model, attributeOptions: [.audioTimeRange])
    let (url, file) = try audioFile(frames: 0)
    defer { try? FileManager.default.removeItem(at: url) }
    let analyzer = SpeechAnalyzer(modules: [module])
    let analysis = Task { try await analyzer.analyzeSequence(from: file) }
    try await completing { await model.entered.wait() }
    analysis.cancel()
    // The input's cancellation cancels the session in another task.
    await eventually { await analyzer.state == .cancelled }
    await model.gate.open()
    await #expect(throws: CancellationError.self) {
        _ = try await completing { try await analysis.value }
    }
    #expect(await analyzer.state == .cancelled)
    #expect(await executor.prepareCount == 0)
    #expect(try await completing { try await collect(module) }.isEmpty)
}

/// A cancellation that ends live input before its first buffer does not ask the model.
@Test(.timeLimit(.minutes(1))) func aCancelledSessionDoesNotCheckAvailability() async throws {
    let model = GatedUnavailableModel(executor: FakeExecutor())
    let module = SpeechTranscriber(model: model, attributeOptions: [.audioTimeRange])
    let analyzer = SpeechAnalyzer(modules: [module])
    let (stream, _) = liveInput()
    try await analyzer.start(inputSequence: stream)
    try await completing { await analyzer.cancelAndFinishNow() }
    #expect(await !model.entered.isOpen)
    await model.gate.open()
}

/// A cancellation does not wait for a model that has not answered the check.
@Test(.timeLimit(.minutes(1))) func aCancellationDoesNotWaitForTheAvailabilityCheck() async throws {
    let model = GatedUnavailableModel(executor: FakeExecutor())
    let module = SpeechTranscriber(model: model, attributeOptions: [.audioTimeRange])
    let analyzer = SpeechAnalyzer(
        inputSequence: AsyncStream<AnalyzerInput> { $0.finish() },
        modules: [module]
    )
    try await completing { await model.entered.wait() }
    try await completing { await analyzer.cancelAndFinishNow() }
    #expect(await analyzer.state == .cancelled)
    await model.gate.open()
}
