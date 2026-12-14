import AVFoundation
import CoreMedia
import Foundation
import Synchronization
import Testing

@testable import AnySpeechRecognizer

// An input operation checks the declared capabilities of the provider modules
// that are not prepared before it reads input.
// Availability and the executor's own checks stay in preparation, at the first buffer.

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
