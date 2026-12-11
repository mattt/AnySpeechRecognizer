import AVFoundation
import CoreMedia
import Foundation
import Testing

@testable import AnySpeechRecognizer

/// Releasing the last reference to an analyzer that reads input by itself.
///
/// The tests hold the analyzer only in a nested function, and bound each wait on its results.
@Suite(.timeLimit(.minutes(1))) struct InputReleaseTests {
    enum Entry: CaseIterable { case method, initializer }

    private func analyzer(
        reading stream: AsyncStream<AnalyzerInput>,
        into module: SpeechTranscriber,
        with entry: Entry
    ) async throws -> SpeechAnalyzer {
        if entry == .initializer {
            return SpeechAnalyzer(inputSequence: stream, modules: [module])
        }
        let analyzer = SpeechAnalyzer(modules: [module])
        try await analyzer.start(inputSequence: stream)
        return analyzer
    }

    /// A release ends input from a source that is waiting for its next buffer.
    /// A result that the module published before it is still delivered.
    @Test(arguments: Entry.allCases)
    func aReleaseEndsInputFromASuspendedSource(entry: Entry) async throws {
        let executor = FakeExecutor(snapshots: [snapshot()])
        let module = SpeechTranscriber(model: FakeModel(executor: executor))
        let (stream, continuation) = liveInput()
        defer { continuation.finish() }
        func analyzeAndRelease() async throws {
            let analyzer = try await analyzer(reading: stream, into: module, with: entry)
            continuation.yield(input(frames: 16_000))
            // The module has published its result when it asks for more input.
            await eventually { await analyzer.inputs.first?.branch.processed == 1 }
        }
        try await analyzeAndRelease()
        #expect(texts(try await completing { try await collect(module) }) == ["Hello."])
        await eventually { await executor.cancelCount == 1 }
    }

    /// A release ends input from a file that no finish follows,
    /// also while a module is not reading.
    @Test func aReleaseEndsInputFromAFile() async throws {
        let gate = Gate()
        let executor = FakeExecutor(analyzeGate: gate)
        let module = SpeechTranscriber(model: FakeModel(executor: executor))
        let (_, file) = try audioFile(frames: 160_000)
        func analyzeAndRelease() async throws {
            let analyzer = SpeechAnalyzer(modules: [module])
            try await analyzer.start(inputAudioFile: file)
            // The module's queue is full, and the next buffer waits for capacity.
            await eventually { await analyzer.inputs.first?.branch.producerCount == 1 }
        }
        try await analyzeAndRelease()
        #expect(try await completing { try await collect(module) }.isEmpty)
        await gate.open()
    }

    /// An analyzer that finishes after its file does so when the caller keeps no reference.
    @Test(arguments: Entry.allCases)
    func aFileIsFinishedWithoutAReference(entry: Entry) async throws {
        let executor = FakeExecutor(deferred: [snapshot()])
        let module = SpeechTranscriber(model: FakeModel(executor: executor))
        let (_, file) = try audioFile(frames: 160_000)
        switch entry {
        case .initializer:
            _ = try await SpeechAnalyzer(
                inputAudioFile: file,
                modules: [module],
                finishAfterFile: true
            )
        case .method:
            try await SpeechAnalyzer(modules: [module])
                .start(inputAudioFile: file, finishAfterFile: true)
        }
        #expect(texts(try await completing { try await collect(module) }) == ["Hello."])
        #expect(await executor.finalizeTimes == [seconds(10)])
        #expect(await executor.pulledFrames == 160_000)
    }
}
