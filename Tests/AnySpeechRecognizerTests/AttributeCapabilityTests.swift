import AVFoundation
import CoreMedia
import Foundation
import Testing

@testable import AnySpeechRecognizer

/// A transcriber and a dictation transcriber that request word times from one model.
private func wordTimeModules(
    _ capabilities: SpeechRecognitionCapabilities
) -> [(FakeExecutor, any SpeechModule)] {
    let transcription = FakeExecutor(snapshots: [snapshot()])
    var transcriptionModel = FakeModel(executor: transcription)
    transcriptionModel.capabilities = capabilities
    let dictation = FakeExecutor(snapshots: [snapshot()])
    var dictationModel = FakeModel(executor: dictation)
    dictationModel.capabilities = capabilities
    return [
        (
            transcription,
            SpeechTranscriber(model: transcriptionModel, attributeOptions: [.audioTimeRange])
        ),
        (
            dictation,
            DictationTranscriber(model: dictationModel, attributeOptions: [.audioTimeRange])
        ),
    ]
}

@Test func defaultCapabilitiesRejectWordTimesBeforePreparation() async throws {
    let capabilities = SpeechRecognitionCapabilities(transcription: .init(), dictation: .init())
    for (executor, module) in wordTimeModules(capabilities) {
        let (url, file) = try audioFile()
        defer { try? FileManager.default.removeItem(at: url) }
        let analyzer = SpeechAnalyzer(modules: [module])
        let error = await #expect(throws: SpeechRecognitionError.self) {
            try await analyzer.analyzeSequence(from: file)
        }
        #expect(error?.kind == .unsupportedConfiguration)
        #expect(await executor.prepareCount == 0)
        #expect(await executor.pulledFrames == 0)
    }
}

@Test func statedWordTimesAreAccepted() async throws {
    let stated = SpeechRecognitionCapabilities(
        transcription: .init(attributeOptions: [.audioTimeRange]),
        dictation: .init(attributeOptions: [.audioTimeRange])
    )
    let defaults = SpeechRecognitionCapabilities(transcription: .init(), dictation: .init())
    let requests: [SpeechRecognitionRequest] = [
        .transcription(.init(attributeOptions: [.audioTimeRange])),
        .dictation(.init(attributeOptions: [.audioTimeRange])),
    ]
    for request in requests {
        // Only the stated option accepts the request.
        #expect(throws: SpeechRecognitionError.self) { try request.validate(for: defaults) }
        try request.validate(for: stated)
    }

    for (executor, module) in wordTimeModules(stated) {
        let (url, file) = try audioFile()
        defer { try? FileManager.default.removeItem(at: url) }
        let analyzer = SpeechAnalyzer(modules: [module])
        let end = try #require(try await analyzer.analyzeSequence(from: file))
        try await analyzer.finalizeAndFinish(through: end)
        #expect(await executor.prepareCount == 1)
        #expect(await executor.pulledFrames == 16_000)
    }
}
