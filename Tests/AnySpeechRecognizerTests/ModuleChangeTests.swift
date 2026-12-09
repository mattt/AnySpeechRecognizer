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
