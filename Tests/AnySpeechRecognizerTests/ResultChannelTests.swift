import Foundation
import Testing

@testable import AnySpeechRecognizer

private typealias Channel = ResultChannel<SpeechTranscriber.Result>

@Test func secondIteratorFailsAndFirstDrains() async throws {
    let transcriber = SpeechTranscriber(model: FakeModel(executor: FakeExecutor()))
    var first = transcriber.results.makeAsyncIterator()
    var second = transcriber.results.makeAsyncIterator()
    let result = SpeechTranscriber.Result(snapshot())
    try transcriber.channel.publish(result)
    transcriber.channel.finish()
    await #expect(throws: SpeechRecognitionError.self) { try await second.next() }
    #expect(try await first.next() == result)
    #expect(try await first.next() == nil)
}

@Test func cancellationClosesAnAwaitingIterator() async throws {
    let channel = Channel()
    let next = Task { try await channel.next() }
    next.cancel()
    await #expect(throws: CancellationError.self) { try await next.value }
    channel.finish()
    #expect(try await channel.next() == nil)
}

@Test func oversizedResultIsRejected() throws {
    let channel = Channel()
    let result = snapshot(String(repeating: "a", count: Channel.maximumTextBytes + 1))
    #expect(throws: SpeechRecognitionError.self) {
        try channel.publish(SpeechTranscriber.Result(result))
    }
}

/// Cancelling a waiting consumer while another thread finishes the channel must not deadlock.
///
/// Cancellation holds the waiting task's status record lock while it runs the handler,
/// and resuming a continuation takes that lock.
@Test(.timeLimit(.minutes(1))) func finishRacingCancellationOfAWaitingConsumerDoesNotDeadlock()
    async
{
    await expectNoDeadlock {
        let channel = Channel()
        let waiting = Task { try await channel.next() }
        while !channel.hasWaiter { await Task.yield() }
        await race({ waiting.cancel() }, { channel.finish(throwing: TestFailure.backend) })
        _ = await waiting.result
    }
}

@Test(.timeLimit(.minutes(1))) func publishRacingCancellationOfAWaitingConsumerDoesNotDeadlock()
    async
{
    let result = SpeechTranscriber.Result(snapshot())
    await expectNoDeadlock {
        let channel = Channel()
        let waiting = Task { try await channel.next() }
        while !channel.hasWaiter { await Task.yield() }
        await race({ waiting.cancel() }, { try? channel.publish(result) })
        _ = await waiting.result
    }
}

/// A consumer reads the results that a module published before the session failed,
/// and then receives the error, as with Speech's result streams.
@Test func unreadResultsAreDeliveredBeforeAnError() async throws {
    let channel = Channel()
    let volatile = SpeechTranscriber.Result(snapshot("Hel", final: false))
    let final = SpeechTranscriber.Result(snapshot("Hello.", start: 16_000, end: 32_000))
    try channel.publish(volatile)
    try channel.publish(final)
    channel.finish(throwing: TestFailure.backend)
    #expect(try await channel.next() == volatile)
    #expect(try await channel.next() == final)
    await #expect(throws: TestFailure.backend) { try await channel.next() }
    #expect(throws: TestFailure.backend) { try channel.publish(final) }
}

/// A result iterator delivers a buffered result, throws the session's error once,
/// and then returns `nil`, as `AsyncIteratorProtocol` requires after an error.
@Test func resultIteratorReturnsNilAfterItThrows() async throws {
    let transcriber = SpeechTranscriber(model: FakeModel(executor: FakeExecutor()))
    let result = SpeechTranscriber.Result(snapshot())
    try transcriber.channel.publish(result)
    transcriber.channel.finish(throwing: TestFailure.backend)
    var iterator = transcriber.results.makeAsyncIterator()
    #expect(try await iterator.next() == result)
    await #expect(throws: TestFailure.backend) { try await iterator.next() }
    #expect(try await iterator.next() == nil)
    #expect(try await iterator.next() == nil)

    // An iterator that is not permitted throws once as well.
    var second = transcriber.results.makeAsyncIterator()
    await #expect(throws: SpeechRecognitionError.self) { try await second.next() }
    #expect(try await second.next() == nil)
}

/// Cancellation discards unread results, with or without an explicit request to discard them.
@Test(arguments: [true, false]) func cancellationDiscardsUnreadResults(discardBuffered: Bool)
    async throws
{
    let channel = Channel()
    try channel.publish(SpeechTranscriber.Result(snapshot()))
    if discardBuffered {
        channel.finish(discardBuffered: true)
        #expect(try await channel.next() == nil)
    } else {
        channel.finish(throwing: CancellationError())
        await #expect(throws: CancellationError.self) { try await channel.next() }
    }
}

@Test func unreadResultsOfAFailedSessionAreDeliveredBeforeItsError() async throws {
    let (url, file) = try audioFile()
    defer { try? FileManager.default.removeItem(at: url) }
    let executor = FakeExecutor(snapshots: [snapshot()], finalizationError: .backend)
    let transcriber = SpeechTranscriber(model: FakeModel(executor: executor))
    let analyzer = SpeechAnalyzer(modules: [transcriber])
    _ = try await analyzer.analyzeSequence(from: file)
    await #expect(throws: SpeechRecognitionError.self) {
        try await analyzer.finalizeAndFinishThroughEndOfInput()
    }
    #expect(await analyzer.state == .failed)
    var iterator = transcriber.results.makeAsyncIterator()
    #expect(try await iterator.next().map { String($0.text.characters) } == "Hello.")
    let error = await #expect(throws: SpeechRecognitionError.self) { try await iterator.next() }
    #expect(error?.underlyingError as? TestFailure == .backend)
    #expect(try await iterator.next() == nil)
}
