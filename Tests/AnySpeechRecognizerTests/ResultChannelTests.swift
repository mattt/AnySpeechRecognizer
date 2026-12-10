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
