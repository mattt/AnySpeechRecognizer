import CoreMedia
import Testing

@testable import AnySpeechRecognizer

/// The rules of ``ResultDelivery``, without an executor.
@Suite(.timeLimit(.minutes(1)))
struct ResultDeliveryTests {
    /// An actor that owns a delivery, as an executor does.
    actor Publisher: DeliveringExecutor {
        let delivery = ResultDelivery<SpeechRecognitionResultSink>()

        func start(_ sink: SpeechRecognitionResultSink) { delivery.start(sink) }
        func enqueue(_ result: SpeechRecognitionResult) { delivery.enqueue(result) }
        func enqueue(_ result: SpeechRecognitionResult, volatileRange: CMTimeRange?) {
            delivery.enqueue(result, volatileRange: volatileRange)
        }
        func enqueue(volatileRange: CMTimeRange?) {
            delivery.enqueue(volatileRange: volatileRange)
        }
        func deliver() async throws { try await delivery.deliver() }
        func cancel() { delivery.cancel() }

        /// Enqueues a result and starts a delivery, without a suspension between them.
        func publish(_ result: SpeechRecognitionResult) async throws {
            delivery.enqueue(result)
            try await delivery.deliver()
        }
    }

    static let one = snapshot("one", start: 0, end: 1)
    static let two = snapshot("two", start: 1, end: 2)
    static let three = snapshot("three", start: 2, end: 3)
    /// A volatile result.
    static let draft = snapshot("draft", start: 1, end: 3, final: false)

    func publisher(_ sink: HeldSink) async -> Publisher {
        let publisher = Publisher()
        await publisher.start(sink.speech)
        return publisher
    }

    /// Starts a delivery of a result that the sink holds.
    func hold(
        _ result: SpeechRecognitionResult,
        _ publisher: Publisher,
        _ sink: HeldSink
    ) async -> Task<Void, any Error> {
        let task = Task { try await publisher.publish(result) }
        await eventually { !sink.attempts.isEmpty }
        return task
    }

    @Test func publishesResultsAndRangesInOrder() async throws {
        let sink = HeldSink()
        let publisher = await publisher(sink)
        await publisher.enqueue(Self.one)
        await publisher.enqueue(Self.draft, volatileRange: Self.draft.range)
        await publisher.enqueue(volatileRange: nil)
        await publisher.enqueue(Self.two, volatileRange: nil)
        #expect(sink.events.isEmpty)
        try await publisher.deliver()
        #expect(sink.results.map(\.text) == ["one", "draft", "two"])
        #expect(
            sink.events == [
                .result(sink.results[0]), .result(sink.results[1]),
                .volatileRange(Self.draft.range), .volatileRange(nil), .result(sink.results[2]),
                .volatileRange(nil),
            ]
        )
        try await publisher.deliver()
        #expect(sink.attempts.count == 3)
    }

    /// The sink has one result at a time. A second call waits for the first one, and then delivers
    /// its own result; the first call returns when its result is delivered.
    @Test func overlappingCallsDeliverInOrder() async throws {
        let sink = HeldSink(.hold)
        let publisher = await publisher(sink)
        let first = await hold(Self.one, publisher, sink)
        let second = Task { try await publisher.publish(Self.two) }
        await eventually { await publisher.deliveryWaiterCount == 1 }
        #expect(sink.attempts.map(\.text) == ["one"])
        await sink.gate.open()
        try await first.value
        try await second.value
        #expect(sink.results.map(\.text) == ["one", "two"])
        #expect(sink.attempts.count == 2)
        #expect(await publisher.deliveryWaiterCount == 0)
    }

    /// A call returns when its results are delivered, and does not send a result that came later.
    @Test func deliversWhatIsPendingAtTheCall() async throws {
        let sink = HeldSink(.hold)
        let publisher = await publisher(sink)
        let first = await hold(Self.one, publisher, sink)
        await publisher.enqueue(Self.two)
        await sink.gate.open()
        try await first.value
        #expect(sink.attempts.map(\.text) == ["one"])
        try await publisher.deliver()
        #expect(sink.results.map(\.text) == ["one", "two"])
    }

    /// A final result that the sink refused is the first one of the next delivery.
    /// A result that the sink accepted before it is not sent again.
    @Test func keepsARefusedFinalResult() async throws {
        let sink = HeldSink()
        sink.setAnswer { $0.text == "two" ? .refuse : .accept }
        let publisher = await publisher(sink)
        await publisher.enqueue(Self.one)
        await publisher.enqueue(Self.two, volatileRange: nil)
        await #expect(throws: CancellationError.self) { try await publisher.deliver() }
        #expect(sink.results.map(\.text) == ["one"])
        #expect(sink.volatileRanges.isEmpty)
        sink.setAnswer(.accept)
        try await publisher.publish(Self.three)
        #expect(sink.results.map(\.text) == ["one", "two", "three"])
        #expect(sink.attempts.map(\.text) == ["one", "two", "two", "three"])
        #expect(sink.volatileRanges == [nil])
    }

    /// A volatile result that the sink refused is not sent again, and its range does not apply.
    @Test func dropsARefusedVolatileResult() async throws {
        let sink = HeldSink(.refuse)
        let publisher = await publisher(sink)
        await publisher.enqueue(Self.draft, volatileRange: Self.draft.range)
        await publisher.enqueue(volatileRange: nil)
        await #expect(throws: CancellationError.self) { try await publisher.deliver() }
        #expect(sink.events.isEmpty)
        sink.setAnswer(.accept)
        try await publisher.deliver()
        #expect(sink.events == [.volatileRange(nil)])
        #expect(sink.attempts.count == 1)
    }

    /// The audio of a result is gone, and no other call may follow, so a cancelled call still sends
    /// its results and ranges. The sink decides whether it accepts them.
    @Test func aCancelledCallDeliversWhatIsPending() async throws {
        let sink = HeldSink(.hold)
        let publisher = await publisher(sink)
        await publisher.enqueue(Self.one)
        await publisher.enqueue(volatileRange: nil)
        let first = await hold(Self.two, publisher, sink)
        first.cancel()
        await sink.gate.open()
        try await first.value
        #expect(sink.results.map(\.text) == ["one", "two"])
        #expect(sink.volatileRanges == [nil])

        let second = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            try await publisher.publish(Self.three)
        }
        try await second.value
        #expect(sink.results.map(\.text) == ["one", "two", "three"])
        #expect(sink.attempts.count == 3)
    }

    /// A call that waits for another one stops when it is cancelled, and the other one goes on.
    @Test func aCancelledWaiterDoesNotCancelTheAttempt() async throws {
        let sink = HeldSink(.hold)
        let publisher = await publisher(sink)
        let first = await hold(Self.one, publisher, sink)
        let waiter = Task { try await publisher.deliver() }
        await eventually { await publisher.deliveryWaiterCount == 1 }
        waiter.cancel()
        await #expect(throws: CancellationError.self) {
            try await completing { try await waiter.value }
        }
        #expect(await publisher.deliveryWaiterCount == 0)
        await sink.gate.open()
        try await first.value
        #expect(sink.results.map(\.text) == ["one"])
        #expect(sink.attempts.count == 1)
    }

    /// A call that waits and is cancelled leaves its results to the call that publishes.
    @Test func deliversWhatACancelledWaiterLeaves() async throws {
        let sink = HeldSink(.hold)
        let publisher = await publisher(sink)
        let first = await hold(Self.one, publisher, sink)
        let waiter = Task { try await publisher.publish(Self.two) }
        await eventually { await publisher.deliveryWaiterCount == 1 }
        waiter.cancel()
        await #expect(throws: CancellationError.self) {
            try await completing { try await waiter.value }
        }
        await sink.gate.open()
        try await first.value
        #expect(sink.results.map(\.text) == ["one", "two"])
        #expect(sink.attempts.count == 2)
    }

    /// When the sink refuses the result of one call, a call that waits sends the result again.
    @Test func aWaiterDeliversWhatTheFirstCallCouldNot() async throws {
        let sink = HeldSink()
        let entered = Gate()
        let release = Gate()
        let publisher = Publisher()
        await publisher.start(
            .init(emit: { result in
                if await !entered.isOpen {
                    await entered.open()
                    await release.wait()
                    throw TestFailure.backend
                }
                try await sink.speech.emit(result)
            })
        )
        let first = Task { try await publisher.publish(Self.one) }
        await entered.wait()
        let second = Task { try await publisher.publish(Self.two) }
        await eventually { await publisher.deliveryWaiterCount == 1 }
        await release.open()
        await #expect(throws: TestFailure.backend) { try await first.value }
        try await second.value
        #expect(sink.results.map(\.text) == ["one", "two"])
    }

    /// The cancellation of the call and that of the delivery both reach the sink.
    @Test(arguments: [false, true])
    func cancelsTheSink(cancelsCall: Bool) async throws {
        let entered = Gate()
        let cancelled = Latch()
        let publisher = Publisher()
        await publisher.start(
            .init(emit: { _ in
                await entered.open()
                await withTaskCancellationHandler {
                    await cancelled.wait()
                } onCancel: {
                    cancelled.open()
                }
                throw CancellationError()
            })
        )
        let call = Task { try await publisher.publish(Self.one) }
        await entered.wait()
        if cancelsCall { call.cancel() } else { await publisher.cancel() }
        await #expect(throws: CancellationError.self) { try await completing { try await call.value } }
    }

    /// Cancellation ends every call. The result that the sink holds is the last one,
    /// and its range does not apply.
    @Test func sendsNothingAfterCancellation() async throws {
        let sink = HeldSink(.hold)
        let publisher = await publisher(sink)
        await publisher.enqueue(Self.draft, volatileRange: Self.draft.range)
        let first = Task { try await publisher.deliver() }
        await eventually { !sink.attempts.isEmpty }
        let second = Task { try await publisher.publish(Self.two) }
        await eventually { await publisher.deliveryWaiterCount == 1 }
        await publisher.cancel()
        await sink.gate.open()
        await #expect(throws: CancellationError.self) { try await first.value }
        await #expect(throws: CancellationError.self) { try await second.value }
        // A sink and results that come later do not count.
        await publisher.start(sink.speech)
        await publisher.enqueue(volatileRange: nil)
        try await publisher.publish(Self.three)
        #expect(sink.attempts.map(\.text) == ["draft"])
        #expect(sink.volatileRanges.isEmpty)
    }
}
