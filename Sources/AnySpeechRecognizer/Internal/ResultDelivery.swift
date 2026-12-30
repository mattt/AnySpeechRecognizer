import CoreMedia

/// A sink that receives an executor's results and volatile ranges.
protocol ResultSink: Sendable {
    associatedtype Element: SpeechModuleResult, Sendable

    func emit(_ result: Element) async throws
    func setVolatileRange(_ range: CMTimeRange?)
}

extension SpeechRecognitionResultSink: ResultSink {}
extension SpeakerDiarizationResultSink: ResultSink {}

/// Publishes the results and the volatile ranges of one executor, in the order that it enqueues them.
///
/// Emitting a result suspends the executor, so a finalization can run while analysis waits to emit,
/// or the reverse. The executor therefore enqueues a result in the same step that takes the result
/// from its state, before it suspends, and then calls ``deliver(isolation:)``.
/// A final result stays pending until the sink accepts it, so a finalization also delivers a result
/// that another call is publishing, and one that the sink refused earlier.
/// Newer results replace a volatile result, so one that the sink refuses is dropped, with its range.
///
/// The executor's actor owns the delivery, and every method runs in the isolation of that actor.
/// Nothing suspends between the check for a cancellation and the call of the sink,
/// so no call of the sink starts after ``cancel()`` returns; one that started before can still run.
final class ResultDelivery<Sink: ResultSink> {
    /// A result, a new volatile range, or a result and the volatile range from then on.
    private struct Publication {
        var result: Sink.Element?
        /// The new range, which can be `nil`, or `nil` if the range stays the same.
        var volatileRange: CMTimeRange??
    }

    private var sink: Sink?
    /// What the sink has not accepted yet, in order.
    private var pending: [Publication] = []
    /// The number of publications that have left ``pending``.
    private var published = 0
    /// The attempt to publish the first element of ``pending``.
    private var attempt: Task<Void, any Error>?
    private var cancelled = false
    /// The number of calls that wait for the attempt of another call, for tests.
    private(set) var waiterCount = 0

    /// Sets the sink, unless the delivery is cancelled.
    func start(_ sink: Sink) {
        if !cancelled { self.sink = sink }
    }

    /// Adds a result, which does not change the volatile range.
    func enqueue(_ result: Sink.Element) { enqueue(Publication(result: result)) }

    /// Adds a result and the volatile range from then on, or `nil` when no result can change.
    func enqueue(_ result: Sink.Element, volatileRange: CMTimeRange?) {
        enqueue(Publication(result: result, volatileRange: .some(volatileRange)))
    }

    /// Adds a new volatile range, or `nil` when no result can change.
    func enqueue(volatileRange: CMTimeRange?) {
        enqueue(Publication(volatileRange: .some(volatileRange)))
    }

    /// Without a sink, analysis has not started or the delivery is cancelled, so nothing is kept.
    private func enqueue(_ publication: Publication) {
        if sink != nil { pending.append(publication) }
    }

    /// Waits until the sink has accepted everything that is pending now.
    ///
    /// One attempt runs at a time. Its caller cancels it, and other callers wait for its end and then
    /// make their own attempt at what is left.
    func deliver(isolation: isolated any Actor = #isolation) async throws {
        let target = published + pending.count
        while published < target {
            guard !cancelled else { throw CancellationError() }
            if let attempt {
                waiterCount += 1
                defer { waiterCount -= 1 }
                try await CancellableWait.value(of: Task { _ = await attempt.result })
                continue
            }
            try Task.checkCancellation()
            let task = Task { try await publishFirst(isolation: isolation) }
            attempt = task
            try await withTaskCancellationHandler {
                try await task.value
            } onCancel: {
                task.cancel()
            }
        }
    }

    private func publishFirst(isolation: isolated any Actor) async throws {
        defer { attempt = nil }
        try Task.checkCancellation()
        guard let sink, let publication = pending.first else { throw CancellationError() }
        if let result = publication.result {
            do {
                try await sink.emit(result)
            } catch {
                if !cancelled, !result.isFinal { removeFirst() }
                throw error
            }
        }
        guard !cancelled else { throw CancellationError() }
        removeFirst()
        if let range = publication.volatileRange { sink.setVolatileRange(range) }
    }

    private func removeFirst() {
        pending.removeFirst()
        published += 1
    }

    /// Cancels the attempt that runs, and discards what is pending.
    func cancel() {
        cancelled = true
        attempt?.cancel()
        sink = nil
        pending = []
    }
}
