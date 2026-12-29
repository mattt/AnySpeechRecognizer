import AVFoundation
import CoreMedia
import Foundation
import Synchronization

/// One module's bounded input queue.
///
/// The producer waits for capacity, so the slowest module paces input.
/// Pulling a buffer marks its source range pulled for that module.
/// The consumer has processed the buffer when it asks for more input
/// or returns from analysis.
/// Each input operation ends with a boundary, which only segment-aware consumers observe.
///
/// The branch counts the buffers that it accepted (`sent`), that the consumer pulled,
/// and that the consumer processed. A mark is a value of `sent`:
/// the mark after a buffer is the count that includes it.
final class AudioBranch: Sendable {
    struct Item: @unchecked Sendable {
        let audio: TimedAudioBuffer
        /// The end of the source input that produced this buffer.
        /// Conversion latency can make it later than `audio.endTime`.
        var sourceEnd: CMTime
    }

    /// The result of one pull.
    enum Pull: @unchecked Sendable {
        case audio(TimedAudioBuffer)
        /// The end of one input operation.
        case boundary
        /// The end of all input.
        case end
    }

    private enum Entry {
        case item(Item)
        case boundary
    }

    private struct Consumer {
        let continuation: CheckedContinuation<Pull, any Error>
        let observesBoundaries: Bool
    }

    /// How far the consumer must be through source input for a wait to end.
    private enum Progress {
        case pulled, processed
    }

    private struct Waiter {
        let id: UUID
        let progress: Progress
        let time: CMTime
        let continuation: CheckedContinuation<Void, any Error>
    }

    /// A wait for the consumer to pass a mark.
    private struct MarkWaiter {
        let id: UUID
        let progress: Progress
        let mark: Int
        let continuation: CheckedContinuation<Void, any Error>
    }

    private struct State {
        var queue: [Entry] = []
        var queuedItems = 0
        var finished = false
        var error: (any Error)?
        var consumer: Consumer?
        var producers: [CheckedContinuation<Void, any Error>] = []
        var pulledThrough: CMTime?
        /// The end of the last buffer that the consumer pulled.
        var pulledAudioEnd: CMTime?
        var processedThrough: CMTime?
        /// Whether the consumer has a buffer and has not asked for more input.
        var isProcessing = false
        var waiters: [Waiter] = []
        /// The number of buffers that the branch accepted.
        var sent = 0
        /// The number of buffers that the consumer pulled.
        var pulled = 0
        /// The number of buffers that the consumer processed.
        var processed = 0
        var markWaiters: [MarkWaiter] = []
        /// Whether the consumer returned from analysis, after which it pulls nothing.
        var consumerReturned = false
        /// The waits that end because no input arrives after ``lastInputEnd``.
        var limitedProgress: Set<Progress> = []
        /// The end of the last input, or `nil` when no input arrives at all.
        var lastInputEnd: CMTime?

        /// Whether no input can reach a time, because the producer sends none after its limit.
        func isBeyondInput(_ progress: Progress, _ time: CMTime) -> Bool {
            limitedProgress.contains(progress) && (lastInputEnd.map { $0 < time } ?? true)
        }

        /// The end of the input that the consumer has pulled or can still pull,
        /// or `nil` when there is none.
        var availableEnd: CMTime? {
            for entry in queue.reversed() {
                if case .item(let item) = entry { return item.sourceEnd }
            }
            return pulledThrough
        }

        func reached(_ progress: Progress, _ time: CMTime) -> Bool {
            let end = progress == .pulled ? pulledThrough : processedThrough
            return end.map { $0 >= time } ?? false
        }

        func reached(_ progress: Progress, mark: Int) -> Bool {
            (progress == .pulled ? pulled : processed) >= mark
        }

        /// Whether the consumer can no longer pull through a mark.
        ///
        /// After the end of input, no buffer is sent, and a consumer that has returned
        /// pulls none of the buffers that are still queued.
        func cannotPull(through mark: Int) -> Bool {
            guard finished, pulled < mark else { return false }
            return mark > sent || queuedItems == 0 || consumerReturned
        }
    }

    /// Continuations taken out of the state while it is locked, to resume after it is unlocked.
    ///
    /// Resuming takes the waiting task's status record lock,
    /// which a cancellation holds while its handler waits for the branch's lock.
    private struct Resumptions {
        private var actions: [() -> Void] = []

        mutating func resume<T: Sendable>(
            _ continuation: CheckedContinuation<T, any Error>,
            with result: Result<T, any Error>
        ) {
            actions.append { continuation.resume(with: result) }
        }

        mutating func resume(_ continuation: CheckedContinuation<Void, any Error>) {
            actions.append { continuation.resume() }
        }

        func run() { for action in actions { action() } }
    }

    let format: AVAudioFormat
    let capacity: Int
    private let state = Mutex(State())

    /// Changes the state while it is locked, then resumes the collected continuations.
    private func withState<R: Sendable>(
        _ body: (inout State, inout Resumptions) throws -> R
    ) rethrows -> R {
        var resumptions = Resumptions()
        defer { resumptions.run() }
        return try state.withLock { state in try body(&state, &resumptions) }
    }

    init(format: AVAudioFormat, capacity: Int = 8) {
        self.format = format
        self.capacity = capacity
    }

    /// The end of the source input the consumer has pulled.
    var pulledThrough: CMTime? { state.withLock { $0.pulledThrough } }
    /// The end of the last buffer that the consumer pulled, or `nil` when it pulled none.
    /// Conversion latency can make it earlier than ``pulledThrough``.
    var pulledAudioEnd: CMTime? { state.withLock { $0.pulledAudioEnd } }
    /// The number of waits for the consumer, for tests.
    var waiterCount: Int { state.withLock { $0.waiters.count } }
    /// The number of sends that wait for capacity, for tests.
    var producerCount: Int { state.withLock { $0.producers.count } }
    /// Whether a consumer is waiting for input, for tests.
    var hasConsumer: Bool { state.withLock { $0.consumer != nil } }
    /// Whether input has ended.
    var isFinished: Bool { state.withLock { $0.finished } }
    /// The number of buffers that the branch accepted, which is the latest mark.
    var sent: Int { state.withLock { $0.sent } }
    /// The number of buffers that the consumer pulled.
    var pulled: Int { state.withLock { $0.pulled } }
    /// The number of buffers that the consumer processed.
    var processed: Int { state.withLock { $0.processed } }
    /// The number of waits for a mark, for tests.
    var markWaiterCount: Int { state.withLock { $0.markWaiters.count } }

    /// Sends a buffer, waiting while the queue is full.
    /// - Returns: The mark after the buffer.
    @discardableResult
    func send(_ item: Item) async throws -> Int {
        let capacity = capacity
        while true {
            if let mark = try accept(item, capacity: capacity) { return mark }
            try await withCheckedThrowingContinuation {
                (continuation: CheckedContinuation<Void, any Error>) in
                withState { state, resumptions in
                    if let error = state.error {
                        resumptions.resume(continuation, with: .failure(error))
                    } else if state.finished {
                        resumptions.resume(continuation, with: .failure(CancellationError()))
                    } else if state.queuedItems < capacity {
                        resumptions.resume(continuation)
                    } else {
                        state.producers.append(continuation)
                    }
                }
            }
        }
    }

    /// Sends a buffer without waiting, also when the queue is full.
    /// - Returns: The mark after the buffer.
    func sendNow(_ item: Item) throws -> Int {
        guard let mark = try accept(item, capacity: .max) else {
            preconditionFailure("A queue without a limit accepts every buffer.")
        }
        return mark
    }

    /// Gives a buffer to the waiting consumer, or to the queue if it has room.
    /// - Returns: The mark after the buffer, or `nil` when the queue is full.
    private func accept(_ item: Item, capacity: Int) throws -> Int? {
        try withState { state, resumptions in
            if let error = state.error { throw error }
            guard !state.finished else { throw CancellationError() }
            if state.queue.isEmpty, let consumer = state.consumer {
                state.consumer = nil
                state.isProcessing = true
                state.sent += 1
                state.pulled += 1
                state.pulledAudioEnd = item.audio.endTime
                Self.markPulled(item.sourceEnd, in: &state, &resumptions)
                Self.resumeMarkWaiters(in: &state, &resumptions)
                resumptions.resume(consumer.continuation, with: .success(.audio(item.audio)))
                return state.sent
            }
            guard state.queuedItems < capacity else { return nil }
            state.queue.append(.item(item))
            state.queuedItems += 1
            state.sent += 1
            return state.sent
        }
    }

    /// Marks the end of one input operation.
    func sendBoundary() {
        withState { state, resumptions in
            guard !state.finished else { return }
            if state.queue.isEmpty, let consumer = state.consumer {
                guard consumer.observesBoundaries else { return }
                state.consumer = nil
                resumptions.resume(consumer.continuation, with: .success(.boundary))
                return
            }
            if case .boundary = state.queue.last { return }
            state.queue.append(.boundary)
        }
    }

    /// Records source input that produced no output yet, such as conversion latency.
    /// The range counts as pulled with the last queued buffer, or now if none is queued.
    func advance(sourceEnd: CMTime) {
        withState { state, resumptions in
            for index in state.queue.indices.reversed() {
                guard case .item(var item) = state.queue[index] else { continue }
                item.sourceEnd = max(item.sourceEnd, sourceEnd)
                state.queue[index] = .item(item)
                return
            }
            Self.markPulled(sourceEnd, in: &state, &resumptions)
        }
    }

    /// Pulls the next buffer, skipping boundaries, or returns `nil` when input ends.
    func next() async throws -> TimedAudioBuffer? {
        switch try await pull(observingBoundaries: false) {
        case .audio(let audio): audio
        case .boundary, .end: nil
        }
    }

    /// Pulls the next buffer, boundary, or end of input.
    func pull(observingBoundaries: Bool) async throws -> Pull {
        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                withState { state, resumptions in
                    Self.markProcessed(in: &state, &resumptions)
                    if Task.isCancelled {
                        resumptions.resume(continuation, with: .failure(CancellationError()))
                        return
                    }
                    while let entry = state.queue.first {
                        state.queue.removeFirst()
                        switch entry {
                        case .boundary:
                            guard observingBoundaries else { continue }
                            resumptions.resume(continuation, with: .success(.boundary))
                        case .item(let item):
                            state.queuedItems -= 1
                            state.isProcessing = true
                            state.pulled += 1
                            state.pulledAudioEnd = item.audio.endTime
                            Self.markPulled(item.sourceEnd, in: &state, &resumptions)
                            Self.resumeMarkWaiters(in: &state, &resumptions)
                            if !state.producers.isEmpty {
                                resumptions.resume(state.producers.removeFirst())
                            }
                            resumptions.resume(continuation, with: .success(.audio(item.audio)))
                        }
                        return
                    }
                    if let error = state.error {
                        resumptions.resume(continuation, with: .failure(error))
                    } else if state.finished {
                        resumptions.resume(continuation, with: .success(.end))
                    } else if state.consumer != nil {
                        resumptions.resume(
                            continuation,
                            with: .failure(
                                SpeechRecognitionError.invalidSessionState(
                                    "Concurrent input iteration is unsupported."
                                )
                            )
                        )
                    } else {
                        state.consumer = Consumer(
                            continuation: continuation,
                            observesBoundaries: observingBoundaries
                        )
                    }
                }
            }
        } onCancel: {
            self.withState { state, resumptions in
                guard let consumer = state.consumer else { return }
                state.consumer = nil
                resumptions.resume(consumer.continuation, with: .failure(CancellationError()))
            }
        }
    }

    private static func markPulled(
        _ sourceEnd: CMTime,
        in state: inout State,
        _ resumptions: inout Resumptions
    ) {
        if let pulled = state.pulledThrough, pulled >= sourceEnd { return }
        state.pulledThrough = sourceEnd
        if !state.isProcessing { state.processedThrough = sourceEnd }
        resumeWaiters(in: &state, &resumptions)
    }

    /// Records that the consumer has processed everything that it pulled.
    private static func markProcessed(in state: inout State, _ resumptions: inout Resumptions) {
        state.isProcessing = false
        state.processedThrough = state.pulledThrough
        state.processed = state.pulled
        resumeWaiters(in: &state, &resumptions)
        resumeMarkWaiters(in: &state, &resumptions)
    }

    /// Resumes the mark waits that the consumer has passed,
    /// and fails those that it can no longer reach.
    private static func resumeMarkWaiters(in state: inout State, _ resumptions: inout Resumptions) {
        guard !state.markWaiters.isEmpty else { return }
        var remaining: [MarkWaiter] = []
        for waiter in state.markWaiters {
            if state.reached(waiter.progress, mark: waiter.mark) {
                resumptions.resume(waiter.continuation)
            } else if let error = state.error {
                resumptions.resume(waiter.continuation, with: .failure(error))
            } else if state.cannotPull(through: waiter.mark) {
                resumptions.resume(waiter.continuation, with: .failure(CancellationError()))
            } else {
                remaining.append(waiter)
            }
        }
        state.markWaiters = remaining
    }

    private static func resumeWaiters(in state: inout State, _ resumptions: inout Resumptions) {
        let ready = state.waiters.filter { state.reached($0.progress, $0.time) }
        state.waiters = state.waiters.filter { !state.reached($0.progress, $0.time) }
        for waiter in ready { resumptions.resume(waiter.continuation) }
    }

    private static func failWaiters(
        throwing error: any Error,
        in state: inout State,
        _ resumptions: inout Resumptions
    ) {
        let waiters = state.waiters
        state.waiters.removeAll()
        for waiter in waiters { resumptions.resume(waiter.continuation, with: .failure(error)) }
    }

    /// Fails the waits for source input after a time, or every wait when the time is `nil`.
    private static func failWaiters(
        for progress: Set<Progress> = [.pulled, .processed],
        after end: CMTime?,
        in state: inout State,
        _ resumptions: inout Resumptions
    ) {
        let unreachable = state.waiters.filter { waiter in
            progress.contains(waiter.progress) && (end.map { $0 < waiter.time } ?? true)
        }
        state.waiters.removeAll { waiter in unreachable.contains { $0.id == waiter.id } }
        for waiter in unreachable {
            resumptions.resume(waiter.continuation, with: .failure(CancellationError()))
        }
    }

    /// Records that no input arrives after `end`, or at all when `end` is `nil`,
    /// without ending input.
    ///
    /// The waits for later input end with `CancellationError`, as they do when input ends,
    /// and so does a wait for later input that starts after this call.
    func failWaits(after end: CMTime?) {
        failWaits(for: [.pulled, .processed], after: end)
    }

    /// Does the same as ``failWaits(after:)``, but only for the waits
    /// until the consumer has processed input, which an executor's finalizations use.
    /// A finish that waits until the consumer has pulled input keeps its wait.
    func failFinalizationWaits(after end: CMTime?) {
        failWaits(for: [.processed], after: end)
    }

    private func failWaits(for progress: Set<Progress>, after end: CMTime?) {
        withState { state, resumptions in
            state.limitedProgress.formUnion(progress)
            state.lastInputEnd = end
            Self.failWaiters(for: progress, after: end, in: &state, &resumptions)
        }
    }

    /// Waits until the consumer has pulled source input through a time.
    /// - Throws: `CancellationError` if input ends first, also before this call.
    func waitUntilPulled(through time: CMTime) async throws {
        try await wait(until: .pulled, through: time)
    }

    /// Waits until the consumer has processed source input through a time.
    /// - Throws: `CancellationError` if input ends before the time, also before this call.
    func waitUntilProcessed(through time: CMTime) async throws {
        try await wait(until: .processed, through: time)
    }

    /// Waits until the consumer has pulled the buffers through a mark.
    /// - Throws: The branch's error, also for a mark that the consumer has passed,
    ///   or `CancellationError` if the caller is cancelled
    ///   or input ends before the consumer can pull through the mark.
    func waitUntilPulled(mark: Int) async throws {
        try await wait(until: .pulled, mark: mark)
    }

    /// Waits until the consumer has processed the buffers through a mark.
    /// - Throws: The branch's error, also for a mark that the consumer has passed,
    ///   or `CancellationError` if the caller is cancelled
    ///   or input ends before the consumer can pull through the mark.
    func waitUntilProcessed(mark: Int) async throws {
        try await wait(until: .processed, mark: mark)
    }

    private func wait(until progress: Progress, mark: Int) async throws {
        let id = UUID()
        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation {
                (continuation: CheckedContinuation<Void, any Error>) in
                withState { state, resumptions in
                    if let error = state.error {
                        resumptions.resume(continuation, with: .failure(error))
                    } else if state.reached(progress, mark: mark) {
                        resumptions.resume(continuation)
                    } else if Task.isCancelled || state.cannotPull(through: mark) {
                        resumptions.resume(continuation, with: .failure(CancellationError()))
                    } else {
                        state.markWaiters.append(
                            MarkWaiter(
                                id: id,
                                progress: progress,
                                mark: mark,
                                continuation: continuation
                            )
                        )
                    }
                }
            }
        } onCancel: {
            self.withState { state, resumptions in
                guard let index = state.markWaiters.firstIndex(where: { $0.id == id }) else {
                    return
                }
                resumptions.resume(
                    state.markWaiters.remove(at: index).continuation,
                    with: .failure(CancellationError())
                )
            }
        }
    }

    private func wait(until progress: Progress, through time: CMTime) async throws {
        let id = UUID()
        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation {
                (continuation: CheckedContinuation<Void, any Error>) in
                withState { state, resumptions in
                    if state.reached(progress, time) {
                        resumptions.resume(continuation)
                    } else if let error = state.error {
                        resumptions.resume(continuation, with: .failure(error))
                    } else if state.finished, state.availableEnd.map({ $0 < time }) ?? true {
                        // Waits can complete only from pulled or queued input.
                        resumptions.resume(continuation, with: .failure(CancellationError()))
                    } else if Task.isCancelled || state.isBeyondInput(progress, time) {
                        resumptions.resume(continuation, with: .failure(CancellationError()))
                    } else {
                        state.waiters.append(
                            Waiter(
                                id: id,
                                progress: progress,
                                time: time,
                                continuation: continuation
                            )
                        )
                    }
                }
            }
        } onCancel: {
            self.withState { state, resumptions in
                guard let index = state.waiters.firstIndex(where: { $0.id == id }) else {
                    return
                }
                resumptions.resume(
                    state.waiters.remove(at: index).continuation,
                    with: .failure(CancellationError())
                )
            }
        }
    }

    /// Records that the consumer returned from analysis without an error.
    /// If input has ended, waits for audio that it did not pull fail.
    func consumerStopped() {
        withState { state, resumptions in
            state.consumerReturned = true
            Self.markProcessed(in: &state, &resumptions)
            guard state.finished else { return }
            state.queue.removeAll()
            state.queuedItems = 0
            Self.failWaiters(throwing: CancellationError(), in: &state, &resumptions)
            Self.resumeMarkWaiters(in: &state, &resumptions)
        }
    }

    /// Ends input. Queued buffers remain available unless an error is supplied.
    /// After input has ended, an error fails the remaining waits.
    func finish(throwing error: (any Error)? = nil) {
        withState { state, resumptions in
            guard !state.finished else {
                guard let error, state.error == nil else { return }
                state.error = error
                Self.failWaiters(throwing: error, in: &state, &resumptions)
                Self.resumeMarkWaiters(in: &state, &resumptions)
                return
            }
            state.finished = true
            if let error {
                state.error = error
                state.queue.removeAll()
                state.queuedItems = 0
            }
            let producers = state.producers
            state.producers.removeAll()
            for producer in producers {
                resumptions.resume(producer, with: .failure(error ?? CancellationError()))
            }
            if state.queue.isEmpty, let consumer = state.consumer {
                state.consumer = nil
                resumptions.resume(
                    consumer.continuation,
                    with: error.map { .failure($0) } ?? .success(.end)
                )
            }
            Self.resumeMarkWaiters(in: &state, &resumptions)
            if let error {
                Self.failWaiters(throwing: error, in: &state, &resumptions)
                return
            }
            // Waits can complete only from pulled or queued input.
            Self.failWaiters(after: state.availableEnd, in: &state, &resumptions)
        }
    }
}
