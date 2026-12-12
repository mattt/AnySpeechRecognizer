import CoreMedia
import Foundation
import Synchronization

/// A result that the channel can size and supersede.
protocol ChannelResult: SpeechModuleResult, Sendable {
    /// The UTF-8 size of the result's text and alternatives.
    var textByteCount: Int { get }
}

/// A finite queue with synchronous cancellation and one waiting consumer.
///
/// Final results are never dropped.
/// An unread volatile result is removed when a newer result supersedes its range.
/// When the channel finishes with an error, the consumer reads the queued results
/// and then receives the error; cancellation discards the queued results.
final class ResultChannel<Element: ChannelResult>: Sendable {
    static var maximumResults: Int { 256 }
    static var maximumTextBytes: Int { 4 * 1024 * 1024 }

    private struct State {
        var claimed = false
        var attached = false
        var queue: [Element] = []
        var textBytes = 0
        var finished = false
        var error: (any Error)?
        var waiter: (UUID, CheckedContinuation<Element?, any Error>)?
    }
    private let state = Mutex(State())

    func attach() -> Bool {
        state.withLock { state in
            guard !state.attached else { return false }
            state.attached = true
            return true
        }
    }

    func detach() {
        state.withLock { $0.attached = false }
    }

    func claimIterator() -> Bool {
        state.withLock { state in
            guard !state.claimed else { return false }
            state.claimed = true
            return true
        }
    }

    var isFinished: Bool { state.withLock { $0.finished } }
    /// Whether a consumer is waiting for a result, for tests.
    var hasWaiter: Bool { state.withLock { $0.waiter != nil } }

    // A continuation is never resumed while the lock is held.
    // Resuming takes the waiting task's status record lock,
    // which a cancellation holds while its handler waits for the channel's lock.

    func publish(_ result: Element) throws {
        let bytes = result.textByteCount
        // Releasing a result can run code in its attributes,
        // so superseded results are released after the lock.
        var superseded: [Element] = []
        defer { _ = superseded }
        let waiter: CheckedContinuation<Element?, any Error>? = try state.withLock { state in
            if let error = state.error { throw error }
            guard !state.finished else { throw CancellationError() }
            guard bytes <= Self.maximumTextBytes else {
                throw SpeechRecognitionError.bufferOverflow
            }
            if let (_, waiter) = state.waiter {
                state.waiter = nil
                return waiter
            }
            state.queue.removeAll { queued in
                guard !queued.isFinal, Self.supersedes(result, queued) else { return false }
                state.textBytes -= queued.textByteCount
                superseded.append(queued)
                return true
            }
            guard state.queue.count < Self.maximumResults,
                state.textBytes + bytes <= Self.maximumTextBytes
            else {
                // A later result supersedes a skipped volatile result.
                if !result.isFinal { return nil }
                throw SpeechRecognitionError.bufferOverflow
            }
            state.queue.append(result)
            state.textBytes += bytes
            return nil
        }
        waiter?.resume(returning: result)
    }

    /// Whether `newer` replaces the unread volatile result `older`.
    private static func supersedes(_ newer: Element, _ older: Element) -> Bool {
        if !newer.isFinal { return newer.range.start <= older.range.start }
        return newer.range.start <= older.range.start && newer.range.end >= older.range.end
    }

    /// Closes the channel.
    /// - Returns: The results that the channel discarded. The caller chooses where to release them,
    ///   because releasing a result can run code that its attributes hold.
    @discardableResult
    func finish(throwing error: (any Error)? = nil, discardBuffered: Bool = false) -> [Element] {
        var discarded: [Element] = []
        let waiter: CheckedContinuation<Element?, any Error>? = state.withLock { state in
            guard !state.finished else { return nil }
            state.finished = true
            state.error = error
            if discardBuffered || error is CancellationError {
                swap(&discarded, &state.queue)
                state.textBytes = 0
            }
            defer { state.waiter = nil }
            return state.waiter?.1
        }
        guard let waiter else { return discarded }
        if let error {
            waiter.resume(throwing: error)
        } else {
            waiter.resume(returning: nil)
        }
        return discarded
    }

    func next() async throws -> Element? {
        let id = UUID()
        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                let ready: Result<Element?, any Error>? = state.withLock { state in
                    if Task.isCancelled {
                        return .failure(CancellationError())
                    } else if !state.queue.isEmpty {
                        let result = state.queue.removeFirst()
                        state.textBytes -= result.textByteCount
                        return .success(result)
                    } else if let error = state.error {
                        return .failure(error)
                    } else if state.finished {
                        return .success(nil)
                    } else if state.waiter != nil {
                        return .failure(
                            SpeechRecognitionError.invalidSessionState(
                                "Concurrent next() calls are unsupported."
                            )
                        )
                    } else {
                        state.waiter = (id, continuation)
                        return nil
                    }
                }
                if let ready { continuation.resume(with: ready) }
            }
        } onCancel: {
            let waiter: CheckedContinuation<Element?, any Error>? = self.state.withLock { state in
                guard let (waitingID, waiter) = state.waiter, waitingID == id else { return nil }
                state.waiter = nil
                return waiter
            }
            waiter?.resume(throwing: CancellationError())
        }
    }
}

/// Results from one module, with one permitted iterator.
///
/// - Note: This API is exclusive to AnySpeechRecognizer
///   and using it means your code is no longer drop-in compatible
///   with the Speech framework.
public struct SpeechModuleResults<Element: Sendable>: AsyncSequence, Sendable {
    public typealias Failure = any Error
    private let pull: @Sendable () async throws -> Element?
    private let claim: @Sendable () -> Bool

    init(channel: ResultChannel<Element>) where Element: ChannelResult {
        self.pull = { try await channel.next() }
        self.claim = { channel.claimIterator() }
    }

    public func makeAsyncIterator() -> AsyncIterator {
        AsyncIterator(pull: pull, permitted: claim())
    }

    /// An iterator that fails if another iterator already owns the sequence.
    ///
    /// After the iterator throws an error or returns `nil`, it returns `nil`.
    public struct AsyncIterator: AsyncIteratorProtocol {
        fileprivate let pull: @Sendable () async throws -> Element?
        fileprivate let permitted: Bool
        private var terminated = false

        fileprivate init(pull: @escaping @Sendable () async throws -> Element?, permitted: Bool) {
            self.pull = pull
            self.permitted = permitted
        }

        public mutating func next() async throws -> Element? {
            guard !terminated else { return nil }
            do {
                guard permitted else {
                    throw SpeechRecognitionError.invalidSessionState(
                        "A module permits only one result iterator."
                    )
                }
                let element = try await pull()
                terminated = element == nil
                return element
            } catch {
                terminated = true
                throw error
            }
        }
    }
}
