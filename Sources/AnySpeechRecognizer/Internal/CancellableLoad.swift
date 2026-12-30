import Foundation
import Synchronization

/// Loads an executor's models outside the executor, so that a cancellation can arrive meanwhile.
///
/// A step of a load, such as one Core ML model, cannot be interrupted. The load checks its task for
/// cancellation before each step, so that a cancellation starts no other step.
final class CancellableLoad: Sendable {
    private struct State {
        var task: Task<Void, any Error>?
        var isCancelled = false
    }

    /// Takes a loaded value from the load's task to the caller, which reads it after the task has ended.
    ///
    /// The value is not the task's result, because a task can still hold its result
    /// for a moment when its caller continues.
    private final class Loaded<Value>: Sendable {
        nonisolated(unsafe) var value: Value?
    }

    private let state = Mutex(State())

    /// Runs a load, and returns what it has loaded. Only one call can run at a time.
    ///
    /// After a cancellation of the caller or a call of ``cancel()``, the method waits for the step
    /// that runs. When it throws, the load has ended and released everything.
    /// - Throws: `CancellationError` after a cancellation, also if the load failed or completed.
    ///   Otherwise the error of the load.
    func value<Value>(of load: @escaping @Sendable () throws -> sending Value) async throws
        -> sending Value
    {
        let loaded = Loaded<Value>()
        let result = try await withTaskCancellationHandler {
            // A cancellation comes before this and prevents the start, or finds the task after it.
            let task = try state.withLock { state in
                guard !state.isCancelled, !Task.isCancelled else { throw CancellationError() }
                let task = Task.detached {
                    try Task.checkCancellation()
                    // Without the pool, the objects that Core ML autoreleases would also stay
                    // until after the caller continues.
                    loaded.value = try autoreleasepool { try load() }
                }
                state.task = task
                return task
            }
            return await task.result
        } onCancel: {
            stop()
        }
        let isCancelled = state.withLock { state in
            state.task = nil
            return state.isCancelled
        }
        guard !isCancelled, !Task.isCancelled else { throw CancellationError() }
        try result.get()
        return loaded.value.take()!
    }

    /// Cancels the load that runs, if any, and every later one, without waiting.
    func cancel() {
        state.withLock { $0.isCancelled = true }
        stop()
    }

    private func stop() { state.withLock { $0.task }?.cancel() }
}
