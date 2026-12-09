import Synchronization

/// Waits for a task's result, until the waiter is cancelled.
/// Cancelling the waiter resumes it with `CancellationError` and does not cancel the task.
final class CancellableWait: Sendable {
    private enum State {
        case idle
        case waiting(CheckedContinuation<Void, any Error>)
        case done
    }

    private let state = Mutex(State.idle)

    /// Waits for a task's result; cancelling the caller ends the wait but not the task.
    static func value(of task: Task<Void, any Error>) async throws {
        let waiter = CancellableWait()
        try await withTaskCancellationHandler {
            try await waiter.wait(for: task)
        } onCancel: {
            waiter.cancel()
        }
    }

    func wait(for task: Task<Void, any Error>) async throws {
        try await withCheckedThrowingContinuation { continuation in
            let started = state.withLock { state -> Bool in
                guard case .idle = state else { return false }
                state = .waiting(continuation)
                return true
            }
            guard started else {
                continuation.resume(throwing: CancellationError())
                return
            }
            Task { [self] in resume(with: await task.result) }
        }
    }

    func cancel() { resume(with: .failure(CancellationError())) }

    private func resume(with result: Result<Void, any Error>) {
        let continuation = state.withLock { state -> CheckedContinuation<Void, any Error>? in
            defer { state = .done }
            if case .waiting(let continuation) = state { return continuation }
            return nil
        }
        continuation?.resume(with: result)
    }
}
