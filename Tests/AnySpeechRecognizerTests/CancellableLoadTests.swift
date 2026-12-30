import Foundation
import Testing

@testable import AnySpeechRecognizer

@Suite(.timeLimit(.minutes(1)), .serialized) struct CancellableLoadTests {
    /// The ways to cancel a load.
    enum Cancellation: CaseIterable { case caller, load }

    /// Cancels a load of one step while the step runs, and returns when the call of `value` has ended.
    private func cancel(_ steps: LoadSteps, by cancellation: Cancellation) async throws {
        let load = CancellableLoad()
        defer { steps.resume() }
        let value = Task {
            _ = try await load.value { try steps.load("model") }
        }
        try await completing { await steps.waiting.wait() }
        // Neither call waits for the step, which goes on only after them.
        switch cancellation {
        case .caller: value.cancel()
        case .load: load.cancel()
        }
        steps.resume()
        await #expect(throws: CancellationError.self) { try await value.value }
    }

    @Test(arguments: Cancellation.allCases, [nil, TestFailure.backend])
    func aCancellationReplacesTheOutcome(
        cancellation: Cancellation,
        error: TestFailure?
    ) async throws {
        let steps = LoadSteps(waitingStep: 0, error: error)
        try await cancel(steps, by: cancellation)
        #expect(steps.held == [])
    }

    /// A cancelled call returns after the step that runs. The step cannot end before `resume()`,
    /// so a slow machine cannot fail this test.
    @Test(arguments: Cancellation.allCases)
    func waitsForTheStepThatRuns(cancellation: Cancellation) async throws {
        let steps = LoadSteps(waitingStep: 0)
        let load = CancellableLoad()
        defer { steps.resume() }
        let value = Task {
            _ = try await load.value { try steps.load("model") }
        }
        try await completing { await steps.waiting.wait() }
        if cancellation == .caller { value.cancel() } else { load.cancel() }
        let early = await finishing(within: .milliseconds(100)) { try await value.value }
        #expect(early == nil)
        steps.resume()
        await #expect(throws: CancellationError.self) { try await value.value }
        #expect(steps.held == [])
    }

    /// The load checks its own task, which gets the cancellation.
    @Test(arguments: Cancellation.allCases)
    func theLoadSeesTheCancellation(cancellation: Cancellation) async throws {
        let steps = LoadSteps(waitingStep: 0)
        let load = CancellableLoad()
        defer { steps.resume() }
        let value = Task {
            _ = try await load.value {
                _ = try steps.load("first")
                try Task.checkCancellation()
                return try steps.load("second")
            }
        }
        try await completing { await steps.waiting.wait() }
        if cancellation == .caller { value.cancel() } else { load.cancel() }
        steps.resume()
        await #expect(throws: CancellationError.self) { try await value.value }
        #expect(steps.started == ["first"])
    }

    /// A cancelled load starts nothing, now or later, and a cancelled caller cancels only its call.
    @Test func startsNothingAfterACancellation() async throws {
        let steps = LoadSteps()
        let load = CancellableLoad()
        let caller = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            _ = try await load.value { try steps.load("cancelled caller") }
        }
        await #expect(throws: CancellationError.self) { try await caller.value }
        #expect(steps.started == [])
        _ = try await load.value { try steps.load("model") }
        load.cancel()
        load.cancel()
        await #expect(throws: CancellationError.self) {
            _ = try await load.value { try steps.load("cancelled load") }
        }
        #expect(steps.started == ["model"])
    }

    /// The caller is the only owner of a loaded value, and an error arrives unchanged.
    @Test func keepsNoReferenceToTheValue() async throws {
        let steps = LoadSteps()
        let load = CancellableLoad()
        do {
            let model = try await load.value { try steps.load("model") }
            #expect(steps.held == [model.name])
        }
        #expect(steps.held == [])
        await #expect(throws: TestFailure.backend) {
            _ = try await load.value { throw TestFailure.backend } as Int
        }
    }

    /// Core ML autoreleases objects, which a task keeps until after its caller can continue.
    @Test func releasesAutoreleasedObjects() async throws {
        /// An object whose slow release a caller that does not wait for it overtakes.
        final class Object: Sendable {
            let released: Latch
            init(_ released: Latch) { self.released = released }
            deinit {
                usleep(20_000)
                released.open()
            }
        }
        let released = Latch()
        try await CancellableLoad().value {
            _ = Unmanaged.passRetained(Object(released)).autorelease()
        }
        #expect(released.isOpen)
    }
}
