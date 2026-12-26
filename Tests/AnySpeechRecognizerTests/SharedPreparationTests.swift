import Foundation
import Testing

@testable import AnySpeechRecognizer

@Test func lastPreparationWaiterWaitsForResourceRelease() async throws {
    let work = SharedPreparation<Int>(retainValue: true)
    let entered = Gate()
    let release = Gate()
    let settled = Gate()
    let waiter = Task {
        do {
            return try await work.value {
                await entered.open()
                await release.wait()
                return 42
            }
        } catch {
            await settled.open()
            throw error
        }
    }
    await entered.wait()
    waiter.cancel()
    while work.waiterCount != 0 { await Task.yield() }
    #expect(work.isRunning)
    #expect(await settled.isOpen == false)
    await release.open()
    await #expect(throws: CancellationError.self) { try await waiter.value }
    #expect(work.isRunning == false)
}

/// A caller that arrives after the last waiter cancelled the work, but before the work stops,
/// starts new work after it, and does not receive the cancellation of the old work.
@Test(.timeLimit(.minutes(1))) func aRetryDoesNotJoinCancelledWork() async throws {
    let work = SharedPreparation<Int>(retainValue: false)
    let entered = Gate()
    let release = Gate()
    let stopped = Gate()
    let first = Task {
        try await work.value {
            await entered.open()
            await release.wait()
            await stopped.open()
            return 1
        }
    }
    await entered.wait()
    first.cancel()
    await eventually { work.waiterCount == 0 }
    let retry = Task {
        try await work.value {
            // The old work has released its resources.
            #expect(await stopped.isOpen)
            return 2
        }
    }
    await eventually { work.waiterCount == 1 }
    await release.open()
    #expect(try await completing { try await retry.value } == 2)
    await #expect(throws: CancellationError.self) { try await first.value }
    #expect(!work.isRunning)
}
