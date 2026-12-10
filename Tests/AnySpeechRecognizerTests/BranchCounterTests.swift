import AVFoundation
import CoreMedia
import Foundation
import Testing

@testable import AnySpeechRecognizer

/// A 16 kHz source buffer item that starts at a frame.
private func item(_ frames: Int, at start: Int64) -> AudioBranch.Item {
    let audio = TimedAudioBuffer(
        buffer: pcmBuffer(frames: frames),
        startTime: CMTime(value: start, timescale: 16_000)
    )
    return .init(audio: audio, sourceEnd: audio.endTime)
}

/// Pulls one queued buffer, as a consumer that asks for more input.
func pullQueued(_ branch: AudioBranch) async throws {
    _ = try await completing { try await branch.pull(observingBoundaries: false) }
}

@Suite struct BranchCounterTests {
    let branch = AudioBranch(format: AudioFormats.monoFloat16k)

    @Test func countersFollowSendPullAndProcess() async throws {
        #expect(try await branch.send(item(1_600, at: 0)) == 1)
        #expect(try await branch.send(item(1_600, at: 1_600)) == 2)
        #expect(try await branch.send(item(1_600, at: 3_200)) == 3)
        #expect((branch.sent, branch.pulled, branch.processed) == (3, 0, 0))
        try await pullQueued(branch)
        #expect((branch.pulled, branch.processed) == (1, 0))
        try await pullQueued(branch)
        #expect((branch.pulled, branch.processed) == (2, 1))
        branch.consumerStopped()
        #expect((branch.pulled, branch.processed) == (2, 2))
    }

    @Test func handoffToAWaitingConsumerCountsAPull() async throws {
        let consumer = Task { try await branch.pull(observingBoundaries: false) }
        await eventually { branch.hasConsumer }
        #expect(try await branch.send(item(1_600, at: 0)) == 1)
        _ = try await completing { try await consumer.value }
        #expect((branch.sent, branch.pulled, branch.processed) == (1, 1, 0))
    }

    @Test func markWaitsEndWhenTheConsumerPassesTheirMarks() async throws {
        try await branch.send(item(1_600, at: 0))
        try await branch.send(item(1_600, at: 1_600))
        // A third buffer stays unread: later audio does not delay a wait for an earlier mark.
        try await branch.send(item(1_600, at: 3_200))
        let pulled = Task { try await branch.waitUntilPulled(mark: 2) }
        let processed = Task { try await branch.waitUntilProcessed(mark: 1) }
        await eventually { branch.markWaiterCount == 2 }
        try await pullQueued(branch)
        // The first buffer is pulled, not processed, and the second is still queued.
        #expect(branch.markWaiterCount == 2)
        try await pullQueued(branch)
        try await completing { try await pulled.value }
        try await completing { try await processed.value }
        #expect(branch.markWaiterCount == 0)
        // A wait for a mark that the consumer has passed returns at once.
        try await completing { try await branch.waitUntilProcessed(mark: 1) }
        // A consumer that returns has processed what it pulled.
        let last = Task { try await branch.waitUntilProcessed(mark: 2) }
        await eventually { branch.markWaiterCount == 1 }
        branch.consumerStopped()
        try await completing { try await last.value }
        #expect((branch.sent, branch.pulled) == (3, 2))
    }

    @Test func markWaitsFailWithTheBranchError() async throws {
        try await branch.send(item(1_600, at: 0))
        let wait = Task { try await branch.waitUntilProcessed(mark: 1) }
        await eventually { branch.markWaiterCount == 1 }
        branch.finish(throwing: TestFailure.backend)
        await #expect(throws: TestFailure.backend) { try await completing { try await wait.value } }
        await #expect(throws: TestFailure.backend) {
            try await completing { try await branch.waitUntilPulled(mark: 1) }
        }
        #expect(branch.markWaiterCount == 0)
    }

    @Test func endOfInputFailsOnlyTheMarksThatCannotBeReached() async throws {
        try await branch.send(item(1_600, at: 0))
        let unsent = Task { try await branch.waitUntilPulled(mark: 2) }
        let queued = Task { try await branch.waitUntilPulled(mark: 1) }
        await eventually { branch.markWaiterCount == 2 }
        branch.finish()
        await #expect(throws: CancellationError.self) {
            try await completing { try await unsent.value }
        }
        // The queued buffer remains available after the end of input.
        #expect(branch.markWaiterCount == 1)
        try await pullQueued(branch)
        try await completing { try await queued.value }
    }

    @Test func aConsumerThatStopsAfterTheEndFailsTheMarksItLeft() async throws {
        try await branch.send(item(1_600, at: 0))
        try await branch.send(item(1_600, at: 1_600))
        branch.finish()
        try await pullQueued(branch)
        let wait = Task { try await branch.waitUntilPulled(mark: 2) }
        await eventually { branch.markWaiterCount == 1 }
        branch.consumerStopped()
        await #expect(throws: CancellationError.self) {
            try await completing { try await wait.value }
        }
    }

    @Test func aConsumerThatReturnsBeforeTheEndFailsTheMarksItLeft() async throws {
        try await branch.send(item(1_600, at: 0))
        try await branch.send(item(1_600, at: 1_600))
        try await pullQueued(branch)
        let wait = Task { try await branch.waitUntilPulled(mark: 2) }
        await eventually { branch.markWaiterCount == 1 }
        branch.consumerStopped()
        // Input is still open, so the wait remains until the end of input.
        #expect(branch.markWaiterCount == 1)
        branch.finish()
        await #expect(throws: CancellationError.self) {
            try await completing { try await wait.value }
        }
        await #expect(throws: CancellationError.self) {
            try await completing { try await branch.waitUntilPulled(mark: 2) }
        }
    }

    @Test func cancellationEndsAMarkWait() async throws {
        let wait = Task { try await branch.waitUntilPulled(mark: 1) }
        await eventually { branch.markWaiterCount == 1 }
        wait.cancel()
        await #expect(throws: CancellationError.self) {
            try await completing { try await wait.value }
        }
        #expect(branch.markWaiterCount == 0)
    }
}
