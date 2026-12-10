import AVFoundation
import CoreMedia
import Foundation
import Testing

@testable import AnySpeechRecognizer

private func time(_ frames: Int64, rate: Int32 = 16_000) -> CMTime {
    CMTime(value: frames, timescale: rate)
}

/// A constant source buffer that starts at a frame of its own rate.
private func timed(_ frames: Int, at start: Int64, rate: Double = 16_000) -> TimedAudioBuffer {
    TimedAudioBuffer(
        buffer: pcmBuffer(frames: frames, sampleRate: rate),
        startTime: time(start, rate: Int32(rate))
    )
}

private func entry(_ mark: Int, through: CMTime? = nil, before: CMTime? = nil)
    -> CoverageLog.Entry
{
    .init(mark: mark, through: through, before: before)
}

@Suite struct CoverageLogTests {
    let input = BranchInput(format: AudioFormats.monoFloat16k)

    @Test func outputEntriesCoverTheEndsOfTheirBuffers() async throws {
        try await input.send(timed(1_600, at: 0))
        // The gap entry of the first segment has mark 0, which counts as processed,
        // so it has collapsed.
        #expect(input.coverageEntries == [entry(1, through: time(1_600))])
        #expect(input.coverage(of: .zero) == 1)
        #expect(input.coverage(of: time(1_600)) == 1)
        #expect(input.coverage(of: time(1_601)) == nil)
        let later = Task { try await input.covered(time(3_200)) }
        await eventually { input.coverageWaiterCount == 1 }
        try await input.send(timed(1_600, at: 1_600))
        #expect(try await completing { try await later.value } == 2)
    }

    @Test func aGapEntrySatisfiesOnlyTimesBeforeItsSegment() async throws {
        try await input.send(timed(1_600, at: 0))
        try await input.send(timed(1_600, at: 3_200))
        #expect(
            input.coverageEntries == [
                // The output, the flush, and the gap at mark 1 merge.
                entry(1, through: time(1_600), before: time(3_200)),
                entry(2, through: time(4_800)),
            ]
        )
        #expect(input.coverage(of: time(2_000)) == 1)
        #expect(input.coverage(of: time(3_199)) == 1)
        // The segment's first sample needs the mark of its real output.
        #expect(input.coverage(of: time(3_200)) == 2)
    }

    @Test func aZeroOutputFirstBufferAfterAGapAddsNoOutputEntry() async throws {
        try await input.send(timed(48, at: 0, rate: 48_000))
        try await input.flush(sourceEnd: time(48, rate: 48_000))
        let marks = input.branch.sent
        // A resampler holds the whole of this short buffer.
        try await input.send(timed(3, at: 96, rate: 48_000))
        #expect(input.branch.sent == marks)
        #expect(
            input.coverageEntries.last
                == entry(marks, through: time(48, rate: 48_000), before: time(96, rate: 48_000))
        )
        #expect(input.coverage(of: time(95, rate: 48_000)) == marks)
        let first = Task { try await input.covered(time(96, rate: 48_000)) }
        await eventually { input.coverageWaiterCount == 1 }
        try await input.flush(sourceEnd: time(99, rate: 48_000))
        #expect(try await completing { try await first.value } == marks + 1)
    }

    @Test func aFlushThatRoundsPastTheSourceEndIsCappedByItsSegment() async throws {
        // 1,000 frames at 44.1 kHz convert to 363 frames at 16 kHz, which end after the source.
        let first = timed(1_000, at: 0, rate: 44_100)
        try await input.send(first)
        // A format change ends the first segment: its flush comes out of this conversion.
        let second = timed(480, at: 1_000 * 48_000 / 44_100 + 1, rate: 48_000)
        try await input.send(second)
        let entries = input.coverageEntries
        // The flush output, the flush, and the new segment's gap share the flush's mark.
        let flush = try #require(entries.first { $0.before == second.startTime })
        #expect(flush.through == first.endTime)
        #expect(entries.filter { $0.mark <= flush.mark }.allSatisfy { $0.through.map { $0 <= first.endTime } ?? true })
        var buffers: [TimedAudioBuffer] = []
        for _ in 0 ..< input.branch.sent {
            let pull = try await completing { try await input.branch.pull(observingBoundaries: false) }
            if case .audio(let audio) = pull { buffers.append(audio) }
        }
        // The last flushed buffer ends after the source, and its entry is capped
        // by the end of the earlier segment, not by the new buffer's end.
        let lastFlushed = buffers[flush.mark - 1]
        #expect(lastFlushed.endTime > first.endTime)
    }

    @Test func segmentsWithoutOutputDoNotGrowTheLog() async throws {
        // The reader is held: one buffer stays queued while segments follow it.
        try await input.send(timed(1, at: 0))
        // One frame at 48 kHz emits nothing, also when its segment is flushed.
        var end = CMTime.zero
        for segment in 1 ... 100 {
            let source = timed(1, at: Int64(6 * segment), rate: 48_000)
            try await input.send(source)
            end = source.endTime
        }
        try await input.flush(sourceEnd: end)
        try #require(input.branch.sent == 1)
        #expect(input.coverageEntries.count == 1)
        #expect(input.coverage(of: time(600, rate: 48_000)) == 1)
        #expect(input.coverage(of: end) == 1)
        #expect(input.coverage(of: end + time(1, rate: 48_000)) == nil)
    }

    @Test func entriesThatTheConsumerProcessedCollapse() async throws {
        try await input.send(timed(1_600, at: 0))
        try await input.send(timed(1_600, at: 3_200))
        try await pullQueued(input.branch)
        try await pullQueued(input.branch)
        input.branch.consumerStopped()
        #expect(input.branch.processed == 2)
        #expect(input.coverageEntries.isEmpty)
        // A time that the bound satisfies needs no wait.
        #expect(input.coverage(of: time(1_000)) == 2)
        #expect(input.coverage(of: time(3_199)) == 2)
        #expect(input.coverage(of: time(4_800)) == 2)
        #expect(input.coverage(of: time(4_801)) == nil)
    }

    @Test func terminationEndsTheWaitsAndRejectsNewOnes() async throws {
        input.assign(sourceEnd: time(1_600))
        let ticket = try #require(input.captureSettlement())
        let settlement = Task { try await ticket.value() }
        let coverage = Task { try await input.covered(time(1_600)) }
        // The settlement task is suspended in the ticket, not only registered for it.
        await eventually { input.coverageWaiterCount == 1 && ticket.waiterCount == 1 }
        input.terminate(TestFailure.backend)
        await #expect(throws: TestFailure.backend) {
            try await completing { try await coverage.value }
        }
        await #expect(throws: TestFailure.backend) {
            try await completing { try await settlement.value }
        }
        await #expect(throws: TestFailure.backend) {
            try await completing { try await input.covered(time(1)) }
        }
        let late = try #require(input.captureSettlement())
        await #expect(throws: TestFailure.backend) { try await completing { try await late.value() } }
    }

    @Test func newCallsAfterTerminationGetTheErrorForEveryTarget() async throws {
        input.assign(sourceEnd: time(1_600))
        try await input.send(timed(1_600, at: 0))
        input.settle()
        try await pullQueued(input.branch)
        input.branch.finish(throwing: TestFailure.backend)
        input.terminate(TestFailure.backend)
        // Reached targets, then targets that were not reached.
        await #expect(throws: TestFailure.backend) {
            try await completing { try await input.covered(time(1_600)) }
        }
        let settled = try #require(input.captureSettlement())
        await #expect(throws: TestFailure.backend) { try await completing { try await settled.value() } }
        await #expect(throws: TestFailure.backend) {
            try await completing { try await input.branch.waitUntilPulled(mark: 1) }
        }
        await #expect(throws: TestFailure.backend) {
            try await completing { try await input.covered(time(3_200)) }
        }
        await #expect(throws: TestFailure.backend) {
            try await completing { try await input.branch.waitUntilPulled(mark: 2) }
        }
    }

    @Test func cancellationEndsACoverageWait() async throws {
        let wait = Task { try await input.covered(time(1_600)) }
        await eventually { input.coverageWaiterCount == 1 }
        wait.cancel()
        await #expect(throws: CancellationError.self) {
            try await completing { try await wait.value }
        }
        #expect(input.coverageWaiterCount == 0)
    }
}

@Suite struct SettlementTests {
    let input = BranchInput(format: AudioFormats.monoFloat16k)

    @Test func aCaptureKeepsTheSettlementOfItsAssignment() async throws {
        #expect(input.captureSettlement() == nil)
        input.assign(sourceEnd: time(1_600))
        #expect((input.assignedEnd, input.pending) == (time(1_600), 1))
        let first = try #require(input.captureSettlement())
        #expect(input.settlementWaiterCount == 1)
        try await input.send(timed(1_600, at: 0))
        // A later assignment before the first settles does not change the first capture.
        input.assign(sourceEnd: time(3_200))
        input.settle()
        try await input.send(timed(1_600, at: 1_600))
        input.settle()
        let expected = BranchInput.Settlement(lastEmittedEnd: time(1_600), mark: 1)
        #expect(try await completing { try await first.value() } == expected)
        #expect(input.pending == 0)
        let second = try #require(input.captureSettlement())
        #expect(input.settlementWaiterCount == 0)
        let latest = BranchInput.Settlement(lastEmittedEnd: time(3_200), mark: 2)
        #expect(try await completing { try await second.value() } == latest)
        #expect(input.lastSettlement == latest)
        // A capture while the last assignment is pending registers for it,
        // and does not copy the settlement before it.
        input.assign(sourceEnd: time(4_800))
        let third = try #require(input.captureSettlement())
        #expect(input.settlementWaiterCount == 1)
        try await input.send(timed(1_600, at: 3_200))
        input.settle()
        let newest = BranchInput.Settlement(lastEmittedEnd: time(4_800), mark: 3)
        #expect(try await completing { try await third.value() } == newest)
    }

    @Test func aFlushAssignmentSettlesWithTheFlushedEnd() async throws {
        let source = timed(100, at: 0, rate: 48_000)
        input.assign(sourceEnd: source.endTime)
        try await input.send(source)
        input.settle()
        input.assign()
        let ticket = try #require(input.captureSettlement())
        try await input.flush(sourceEnd: source.endTime)
        input.settle()
        // The flush emits frames that end before the source; its entry covers the source end.
        let settlement = try await completing { try await ticket.value() }
        #expect(settlement == .init(lastEmittedEnd: source.endTime, mark: input.branch.sent))
        #expect(input.assignedEnd == source.endTime)
    }

    @Test func aBranchWithoutOutputSettlesWithoutAnEnd() async throws {
        let source = timed(1, at: 0, rate: 48_000)
        input.assign(sourceEnd: source.endTime)
        try await input.send(source)
        input.settle()
        #expect(input.lastSettlement == .init(lastEmittedEnd: nil, mark: 0))
        // One frame at 48 kHz emits nothing, also through the flush.
        input.assign()
        try await input.flush(sourceEnd: source.endTime)
        input.settle()
        try #require(input.branch.sent == 0)
        #expect(input.lastSettlement == .init(lastEmittedEnd: nil, mark: 0))
        // The flush still covers the source for a timed request.
        #expect(input.coverage(of: source.endTime) == 0)
    }

    @Test func capturesOfOnePendingAssignmentShareATicket() async throws {
        input.assign(sourceEnd: time(1_600))
        let ticket = try #require(input.captureSettlement())
        let waits = (0 ..< 3).map { _ in Task { try await ticket.value() } }
        await eventually { ticket.waiterCount == 3 }
        for wait in waits.dropFirst() { wait.cancel() }
        for wait in waits.dropFirst() {
            await #expect(throws: CancellationError.self) {
                try await completing { try await wait.value }
            }
        }
        // Captures that later callers abandon do not add tickets.
        for _ in 0 ..< 10 { #expect(input.captureSettlement() === ticket) }
        #expect((input.settlementWaiterCount, ticket.waiterCount) == (1, 1))
        try await input.send(timed(1_600, at: 0))
        input.settle()
        let expected = BranchInput.Settlement(lastEmittedEnd: time(1_600), mark: 1)
        #expect(try await completing { try await waits[0].value } == expected)
        #expect(input.settlementWaiterCount == 0)
    }

    @Test func performSettlesTheAssignmentsThatAnErrorLeavesUnstarted() async throws {
        let other = BranchInput(format: AudioFormats.monoFloat16k)
        for each in [input, other] { each.assign(sourceEnd: time(1_600)) }
        await #expect(throws: TestFailure.backend) {
            try await BranchInput.perform([input, other]) { _ in throw TestFailure.backend }
        }
        #expect((input.pending, other.pending) == (0, 0))
    }
}

@Suite struct AnalyzerRecordTests {
    @Test func inputOperationsAssignAndSettleEveryPieceOfWork() async throws {
        let executor = FakeExecutor()
        let analyzer = SpeechAnalyzer(modules: [SpeechTranscriber(model: FakeModel(executor: executor))])
        let audio = AsyncStream<AnalyzerInput> { continuation in
            for _ in 0 ..< 3 { continuation.yield(input(frames: 1_600)) }
            continuation.finish()
        }
        _ = try await analyzer.analyzeSequence(audio)
        let branchInput = try #require(await analyzer.inputs.first)
        // Three buffers and the flush at the end of the operation.
        #expect((branchInput.assignments, branchInput.pending) == (4, 0))
        #expect(branchInput.assignedEnd == time(4_800))
        let marks = branchInput.branch.sent
        #expect(marks == 3)
        #expect(branchInput.lastSettlement == .init(lastEmittedEnd: time(4_800), mark: marks))
        try await analyzer.finalizeAndFinishThroughEndOfInput()
        // The finish assigns one more flush.
        #expect((branchInput.assignments, branchInput.pending) == (5, 0))
    }

    @Test func releaseTerminatesTheRecords() async throws {
        let executor = FakeExecutor()
        var analyzer: SpeechAnalyzer? = SpeechAnalyzer(
            modules: [SpeechTranscriber(model: FakeModel(executor: executor))]
        )
        let audio = AsyncStream<AnalyzerInput> { continuation in
            continuation.yield(input(frames: 1_600))
            continuation.finish()
        }
        _ = try await analyzer?.analyzeSequence(audio)
        let branchInput = try #require(await analyzer?.inputs.first)
        let wait = Task { try await branchInput.covered(time(32_000)) }
        await eventually { branchInput.coverageWaiterCount == 1 }
        analyzer = nil
        await #expect(throws: CancellationError.self) {
            try await completing { try await wait.value }
        }
    }

    @Test func cleanupTerminatesTheRecords() async throws {
        let executor = FakeExecutor()
        let analyzer = SpeechAnalyzer(modules: [SpeechTranscriber(model: FakeModel(executor: executor))])
        let (stream, continuation) = liveInput()
        defer { continuation.finish() }
        try await analyzer.start(inputSequence: stream)
        continuation.yield(input(frames: 1_600))
        await eventually { await executor.pulledFrames == 1_600 }
        let branchInput = try #require(await analyzer.inputs.first)
        let wait = Task { try await branchInput.covered(time(32_000)) }
        await eventually { branchInput.coverageWaiterCount == 1 }
        await analyzer.cancelAndFinishNow()
        await #expect(throws: CancellationError.self) {
            try await completing { try await wait.value }
        }
    }
}
