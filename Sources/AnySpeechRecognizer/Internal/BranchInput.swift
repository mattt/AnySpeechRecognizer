import AVFoundation
import CoreMedia
import Foundation
import Synchronization

/// One module branch and the converter that feeds it, with the records of its input.
///
/// The analyzer assigns work to a branch before the work starts: each buffer of an input
/// operation, and each flush. Only one input operation runs at a time, and it performs
/// the assigned work one piece at a time, so the converter is never used concurrently.
///
/// The records are the number of assignments and the work that has not settled,
/// the end of the last assigned source buffer, the coverage log, and the last settlement.
final class BranchInput: @unchecked Sendable {
    let branch: AudioBranch
    private let converter: StreamConverter

    /// The outcome of one settled assignment.
    struct Settlement: Equatable, Sendable {
        /// The time through which the branch's output covers the source,
        /// from its last output or flush, or `nil` when the branch has emitted nothing.
        let lastEmittedEnd: CMTime?
        /// The mark after the branch's last output.
        let mark: Int
    }

    private struct CoverageWaiter {
        let id: UUID
        let time: CMTime
        let continuation: CheckedContinuation<Int, any Error>
    }

    private struct Records {
        /// The number of assignments.
        var assignments = 0
        /// The number of assignments that have settled.
        var settled = 0
        /// The end of the last source buffer that the analyzer assigned to the branch.
        var assignedEnd: CMTime?
        var lastSettlement: Settlement?
        /// One ticket for each pending assignment that a request captured.
        var tickets: [Int: SettlementTicket] = [:]
        var coverage = CoverageLog()
        var coverageWaiters: [CoverageWaiter] = []
        /// The error that terminated the records, which rejects new waits.
        var termination: (any Error)?
        /// Whether a module change is removing the branch's module.
        var isRemoved = false
    }
    private let records = Mutex(Records())

    init(format: AVAudioFormat) {
        branch = AudioBranch(format: format)
        converter = StreamConverter(output: format)
    }

    // MARK: Removal

    /// Records that a module change is removing the branch's module,
    /// which ends the branch while an input operation can still send to it.
    func markRemoved() { records.withLock { $0.isRemoved = true } }
    /// Whether a module change is removing the branch's module.
    var isRemoved: Bool { records.withLock { $0.isRemoved } }

    /// Performs work on the branch, which the removal of its module can end.
    ///
    /// The other modules continue, so the `CancellationError` of a removed module's branch
    /// ends only the work on that branch.
    /// - Returns: Whether the work completed, or `false` if the removal ended it.
    /// - Throws: The error of the work, or `CancellationError` if the caller is cancelled.
    @discardableResult
    func untilRemoved(_ work: () async throws -> Void) async throws -> Bool {
        do {
            try await work()
            return true
        } catch is ModulesRemoved {
            // Apple-backed modules share a branch, which stays open without them.
            try Task.checkCancellation()
            return false
        } catch is CancellationError where isRemoved {
            try Task.checkCancellation()
            return false
        }
    }

    // MARK: Assignment and settlement

    /// The end of the last source buffer that the analyzer assigned to the branch,
    /// also while the buffer is on its way, or `nil` when it assigned none.
    var assignedEnd: CMTime? { records.withLock { $0.assignedEnd } }
    /// The number of pieces of work that the analyzer assigned to the branch.
    var assignments: Int { records.withLock { $0.assignments } }
    /// The number of assigned pieces of work that have not settled.
    var pending: Int { records.withLock { $0.assignments - $0.settled } }
    /// The settlement of the last settled assignment.
    var lastSettlement: Settlement? { records.withLock { $0.lastSettlement } }
    /// The number of captures that wait for a settlement, for tests.
    var settlementWaiterCount: Int { records.withLock { $0.tickets.count } }

    /// Assigns one piece of work to the branch: a source buffer that ends at a time, or a flush.
    func assign(sourceEnd: CMTime? = nil) {
        records.withLock { records in
            records.assignments += 1
            if let sourceEnd { records.assignedEnd = sourceEnd }
        }
    }

    /// Ends the oldest assigned piece of work, whether or not it ran,
    /// and records its settlement.
    func settle() {
        let ready = records.withLock { records -> [(SettlementTicket, Settlement)] in
            precondition(records.settled < records.assignments, "No assigned work to settle.")
            records.settled += 1
            let settlement = Settlement(
                lastEmittedEnd: records.coverage.lastEmittedEnd,
                mark: records.coverage.lastMark
            )
            records.lastSettlement = settlement
            guard let ticket = records.tickets.removeValue(forKey: records.settled) else {
                return []
            }
            return [(ticket, settlement)]
        }
        for (ticket, settlement) in ready { ticket.fulfill(.success(settlement)) }
    }

    /// Captures the settlement of the last assignment, a flush included.
    ///
    /// The capture copies the settlement when that assignment has settled,
    /// and otherwise registers for it, so a later assignment cannot replace the value.
    /// Captures of the same pending assignment share one ticket.
    /// After termination, the ticket holds the termination error.
    /// - Returns: A ticket for the settlement, or `nil` when the branch has no assignment.
    func captureSettlement() -> SettlementTicket? {
        records.withLock { records in
            guard records.assignments > 0 else { return nil }
            if let error = records.termination {
                let ticket = SettlementTicket()
                ticket.fulfill(.failure(error))
                return ticket
            }
            if records.settled == records.assignments, let settlement = records.lastSettlement {
                let ticket = SettlementTicket()
                ticket.fulfill(.success(settlement))
                return ticket
            }
            if let ticket = records.tickets[records.assignments] { return ticket }
            let ticket = SettlementTicket()
            records.tickets[records.assignments] = ticket
            return ticket
        }
    }

    /// Performs the work that is assigned to each branch, one branch at a time,
    /// and settles every assignment, also the assignments that an error leaves unstarted.
    static func perform(
        _ inputs: [BranchInput],
        _ work: (BranchInput) async throws -> Void
    ) async throws {
        for (index, input) in inputs.enumerated() {
            do {
                try await input.untilRemoved { try await work(input) }
            } catch {
                for input in inputs[index...] { input.settle() }
                throw error
            }
            input.settle()
        }
    }

    // MARK: Coverage

    /// The coverage log's entries that the consumer has not processed, for tests.
    var coverageEntries: [CoverageLog.Entry] {
        let processed = branch.processed
        return records.withLock { records in
            records.coverage.collapse(processed: processed)
            return records.coverage.entries
        }
    }
    /// The number of waits for coverage, for tests.
    var coverageWaiterCount: Int { records.withLock { $0.coverageWaiters.count } }

    /// The mark after which every buffer starts at or after a time, if the log has one.
    func coverage(of time: CMTime) -> Int? {
        let processed = branch.processed
        return records.withLock { records in
            records.coverage.collapse(processed: processed)
            return records.coverage.mark(covering: time)
        }
    }

    /// Waits until the log has a mark after which every buffer starts at or after a time.
    /// - Returns: The mark of the first entry that satisfies the time.
    /// - Throws: The termination error, also for a time that the log covers,
    ///   or `CancellationError` if the caller is cancelled.
    func covered(_ time: CMTime) async throws -> Int {
        let id = UUID()
        let processed = branch.processed
        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                let outcome = records.withLock { records -> Result<Int, any Error>? in
                    if let error = records.termination { return .failure(error) }
                    records.coverage.collapse(processed: processed)
                    if let mark = records.coverage.mark(covering: time) { return .success(mark) }
                    if Task.isCancelled { return .failure(CancellationError()) }
                    records.coverageWaiters.append(
                        CoverageWaiter(id: id, time: time, continuation: continuation)
                    )
                    return nil
                }
                if let outcome { continuation.resume(with: outcome) }
            }
        } onCancel: {
            let waiter = records.withLock { records -> CoverageWaiter? in
                guard let index = records.coverageWaiters.firstIndex(where: { $0.id == id })
                else { return nil }
                return records.coverageWaiters.remove(at: index)
            }
            waiter?.continuation.resume(throwing: CancellationError())
        }
    }

    private func record(_ kind: CoverageLog.Kind, _ time: CMTime, mark: Int) {
        let processed = branch.processed
        let ready = records.withLock { records -> [(CheckedContinuation<Int, any Error>, Int)] in
            records.coverage.append(kind, time, mark: mark)
            records.coverage.collapse(processed: processed)
            var ready: [(CheckedContinuation<Int, any Error>, Int)] = []
            records.coverageWaiters.removeAll { waiter in
                guard let mark = records.coverage.mark(covering: waiter.time) else { return false }
                ready.append((waiter.continuation, mark))
                return true
            }
            return ready
        }
        for (continuation, mark) in ready { continuation.resume(returning: mark) }
    }

    /// Ends every wait on the records with an error, and rejects later waits.
    func terminate(_ error: any Error) {
        let (waiters, tickets) = records.withLock { records in
            if records.termination == nil { records.termination = error }
            defer {
                records.coverageWaiters.removeAll()
                records.tickets.removeAll()
            }
            return (records.coverageWaiters, Array(records.tickets.values))
        }
        for waiter in waiters { waiter.continuation.resume(throwing: error) }
        for ticket in tickets { ticket.fulfill(.failure(error)) }
    }

    // MARK: Sending

    /// Converts and sends one assigned source buffer.
    func send(_ timed: TimedAudioBuffer) async throws {
        let conversion = try converter.convertSegments(timed)
        var labels = Labels(count: conversion.buffers.count, sourceEnd: timed.endTime)
        if let ended = conversion.ended { try await send(ended, labels: &labels) }
        if let start = conversion.started { record(.gap, start, mark: branch.sent) }
        for audio in conversion.output {
            let mark = try await branch.send(labels.item(audio))
            record(.output, min(audio.endTime, timed.endTime), mark: mark)
        }
        if conversion.buffers.isEmpty { branch.advance(sourceEnd: timed.endTime) }
    }

    /// Emits the frames that the converter holds.
    func flush(sourceEnd: CMTime) async throws {
        guard let ended = try converter.flushSegment() else {
            branch.advance(sourceEnd: sourceEnd)
            return
        }
        var labels = Labels(count: ended.output.count, sourceEnd: sourceEnd)
        try await send(ended, labels: &labels)
        if ended.output.isEmpty { branch.advance(sourceEnd: sourceEnd) }
    }

    /// Emits the frames that the converter holds, without waiting for the branch's capacity.
    ///
    /// Call this method where the analyzer assigns work, while no assigned work is pending,
    /// so that nothing else uses the converter.
    /// Input that arrives later starts a new segment.
    /// - Returns: The mark after the frames, or `nil` when the converter held none.
    func flushNow() throws -> Int? {
        guard !branch.isFinished, let sourceEnd = assignedEnd,
            let ended = try converter.flushSegment()
        else { return nil }
        var labels = Labels(count: ended.output.count, sourceEnd: sourceEnd)
        for audio in ended.output {
            let mark = try branch.sendNow(labels.item(audio))
            record(.output, min(audio.endTime, ended.sourceEnd), mark: mark)
        }
        let mark = branch.sent
        record(.flush, ended.sourceEnd, mark: mark)
        return ended.output.isEmpty ? nil : mark
    }

    /// Sends the flush output of a segment, then records that the flush completed.
    private func send(_ ended: StreamConverter.SegmentEnd, labels: inout Labels) async throws {
        for audio in ended.output {
            let mark = try await branch.send(labels.item(audio))
            record(.output, min(audio.endTime, ended.sourceEnd), mark: mark)
        }
        record(.flush, ended.sourceEnd, mark: branch.sent)
    }

    /// Labels the buffers of one send with the source end that the branch's time waits use.
    ///
    /// The last buffer carries the source end of the send, and each other buffer its own end.
    private struct Labels {
        let count: Int
        let sourceEnd: CMTime
        var index = 0

        mutating func item(_ audio: TimedAudioBuffer) -> AudioBranch.Item {
            defer { index += 1 }
            let end = index == count - 1 ? max(sourceEnd, audio.endTime) : audio.endTime
            return AudioBranch.Item(audio: audio, sourceEnd: end)
        }
    }
}

/// The record of which source times a branch's output covers.
///
/// An entry for mark `m` states facts about every buffer sent after `m`.
/// An output or a flush that covers through `C` means that every such buffer starts
/// at or after `C`, and it satisfies a time `T <= C`.
/// A gap, for the start `S` of a segment, satisfies only `T < S`:
/// no sample arrives before `S`, but the segment's own sample at `S` is still to come.
/// The facts at one mark merge into one entry, so a run of segments without output
/// does not grow the log.
/// Entries whose mark the consumer has processed collapse into one bound.
struct CoverageLog {
    enum Kind: Equatable, Sendable {
        /// The branch accepted an output buffer.
        /// The time is its end, capped by the source end of its segment.
        case output
        /// A flush completed. The time is the source end of its segment.
        case flush
        /// A segment started. The time is its start.
        case gap
    }

    struct Entry: Equatable, Sendable {
        let mark: Int
        /// The latest time through which an output or flush at this mark covers the source.
        var through: CMTime?
        /// The latest start of a segment at this mark.
        var before: CMTime?

        init(mark: Int, through: CMTime? = nil, before: CMTime? = nil) {
            self.mark = mark
            self.through = through
            self.before = before
        }

        func satisfies(_ target: CMTime) -> Bool {
            through.map { target <= $0 } == true || before.map { target < $0 } == true
        }

        /// Adds the facts of another entry, keeping the greatest end and the greatest start.
        func merged(with other: Entry) -> Entry {
            Entry(
                mark: max(mark, other.mark),
                through: Self.latest(through, other.through),
                before: Self.latest(before, other.before)
            )
        }

        private static func latest(_ lhs: CMTime?, _ rhs: CMTime?) -> CMTime? {
            guard let lhs, let rhs else { return lhs ?? rhs }
            return max(lhs, rhs)
        }
    }

    /// The entries that have not collapsed, in the order of their marks.
    private(set) var entries: [Entry] = []
    /// The collapsed entries, whose mark is processed.
    private var bound: Entry?
    /// The latest time of an output or flush entry.
    private var emittedEnd: CMTime?
    /// Whether the branch has accepted an output buffer.
    private var hasOutput = false
    /// The mark of the latest entry.
    private(set) var lastMark = 0

    /// The time through which the output covers the source,
    /// or `nil` until the branch has accepted an output buffer.
    var lastEmittedEnd: CMTime? { hasOutput ? emittedEnd : nil }

    mutating func append(_ kind: Kind, _ time: CMTime, mark: Int) {
        let entry =
            kind == .gap ? Entry(mark: mark, before: time) : Entry(mark: mark, through: time)
        if let last = entries.last, last.mark == mark {
            entries[entries.count - 1] = last.merged(with: entry)
        } else {
            entries.append(entry)
        }
        lastMark = max(lastMark, mark)
        if kind == .output { hasOutput = true }
        if kind != .gap { emittedEnd = max(emittedEnd ?? time, time) }
    }

    /// Collapses the entries whose mark the consumer has processed.
    mutating func collapse(processed: Int) {
        while let first = entries.first, first.mark <= processed {
            entries.removeFirst()
            bound = bound.map { $0.merged(with: first) } ?? first
        }
    }

    /// The mark of the first entry that satisfies a time, or `nil` when none does.
    ///
    /// A time that the collapsed bound satisfies gets the bound's mark, which is processed.
    func mark(covering time: CMTime) -> Int? {
        if let bound, bound.satisfies(time) { return bound.mark }
        return entries.first { $0.satisfies(time) }?.mark
    }
}

/// A settlement that a request captured, which a later settlement cannot replace.
final class SettlementTicket: Sendable {
    private struct State {
        var result: Result<BranchInput.Settlement, any Error>?
        var waiters: [UUID: CheckedContinuation<BranchInput.Settlement, any Error>] = [:]
    }
    private let state = Mutex(State())

    /// The number of callers that wait for the outcome, for tests.
    var waiterCount: Int { state.withLock { $0.waiters.count } }

    /// Records the outcome once, and resumes the waits for it.
    func fulfill(_ result: Result<BranchInput.Settlement, any Error>) {
        let waiters = state.withLock { state -> [CheckedContinuation<BranchInput.Settlement, any Error>] in
            guard state.result == nil else { return [] }
            state.result = result
            defer { state.waiters.removeAll() }
            return Array(state.waiters.values)
        }
        for waiter in waiters { waiter.resume(with: result) }
    }

    /// The captured settlement, once its assignment has settled.
    /// - Throws: The termination error, or `CancellationError` if the caller is cancelled.
    func value() async throws -> BranchInput.Settlement {
        let id = UUID()
        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                let outcome = state.withLock { state -> Result<BranchInput.Settlement, any Error>? in
                    if let result = state.result { return result }
                    if Task.isCancelled { return .failure(CancellationError()) }
                    state.waiters[id] = continuation
                    return nil
                }
                if let outcome { continuation.resume(with: outcome) }
            }
        } onCancel: {
            state.withLock { $0.waiters.removeValue(forKey: id) }?
                .resume(throwing: CancellationError())
        }
    }
}
