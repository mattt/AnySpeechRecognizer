import AVFoundation
import CoreMedia
import Foundation

/// Drives one speaker diarizer through its public executor.
///
/// The engine follows ``ExecutorEngine``: it owns one input branch,
/// validates every result before publishing it, and serializes finalization.
actor DiarizationEngine: AnalysisEngine {
    nonisolated var id: ObjectIdentifier { binding.id }
    nonisolated let binding: ModuleBinding
    let member: DiarizationMember
    let executor: any SpeakerDiarizationExecutor
    let options: SpeechAnalyzer.Options?
    let events: EngineEvents
    private var branch: AudioBranch?
    /// The time through which the published results are final.
    private var finalization: CMTime?
    /// The latest time of a request that the executor has completed.
    private var finalizedThrough: CMTime?
    private(set) var closed = false
    private(set) var queue = FinalizationQueue()

    init(
        binding: ModuleBinding,
        member: DiarizationMember,
        options: SpeechAnalyzer.Options?,
        events: EngineEvents
    ) {
        self.binding = binding
        self.member = member
        self.executor = member.model.makeExecutor()
        self.options = options
        self.events = events
    }

    func inputFormat(considering natural: AVAudioFormat?) async -> AVAudioFormat {
        let formats = await member.model.compatibleAudioFormats(for: member.request)
        if let natural,
            formats.contains(where: {
                $0.sampleRate == natural.sampleRate && $0.channelCount == natural.channelCount
                    && $0.commonFormat == natural.commonFormat
                    && $0.isInterleaved == natural.isInterleaved
            })
        {
            return natural
        }
        return formats.first ?? AudioFormats.monoFloat16k
    }

    func prepare(format: AVAudioFormat, context: AnalysisContext) async throws {
        let model = member.model
        try member.request.validate(for: model.capabilities)
        if case .unavailable(let reason) = await model.availability(for: member.request) {
            throw SpeechRecognitionError.unavailable(reason, modelID: model.modelID)
        }
        try Task.checkCancellation()
        try await executor.prepare(
            SpeakerDiarizationPreparation(
                request: member.request,
                audioFormat: format,
                options: options
            )
        )
    }

    func run(_ branch: AudioBranch) async throws {
        self.branch = branch
        let id = id
        let events = events
        let (ranges, continuation) = AsyncStream<CMTimeRange?>.makeStream(
            bufferingPolicy: .bufferingNewest(1)
        )
        let forwarding = Task {
            for await range in ranges { await events.volatileRangeChanged(id, range) }
        }
        defer {
            continuation.finish()
            forwarding.cancel()
        }
        let sink = SpeakerDiarizationResultSink(
            publish: { [weak self] result in
                guard let self else { throw CancellationError() }
                try await self.publish(result)
            },
            volatile: { continuation.yield($0) }
        )
        do {
            try await executor.analyze(SpeechAnalysisInput(branch: branch), results: sink)
        } catch let error where error is CancellationError && closed {
            // Finishing after a time cancels the executor, which can end analysis this way.
            // That is the end that the caller asked for, not a session failure.
        }
        // If analysis throws another error, the analyzer fails and ends the branch with it.
        branch.consumerStopped()
    }

    private func publish(_ result: SpeakerDiarizer.Result) async throws {
        guard !closed else { throw CancellationError() }
        do {
            try validate(result)
            try member.deliver(result)
            finalization = max(
                finalization ?? result.resultsFinalizationTime,
                result.resultsFinalizationTime
            )
        } catch {
            await events.fail(error)
            throw error
        }
    }

    /// Checks result timing, segment containment and order, and speaker identifiers.
    private func validate(_ result: SpeakerDiarizer.Result) throws {
        let range = result.range
        // Converted timestamps can round past the source input by part of a frame.
        let tolerance = CMTime(value: 1, timescale: 1000)
        guard range.isValid, range.start.isNumeric, range.duration.isNumeric,
            range.duration >= .zero, range.start >= .zero,
            result.resultsFinalizationTime.isNumeric,
            let pulled = branch?.pulledThrough, range.end <= pulled + tolerance,
            finalization.map({ range.start >= $0 && result.resultsFinalizationTime >= $0 })
                ?? true,
            !result.isFinal || result.resultsFinalizationTime >= range.end
        else {
            throw SpeechRecognitionError.invalidResult(
                "A diarization result has invalid, overlapping, or unfinalized source timing."
            )
        }
        let maximum = member.model.capabilities.maximumSpeakerCount
        var previous: CMTime?
        for segment in result.segments {
            let segmentRange = segment.range
            guard segmentRange.isValid, segmentRange.start.isNumeric,
                segmentRange.duration.isNumeric, segmentRange.duration >= .zero,
                segmentRange.start >= range.start, segmentRange.end <= range.end,
                previous.map({ segmentRange.start >= $0 }) ?? true,
                (0 ..< maximum).contains(segment.speaker.id)
            else {
                throw SpeechRecognitionError.invalidResult(
                    "A diarization segment is outside its result, out of order, "
                        + "or has an unknown speaker."
                )
            }
            previous = segmentRange.start
        }
    }

    func waitUntilConsumed(through time: CMTime, branch: AudioBranch) async throws {
        try await branch.waitUntilPulled(through: time)
    }

    func finalize(through time: CMTime, branch: AudioBranch) async throws {
        let executor = executor
        let events = events
        // The request waits for its input before it enters the queue,
        // so a request for later audio does not hold the requests after it.
        try await branch.waitUntilProcessed(through: time)
        let task = queue.enqueue { [weak self] in
            guard let self, try await self.needsFinalization(through: time) else { return }
            try await FinalizationQueue.reportingFailure(to: events) {
                try await executor.finalize(through: time)
            }
            try await self.recordFinalization(through: time)
        }
        try await FinalizationQueue.wait(for: task)
    }

    /// - Throws: `CancellationError` if a finish stopped the executor first,
    ///   which can then return without the results.
    private func recordFinalization(through time: CMTime) throws {
        guard !closed else { throw CancellationError() }
        finalizedThrough = max(finalizedThrough ?? time, time)
    }

    /// Whether the executor has read input that is not final through a time.
    /// - Throws: `CancellationError` if the session ended before a finalization through the time.
    private func needsFinalization(through time: CMTime) throws -> Bool {
        // A module that is added after the last input reads nothing.
        guard let branch, branch.pulled > 0 else { return false }
        // Requests whose input arrives together can enter the queue in any order.
        if let finalizedThrough, closed ? finalizedThrough >= time : finalizedThrough > time {
            return false
        }
        guard !closed else { throw CancellationError() }
        return finalization.map { $0 <= time } ?? true
    }

    func cancelAnalysis(before time: CMTime) async { await executor.cancelAnalysis(before: time) }

    /// Diarization ignores contextual strings.
    func setContext(_ context: AnalysisContext) async throws {}

    func finishThroughEndOfInput(end: CMTime?, branch: AudioBranch, run: Task<Void, Never>)
        async throws
    {
        // No input arrives after `end`, so a finalization of later audio cannot complete.
        // The branch also rejects a wait that starts later.
        branch.failWaits(after: end)
        if let end {
            // The frames that the converter held have the source end of the buffer before them,
            // so the finalization's wait for that time does not include them.
            try await branch.waitUntilProcessed(mark: branch.sent)
            try await finalize(through: end, branch: branch)
        }
        branch.finish()
        await run.value
        guard !closed else { return }
        closed = true
        binding.finish(nil, false)
    }

    func finish(after time: CMTime, branch: AudioBranch, run: Task<Void, Never>) async throws {
        try await branch.waitUntilPulled(through: time)
        await close(branch, run: run)
    }

    func close(_ branch: AudioBranch, run: Task<Void, Never>) async {
        if !closed {
            closed = true
            binding.finish(nil, false)
            // Input ends before the wait for the executor's cancellation: an executor whose
            // analysis returns during that wait has then stopped at the end of input.
            branch.finish()
            await executor.cancel()
            run.cancel()
        }
        await run.value
    }

    func cancel(error: (any Error)?) async {
        if !closed {
            closed = true
            binding.finish(error, error == nil)
        }
        await executor.cancel()
    }
}
