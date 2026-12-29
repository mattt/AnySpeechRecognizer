import AVFoundation
import CoreMedia
import Foundation
import Speech
import Synchronization

/// Callbacks from an engine to its analyzer.
struct EngineEvents: Sendable {
    /// Fails the session. Must not wait for the engine's run task.
    let fail: @Sendable (any Error) async -> Void
    /// Reports an engine's volatile range, or `nil` when none remains.
    let volatileRangeChanged: @Sendable (ObjectIdentifier, CMTimeRange?) async -> Void
}

/// A module change removed every module that a request was for, so the request cannot complete.
struct ModulesRemoved: Error {}

/// Runs one or more modules on one input branch.
protocol AnalysisEngine: AnyObject, Sendable {
    nonisolated var id: ObjectIdentifier { get }
    /// Chooses the branch format, preferring the source format when the backend accepts it.
    func inputFormat(considering natural: AVAudioFormat?) async throws -> AVAudioFormat
    /// Validates configuration and loads local resources.
    func prepare(format: AVAudioFormat, context: AnalysisContext) async throws
    /// Consumes the branch until it ends.
    func run(_ branch: AudioBranch) async throws
    /// Returns when the engine has consumed input through `time`.
    func waitUntilConsumed(through time: CMTime, branch: AudioBranch) async throws
    /// Returns when results through `time` are final.
    func finalize(through time: CMTime, branch: AudioBranch) async throws
    /// Requests that analysis skip audio before a time.
    func cancelAnalysis(before time: CMTime) async
    /// Applies new context.
    func setContext(_ context: AnalysisContext) async throws
    /// Finalizes through `end`, ends input, waits for analysis, and closes results.
    func finishThroughEndOfInput(end: CMTime?, branch: AudioBranch, run: Task<Void, Never>)
        async throws
    /// Stops after `time` without finalizing, and closes results.
    func finish(after time: CMTime, branch: AudioBranch, run: Task<Void, Never>) async throws
    /// Ends input, stops without finalizing, and closes results, unless the engine is closed.
    func close(_ branch: AudioBranch, run: Task<Void, Never>) async
    /// Stops work and closes results with an error, or discards them when `error` is `nil`.
    func cancel(error: (any Error)?) async
}

/// Serializes finalization requests so each waits for the previous one.
///
/// A cancelled request keeps its place: it still ends after the previous request,
/// so that the next request cannot start early, but it does not run its work.
/// A caller that must not wait for the previous request ends its own wait
/// with ``wait(for:)``.
struct FinalizationQueue {
    private var tail: Task<Void, any Error>?
    /// The number of requests so far, for tests.
    private(set) var count = 0

    mutating func enqueue(_ body: @escaping @Sendable () async throws -> Void) -> Task<
        Void, any Error
    > {
        let previous = tail
        let task = Task {
            _ = await previous?.result
            try Task.checkCancellation()
            try await body()
        }
        tail = task
        count += 1
        return task
    }

    /// Runs an executor's finalization, and fails the session when it throws.
    ///
    /// A cancelled caller has stopped waiting for the request, and the next request ignores
    /// its result, so the request reports the failure itself.
    static func reportingFailure(
        to events: EngineEvents,
        _ finalize: @Sendable () async throws -> Void
    ) async throws {
        do {
            try await finalize()
        } catch {
            if !(error is CancellationError) { await events.fail(error) }
            throw error
        }
    }

    /// Waits for a request. Cancelling the caller cancels the request and ends the wait,
    /// without waiting for the requests before it.
    static func wait(for task: Task<Void, any Error>) async throws {
        try await withTaskCancellationHandler {
            try await CancellableWait.value(of: task)
        } onCancel: {
            task.cancel()
        }
    }
}

/// Drives one model-backed module through its public executor.
actor ExecutorEngine: AnalysisEngine {
    nonisolated var id: ObjectIdentifier { binding.id }
    nonisolated let binding: ModuleBinding
    let model: any SpeechRecognitionModel
    let request: SpeechRecognitionRequest
    let executor: any SpeechRecognitionExecutor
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
        model: any SpeechRecognitionModel,
        request: SpeechRecognitionRequest,
        options: SpeechAnalyzer.Options?,
        events: EngineEvents
    ) {
        self.binding = binding
        self.model = model
        self.request = request
        self.executor = model.makeExecutor()
        self.options = options
        self.events = events
    }

    func inputFormat(considering natural: AVAudioFormat?) async -> AVAudioFormat {
        let formats = await model.compatibleAudioFormats(for: request)
        if let natural, formats.contains(where: { Self.matches($0, natural) }) { return natural }
        return formats.first ?? AudioFormats.monoFloat16k
    }

    private static func matches(_ lhs: AVAudioFormat, _ rhs: AVAudioFormat) -> Bool {
        lhs.sampleRate == rhs.sampleRate && lhs.channelCount == rhs.channelCount
            && lhs.commonFormat == rhs.commonFormat && lhs.isInterleaved == rhs.isInterleaved
    }

    func prepare(format: AVAudioFormat, context: AnalysisContext) async throws {
        try request.validate(for: model.capabilities)
        if case .unavailable(let reason) = await model.availability(for: request) {
            throw SpeechRecognitionError.unavailable(reason, modelID: model.modelID)
        }
        try Task.checkCancellation()
        try await executor.prepare(
            SpeechRecognitionPreparation(
                request: request,
                audioFormat: format,
                context: context,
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
        let sink = SpeechRecognitionResultSink(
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

    private func publish(_ result: SpeechRecognitionResult) async throws {
        guard !closed else { throw CancellationError() }
        do {
            try validate(result)
            try binding.deliver(result)
            finalization = max(
                finalization ?? result.resultsFinalizationTime,
                result.resultsFinalizationTime
            )
        } catch {
            await events.fail(error)
            throw error
        }
    }

    private func validate(_ result: SpeechRecognitionResult) throws {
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
                "A result has invalid, overlapping, or unfinalized source timing."
            )
        }
        try validateTiming(in: result.text, range: range)
        for alternative in result.alternatives { try validateTiming(in: alternative, range: range) }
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

    func setContext(_ context: AnalysisContext) async throws {
        try await executor.setContext(context)
    }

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

/// Drives every Apple-backed module of one analyzer with one native analyzer.
actor NativeEngine: AnalysisEngine {
    nonisolated var id: ObjectIdentifier { ObjectIdentifier(self) }
    /// Finds the best installed format for modules.
    typealias FormatQuery =
        @Sendable ([any Speech.SpeechModule], AVAudioFormat?) async ->
        AVAudioFormat?
    private(set) var members: [(binding: ModuleBinding, member: NativeMember)]
    private let options: Speech.SpeechAnalyzer.Options?
    private let events: EngineEvents
    private var findFormat: FormatQuery = {
        await Speech.SpeechAnalyzer.bestAvailableAudioFormat(compatibleWith: $0, considering: $1)
    }
    /// Replaces the modules of Speech's analyzer.
    typealias ModuleReplacement =
        @Sendable (
            Speech.SpeechAnalyzer, [any Speech.SpeechModule]
        ) async throws -> Void
    private var replaceModules: ModuleReplacement = { try await $0.setModules($1) }
    private(set) var analyzer: Speech.SpeechAnalyzer?
    private(set) var forwarders: [ObjectIdentifier: Task<Void, Never>] = [:]
    private var volatileTask: Task<Void, Never>?
    /// Whether the engine has finished or was cancelled.
    private(set) var closed = false
    /// Whether the engine has asked Speech to finish.
    /// Speech ignores a change of the modules of a finished analyzer,
    /// so from then on the engine adds no module.
    private var speechFinishes = false
    /// Whether Speech's analyzer has finished.
    private var speechFinished: Bool { speechFinish.value.withLock { $0 } }
    /// Records Speech's finish where its call returns, before the engine's actor gets the answer.
    private let speechFinish = EndFlag()
    /// Whether Speech's analysis has thrown an error after the finish.
    private var analysisFailed = false
    /// Whether the engine has cancelled Speech's analyzer, which then answers a finalization
    /// also when it has discarded the results.
    private var speechCancelled = false
    private var cancelled = false
    /// The input that the engine reads, once analysis has started.
    private var branch: AudioBranch?
    /// The number of buffers that the engine had read when a change added a module.
    private var pulledBeforeModule: [ObjectIdentifier: Int] = [:]
    /// Whether a module had results of a removed module that were not final
    /// when the last removal ended.
    /// Speech's volatile range alone does not tell this:
    /// a late result of a removed module can raise it again.
    private var hasTakenOverResults = false
    /// The wait for the analysis of Speech's analyzer, which the engine's cancellation ends.
    private var analysisWait: CancellableWait?
    private var consumedThrough: CMTime?
    private var consumptionWaiters: [(CMTime, CheckedContinuation<Void, any Error>)] = []

    init(
        members: [(binding: ModuleBinding, member: NativeMember)],
        options: Speech.SpeechAnalyzer.Options?,
        events: EngineEvents
    ) {
        self.members = members
        self.options = options
        self.events = events
    }

    /// Runs Speech's analyzer on one input segment until it has read the segment.
    typealias Analysis = @Sendable (Speech.SpeechAnalyzer, NativeInput) async throws -> Void
    private var analyzeSpeech: Analysis = { _ = try await $0.analyzeSequence($1) }
    /// Finalizes the results of Speech's analyzer through a time.
    typealias Finalization = @Sendable (Speech.SpeechAnalyzer, CMTime) async throws -> Void
    private var finalizeSpeech: Finalization = { try await $0.finalize(through: $1) }
    /// Finalizes all input of Speech's analyzer and finishes it.
    typealias FinishThroughEndOfInput = @Sendable (Speech.SpeechAnalyzer) async throws -> Void
    private var finishSpeechThroughEndOfInput: FinishThroughEndOfInput = {
        try await $0.finalizeAndFinishThroughEndOfInput()
    }
    /// Finishes Speech's analyzer after a time.
    typealias FinishAfter = @Sendable (Speech.SpeechAnalyzer, CMTime) async throws -> Void
    private var finishSpeechAfter: FinishAfter = { try await $0.finish(after: $1) }
    /// The waits for Speech's answers, which end when the engine is cancelled.
    private var speechWaits: [Int: Task<Void, any Error>] = [:]
    private var speechWaitCount = 0
    /// The requests that Speech has not answered.
    private var speechRequests: [Int: @Sendable () async throws -> Void] = [:]
    /// A finalization or finish that has not ended.
    private struct ModuleRequest {
        /// The modules that the request is for: one of them must stay.
        let ids: Set<ObjectIdentifier>
        let work: Task<Void, any Error>
        /// Whether the request waits for Speech, which might answer only if a module has audio.
        var isInSpeech = false
    }
    private var moduleRequests: [Int: ModuleRequest] = [:]
    private var moduleRequestCount = 0
    /// The call that finishes Speech's analyzer, once it has started.
    private var speechFinishCall: Task<Void, any Error>?
    /// How long an error of Speech's analysis waits for the answer to the finish.
    private var speechFinishLimit: Duration = .seconds(5)
    /// Reads the volatile range of Speech's analyzer.
    typealias VolatileRangeQuery = @Sendable (Speech.SpeechAnalyzer) async -> CMTimeRange?
    private var findVolatileRange: VolatileRangeQuery = { await $0.volatileRange }
    /// The last call to Speech's analyzer, for tests.
    private(set) var lastSpeechCall: Task<Void, any Error>?

    /// Replaces Speech's calls, for tests.
    func use(
        findFormat: FormatQuery? = nil,
        replaceModules: ModuleReplacement? = nil,
        analyze: Analysis? = nil,
        finalize: Finalization? = nil,
        finishThroughEndOfInput: FinishThroughEndOfInput? = nil,
        finishAfter: FinishAfter? = nil,
        finishLimit: Duration? = nil,
        findVolatileRange: VolatileRangeQuery? = nil
    ) {
        if let analyze { analyzeSpeech = analyze }
        if let finalize { finalizeSpeech = finalize }
        if let findFormat { self.findFormat = findFormat }
        if let replaceModules { self.replaceModules = replaceModules }
        if let finishThroughEndOfInput { finishSpeechThroughEndOfInput = finishThroughEndOfInput }
        if let finishAfter { finishSpeechAfter = finishAfter }
        if let finishLimit { speechFinishLimit = finishLimit }
        if let findVolatileRange { self.findVolatileRange = findVolatileRange }
    }

    private var natives: [any Speech.SpeechModule] { members.map(\.member.module) }
    private var memberIDs: Set<ObjectIdentifier> { Set(members.map(\.binding.id)) }

    func inputFormat(considering natural: AVAudioFormat?) async throws -> AVAudioFormat {
        try await inputFormat(for: natives, considering: natural)
    }

    /// Finds a format for modules, or throws the reason that Speech has none.
    /// Call this before Speech receives a module, which can start a download of its assets.
    private func inputFormat(
        for modules: [any Speech.SpeechModule],
        considering natural: AVAudioFormat?
    ) async throws -> AVAudioFormat {
        guard let format = await findFormat(modules, natural) else {
            // Speech's own error says why it does not support a module.
            for module in modules
            where await Speech.AssetInventory.status(forModules: [module]) == .unsupported {
                try await Speech.SpeechAnalyzer(modules: [module]).prepareToAnalyze(in: natural)
            }
            // Do not ask Speech to prepare a module without assets to get its error:
            // on macOS 27, that also starts a download of the assets.
            throw SpeechRecognitionError.missingAssets(
                "Install Apple Speech assets with AssetInventory before analysis."
            )
        }
        return format
    }

    func prepare(format: AVAudioFormat, context: AnalysisContext) async throws {
        try Task.checkCancellation()
        guard !closed else { throw CancellationError() }
        let analyzer = Speech.SpeechAnalyzer(modules: natives, options: options)
        let (stream, continuation) = AsyncStream<CMTimeRange?>.makeStream(
            bufferingPolicy: .bufferingNewest(1)
        )
        await analyzer.setVolatileRangeChangedHandler { range, _, _ in
            continuation.yield(range.duration > .zero ? range : nil)
        }
        let events = events
        let id = id
        volatileTask = Task {
            for await range in stream { await events.volatileRangeChanged(id, range) }
        }
        try await analyzer.setContext(context)
        try await analyzer.prepareToAnalyze(in: format)
        // A cancellation during the wait above did not find Speech's analyzer.
        guard !closed else {
            await analyzer.cancelAndFinishNow()
            throw CancellationError()
        }
        self.analyzer = analyzer
        for (binding, member) in members { startForwarding(binding, member) }
    }

    private func startForwarding(_ binding: ModuleBinding, _ member: NativeMember) {
        let events = events
        forwarders[binding.id] = Task { [weak self] in
            do {
                try await member.forward()
                binding.finish(nil, false)
            } catch {
                guard let self, await !self.closed else { return }
                binding.finish(error, false)
                await events.fail(error)
            }
        }
    }

    /// Runs one native analysis per input operation.
    ///
    /// Apple's analyzer can hold the end of an open input sequence until more input arrives,
    /// so each package input operation ends its native sequence.
    /// A new native sequence starts only when audio arrives.
    func run(_ branch: AudioBranch) async throws {
        guard let analyzer else { throw CancellationError() }
        self.branch = branch
        while true {
            let first: TimedAudioBuffer
            switch try await branch.pull(observingBoundaries: true) {
            case .audio(let audio): first = audio
            case .boundary:
                // The engine can get the end of an input operation without its audio.
                if let end = branch.pulledThrough { markConsumed(through: end) }
                continue
            case .end: return
            }
            let segment = NativeInput(branch: branch, first: first)
            do {
                try await analyze(segment, with: analyzer)
            } catch {
                // Speech can close the connection to its service while it finishes,
                // for example if it was preparing for audio after a gap in the start times.
                // The analysis then throws, also when the finish succeeds.
                // Another error can mean that results are missing, so it fails the session.
                guard Self.isClosedConnection(error), await speechFinishSucceeds()
                else { throw error }
                // Speech does not process the audio that it has read,
                // so the finalizations that wait for that audio end here.
                analysisFailed = true
                branch.finish(throwing: CancellationError())
                return
            }
            repeatSpeechRequests()
            // The input can end after the segment's audio:
            // the last source buffer can start after a gap and give no converted frames.
            markConsumed(through: max(segment.end, branch.pulledThrough ?? segment.end))
            if segment.reachedEnd { return }
        }
    }

    /// Runs Speech's analyzer on one input segment.
    ///
    /// Speech's analysis can stay suspended after its analyzer is cancelled,
    /// for example while Speech prepares for audio after a gap in the start times,
    /// so the cancellation of the engine ends the wait for it.
    /// The task that stays behind holds Speech's analyzer and the segment,
    /// and nothing uses its result.
    private func analyze(_ segment: NativeInput, with analyzer: Speech.SpeechAnalyzer) async throws {
        guard !cancelled else { throw CancellationError() }
        let analyzeSpeech = analyzeSpeech
        let analysis = Task { try await analyzeSpeech(analyzer, segment) }
        let wait = CancellableWait()
        analysisWait = wait
        defer { analysisWait = nil }
        try await withTaskCancellationHandler {
            try await wait.wait(for: analysis)
        } onCancel: {
            analysis.cancel()
        }
    }

    /// Whether an error says that the connection to Speech's service is closed.
    private static func isClosedConnection(_ error: any Error) -> Bool {
        let error = error as NSError
        return error.domain == NSCocoaErrorDomain && error.code == NSXPCConnectionInvalid
    }

    /// Whether Speech has finished without an error.
    ///
    /// Speech's analysis can throw its error before Speech answers the finish that caused it.
    /// The wait for the answer has a limit, because Speech can also leave it out.
    private func speechFinishSucceeds() async -> Bool {
        guard let speechFinishCall, !speechFinished, !cancelled else { return speechFinished }
        let wait = CancellableWait()
        analysisWait = wait
        let limit = Task { [speechFinishLimit] in
            try await Task.sleep(for: speechFinishLimit)
            wait.cancel()
        }
        defer {
            limit.cancel()
            analysisWait = nil
        }
        try? await wait.wait(for: speechFinishCall)
        return speechFinished
    }

    private func markConsumed(through end: CMTime) {
        consumedThrough = max(consumedThrough ?? end, end)
        let ready = consumptionWaiters.filter { $0.0 <= end }
        consumptionWaiters.removeAll { $0.0 <= end }
        for (_, waiter) in ready { waiter.resume() }
    }

    /// Waits until a native analysis that read input through `time` has returned.
    func waitUntilConsumed(through time: CMTime, branch: AudioBranch) async throws {
        if let consumedThrough, consumedThrough >= time { return }
        guard !closed else { throw CancellationError() }
        try await withCheckedThrowingContinuation { consumptionWaiters.append((time, $0)) }
    }

    private func failConsumptionWaiters() {
        let waiters = consumptionWaiters
        consumptionWaiters.removeAll()
        for (_, waiter) in waiters { waiter.resume(throwing: CancellationError()) }
    }

    /// Finalizes results through a source time that the engine has read.
    ///
    /// The branch, and not Speech, waits for the time.
    /// Speech waits for the sample that starts at a time,
    /// so at the end of the audio it would wait for a sample that might never come.
    /// It can also leave a request without an answer, until later audio arrives,
    /// if the request arrives before Speech asks for the buffer
    /// after the one that contains the time.
    /// - Throws: ``ModulesRemoved`` if a change removes every module of the request.
    func finalize(through time: CMTime, branch: AudioBranch) async throws {
        guard let analyzer, !cancelled else { throw CancellationError() }
        let finalizeSpeech = finalizeSpeech
        try await untilRemoved { engine, request in
            guard let speechTime = try await engine.speechTime(for: time, in: branch) else {
                // Without this check, a removal during the wait would count as an answer.
                return try Task.checkCancellation()
            }
            // Speech answers a request for results that a finish has already finalized.
            try await engine.callSpeech(for: request) {
                try await finalizeSpeech(analyzer, speechTime)
            }
        }
    }

    /// Performs a request for the engine's modules, until a change removes all of them.
    ///
    /// The removal ends the wait for the input and the wait for Speech,
    /// which might not answer a request without a module that has audio.
    /// If a module without audio stays, the request ends without an error:
    /// that module has no results to finalize.
    /// - Throws: ``ModulesRemoved`` if the engine has no module of the request any more.
    private func untilRemoved(
        _ body: @escaping @Sendable (isolated NativeEngine, _ request: Int) async throws -> Void
    ) async throws {
        guard !members.isEmpty else { throw ModulesRemoved() }
        moduleRequestCount += 1
        let id = moduleRequestCount
        let ids = memberIDs
        let work = Task { try await body(self, id) }
        moduleRequests[id] = ModuleRequest(ids: ids, work: work)
        defer { moduleRequests[id] = nil }
        do {
            try await FinalizationQueue.wait(for: work)
        } catch is CancellationError where moduleRequests[id] == nil {
            guard !cancelled else { throw CancellationError() }
            try Task.checkCancellation()
            if ids.isDisjoint(with: memberIDs) { throw ModulesRemoved() }
        }
    }

    /// Ends the requests of which no module remains.
    private func endRequestsOfRemovedModules() {
        let remaining = memberIDs
        endRequests { $0.ids.isDisjoint(with: remaining) }
    }

    /// Ends the requests that Speech might not answer,
    /// because a change has removed the modules that have audio.
    private func endRequestsWithoutAudio() async {
        guard let branch, moduleRequests.values.contains(where: \.isInSpeech) else { return }
        // The wait throws only if the session ends, which also ends the requests.
        guard let hasAudio = try? await hasAudio(in: branch), !hasAudio else { return }
        endRequests(where: \.isInSpeech)
    }

    private func endRequests(where isEnded: (ModuleRequest) -> Bool) {
        for (id, request) in moduleRequests where isEnded(request) {
            moduleRequests[id] = nil
            request.work.cancel()
        }
    }

    /// Whether Speech's analyzer has read audio while it had one of the engine's modules.
    private func hasReadAudio(from branch: AudioBranch) -> Bool {
        hasReadAudio(from: branch, for: members.map(\.binding))
    }

    private func hasReadAudio(from branch: AudioBranch, for bindings: [ModuleBinding]) -> Bool {
        bindings.contains { branch.pulled > pulledBeforeModule[$0.id] ?? 0 }
    }

    /// Whether Speech's analyzer has audio for one of the engine's modules.
    ///
    /// Without audio, Speech's analyzer has no results to finalize.
    /// It does not answer a finalization or a finish that finalizes,
    /// but it answers a finish after a time.
    ///
    /// A module can also have audio that Speech read before the module's addition:
    /// it takes over the results of another module that are not final
    /// if the configuration of that module covers its own.
    /// The volatile range of Speech's analyzer then contains that audio,
    /// also after the removal of the other module.
    /// - Throws: `CancellationError` if the session ends before Speech reports the range.
    private func hasAudio(in branch: AudioBranch) async throws -> Bool {
        if hasReadAudio(from: branch) { return true }
        guard !cancelled else { throw CancellationError() }
        guard let analyzer, hasTakenOverResults, !speechCancelled else { return false }
        let isVolatile = try await hasVolatileResults(analyzer)
        // The modules and the input can change during the wait.
        return hasTakenOverResults && isVolatile || hasReadAudio(from: branch)
    }

    /// Names the modules of Speech's analyzer again after a removal,
    /// and finds whether one of them has taken over results that are not final.
    ///
    /// A result of a removed module can arrive just after its removal.
    /// Speech's volatile range then keeps the audio of that result,
    /// until a change that names the same modules corrects the range.
    /// The result can also arrive after that change, so a second one checks the first.
    private func takesOverResults(in analyzer: Speech.SpeechAnalyzer) async throws -> Bool {
        for _ in 0 ..< 2 {
            try await replaceModules(analyzer, analyzer.modules)
            guard try await hasVolatileResults(analyzer) else { return false }
        }
        return true
    }

    /// Whether Speech's analyzer has results that are not final.
    /// - Throws: `CancellationError` if the session ends before Speech reports its volatile range.
    private func hasVolatileResults(_ analyzer: Speech.SpeechAnalyzer) async throws -> Bool {
        let findVolatileRange = findVolatileRange
        let isVolatile = Mutex(false)
        try await waitForSpeech(
            Task {
                guard let range = await findVolatileRange(analyzer) else { return }
                isVolatile.withLock { $0 = range.duration > .zero }
            }
        )
        return isVolatile.withLock { $0 }
    }

    /// Waits until Speech has processed input through a source time,
    /// and finds the time to give to Speech for it:
    /// at most the start of the last sample that Speech received.
    /// - Returns: The time, or `nil` if Speech has no audio for a module.
    private func speechTime(for time: CMTime, in branch: AudioBranch) async throws -> CMTime? {
        try await branch.waitUntilProcessed(through: time)
        guard try await hasAudio(in: branch), let end = branch.pulledAudioEnd else { return nil }
        let sample = CMTime(value: 1, timescale: CMTimeScale(branch.format.sampleRate))
        // The sample at the end of one buffer is in the next one, which Speech can already have.
        try await branch.waitUntilProcessed(mark: branch.pulled)
        // The modules can change during the wait.
        return try await hasAudio(in: branch) ? min(time, end - sample) : nil
    }

    /// Calls Speech's analyzer.
    ///
    /// Speech's call can stay suspended after its analyzer is cancelled,
    /// so the wait ends when the caller or the session is cancelled, or the session fails.
    /// The call then reports a later failure, other than `CancellationError`,
    /// to the session itself.
    private func callSpeech(
        for request: Int,
        finishes: Bool = false,
        _ body: @escaping @Sendable () async throws -> Void
    ) async throws {
        guard !cancelled, !speechCancelled else { throw CancellationError() }
        try Task.checkCancellation()
        moduleRequests[request]?.isInSpeech = true
        let events = events
        let call = Task {
            try Task.checkCancellation()
            try await FinalizationQueue.reportingFailure(to: events, body)
        }
        lastSpeechCall = call
        if finishes { speechFinishCall = call }
        speechRequests[request] = body
        defer { speechRequests[request] = nil }
        try await waitForSpeech(call)
    }

    /// Waits for a call to Speech's analyzer, until the caller is cancelled or the session ends.
    private func waitForSpeech(_ call: Task<Void, any Error>) async throws {
        let wait = Task { try await FinalizationQueue.wait(for: call) }
        speechWaitCount += 1
        let id = speechWaitCount
        speechWaits[id] = wait
        defer { speechWaits[id] = nil }
        try await FinalizationQueue.wait(for: wait)
    }

    /// Repeats the requests that Speech has not answered when its input sequence ends.
    ///
    /// Speech can leave a request without an answer if the sequence ends just after the request.
    /// The same request after the end of the sequence gets an answer, and so does the first one.
    private func repeatSpeechRequests() {
        // The first request reports an error of Speech.
        for request in speechRequests.values { Task { try? await request() } }
    }

    func cancelAnalysis(before time: CMTime) async {
        await analyzer?.cancelAnalysis(before: time)
    }

    func setContext(_ context: AnalysisContext) async throws {
        try await analyzer?.setContext(context)
    }

    /// The modules that stay in Speech's analyzer, in the order for its next change.
    ///
    /// Speech moves its last module to the place of a module that it removes,
    /// and it ends the process if a change names the modules that stay in another order.
    /// Its `modules` property has the order that it expects.
    /// Apple does not document this: it is the behavior of macOS 27.0.1.
    /// If the property leaves out a module that stays, the module comes last, as an added one.
    static func inSpeechOrder(
        _ kept: [any Speech.SpeechModule],
        modules: [any Speech.SpeechModule]
    ) -> [any Speech.SpeechModule] {
        let ordered = modules.filter { module in kept.contains { $0 === module } }
        return ordered + kept.filter { module in !ordered.contains { $0 === module } }
    }

    /// Replaces the native modules, keeping the native analyzer's timeline.
    ///
    /// The analyzer removes modules and adds them in two calls:
    /// Speech's recognition service can stop, and the session then fails,
    /// if one call to Speech does both.
    /// - Returns: Whether the engine installed the modules. It does not when it closes first,
    ///   and it adds no module after it has asked Speech to finish.
    @discardableResult
    func setMembers(_ newMembers: [(binding: ModuleBinding, member: NativeMember)]) async throws
        -> Bool
    {
        let removed = members.filter { old in
            !newMembers.contains { $0.binding.id == old.binding.id }
        }
        let added = newMembers.filter { new in !members.contains { $0.binding.id == new.binding.id }
        }
        if analyzer != nil, !added.isEmpty {
            // The engine can close during the query, whose answer then has no meaning.
            do {
                _ = try await inputFormat(for: newMembers.map(\.member.module), considering: nil)
            } catch { if acceptsModules { throw error } }
            guard acceptsModules else { return false }
        }
        var takesOverResults = false
        if let analyzer, !added.isEmpty || !removed.isEmpty {
            let kept = members.filter { old in
                newMembers.contains { $0.binding.id == old.binding.id }
            }
            do {
                let staying = await Self.inSpeechOrder(
                    kept.map(\.member.module),
                    modules: analyzer.modules
                )
                try await replaceModules(analyzer, staying + added.map(\.member.module))
                // This matters only if no module that stays has read audio itself.
                if added.isEmpty, !kept.isEmpty, let branch,
                    !hasReadAudio(from: branch, for: kept.map(\.binding))
                {
                    takesOverResults = try await self.takesOverResults(in: analyzer)
                }
            } catch { if acceptsModules { throw error } }
        }
        // Speech can have finished before the change reached it.
        if !added.isEmpty, !acceptsModules { return false }
        // The engine keeps no module that it does not install: the analyzer can release it,
        // and a later module can then have the same identifier.
        if !closed {
            for (binding, _) in removed { pulledBeforeModule[binding.id] = nil }
            for (binding, _) in added { pulledBeforeModule[binding.id] = branch?.pulled ?? 0 }
            members = newMembers
            if !removed.isEmpty { hasTakenOverResults = takesOverResults }
            endRequestsOfRemovedModules()
            if analyzer != nil {
                for (binding, member) in added { startForwarding(binding, member) }
            }
            if !removed.isEmpty { await endRequestsWithoutAudio() }
        }
        for (binding, _) in removed {
            await forwarders.removeValue(forKey: binding.id)?.value
            binding.finish(nil, false)
        }
        return !closed
    }

    /// Whether a change can still add a module.
    private var acceptsModules: Bool { !closed && !speechFinishes }

    var isEmpty: Bool { members.isEmpty }

    func finishThroughEndOfInput(end: CMTime?, branch: AudioBranch, run: Task<Void, Never>)
        async throws
    {
        branch.finish()
        await run.value
        if let analyzer {
            let finish = finishSpeechThroughEndOfInput
            let speechFinish = speechFinish
            do {
                try await untilRemoved { engine, request in
                    guard try await engine.hasAudio(in: branch) else { return }
                    engine.speechFinishes = true
                    try await engine.callSpeech(for: request, finishes: true) {
                        try await finish(analyzer)
                        speechFinish.value.withLock { $0 = true }
                    }
                }
            } catch is ModulesRemoved {
                // The session finishes without the removed modules.
            }
        }
        await settle()
    }

    /// - Throws: ``ModulesRemoved`` if a change removes every module of the finish.
    ///   The engine then stays open for a module that is added later,
    ///   until the analyzer calls ``close(_:run:)``.
    func finish(after time: CMTime, branch: AudioBranch, run: Task<Void, Never>) async throws {
        let finish = finishSpeechAfter
        let speechFinish = speechFinish
        try await untilRemoved { engine, request in
            // As in a finalization, the branch waits for the time.
            guard let speechTime = try await engine.speechTime(for: time, in: branch),
                let analyzer = engine.analyzer
            else { return try Task.checkCancellation() }
            engine.speechFinishes = true
            try await engine.callSpeech(for: request, finishes: true) {
                try await finish(analyzer, speechTime)
                speechFinish.value.withLock { $0 = true }
            }
        }
        await close(branch, run: run)
    }

    func close(_ branch: AudioBranch, run: Task<Void, Never>) async {
        guard !closed else { return }
        branch.finish()
        await run.value
        await settle()
    }

    /// Closes the modules' results.
    private func settle() async {
        if !speechFinished {
            // Speech had no results for a module when the finish started.
            // Cancelling its analyzer ends the results that wait for a module's first audio,
            // and the call that the removal of the last module abandoned,
            // which would otherwise keep Speech's analyzer in memory.
            closed = true
            // The finalizations that are still in Speech have lost their results.
            speechCancelled = true
            for wait in speechWaits.values { wait.cancel() }
            await analyzer?.cancelAndFinishNow()
        } else if analysisFailed {
            // Speech might not answer the finalizations that the finish has overtaken.
            for wait in speechWaits.values { wait.cancel() }
        }
        for forwarder in forwarders.values { await forwarder.value }
        forwarders.removeAll()
        closed = true
        failConsumptionWaiters()
        for (binding, _) in members { binding.finish(nil, false) }
        volatileTask?.cancel()
    }

    func cancel(error: (any Error)?) async {
        // A settled engine still answers finalizations until the session is cancelled.
        cancelled = true
        for wait in speechWaits.values { wait.cancel() }
        guard !closed else { return }
        closed = true
        failConsumptionWaiters()
        for (binding, _) in members { binding.finish(error, error == nil) }
        await analyzer?.cancelAndFinishNow()
        analysisWait?.cancel()
        for forwarder in forwarders.values { forwarder.cancel() }
        for forwarder in forwarders.values { await forwarder.value }
        forwarders.removeAll()
        volatileTask?.cancel()
    }
}

/// Presents one input segment to Apple's analyzer as native input with explicit source times.
struct NativeInput: AsyncSequence, Sendable {
    typealias Element = AnalyzerInput
    typealias Failure = any Error
    let branch: AudioBranch
    let first: TimedAudioBuffer
    private let ended = EndFlag()
    private let last = LastEnd()

    init(branch: AudioBranch, first: TimedAudioBuffer) {
        self.branch = branch
        self.first = first
    }

    /// Whether the segment ended because all input ended.
    var reachedEnd: Bool { ended.value.withLock { $0 } }
    /// The source end of the last buffer delivered in this segment.
    var end: CMTime { last.value.withLock { $0 } ?? first.endTime }

    func makeAsyncIterator() -> Iterator { Iterator(input: self) }

    struct Iterator: AsyncIteratorProtocol {
        let input: NativeInput
        var pending: TimedAudioBuffer?

        init(input: NativeInput) {
            self.input = input
            self.pending = input.first
        }

        mutating func next() async throws -> AnalyzerInput? {
            if let audio = pending {
                pending = nil
                input.last.value.withLock { $0 = audio.endTime }
                return AnalyzerInput(buffer: audio.buffer, bufferStartTime: audio.startTime)
            }
            switch try await input.branch.pull(observingBoundaries: true) {
            case .audio(let audio):
                input.last.value.withLock { $0 = audio.endTime }
                return AnalyzerInput(buffer: audio.buffer, bufferStartTime: audio.startTime)
            case .boundary:
                return nil
            case .end:
                input.ended.value.withLock { $0 = true }
                return nil
            }
        }
    }
}

/// A shared flag that records an end, such as the end of input in a native segment.
private final class EndFlag: Sendable {
    let value = Mutex(false)
}

/// The end time of the last buffer a native segment delivered.
private final class LastEnd: Sendable {
    let value = Mutex<CMTime?>(nil)
}

extension SpeechRecognitionError {
    /// The error that the analyzer throws, before preparation,
    /// for a model that reports a request as unavailable.
    static func unavailable(
        _ reason: SpeechRecognitionAvailability.UnavailableReason,
        modelID: String
    ) -> SpeechRecognitionError {
        switch reason {
        case .assetsNotInstalled:
            .missingAssets(
                "Install assets for \(modelID) with AssetInventory before analysis."
            )
        case .assetsInstalling:
            .missingAssets(
                "Assets for \(modelID) are installing. "
                    + "Await the installation request's downloadAndInstall() before analysis."
            )
        case .unsupportedHardware:
            .unavailableProvider("The device does not support \(modelID).")
        case .unsupportedLanguage:
            .unsupportedLanguage(
                "The language configuration is unsupported by \(modelID)."
            )
        }
    }
}
