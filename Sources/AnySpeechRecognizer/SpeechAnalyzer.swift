import AVFoundation
import CoreMedia
import Foundation
import Speech
import Synchronization

/// Coordinates audio input, analysis modules, and session lifecycle.
///
/// The analyzer reads input once, converts it to each module's format,
/// and keeps every result on the source timeline.
/// Controls such as ``finalize(through:)`` refer to source times,
/// so they can run while another task supplies input.
///
/// Keep a reference to an analyzer that reads input by itself.
/// Releasing it ends the input and closes the modules' results.
/// Three operations delay the release until they end:
/// the preparation of the modules for the first buffer,
/// after the last buffer, the wait until each module has read its input,
/// and, after an input without audio, the check that each model is available.
public final actor SpeechAnalyzer {
    /// Native analysis options: task priority, model retention, and resource limits.
    ///
    /// Model retention affects only Apple-backed modules.
    /// Each module that uses one of the package's own models loads it for one session.
    public typealias Options = Speech.SpeechAnalyzer.Options

    /// The session's lifecycle state.
    ///
    /// - Note: This API is exclusive to AnySpeechRecognizer
    ///   and using it means your code is no longer drop-in compatible
    ///   with the Speech framework.
    ///   Speech's analyzer does not report its state.
    ///
    /// More states can be added, so a `switch` over them needs an `@unknown default`.
    @nonexhaustive
    public enum State: String, Sendable, Codable {
        /// No input has been analyzed.
        case configured
        /// Modules are loading local resources.
        case preparing
        /// An input sequence is being read.
        case analyzing
        /// No input is being read; more input, finalization, or finishing can follow.
        case draining
        /// Finishing completed and results are closed.
        case finished
        /// An error terminated the session.
        case failed
        /// Cancellation closed result delivery.
        case cancelled
    }

    /// The modules that receive input.
    public private(set) var modules: [any SpeechModule]
    /// The audio range whose results can still change, or `nil` when none can.
    public private(set) var volatileRange: CMTimeRange?
    /// The session's lifecycle state.
    ///
    /// - Note: This API is exclusive to AnySpeechRecognizer
    ///   and using it means your code is no longer drop-in compatible
    ///   with the Speech framework.
    ///   Speech's analyzer does not report its state.
    public private(set) var state: State = .configured

    private let options: Options?
    private var contextValue: AnalysisContext
    /// The number of context changes. A caller can change a context and set it again,
    /// so its identity does not tell whether it changed.
    private var contextChangeCount = 0
    private var volatileHandler: ((CMTimeRange, Bool, Bool) -> Void)?
    private var bindings: [ModuleBinding] = []
    private var configurationError: (any Error)?
    private var slots: [Slot] = []
    /// The engines that receive input, for tests.
    var engines: [any AnalysisEngine] { slots.map(\.engine) }
    /// The inputs of the engines, in the same order, for tests.
    var inputs: [BranchInput] { slots.map(\.input) }
    private(set) var native: NativeEngine?
    private var prepared = false
    private var preparation: Task<Void, any Error>?
    private var timeline = InputTimeline(lastEnd: nil)
    private var lastInputFormat: AVAudioFormat?
    private var engineRanges: [ObjectIdentifier: CMTimeRange] = [:]
    private var failure: (any Error)?
    private var cleanup: Task<Void, Never>?
    private var finishing = false
    /// The time that the current finish waits for, or `nil` for the end of input.
    private var finishTime: CMTime?
    /// Whether a file that finishes the session has ended while a finish waits for a later time.
    private var fileEndedBeforeFinishTime = false
    /// The finish that the analyzer started after a file, which a caller's finish waits for.
    private var automaticFinish: Task<Void, any Error>?
    /// The wait of a finish for its modules, which cleanup ends.
    private var finishWait: CancellableWait?
    /// The last finish's work on its modules, for tests.
    private(set) var lastFinishWork: Task<Void, any Error>?
    private var controls: Task<Void, Never>?
    private var preparingEngines: [any AnalysisEngine] = []
    private var inputActive = false
    /// Whether an input operation holds the input slot, for tests.
    var isInputReserved: Bool { inputActive }
    /// Whether the analyzer holds an input task, for tests.
    var hasInputTask: Bool { input.withLock { $0 != nil } }
    private var preparationWaiters: [(id: UUID, continuation: CheckedContinuation<Void, any Error>)] = []
    /// The last module change, which the next one waits for.
    private var moduleChange: Task<Void, any Error>?
    /// The module changes that have not ended, by the order of their calls.
    /// Cleanup cancels them: the last change alone does not cancel the changes before it.
    private var pendingModuleChanges: [Int: Task<Void, any Error>] = [:]
    /// The work of a module change on the modules that it removes,
    /// which ``finalizeAndFinish(through:)`` waits for.
    private var removal: Task<Void, any Error>?
    /// The number of times that a finish has started to wait for a removal, for tests.
    private(set) var removalWaitCount = 0
    /// The number of module changes that callers have requested, for tests.
    private(set) var moduleChangeCount = 0
    /// The number of module changes that have started to wait for the first preparation,
    /// for tests.
    private(set) var preparationWaitCount = 0
    /// The number of finalizations that wait for the first input, for tests.
    var preparationWaiterCount: Int { preparationWaiters.count }
    /// The number of engines that the analyzer holds for a preparation, for tests.
    var preparingEngineCount: Int { preparingEngines.count }
    let input = Mutex<Task<CMTime?, any Error>?>(nil)

    /// An engine with its input branch, converter, and analysis task.
    private struct Slot {
        let engine: any AnalysisEngine
        let input: BranchInput
        let run: Task<Void, Never>
        var moduleIDs: Set<ObjectIdentifier>
    }

    /// Creates an analyzer without loading assets or performing inference.
    /// - Parameters:
    ///   - modules: Package modules. Native Speech modules are not accepted.
    ///   - options: Analysis options, or `nil` for defaults.
    public init(modules: [any SpeechModule], options: Options? = nil) {
        self.modules = modules
        self.options = options
        self.contextValue = AnalysisContext()
        (self.bindings, self.configurationError) = Self.bind(modules)
    }

    /// Creates an analyzer and starts analyzing an input sequence autonomously.
    ///
    /// Keep a reference to the analyzer: releasing it ends the input.
    /// After the analyzer binds its modules, if a module's model does not declare
    /// an option that the module requests, the session fails before it reads the sequence,
    /// and the module's results end with a ``SpeechRecognitionError``
    /// of the kind ``SpeechRecognitionError/Kind/unsupportedConfiguration``.
    /// If binding the modules fails first, for example because a module appears twice,
    /// the results of the modules that this analyzer attached end with the binding error instead.
    /// - Parameters:
    ///   - inputSequence: Audio with optional explicit start times.
    ///   - modules: Package modules.
    ///   - options: Analysis options, or `nil` for defaults.
    ///   - analysisContext: Context for the modules.
    ///   - volatileRangeChangedHandler: Called when the volatile range changes.
    public init<InputSequence: AsyncSequence & Sendable>(
        inputSequence: InputSequence,
        modules: [any SpeechModule],
        options: Options? = nil,
        analysisContext: AnalysisContext = .init(),
        volatileRangeChangedHandler:
            sending (
                (
                    _ range: CMTimeRange, _ changedStart: Bool, _ changedEnd: Bool
                ) -> Void
            )? = nil
    ) where InputSequence.Element == AnalyzerInput {
        self.modules = modules
        self.options = options
        self.contextValue = analysisContext
        self.volatileHandler = volatileRangeChangedHandler
        (self.bindings, self.configurationError) = Self.bind(modules)
        // The same check as an input operation's, before the reader starts.
        // A rejected configuration has already closed the results with its own error,
        // and the reader reports that error.
        if configurationError == nil {
            do {
                try Self.validateCapabilities(of: bindings)
            } catch {
                // No engine, preparation, or input exists yet,
                // so the failure only closes the results and leaves the input slot free.
                failure = error
                state = .failed
                for binding in bindings { binding.finish(error, false) }
                return
            }
        }
        self.inputActive = true
        let task = Task<CMTime?, any Error> { [weak self] in
            let source = InputSource.sequence(AnyInputSequence(inputSequence))
            return try await Self.consume(source, for: { [weak self] in self })
        }
        input.withLock { $0 = task }
        Task { [weak self] in
            let result = await task.result
            await self?.inputEnded(result, finishAfter: false)
        }
    }

    /// Creates an analyzer and starts analyzing a file autonomously.
    ///
    /// Releasing the analyzer ends the input, unless `finishAfterFile` is `true`.
    /// - Parameters:
    ///   - inputAudioFile: The file, read from its current position.
    ///   - modules: Package modules.
    ///   - options: Analysis options, or `nil` for defaults.
    ///   - analysisContext: Context for the modules.
    ///   - finishAfterFile: Whether to finalize and finish after the file.
    ///   - volatileRangeChangedHandler: Called when the volatile range changes.
    public init(
        inputAudioFile: AVAudioFile,
        modules: [any SpeechModule],
        options: Options? = nil,
        analysisContext: AnalysisContext = .init(),
        finishAfterFile: Bool = false,
        volatileRangeChangedHandler:
            sending (
                (
                    _ range: CMTimeRange, _ changedStart: Bool, _ changedEnd: Bool
                ) -> Void
            )? = nil
    ) async throws {
        self.modules = modules
        self.options = options
        self.contextValue = analysisContext
        self.volatileHandler = volatileRangeChangedHandler
        (self.bindings, self.configurationError) = Self.bind(modules)
        try await start(inputAudioFile: inputAudioFile, finishAfterFile: finishAfterFile)
    }

    /// Releasing an analyzer without finishing it ends input and closes its modules' results.
    /// Results that the modules have published can still be read.
    deinit {
        input.withLock { $0 }?.cancel()
        // A cleanup that has started closes the modules' results with the session's error
        // and cancels the engines, so only the analysis tasks remain to cancel.
        if cleanup != nil {
            for slot in slots { slot.run.cancel() }
            return
        }
        // The results end before an engine's cancellation, which discards unread results.
        for binding in bindings { binding.finish(nil, false) }
        for slot in slots {
            slot.input.branch.finish(throwing: CancellationError())
            slot.input.terminate(CancellationError())
            slot.run.cancel()
            let engine = slot.engine
            Task { await engine.cancel(error: nil) }
        }
    }

    /// Claims each module for this analyzer.
    /// - Parameter isChange: Whether the modules are the additions of a module change.
    ///   A rejected change releases the modules that it claimed and leaves their results open,
    ///   so that a later change can add them.
    ///   A rejected analyzer keeps its modules and closes their results with the error.
    private static func bind(_ modules: [any SpeechModule], isChange: Bool = false) -> (
        [ModuleBinding], (any Error)?
    ) {
        var bindings: [ModuleBinding] = []
        var error: (any Error)?
        for module in modules {
            guard let module = module as? any AnalyzerModule else {
                error = SpeechRecognitionError.unsupportedConfiguration(
                    "\(type(of: module)) is not a package speech module."
                )
                continue
            }
            let binding = module.binding
            guard binding.attach() else {
                error =
                    error
                    ?? SpeechRecognitionError.invalidSessionState(
                        "A module already belongs to another analyzer."
                    )
                continue
            }
            bindings.append(binding)
        }
        if error != nil {
            for binding in bindings {
                if isChange { binding.detach() } else { binding.finish(error, false) }
            }
        }
        return (bindings, error)
    }

    // MARK: Preparation

    /// Loads local resources for the modules without downloading assets.
    /// Analysis prepares automatically if this method has not been called.
    ///
    /// Cancelling the call cancels the session if the call has started the preparation.
    /// If an input operation or another call has started it, only this call ends.
    /// - Parameter audioFormat: The expected input format, or `nil` if unknown.
    /// - Throws: ``SpeechRecognitionError`` for a configuration that a module does not support
    ///   or assets that are missing, the error of Apple's Speech framework or of a custom model,
    ///   or `CancellationError` if the session or the call is cancelled.
    public func prepareToAnalyze(in audioFormat: AVAudioFormat?) async throws {
        try await prepareToAnalyze(in: audioFormat, withProgressReadyHandler: nil)
    }

    /// Loads local resources and reports preparation progress.
    ///
    /// Cancelling the call cancels the session if the call has started the preparation.
    /// If an input operation or another call has started it, only this call ends.
    /// - Parameters:
    ///   - audioFormat: The expected input format, or `nil` if unknown.
    ///   - progressReadyHandler: Receives a progress object for preparation.
    /// - Throws: ``SpeechRecognitionError`` for a configuration that a module does not support
    ///   or assets that are missing, the error of Apple's Speech framework or of a custom model,
    ///   or `CancellationError` if the session or the call is cancelled.
    public func prepareToAnalyze(
        in audioFormat: AVAudioFormat?,
        withProgressReadyHandler progressReadyHandler: sending ((Progress) -> Void)?
    ) async throws {
        try checkUsable()
        let progress = Progress(totalUnitCount: 1)
        progressReadyHandler?(progress)
        if !prepared, preparation != nil {
            try await waitForPreparation()
        } else {
            try await ensurePrepared(natural: audioFormat)
        }
        progress.completedUnitCount = 1
    }

    private func ensurePrepared(natural: AVAudioFormat?) async throws {
        if prepared { return }
        if let preparation { return try await settle(preparation) }
        try checkUsable()
        let task = Task<Void, any Error> { try await self.prepare(natural: natural) }
        preparation = task
        try await settle(task)
    }

    /// Waits for shared work, cancelling the session if the waiting task is cancelled.
    /// - Parameter interruptible: Whether cancellation of the waiting task ends the wait
    ///   before the work ends. A module change uses this, so that cleanup can end it.
    private func settle(_ task: Task<Void, any Error>, interruptible: Bool = false) async throws {
        do {
            try await withTaskCancellationHandler {
                if interruptible {
                    try await CancellableWait.value(of: task)
                } else {
                    try await task.value
                }
            } onCancel: {
                Task { await self.cancelAndFinishNow() }
            }
        } catch {
            if let failure { throw failure }
            if state == .cancelled || Task.isCancelled { throw CancellationError() }
            throw error
        }
        try checkUsable()
    }

    private func prepare(natural: AVAudioFormat?) async throws {
        if let configurationError { throw fail(configurationError) }
        guard !bindings.isEmpty else {
            throw fail(
                SpeechRecognitionError.unsupportedConfiguration(
                    "An analyzer requires at least one module."
                )
            )
        }
        if state == .configured { state = .preparing }
        do {
            try Self.validateCapabilities(of: bindings)
            try await addEngines(for: bindings, natural: natural)
            try checkUsable()
            prepared = true
            if state == .preparing { state = .configured }
            resumePreparationWaiters(throwing: nil)
        } catch {
            throw fail(error)
        }
    }

    /// Checks each provider module's request against its model's declared capabilities.
    /// Modules on Apple's native analyzer are not checked here.
    /// - Throws: ``SpeechRecognitionError/unsupportedConfiguration(_:)``.
    private static func validateCapabilities(of bindings: [ModuleBinding]) throws {
        for binding in bindings {
            switch binding.backend {
            case .model(let model, let request): try request.validate(for: model.capabilities)
            case .diarization(let member):
                try member.request.validate(for: member.model.capabilities)
            case .native: break
            }
        }
    }

    private var events: EngineEvents {
        EngineEvents(
            fail: { [weak self] error in _ = await self?.fail(error) },
            volatileRangeChanged: { [weak self] id, range in
                await self?.updateVolatileRange(id, range)
            }
        )
    }

    /// The native engine closed before it could install a module.
    private struct EngineClosed: Error {}

    /// Creates, prepares, and starts engines for new bindings.
    private func addEngines(for bindings: [ModuleBinding], natural: AVAudioFormat?) async throws {
        // Cleanup cancels the engines that exist when it starts, so none is created after it.
        try checkUsable()
        var engines: [(any AnalysisEngine, Set<ObjectIdentifier>)] = []
        let natives = bindings.compactMap {
            binding -> (binding: ModuleBinding, member: NativeMember)? in
            if case .native(let member) = binding.backend { return (binding, member) }
            return nil
        }
        if !natives.isEmpty {
            if let native {
                let current = slots.first { $0.engine.id == native.id }
                let all = (current?.moduleIDs ?? []).union(natives.map(\.binding.id))
                let installed = try await native.setMembers(
                    self.bindings.filter { all.contains($0.id) }.compactMap { binding in
                        if case .native(let member) = binding.backend { return (binding, member) }
                        return nil
                    }
                )
                guard installed else { throw EngineClosed() }
                // The session can end during the wait above.
                try checkUsable()
                if let index = slots.firstIndex(where: { $0.engine.id == native.id }) {
                    slots[index].moduleIDs = all
                }
            } else {
                let engine = NativeEngine(members: natives, options: options, events: events)
                native = engine
                engines.append((engine, Set(natives.map(\.binding.id))))
            }
        }
        for binding in bindings {
            switch binding.backend {
            case .model(let model, let request):
                let engine = ExecutorEngine(
                    binding: binding,
                    model: model,
                    request: request,
                    options: options,
                    events: events
                )
                engines.append((engine, [binding.id]))
            case .diarization(let member):
                let engine = DiarizationEngine(
                    binding: binding,
                    member: member,
                    options: options,
                    events: events
                )
                engines.append((engine, [binding.id]))
            case .native: break
            }
        }
        let context = contextValue
        var appliedContextChange = contextChangeCount
        // If preparation throws, these engines stay here until cleanup takes them.
        // No suspension separates the last check of the session from this line,
        // so cleanup has not started yet and takes these engines when it does.
        preparingEngines = engines.map(\.0)
        let prepared = try await withThrowingTaskGroup(
            of: (Int, AVAudioFormat).self,
            returning: [(Int, AVAudioFormat)].self
        ) { group in
            for (index, (engine, _)) in engines.enumerated() {
                group.addTask {
                    let format = try await engine.inputFormat(considering: natural)
                    try await engine.prepare(format: format, context: context)
                    return (index, format)
                }
            }
            // A failure starts cleanup here, before the group waits for the other engines:
            // an executor can stay in preparation until cleanup cancels it.
            var formats: [(Int, AVAudioFormat)] = []
            do {
                while let format = try await group.next() { formats.append(format) }
            } catch {
                throw fail(error)
            }
            return formats
        }
        try checkUsable()
        // The engines are not in `slots` yet, so a context that was set
        // during their preparation has not reached them.
        while appliedContextChange != contextChangeCount {
            appliedContextChange = contextChangeCount
            for (engine, _) in engines { try await engine.setContext(contextValue) }
            try checkUsable()
        }
        for (index, format) in prepared.sorted(by: { $0.0 < $1.0 }) {
            let (engine, ids) = engines[index]
            let input = BranchInput(format: format)
            let branch = input.branch
            let run = Task(priority: options?.priority) { [weak self] in
                do {
                    try await engine.run(branch)
                    if !branch.isFinished {
                        _ = await self?.fail(
                            SpeechRecognitionError.invalidSessionState(
                                "A module stopped reading input before input ended."
                            )
                        )
                    }
                } catch {
                    _ = await self?.fail(error)
                }
            }
            // The module gets no input from before its start, so it does not wait for that input.
            if let end = timeline.lastEnd { branch.advance(sourceEnd: end) }
            slots.append(Slot(engine: engine, input: input, run: run, moduleIDs: ids))
        }
        preparingEngines.removeAll()
    }

    // MARK: Input

    /// Analyzes an input sequence and returns after it ends.
    ///
    /// Results continue after this method returns; finalize or finish to close them.
    /// Buffers without a start time continue from the previous buffer's end.
    /// - Parameter inputSequence: Audio with optional explicit start times.
    /// - Returns: The time of the last input sample, or `nil` if the sequence was empty.
    /// - Throws: ``SpeechRecognitionError``, the error of the input sequence,
    ///   Apple's Speech framework, or a custom model, or `CancellationError`
    ///   when the session is cancelled, or when a finish interrupts the sequence before it ends.
    public func analyzeSequence<InputSequence: AsyncSequence & Sendable>(
        _ inputSequence: InputSequence
    ) async throws -> CMTime? where InputSequence.Element == AnalyzerInput {
        try await runInput(.sequence(AnyInputSequence(inputSequence)))
    }

    /// Analyzes a file from its current frame position through its end.
    ///
    /// The first input of a session keeps the file's frame position on the timeline.
    /// Later input continues from the previous input's end.
    /// - Parameter audioFile: The file. Do not use it until analysis returns.
    /// - Returns: The time of the last input sample, or `nil` for an empty file.
    /// - Throws: ``SpeechRecognitionError``, the error of the audio file,
    ///   Apple's Speech framework, or a custom model, or `CancellationError`.
    public func analyzeSequence(from audioFile: AVAudioFile) async throws -> CMTime? {
        try await runInput(.file(FileSource(file: audioFile)))
    }

    /// Starts analyzing an input sequence autonomously and returns immediately.
    ///
    /// Keep a reference to the analyzer: releasing it ends the input.
    /// If the sequence throws an error, the session fails with it.
    /// If the sequence throws `CancellationError`, the session is cancelled.
    /// It loses the results that are not final yet, and final results that nothing has read.
    /// To keep them, end the sequence without an error.
    /// - Parameter inputSequence: Audio with optional explicit start times.
    /// - Throws: An error if the session cannot accept input,
    ///   or ``SpeechRecognitionError`` when a module that is not prepared requests an option
    ///   that its model's declared capabilities exclude.
    ///   An option that only the model's executor rejects fails later,
    ///   if the analyzer prepares the module, after this method has returned.
    public func start<InputSequence: AsyncSequence & Sendable>(inputSequence: InputSequence)
        async throws where InputSequence.Element == AnalyzerInput
    {
        try startInput(.sequence(AnyInputSequence(inputSequence)), finishAfter: false)
    }

    /// Starts analyzing a file autonomously and returns immediately.
    ///
    /// Releasing the analyzer ends the input, unless `finishAfterFile` is `true`.
    /// - Parameters:
    ///   - audioFile: The file, read from its current position.
    ///   - finishAfterFile: Whether to finalize and finish after the file.
    /// - Throws: An error if the session cannot accept input,
    ///   or ``SpeechRecognitionError`` when a module that is not prepared requests an option
    ///   that its model's declared capabilities exclude.
    ///   An option that only the model's executor rejects fails later,
    ///   if the analyzer prepares the module, after this method has returned.
    public func start(inputAudioFile audioFile: AVAudioFile, finishAfterFile: Bool = false)
        async throws
    {
        try startInput(.file(FileSource(file: audioFile)), finishAfter: finishAfterFile)
    }

    private func startInput(_ source: InputSource, finishAfter: Bool) throws {
        try checkUsable()
        try reserveInput()
        let task = Task<CMTime?, any Error>(priority: options?.priority) { [weak self] in
            try await Self.consume(source, for: { [weak self] in self })
        }
        input.withLock { $0 = task }
        // An analyzer that finishes after its input stays alive until it has finished.
        let owner = finishAfter ? self : nil
        Task { [weak self] in
            let result = await task.result
            await (owner ?? self)?.inputEnded(result, finishAfter: finishAfter)
        }
    }

    /// Optionally finishes after autonomous input ends. ``consume(_:for:)`` records its failure.
    private func inputEnded(_ result: Result<CMTime?, any Error>, finishAfter: Bool) async {
        guard finishAfter, case .success = result else { return }
        guard finishing else {
            let finish = Task {
                do {
                    try await self.finish(finalizing: true, after: nil, isAutomatic: true)
                } catch {
                    throw self.fail(error)
                }
            }
            automaticFinish = finish
            _ = await finish.result
            return
        }
        // The finish that the caller has started ends the session.
        // If it waits for audio after the end of the file, no more audio can come,
        // so the results become final, as in the automatic finish, and then the wait ends.
        guard let finishTime, timeline.lastEnd.map({ $0 < finishTime }) ?? true else { return }
        if prepared, let end = timeline.lastEnd {
            // A finalization of later audio cannot complete, as in the automatic finish.
            for slot in slots where slot.engine.id != native?.id {
                slot.input.branch.failFinalizationWaits(after: end)
            }
            // An error has failed the session, or the finish throws the same cancellation.
            try? await finalizeEngines(through: end)
        }
        fileEndedBeforeFinishTime = true
        endWaitsForFinishTime()
    }

    /// Lets every module pass the time of the current finish, which no input reaches.
    private func endWaitsForFinishTime() {
        guard fileEndedBeforeFinishTime, let finishTime else { return }
        for slot in slots { slot.input.branch.advance(sourceEnd: finishTime) }
    }

    /// Claims the single input slot.
    ///
    /// Before it claims the slot, it checks the requests of the provider modules
    /// that have no prepared engine, so that a request that a model cannot serve
    /// fails before the input operation reads.
    /// The method is synchronous, so no module change, cancellation, or finish
    /// runs between the check and the claim.
    /// Preparation checks the capabilities again, together with availability.
    /// - Throws: An error if the analyzer is busy, or the session's failure
    ///   after a rejected request fails the session. A rejected request leaves the slot free.
    private func reserveInput() throws {
        guard !inputActive, !finishing else {
            throw SpeechRecognitionError.invalidSessionState(
                "The analyzer is already reading input or finishing."
            )
        }
        let preparedIDs = slots.reduce(into: Set<ObjectIdentifier>()) { $0.formUnion($1.moduleIDs) }
        do {
            try Self.validateCapabilities(of: bindings.filter { !preparedIDs.contains($0.id) })
        } catch {
            throw fail(error)
        }
        inputActive = true
    }

    /// Whether the caller of an input operation has cancelled it.
    private final class CancellationFlag: Sendable {
        private let value = Mutex(false)
        var isSet: Bool { value.withLock { $0 } }
        func set() { value.withLock { $0 = true } }
    }

    private func runInput(_ source: InputSource) async throws -> CMTime? {
        try checkUsable()
        try reserveInput()
        let cancelled = CancellationFlag()
        let task = Task<CMTime?, any Error>(priority: options?.priority) {
            try await Self.consume(source, cancelled: { cancelled.isSet }, for: { self })
        }
        input.withLock { $0 = task }
        do {
            return try await withTaskCancellationHandler {
                try await task.value
            } onCancel: {
                cancelled.set()
                task.cancel()
                Task { await self.cancelAndFinishNow() }
            }
        } catch {
            if let failure { throw failure }
            if state == .cancelled || Task.isCancelled { throw CancellationError() }
            if error is CancellationError, isFinishEndingInput { throw error }
            throw fail(error)
        }
    }

    /// Whether finishing after a time has ended the modules' input under an input operation.
    /// That ends the operation with a `CancellationError`, but it is not a session failure.
    private var isFinishEndingInput: Bool {
        finishing && slots.contains { $0.input.branch.isFinished }
    }

    /// Records a `CancellationError` that an input sequence threw as the session's failure,
    /// unless a finish has ended the input of every module and needs no more of it.
    private func recordCancellation(_ error: CancellationError) {
        if finishing, !slots.isEmpty, slots.allSatisfy({ $0.input.branch.isFinished }) { return }
        fail(error)
    }

    /// Reads one source, and records its failure before the input's task ends,
    /// so that no finish that waits for the task, or starts after it, can miss the failure.
    ///
    /// A `CancellationError` is a failure only when the input sequence throws it.
    /// The end of the session, a finish, and the release of the analyzer
    /// end the input with the same error.
    /// - Parameters:
    ///   - source: The input.
    ///   - cancelled: Whether the caller of an input operation cancelled it.
    ///     A cancelled source can throw any error, and the cancellation ends the session.
    ///   - owner: Returns the analyzer, or `nil` after its release.
    private static func consume(
        _ source: InputSource,
        cancelled: @Sendable () -> Bool = { false },
        for owner: @Sendable () -> SpeechAnalyzer?
    ) async throws -> CMTime? {
        do {
            return try await read(source, for: owner)
        } catch let cancellation as SourceCancellation {
            if !cancelled() { await owner()?.recordCancellation(cancellation.error) }
            throw cancellation.error
        } catch {
            if !(error is CancellationError), !cancelled() { _ = await owner()?.fail(error) }
            throw error
        }
    }

    /// Reads one source, sending each buffer to every module branch.
    ///
    /// The method keeps no analyzer while it waits for the source or for a module's capacity,
    /// so that releasing an analyzer that reads input by itself ends the input.
    /// - Parameter owner: Returns the analyzer, or `nil` after its release.
    private static func read(
        _ source: InputSource,
        for owner: @Sendable () -> SpeechAnalyzer?
    ) async throws -> CMTime? {
        var last: CMTime?
        do {
            guard let timeline = try await owner()?.beginInput() else { throw CancellationError() }
            var iterator = source.makeIterator(continuingAt: timeline.lastEnd)
            while let (buffer, start) = try await iterator.next() {
                try Task.checkCancellation()
                // The source gives the buffer up, and nothing here uses it after the analyzer.
                nonisolated(unsafe) let buffer = buffer
                guard let (timed, inputs) = try await owner()?.admit(buffer, startTime: start)
                else { throw CancellationError() }
                try await BranchInput.perform(inputs) { try await $0.send(timed) }
                last = timed.endTime
            }
        } catch {
            await owner()?.releaseInput()
            throw error
        }
        guard let analyzer = owner() else { throw CancellationError() }
        return try await analyzer.completeInput(through: last)
    }

    private func beginInput() throws -> InputTimeline {
        try checkUsable()
        return timeline
    }

    private func releaseInput() { inputActive = false }

    /// Flushes the modules after the last buffer, and waits until they have read their input.
    /// After an input without audio, checks instead that each model is available.
    private func completeInput(through last: CMTime?) async throws -> CMTime? {
        defer { inputActive = false }
        // Each input operation delivers all of its audio, then ends its native segment.
        // Input is consumed when every module has pulled it.
        if let last {
            let inputs = slots.map(\.input)
            for input in inputs { input.assign() }
            try await BranchInput.perform(inputs) { input in
                try await input.flush(sourceEnd: last)
                input.branch.sendBoundary()
            }
            // A module that a change added during the flush did not get the end of this input.
            for slot in slots where inputs.contains(where: { $0 === slot.input }) {
                // Converted buffers can end a fraction of a frame before the source.
                let converted = last - CMTime(value: 1, timescale: 1000)
                try await slot.input.untilRemoved {
                    try await slot.engine.waitUntilConsumed(
                        through: converted,
                        branch: slot.input.branch
                    )
                }
            }
        } else {
            for slot in slots { slot.input.branch.sendBoundary() }
            try await checkAvailabilityWithoutPreparation()
        }
        try checkUsable()
        if state == .analyzing { state = .draining }
        guard let last else { return nil }
        let rate = CMTimeScale(lastInputFormat?.sampleRate ?? 16_000)
        return last - CMTime(value: 1, timescale: rate)
    }

    /// Checks that each provider module's model is available,
    /// after an input operation that read no audio.
    ///
    /// The first buffer of a session starts the preparation that reports an unavailable model.
    /// An input without audio starts no preparation, so the session could finish
    /// without that error. This check reports it before the input operation returns.
    /// It prepares no executor, and it does not check modules on Apple's native analyzer.
    /// - Throws: The session's error if the session ends during the check,
    ///   or the ``SpeechRecognitionError`` for an unavailable model.
    private func checkAvailabilityWithoutPreparation() async throws {
        // A session that has ended asks no model.
        try checkUsable()
        var checked: Set<ObjectIdentifier> = []
        // A preparation that has started checks its modules, and each module change
        // after it checks the modules that it adds, so the check stops for either.
        // A module change during a query can add a module, which the next pass checks.
        while !prepared, preparation == nil,
            let binding = bindings.first(where: { !checked.contains($0.id) })
        {
            checked.insert(binding.id)
            let query = Task { try await Self.checkAvailability(of: binding) }
            do {
                // Cancelling the input ends the wait, because cleanup waits for the input.
                defer { query.cancel() }
                try await CancellableWait.value(of: query)
            } catch {
                // The session can end during the query, and its error comes first.
                try checkUsable()
                try Task.checkCancellation()
                // A module change can remove the module during the query.
                if bindings.contains(where: { $0.id == binding.id }) { throw error }
            }
            try checkUsable()
        }
    }

    /// Asks a provider module's model whether analysis of the module's request can start.
    /// - Throws: The error that preparation throws for an unavailable model.
    private static func checkAvailability(of binding: ModuleBinding) async throws {
        switch binding.backend {
        case .model(let model, let request):
            if case .unavailable(let reason) = await model.availability(for: request) {
                throw SpeechRecognitionError.unavailable(reason, modelID: model.modelID)
            }
        case .diarization(let member):
            let model = member.model
            if case .unavailable(let reason) = await model.availability(for: member.request) {
                throw SpeechRecognitionError.unavailable(reason, modelID: model.modelID)
            }
        case .native: break
        }
    }

    /// Stamps a buffer, prepares modules on first input, and assigns the buffer
    /// to the branches to feed, which it returns.
    private func admit(_ buffer: AVAudioPCMBuffer, startTime: CMTime?) async throws -> (
        TimedAudioBuffer, [BranchInput]
    ) {
        try checkUsable()
        var stamped = timeline
        let timed = try stamped.stamp(buffer, startTime: startTime)
        if !prepared { try await ensurePrepared(natural: buffer.format) }
        try checkUsable()
        timeline = stamped
        lastInputFormat = buffer.format
        state = .analyzing
        let inputs = slots.map(\.input)
        for input in inputs { input.assign(sourceEnd: timed.endTime) }
        return (timed, inputs)
    }

    // MARK: Finalization and finishing

    /// Finalizes results through a time, waiting until input reaches it.
    /// - Parameter time: The inclusive source time, or `nil` for the last consumed input.
    /// - Throws: The session's error if the session fails, also when its input fails
    ///   before it reaches the time, or `CancellationError` if the call is cancelled,
    ///   or if the session is cancelled or finishes
    ///   before the results through the time are final.
    ///   If the session has already finished when you call the method, the call throws
    ///   an error of the kind ``SpeechRecognitionError/Kind/invalidSessionState``.
    ///   If a module change removes a module during the call,
    ///   the call goes on with the other modules.
    ///   If none of them remains, the call throws `CancellationError`
    ///   and the session continues.
    ///   The same applies to a call for a time that input has not reached
    ///   while a change prepares new modules and the session has no other module.
    public func finalize(through time: CMTime?) async throws {
        try checkUsable()
        if !prepared {
            // Without input there is nothing consumed to finalize.
            guard time != nil else { return }
            try await waitForPreparation()
        }
        guard let target = time ?? timeline.lastEnd else { return }
        try await finalizeEngines(through: target)
    }

    /// Waits until the first input prepares the modules, or the session ends.
    /// Cancelling the caller ends the wait and leaves the session as it is.
    private func waitForPreparation() async throws {
        if let preparation {
            do {
                try await CancellableWait.value(of: preparation)
            } catch {
                if let failure { throw failure }
                throw error
            }
        } else {
            let id = UUID()
            try await withTaskCancellationHandler {
                try await withCheckedThrowingContinuation {
                    (continuation: CheckedContinuation<Void, any Error>) in
                    if Task.isCancelled {
                        continuation.resume(throwing: CancellationError())
                    } else {
                        preparationWaiters.append((id, continuation))
                    }
                }
            } onCancel: {
                Task { await self.cancelPreparationWaiter(id) }
            }
        }
        // The session can finish between the end of the preparation and this line.
        if state != .finished || !prepared { try checkUsable() }
    }

    private func cancelPreparationWaiter(_ id: UUID) {
        guard let index = preparationWaiters.firstIndex(where: { $0.id == id }) else { return }
        preparationWaiters.remove(at: index).continuation.resume(throwing: CancellationError())
    }

    private func resumePreparationWaiters(throwing error: (any Error)?) {
        let waiters = preparationWaiters
        preparationWaiters.removeAll()
        for (_, waiter) in waiters {
            if let error { waiter.resume(throwing: error) } else { waiter.resume() }
        }
    }

    private func finalizeEngines(through time: CMTime) async throws {
        // The native engine stays without a module after the removal of the last one.
        let slots = slots.filter { !$0.moduleIDs.isEmpty }
        // While a change prepares the modules that replace every other one,
        // no module can reach a time after the input.
        if slots.isEmpty, !bindings.isEmpty, timeline.lastEnd.map({ $0 < time }) ?? true {
            throw CancellationError()
        }
        do {
            try await withThrowingTaskGroup(of: Bool.self) { group in
                for slot in slots {
                    group.addTask {
                        try await slot.input.untilRemoved {
                            try await slot.engine.finalize(through: time, branch: slot.input.branch)
                        }
                    }
                }
                // A cancelled call leaves the session as it is; another error fails it,
                // as the same error would during analysis, before the group waits for
                // the other modules.
                do {
                    var completed = slots.isEmpty
                    while let result = try await group.next() { completed = completed || result }
                    // A change removed every module, so none reached the time.
                    guard completed else { throw CancellationError() }
                } catch {
                    if error is CancellationError { throw error }
                    throw fail(error)
                }
            }
        } catch {
            if let failure { throw failure }
            throw error
        }
        // The results are final, also if the session has finished since then.
        if state != .finished { try checkUsable() }
    }

    /// Finishes after the current input ends, finalizing all results.
    ///
    /// If no input operation has started, the session finishes without input,
    /// at once or after a preparation that is in progress.
    /// Speech's analyzer waits for an input sequence instead,
    /// so start the input before you call this method.
    ///
    /// If the analyzer already finishes by itself after a file,
    /// the call waits for that finish. Cancelling the call cancels the session.
    ///
    /// If the session fails or another call cancels it while this call waits for the input,
    /// this call returns only after the input operation has ended.
    /// An input sequence whose `next()` ignores cancellation delays that end until it returns.
    /// - Throws: ``SpeechRecognitionError``,
    ///   the error of Apple's Speech framework or of a custom model,
    ///   or `CancellationError` when the session is cancelled before it finishes.
    public func finalizeAndFinishThroughEndOfInput() async throws {
        try await finish(finalizing: true, after: nil)
    }

    /// Finalizes through a time and then finishes after it.
    ///
    /// The finish can interrupt an input operation that is still reading input.
    /// That operation then throws `CancellationError`, although the session finishes
    /// without an error. A module can read audio after the time before the session finishes.
    /// If a module change is removing a module, the finish waits for its final results.
    /// The removal can first wait for the input, which waits for the slowest module that stays,
    /// such as a hosted model that uploads audio.
    /// - Parameter time: The inclusive source time.
    /// - Throws: ``SpeechRecognitionError``, the error of Apple's Speech framework
    ///   or of a custom model, or `CancellationError`.
    ///   If a module change removes every module before one finalizes through the time,
    ///   the call throws `CancellationError` and the session continues.
    ///   The same applies to a call for a time that input has not reached
    ///   while a change prepares new modules and the session has no other module.
    ///   After a file that started with `finishAfterFile: true` ends,
    ///   the call waits for the analyzer's own finish,
    ///   also when the time is after the end of the file.
    ///   If another call is finishing the session, this call throws an error,
    ///   although the session can finish without one.
    public func finalizeAndFinish(through time: CMTime) async throws {
        do {
            try await finalize(through: time)
        } catch {
            // The automatic finish ends a finalization of later audio, and it finalizes
            // all results itself, so the call has the result of that finish.
            guard automaticFinish != nil, failure == nil, state != .cancelled, !Task.isCancelled
            else { throw error }
        }
        // A change that is removing a module finalizes the input that the module has read.
        // An error of the removal ends the session, and the finish below throws it.
        // A cancelled caller also goes on to that finish, which cancels the session.
        // If another finish is running, this call does not finish the session, so it does not wait.
        while !finishing, let removal {
            removalWaitCount += 1
            do { try await CancellableWait.value(of: removal) } catch { break }
        }
        try await finish(after: time)
    }

    /// Finishes after a time without finalizing remaining results.
    ///
    /// The finish can interrupt an input operation that is still reading input.
    /// That operation then throws `CancellationError`, although the session finishes
    /// without an error. A module can read audio after the time before the session finishes.
    /// A session whose preparation has not started finishes at once, and no module reads audio.
    /// A session that is preparing or prepared waits
    /// until the modules have read through the time or the session ends.
    /// No input operation can start during this wait, so start the input before you call
    /// this method. If no input operation is active and the modules have not read through
    /// the time, the call returns only when the session is cancelled or fails.
    /// These are the modules that are installed when the wait starts:
    /// the finish does not wait for a module that ``setModules(_:)`` installs later.
    /// If a file that started with `finishAfterFile: true` ends before the time,
    /// the results become final and the session finishes without an error.
    /// - Parameter time: The requested source time.
    ///   A session that is preparing or prepared finishes
    ///   when the modules that the finish waits for have read through this time.
    /// - Throws: The session's error if the session fails before it finishes,
    ///   or `CancellationError` if the session is cancelled before it finishes,
    ///   also after input has passed the time.
    ///   If a module change removes every module that the finish waits for,
    ///   the call throws `CancellationError` and the session is cancelled,
    ///   together with the modules that the change adds.
    public func finish(after time: CMTime) async throws {
        try await finish(finalizing: false, after: time)
    }

    private func finish(
        finalizing: Bool,
        after time: CMTime?,
        isAutomatic: Bool = false
    ) async throws {
        if state == .finished { return }
        try checkUsable()
        if let automaticFinish, !isAutomatic {
            do {
                return try await CancellableWait.value(of: automaticFinish)
            } catch {
                // As in a finish of the caller's own, a cancelled caller cancels the session.
                throw failure ?? fail(error)
            }
        }
        guard !finishing else {
            throw SpeechRecognitionError.invalidSessionState("The analyzer is already finishing.")
        }
        finishing = true
        finishTime = time
        defer { finishing = false }
        if finalizing, let active = input.withLock({ $0 }) {
            // The input's own failure is the session's, which the check below throws.
            let ended = Task<Void, any Error> { _ = await active.result }
            do {
                try await CancellableWait.value(of: ended)
            } catch {
                // The caller is cancelled, which cancels the session and its input.
                throw fail(error)
            }
        }
        try checkUsable()
        if !prepared {
            if let preparation { try await settle(preparation) }
        }
        if !prepared {
            // An input operation can still wait for its first buffer.
            input.withLock { $0 }?.cancel()
            for binding in bindings { binding.finish(nil, false) }
            state = .finished
            // A finalization that waits for the first input cannot complete.
            resumePreparationWaiters(throwing: CancellationError())
            return
        }
        do {
            if finalizing { try await flushConverters() }
            // Cleanup can start during the flush, and it ends only a wait that it can see,
            // so the check and the registration of the wait below do not suspend between them.
            try checkUsable()
            endWaitsForFinishTime()
            let end = timeline.lastEnd
            let slots = slots
            // The work holds the analyzer weakly, so that a module that is slow to stop
            // does not keep a session that has ended alive.
            let work = Task<Void, any Error> { [weak self] in
                try await withThrowingTaskGroup(of: Bool.self) { group in
                    for slot in slots {
                        group.addTask {
                            try await slot.input.untilRemoved {
                                if let time {
                                    try await slot.engine.finish(
                                        after: time,
                                        branch: slot.input.branch,
                                        run: slot.run
                                    )
                                } else {
                                    try await slot.engine.finishThroughEndOfInput(
                                        end: end,
                                        branch: slot.input.branch,
                                        run: slot.run
                                    )
                                }
                            }
                        }
                    }
                    // The first error ends the session, and cleanup then ends the other modules,
                    // which could otherwise wait for input that does not come.
                    do {
                        var completed = slots.allSatisfy(\.moduleIDs.isEmpty)
                        while let result = try await group.next() {
                            completed = completed || result
                        }
                        // A change removed every module, so none reached the time.
                        guard completed || time == nil else { throw CancellationError() }
                        for slot in slots where slot.engine is NativeEngine {
                            await slot.engine.close(slot.input.branch, run: slot.run)
                        }
                    } catch {
                        throw await self?.fail(error) ?? error
                    }
                }
            }
            lastFinishWork = work
            // A module can stay suspended after the session ends,
            // so cleanup and the caller's cancellation end the wait.
            let wait = CancellableWait()
            finishWait = wait
            // Cancelling the work ends its modules' cancellable waits.
            // A module's cancellation handler can wait for the session's cleanup,
            // so the work is cancelled in another task, after this wait has ended.
            defer {
                finishWait = nil
                Task.detached { work.cancel() }
            }
            try await withTaskCancellationHandler {
                try await wait.wait(for: work)
            } onCancel: {
                wait.cancel()
            }
            try checkUsable()
            input.withLock { $0 }?.cancel()
            state = .finished
            // A module change can add modules after the finish took its slots above.
            for slot in self.slots { slot.input.branch.finish() }
            // A change that is removing a module ends here, and so does that module.
            let removed = removedSlots
            removal?.cancel()
            for binding in bindings { binding.finish(nil, false) }
            engineRanges.removeAll()
            reportVolatileRange()
            // A change can still wait for a module that prepares,
            // and the finish does not wait for that module to stop.
            let preparing = cancelModuleChanges()
            Task.detached {
                await withTaskGroup(of: Void.self) { group in
                    for engine in preparing { group.addTask { await engine.cancel(error: nil) } }
                    for slot in removed {
                        group.addTask { await slot.engine.close(slot.input.branch, run: slot.run) }
                    }
                }
            }
        } catch {
            if let failure { throw failure }
            if state == .cancelled { throw CancellationError() }
            throw fail(error)
        }
    }

    /// Emits frames held by sample-rate converters before final analysis.
    private func flushConverters() async throws {
        guard let end = timeline.lastEnd else { return }
        let inputs = slots.map(\.input)
        for input in inputs { input.assign() }
        try await BranchInput.perform(inputs) { try await $0.flush(sourceEnd: end) }
    }

    /// Requests that modules skip analysis before a time. This request is best effort.
    /// - Parameter time: The source time before which results are no longer wanted.
    public func cancelAnalysis(before time: CMTime) {
        let slots = slots
        let previous = controls
        controls = Task {
            await previous?.value
            for slot in slots { await slot.engine.cancelAnalysis(before: time) }
        }
    }

    /// Cancels input and analysis, closes results, and waits for module cleanup.
    /// Buffered results are discarded. Repeated calls are safe.
    ///
    /// Unless the session has already finished, the call also waits
    /// for the input operation to end.
    /// An input sequence whose `next()` ignores cancellation delays that end until it returns.
    public func cancelAndFinishNow() async {
        if state == .finished { return }
        if state != .failed { state = .cancelled }
        await startCleanup(error: nil).value
    }

    @discardableResult
    private func startCleanup(error: (any Error)?) -> Task<Void, Never> {
        if let cleanup { return cleanup }
        resumePreparationWaiters(throwing: error ?? CancellationError())
        let active = input.withLock { $0 }
        active?.cancel()
        preparation?.cancel()
        let preparing = cancelModuleChanges()
        let slots = slots
        let bindings = bindings
        // The results close with the session's error before a finish or a release of the analyzer
        // can let a module end its results without it.
        let discarded = DiscardedResults(bindings.map { $0.close(error, error == nil) })
        finishWait?.cancel()
        removal?.cancel()
        let task = Task<Void, Never> {
            for slot in slots {
                slot.input.branch.finish(throwing: error ?? CancellationError())
                slot.input.terminate(error ?? CancellationError())
            }
            // Releasing a discarded result can run code in its attributes,
            // which could wait for a module or for the analyzer,
            // so the results are released outside the analyzer, without waiting for the modules.
            Task.detached { discarded.release() }
            // Engines cancel at the same time, so that one that is slow to cancel
            // does not keep another's callers waiting.
            await withTaskGroup(of: Void.self) { group in
                for engine in preparing { group.addTask { await engine.cancel(error: error) } }
                for slot in slots { group.addTask { await slot.engine.cancel(error: error) } }
            }
            for slot in slots { await slot.run.value }
            _ = await active?.result
        }
        cleanup = task
        engineRanges.removeAll()
        reportVolatileRange()
        return task
    }

    /// Cancels the module changes that have not ended, and takes the engines that prepare,
    /// so that the analyzer does not keep them after it ends.
    ///
    /// A change that is preparing a module stops when the preparation ends,
    /// which can ignore the cancellation. Each change queued behind it stops at once.
    /// - Returns: The engines, which the caller must cancel:
    ///   an executor can ignore the cancellation of the task that prepares it.
    private func cancelModuleChanges() -> [any AnalysisEngine] {
        for change in pendingModuleChanges.values { change.cancel() }
        defer { preparingEngines.removeAll() }
        return preparingEngines
    }

    /// Records a session failure, closes every module's results, and starts cleanup.
    /// - Returns: The recorded failure.
    @discardableResult
    private func fail(_ error: any Error) -> any Error {
        if let failure { return failure }
        if state == .cancelled || state == .finished { return CancellationError() }
        failure = error
        state = error is CancellationError ? .cancelled : .failed
        startCleanup(error: error)
        return error
    }

    private func checkUsable() throws {
        if let failure { throw failure }
        switch state {
        case .cancelled: throw CancellationError()
        case .finished:
            throw SpeechRecognitionError.invalidSessionState("The analyzer has finished.")
        default: break
        }
        if let configurationError { throw configurationError }
    }

    // MARK: Modules and context

    /// Replaces the analyzer's modules.
    ///
    /// Added modules receive input after the current buffer.
    /// Removed modules close their results.
    /// A module that is not Apple-backed first finalizes its consumed input.
    /// An Apple-backed module discards its results that are not final yet:
    /// to keep them, first call ``finalize(through:)`` with a time that the input has passed.
    /// The analyzer does not wait for a module to read input from before its addition.
    /// If you add an Apple-backed module to a running session,
    /// audio that arrives during the change can produce no results for that module
    /// when no more audio follows.
    /// Apple's framework can end the process when a change adds or replaces a ``SpeechDetector-88d0e``.
    /// If the analyzer is preparing its modules, the change waits for that preparation.
    /// Changes apply one at a time, in the order of the calls:
    /// a change waits until the change before it has prepared and installed its modules.
    /// A finish does not wait for a change to add a module.
    /// If the session finishes while a change is adding a module,
    /// the module's results close without a finalization,
    /// the finish cancels the module's preparation,
    /// and the change throws `CancellationError` if it has not installed the module.
    /// The change ends only after the preparation does.
    /// The built-in Core ML models first finish the file or the model that they are loading,
    /// and a custom model can ignore the cancellation.
    /// A change that still waits for its turn then throws an error of the kind
    /// ``SpeechRecognitionError/Kind/invalidSessionState`` and does not claim its modules.
    /// If the session finishes while a change is removing a module that is not Apple-backed,
    /// ``finish(after:)`` stops the module, whose results close without a finalization,
    /// and a finish that finalizes waits for the module's final results.
    /// A finish chooses its modules when it starts to wait for them.
    /// A module that is installed later can read audio until the session finishes,
    /// but loses the results that it has not published by then,
    /// also when this method has returned.
    /// A change that removes every module of a waiting ``finish(after:)`` cancels the session.
    /// Cancelling the task that calls this method cancels the session.
    /// - Parameter newModules: Package modules.
    /// - Throws: A configuration error, or an error from preparing added modules.
    public func setModules(_ newModules: [any SpeechModule]) async throws {
        try checkUsable()
        // A change that overlapped another could remove a module before the other change
        // installed it, so each change waits for the change before it.
        let previous = moduleChange
        moduleChangeCount += 1
        let id = moduleChangeCount
        let change = Task {
            defer { self.pendingModuleChanges[id] = nil }
            // Cleanup cancels this task, which ends the wait while the change before it
            // still runs. That change's own error does not stop this one:
            // a change that was rejected for its configuration leaves the session usable.
            if let previous { try? await CancellableWait.value(of: previous) }
            try await self.applyModules(newModules)
        }
        moduleChange = change
        pendingModuleChanges[id] = change
        try await withTaskCancellationHandler {
            try await change.value
        } onCancel: {
            Task { await self.cancelAndFinishNow() }
        }
    }

    private func applyModules(_ newModules: [any SpeechModule]) async throws {
        // The recorded session error comes first. Without one, a cancelled change stops here,
        // because the change before it can still be running.
        try checkUsable()
        try Task.checkCancellation()
        // A preparation in progress has already taken the current modules,
        // so the change waits for it and then adds and removes engines.
        if !prepared, let preparation {
            preparationWaitCount += 1
            try await settle(preparation, interruptible: true)
        }
        let newIDs = Set(newModules.map { ObjectIdentifier($0) })
        // The change keeps an installed module without claiming it again,
        // so a claim would not reject a module that the change names twice.
        guard newIDs.count == newModules.count else {
            throw SpeechRecognitionError.invalidSessionState(
                "A module change names a module more than once."
            )
        }
        let kept = bindings.filter { newIDs.contains($0.id) }
        let removed = bindings.filter { !newIDs.contains($0.id) }
        let (added, error) = Self.bind(
            newModules.filter { module in !kept.contains { $0.id == ObjectIdentifier(module) } },
            isChange: true
        )
        if let error { throw error }
        bindings = kept + added
        modules = newModules
        guard prepared else {
            for binding in removed { binding.finish(nil, false) }
            return
        }
        do {
            let work = Task {
                defer { self.removal = nil }
                try await self.removeEngines(for: removed)
            }
            // A module can stay suspended after the session ends, so cleanup ends this wait.
            removal = Task { try await CancellableWait.value(of: work) }
            try await withTaskCancellationHandler {
                try await work.value
            } onCancel: {
                work.cancel()
            }
            // The session can end during the removal. Cleanup has then taken the engines
            // to cancel, and would not cancel an engine that is created after it.
            try checkUsable()
            if !added.isEmpty { try await addEngines(for: added, natural: lastInputFormat) }
        } catch is EngineClosed {
            // The session has ended, or a finish has closed the engine and waits for another one.
            // The change ends without the added modules, none of which has an engine.
            let ids = Set(added.map(\.id))
            bindings.removeAll { ids.contains($0.id) }
            modules.removeAll { ids.contains(ObjectIdentifier($0)) }
            for binding in added { binding.finish(failure, false) }
            throw failure ?? CancellationError()
        } catch {
            throw fail(error)
        }
    }

    /// The slots of the modules that a change is removing, and has not removed yet.
    /// The change takes the bindings of these modules out before it starts the removal.
    private var removedSlots: [Slot] {
        let ids = Set(bindings.map(\.id))
        return slots.filter { $0.engine.id != native?.id && $0.moduleIDs.isDisjoint(with: ids) }
    }

    private func removeEngines(for removed: [ModuleBinding]) async throws {
        let removedIDs = Set(removed.map(\.id))
        // An input operation can send to a module until its slot is removed below.
        for slot in slots
        where slot.engine.id != native?.id && !slot.moduleIDs.isDisjoint(with: removedIDs) {
            slot.input.markRemoved()
        }
        if let native, let index = slots.firstIndex(where: { $0.engine.id == native.id }) {
            let remaining = slots[index].moduleIDs.subtracting(removedIDs)
            if remaining.count != slots[index].moduleIDs.count {
                try await native.setMembers(
                    bindings.filter { remaining.contains($0.id) }.compactMap { binding in
                        if case .native(let member) = binding.backend { return (binding, member) }
                        return nil
                    }
                )
                slots[index].moduleIDs = remaining
            }
        }
        let end = timeline.lastEnd
        for slot in slots
        where slot.engine.id != native?.id && !slot.moduleIDs.isDisjoint(with: removedIDs) {
            do {
                if let end { try await flushConverter(of: slot.input, through: end) }
                try await slot.engine.finishThroughEndOfInput(
                    end: end,
                    branch: slot.input.branch,
                    run: slot.run
                )
            } catch is CancellationError where finishing && slot.input.branch.isFinished {
                // A finish closed the module first, and still waits for the other modules.
                try checkUsable()
                try Task.checkCancellation()
            }
        }
        slots.removeAll { $0.engine.id != native?.id && !$0.moduleIDs.isDisjoint(with: removedIDs) }
        let remainingIDs = Set(slots.filter { !$0.moduleIDs.isEmpty }.map(\.engine.id))
        engineRanges = engineRanges.filter { remainingIDs.contains($0.key) }
        reportVolatileRange()
    }

    /// Gives a module the frames that its converter holds, before a change removes the module.
    ///
    /// An input operation can still be sending to the module, and it uses the converter,
    /// so the flush waits until the assigned work has settled.
    /// The flush itself does not suspend, so no input operation can start work during it.
    /// The method returns when the module has processed the frames.
    private func flushConverter(of input: BranchInput, through end: CMTime) async throws {
        // Later input also pushes out the held frames, so a feeder that is always ahead
        // of this method does not extend the wait.
        while input.assignedEnd != nil, input.pending > 0, input.coverage(of: end) == nil,
            let settlement = input.captureSettlement()
        {
            _ = try await settlement.value()
        }
        // The frames have the source end of the buffer before them,
        // so the finalization's wait for that time does not include them.
        if input.pending == 0, let mark = try input.flushNow() {
            try await input.branch.waitUntilProcessed(mark: mark)
        }
    }

    /// The analysis context for the modules.
    public var context: AnalysisContext { contextValue }

    /// Replaces the analysis context.
    ///
    /// A module that is not prepared yet receives the new context when the analyzer prepares it,
    /// and a module that is preparing receives it when its preparation ends.
    /// If the module cannot apply it then, its error fails the session,
    /// and this method, which has returned, does not throw it.
    /// A prepared module receives it at once.
    /// A module whose model applies the context uses it as soon as possible;
    /// another model ignores it without an error.
    /// - Parameter newContext: The replacement context.
    /// - Throws: An error if a prepared module cannot apply a context that its model uses.
    ///   The session continues, and the other modules can keep the previous context.
    public func setContext(_ newContext: AnalysisContext) async throws {
        try checkUsable()
        contextValue = newContext
        contextChangeCount += 1
        for slot in slots { try await slot.engine.setContext(newContext) }
    }

    /// Sets or clears the volatile range handler.
    ///
    /// When no range is volatile any more, the handler receives an empty range
    /// at the end of the last one.
    /// This also happens when a range is still volatile
    /// and a change removes its module, or the session finishes, fails, or is cancelled.
    /// - Parameter handler: Called with the new range and whether its start and end changed.
    public func setVolatileRangeChangedHandler(
        _ handler:
            sending ((_ range: CMTimeRange, _ changedStart: Bool, _ changedEnd: Bool) -> Void)?
    ) {
        volatileHandler = handler
    }

    /// Records the volatile range of an engine. Tests also call this method.
    func updateVolatileRange(_ id: ObjectIdentifier, _ range: CMTimeRange?) {
        // An engine can report a range after its modules or the session has ended.
        guard cleanup == nil, state != .finished,
            slots.contains(where: { $0.engine.id == id && !$0.moduleIDs.isEmpty })
        else { return }
        engineRanges[id] = range
        reportVolatileRange()
    }

    /// Updates the range that covers every engine's range, and reports a change.
    private func reportVolatileRange() {
        let ranges = engineRanges.values
        let union = ranges.reduce(nil as CMTimeRange?) { union, range in
            guard let union else { return range }
            return CMTimeRange(start: min(union.start, range.start), end: max(union.end, range.end))
        }
        guard union != volatileRange else { return }
        let previous = volatileRange
        volatileRange = union
        let reported = union ?? CMTimeRange(start: previous?.end ?? .zero, duration: .zero)
        volatileHandler?(
            reported,
            reported.start != previous?.start,
            reported.end != previous?.end
        )
    }

    // MARK: Formats

    /// Returns the best format for the modules from installed assets.
    /// - Parameter modules: Package modules.
    /// - Returns: A format, or `nil` if no format is available.
    public static func bestAvailableAudioFormat(compatibleWith modules: [any SpeechModule]) async
        -> AVAudioFormat?
    {
        await bestAvailableAudioFormat(compatibleWith: modules, considering: nil)
    }

    /// Returns the best format for the modules, preferring the natural format of the input.
    ///
    /// The analyzer converts input for each module, so any input format works.
    /// This method returns the natural format when every module accepts it.
    /// - Parameters:
    ///   - modules: Package modules.
    ///   - naturalFormat: The format of the input, if known.
    /// - Returns: A format, or `nil` if no format is available.
    public static func bestAvailableAudioFormat(
        compatibleWith modules: [any SpeechModule],
        considering naturalFormat: AVAudioFormat?
    ) async -> AVAudioFormat? {
        guard let groups = try? ModuleGroups(modules) else { return nil }
        if groups.models.isEmpty && groups.diarizers.isEmpty {
            return await Speech.SpeechAnalyzer.bestAvailableAudioFormat(
                compatibleWith: groups.native,
                considering: naturalFormat
            )
        }
        var lists: [[AVAudioFormat]] = []
        for module in modules { lists.append(await module.availableCompatibleAudioFormats) }
        if let naturalFormat,
            lists.allSatisfy({ $0.contains { $0.isEqual(naturalFormat) } })
        {
            return naturalFormat
        }
        return lists.first?.first
    }
}

/// A caller input sequence or file, read in bounded blocks.
enum InputSource: Sendable {
    case sequence(AnyInputSequence)
    case file(FileSource)

    func makeIterator(continuingAt lastEnd: CMTime?) -> InputIterator {
        switch self {
        case .sequence(let sequence): .sequence(sequence.makeIterator())
        case .file(let file): .file(file, base: lastEnd, start: file.file.framePosition)
        }
    }
}

enum InputIterator {
    case sequence(AnyInputSequence.Iterator)
    case file(FileSource, base: CMTime?, start: AVAudioFramePosition)

    /// Returns the next buffer and its explicit start time, if any.
    mutating func next() async throws -> (AVAudioPCMBuffer, CMTime?)? {
        switch self {
        case .sequence(let iterator):
            let input: AnalyzerInput?
            do {
                input = try await iterator.next()
            } catch let error as CancellationError {
                throw SourceCancellation(error: error)
            }
            guard let input else { return nil }
            return (input.buffer, input.bufferStartTime)
        case .file(let source, let base, let start):
            return try source.read(base: base, start: start)
        }
    }
}

/// A `CancellationError` that an input sequence threw,
/// marked to tell it from the one that the end of the session throws.
private struct SourceCancellation: Error {
    let error: CancellationError
}

/// A type-erased native input sequence.
struct AnyInputSequence: Sendable {
    private let make: @Sendable () -> Iterator

    init<S: AsyncSequence & Sendable>(_ sequence: S) where S.Element == AnalyzerInput {
        make = {
            var iterator = sequence.makeAsyncIterator()
            return Iterator { try await iterator.next() }
        }
    }

    func makeIterator() -> Iterator { make() }

    struct Iterator {
        let next: () async throws -> AnalyzerInput?
    }
}

/// A file read from its current position in bounded blocks.
///
/// The analyzer owns the file for the duration of one input operation.
struct FileSource: @unchecked Sendable {
    let file: AVAudioFile
    static let blockFrames: AVAudioFrameCount = 4096

    /// Reads the next block and computes its source start time.
    func read(base: CMTime?, start: AVAudioFramePosition) throws -> (AVAudioPCMBuffer, CMTime?)? {
        guard file.framePosition < file.length else { return nil }
        let format = file.processingFormat
        let position = file.framePosition
        let count = AVAudioFrameCount(min(Int64(Self.blockFrames), file.length - position))
        guard let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: count) else {
            throw SpeechRecognitionError.invalidAudio("Cannot allocate a file input block.")
        }
        try file.read(into: buffer, frameCount: count)
        guard buffer.frameLength > 0 else { return nil }
        let rate = CMTimeScale(format.sampleRate)
        let origin = base ?? CMTime(value: start, timescale: rate)
        return (buffer, origin + CMTime(value: position - start, timescale: rate))
    }
}

/// The results that cleanup discarded, which it releases outside the analyzer.
private final class DiscardedResults: Sendable {
    private let results: Mutex<[any Sendable]>

    init(_ results: [any Sendable]) { self.results = Mutex(results) }

    /// Releases the results outside the lock.
    func release() {
        let released = results.withLock { results in
            defer { results = [] }
            return results
        }
        _ = released
    }
}
