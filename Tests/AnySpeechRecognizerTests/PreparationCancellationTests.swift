import AVFoundation
import CoreML
import CoreMedia
import Foundation
import Synchronization
import Testing

@testable import AnySpeechRecognizer

/// The steps of a load, each of which loads a fake model.
/// One step waits until the test resumes it, as a Core ML load goes on after a cancellation.
final class LoadSteps: Sendable {
    final class Model: Sendable {
        let name: String
        init(name: String) { self.name = name }
    }

    /// The tests only ask whether the object still exists, so it can have any type.
    private struct Object: @unchecked Sendable {
        let name: String
        weak var value: AnyObject?
    }

    private struct State {
        var started: [String] = []
        var objects: [Object] = []
    }

    /// Opens when the step that waits has started.
    let waiting = Latch()
    private let state = Mutex(State())
    private let waitingStep: Int?
    private let error: TestFailure?
    private let semaphore = DispatchSemaphore(value: 0)

    /// - Parameters:
    ///   - waitingStep: The index of the step that waits for ``resume()``, or `nil` for none.
    ///   - error: The error that this step throws after the wait.
    init(waitingStep: Int? = nil, error: TestFailure? = nil) {
        self.waitingStep = waitingStep
        self.error = error
    }

    /// The names of the steps that have started.
    var started: [String] { state.withLock { $0.started } }
    /// The names of the loaded models and engines that still exist.
    var held: [String] { state.withLock { $0.objects.filter { $0.value != nil }.map(\.name) } }

    func load(_ name: String) throws -> Model {
        let index = state.withLock { state in
            state.started.append(name)
            return state.started.count - 1
        }
        if index == waitingStep {
            waiting.open()
            semaphore.wait()
            if let error { throw error }
        }
        return track(Model(name: name), as: name)
    }

    /// Adds an object to those that ``held`` reports, without a reference that keeps it.
    func track<Value: AnyObject>(_ value: Value, as name: String = "engine") -> Value {
        let object = Object(name: name, value: value)
        state.withLock { $0.objects.append(object) }
        return value
    }

    func resume() { semaphore.signal() }
}

/// The built-in executors with fake models, and real files where they read some.
enum LoadingBackend: CaseIterable {
    case cohere, parakeet, qwen, sortformer, tinyASR

    /// An executor of either protocol.
    struct Executor: Sendable {
        let prepare: @Sendable () async throws -> Void
        let cancel: @Sendable () async -> Void
    }

    /// The models of a complete load, in order.
    var steps: [String] {
        switch self {
        case .cohere:
            [CoreMLCohereEngine.decoderName, CoreMLCohereEngine.alignerName]
                + Array(repeating: CoreMLCohereEngine.encoderName, count: 3)
        case .parakeet:
            [
                CoreMLParakeetEngine.liveEncoderName, "Encoder.mlmodelc", "Decoder.mlmodelc",
                "JointDecisionv3.mlmodelc",
            ]
        case .qwen: [CoreMLQwenEngine.encoderName, CoreMLQwenEngine.decoderName]
        case .sortformer: ["Sortformer"]
        case .tinyASR: ["256 cpuAndGPU", "1088 cpuAndGPU"]
        }
    }

    private func stage(in directory: URL) throws {
        func write(_ data: Data, to name: String) throws {
            try data.write(to: directory.appending(path: name))
        }
        switch self {
        case .cohere:
            let fixture = try #require(
                Bundle.module.url(forResource: "alignment", withExtension: "json", subdirectory: "Fixtures")
            )
            let contents = try JSONSerialization.jsonObject(with: Data(contentsOf: fixture))
            let tokenizers = try #require((contents as? [String: Any])?["tokenizers"])
            try write(
                Data(CohereTestSupport.configurationJSON().utf8),
                to: CoreMLCohereEngine.configurationName
            )
            try write(
                JSONSerialization.data(withJSONObject: tokenizers),
                to: CoreMLCohereEngine.tokenizersName
            )
        case .parakeet:
            let count = ParakeetSpeechModel().variant.modelDescription.vocabularySize
            try write(
                JSONEncoder().encode((0 ..< count).map { "\($0)" }),
                to: ParakeetSpeechModel().manifest.components.vocabulary
            )
            // The live encoder is used only when the directory has it.
            try write(Data(), to: CoreMLParakeetEngine.liveEncoderName)
        case .qwen:
            try write(
                Data(QwenTestSupport.configurationJSON().utf8),
                to: CoreMLQwenEngine.configurationName
            )
            try write(
                JSONEncoder().encode(QwenTestSupport.strings),
                to: CoreMLQwenEngine.vocabularyName
            )
        case .sortformer: break
        case .tinyASR: try TinyASRModelTests.stage(TinyASRTestSupport.configuration, in: directory)
        }
    }

    /// Runs a test with an executor whose models `steps` loads.
    func withExecutor(
        _ steps: LoadSteps,
        _ body: (Executor, _ directory: URL) async throws -> Void
    ) async throws {
        let directory = URL.temporaryDirectory.appending(path: "anyspeech-\(UUID())")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        try stage(in: directory)
        try await body(executor(steps, directory), directory)
    }

    private func executor(_ steps: LoadSteps, _ directory: URL) -> Executor {
        guard self != .sortformer else {
            let model = SortformerDiarizationModel(
                manifest: .builtIn,
                store: .shared,
                makeInference: { _, _ in
                    _ = try steps.load("Sortformer")
                    return steps.track(ToneInference())
                }
            )
            let executor = SortformerExecutor(model: model)
            return Executor(
                prepare: {
                    try await executor.prepare(
                        .init(request: .init(), audioFormat: AudioFormats.monoFloat16k)
                    )
                },
                cancel: { await executor.cancel() }
            )
        }
        let (executor, request) = speechExecutor(steps, directory)
        return Executor(
            prepare: {
                try await executor.prepare(
                    .init(request: request, audioFormat: AudioFormats.monoFloat16k)
                )
            },
            cancel: { await executor.cancel() }
        )
    }

    /// An executor and the request that loads the most models.
    private func speechExecutor(_ steps: LoadSteps, _ directory: URL)
        -> (any SpeechRecognitionExecutor, SpeechRecognitionRequest)
    {
        let volatile = SpeechRecognitionRequest.transcription(
            .init(reportingOptions: [.volatileResults])
        )
        switch self {
        case .cohere:
            return (
                Self.makeCohereExecutor(steps, directory),
                .transcription(.init(attributeOptions: [.audioTimeRange]))
            )
        case .parakeet:
            let model = ParakeetSpeechModel(assets: .directory(directory))
            let executor = ParakeetExecutor(model: model) { _, configuration, _ in
                _ = try CoreMLParakeetEngine.loadModels(
                    encoderName: #require(configuration.encoderName),
                    forcedCommitEncoderName: configuration.forcedCommitEncoderName,
                    loadEncoder: steps.load,
                    loadNetwork: steps.load
                )
                return steps.track(FakeParakeetEngine(forcedCommitWindow: true))
            }
            return (executor, volatile)
        case .qwen:
            let model = QwenSpeechModel(assets: .directory(directory))
            let executor = QwenExecutor(model: model) { _, _, configuration in
                _ = try CoreMLQwenEngine.loadModels(steps.load)
                return steps.track(FakeQwenEngine(configuration: configuration, scripts: [[]]))
            }
            return (executor, .transcription(.init()))
        case .sortformer: preconditionFailure("Sortformer has no speech executor.")
        case .tinyASR:
            struct Window: CoreMLTinyASREncoder.Window {
                let model: LoadSteps.Model
                func encode(_ features: [Float], frames: Int) throws -> [Float] { [] }
            }
            let model = TinyASRSpeechModel(
                language: .init(identifier: "en"),
                assets: .directory(directory)
            )
            let executor = TinyASRExecutor(model: model) { _, files, _, units in
                steps.track(
                    CoreMLTinyASREncoder(windows: files.configuration.windows, computeUnits: units) {
                        try Window(model: steps.load("\($0) \($1.name)"))
                    }
                )
            }
            return (executor, volatile)
        }
    }

    /// Loads the Core ML engine from a directory without Core ML models.
    func loadBuiltInEngine(from directory: URL) throws {
        switch self {
        case .cohere:
            _ = try CoreMLCohereEngine(
                directory: directory,
                configuration: CohereTestSupport.configuration(),
                encoderComputeUnits: .cpuOnly,
                decoderComputeUnits: .cpuOnly,
                loadsAligner: true
            )
        case .parakeet: _ = try CoreMLParakeetEngine(directory: directory)
        case .qwen:
            _ = try CoreMLQwenEngine(
                directory: directory,
                configuration: QwenTestSupport.configuration(),
                encoderComputeUnits: .cpuOnly,
                decoderComputeUnits: .cpuOnly
            )
        case .sortformer: _ = try CoreMLSortformerEngine(contentsOf: directory, computeUnits: .cpuOnly)
        case .tinyASR:
            _ = try CoreMLTinyASREncoder(
                directory: directory,
                configuration: TinyASRTestSupport.configuration,
                weights: TinyASRWeights(data: TinyASRTestSupport.weights()),
                language: 0,
                computeUnits: .cpuOnly
            )
        }
    }

    static func makeCohereExecutor(_ steps: LoadSteps, _ directory: URL) -> CohereExecutor {
        CohereExecutor(model: CohereSpeechModel(assets: .directory(directory))) {
            _,
            _,
            configuration,
            timesWords in
            _ = try CoreMLCohereEngine.loadModels(
                configuration: configuration,
                loadsAligner: timesWords,
                load: steps.load,
                interface: { model in
                    let audio = configuration.audio
                    return switch model.name {
                    case CoreMLCohereEngine.decoderName:
                        .init(inputs: [
                            "causal_mask": .fixed([1, 1, 1, configuration.contextLength]),
                            "cross_mask": .fixed([1, 1, 1, audio.tokens]),
                        ])
                    case CoreMLCohereEngine.alignerName:
                        CoreMLCohereEngineTests.contract2Aligner(configuration: configuration)
                    default:
                        .init(inputs: [
                            "mel": .enumerated(audio.windows.map { [1, audio.melBins, $0] })
                        ])
                    }
                }
            )
            return steps.track(FakeCohereEngine(configuration: configuration, scripts: [[]]))
        }
    }
}

/// A cancelled preparation of a built-in model stops before the next step of its load.
@Suite(.timeLimit(.minutes(1)), .serialized) struct PreparationCancellationTests {
    /// The ways to cancel a preparation.
    enum Cancellation: CaseIterable {
        /// The task that called ``SpeechRecognitionExecutor/prepare(_:)`` is cancelled.
        case caller
        /// ``SpeechRecognitionExecutor/cancel()`` is called.
        case executor

        /// Returns when the cancellation has been requested, and does not wait for the load.
        func callAsFunction(
            _ preparation: Task<Void, any Error>,
            of executor: LoadingBackend.Executor
        ) async throws {
            switch self {
            case .caller: preparation.cancel()
            case .executor: try await completing { await executor.cancel() }
            }
        }
    }

    /// Cancels a preparation during the step that waits, and then lets that step end.
    private func cancelLoad(
        of backend: LoadingBackend,
        by cancellation: Cancellation,
        _ steps: LoadSteps
    ) async throws {
        try await backend.withExecutor(steps) { executor, _ in
            defer { steps.resume() }
            let preparation = Task { try await executor.prepare() }
            try await completing { await steps.waiting.wait() }
            try await cancellation(preparation, of: executor)
            steps.resume()
            await #expect(throws: CancellationError.self) { try await preparation.value }
            // The executor still exists, and nothing holds what the steps have loaded.
            #expect(steps.held == [])
        }
    }

    /// A cancellation during any step starts no other step. The last step completes the load,
    /// and the cancellation still ends the preparation.
    @Test(arguments: LoadingBackend.allCases, Cancellation.allCases)
    func startsNoOtherStep(backend: LoadingBackend, cancellation: Cancellation) async throws {
        for step in backend.steps.indices {
            let steps = LoadSteps(waitingStep: step)
            try await cancelLoad(of: backend, by: cancellation, steps)
            #expect(steps.started == Array(backend.steps[...step]))
        }
    }

    /// The caller has cancelled the preparation, so the failure of a step is not its error.
    /// TinyASR does not load the window on the CPU instead.
    @Test(arguments: LoadingBackend.allCases, Cancellation.allCases)
    func reportsTheCancellationInsteadOfAFailure(
        backend: LoadingBackend,
        cancellation: Cancellation
    ) async throws {
        let steps = LoadSteps(waitingStep: 0, error: .backend)
        try await cancelLoad(of: backend, by: cancellation, steps)
        #expect(steps.started == [backend.steps[0]])
    }

    @Test(arguments: LoadingBackend.allCases, Cancellation.allCases)
    func startsNothingAfterACancellation(
        backend: LoadingBackend,
        cancellation: Cancellation
    ) async throws {
        let steps = LoadSteps()
        try await backend.withExecutor(steps) { executor, _ in
            if cancellation == .executor { await executor.cancel() }
            let preparation = Task {
                if cancellation == .caller { withUnsafeCurrentTask { $0?.cancel() } }
                try await executor.prepare()
            }
            await #expect(throws: CancellationError.self) { try await preparation.value }
        }
        #expect(steps.started == [])
    }

    /// A cancellation while the files are read starts no model:
    /// the built-in engines check for it before the first one.
    @Test(arguments: LoadingBackend.allCases.filter { $0 != .sortformer })
    func startsNoCoreMLModelInACancelledTask(backend: LoadingBackend) async throws {
        try await backend.withExecutor(LoadSteps()) { _, directory in
            let load = Task {
                withUnsafeCurrentTask { $0?.cancel() }
                try backend.loadBuiltInEngine(from: directory)
            }
            await #expect(throws: CancellationError.self) { try await load.value }
        }
    }

    /// A cancellation while the configuration is read leaves out the next file, which is missing here.
    @Test(arguments: [LoadingBackend.cohere, .tinyASR])
    func readsNoOtherFileInACancelledTask(backend: LoadingBackend) async throws {
        try await backend.withExecutor(LoadSteps()) { _, directory in
            let isCohere = backend == .cohere
            let file = isCohere ? CoreMLCohereEngine.tokenizersName : TinyASRModelFiles.weightsName
            try FileManager.default.removeItem(at: directory.appending(path: file))
            let load = Task {
                withUnsafeCurrentTask { $0?.cancel() }
                if isCohere {
                    _ = try CohereModelFiles(directory: directory)
                } else {
                    _ = try TinyASRModelFiles(directory: directory)
                }
            }
            await #expect(throws: CancellationError.self) { try await load.value }
        }
    }

    /// Without a cancellation, every step runs, and the executor holds the engine until it is cancelled.
    @Test(arguments: LoadingBackend.allCases) func loadsEveryStep(backend: LoadingBackend) async throws {
        let steps = LoadSteps()
        try await backend.withExecutor(steps) { executor, _ in
            try await executor.prepare()
            #expect(steps.started == backend.steps)
            #expect(steps.held.contains("engine"))
            await executor.cancel()
            #expect(steps.held == [])
        }
    }
}

/// The end of a session stops the load of a module that the session prepares.
@Suite(.timeLimit(.minutes(1)), .serialized) struct SessionLoadCancellationTests {
    struct Model: SpeechRecognitionModel {
        let modelID = "test/loading"
        let capabilities = SpeechRecognitionCapabilities(transcription: .init(), liveInput: true)
        let executor: CohereExecutor
        func makeExecutor() -> any SpeechRecognitionExecutor { executor }
    }

    /// The cancellation waits for the input operation, whose preparation waits for the step that runs,
    /// so nothing is loaded when it returns.
    @Test func cancellingTheSessionStopsTheLoad() async throws {
        let steps = LoadSteps(waitingStep: 0)
        try await LoadingBackend.cohere.withExecutor(steps) { _, directory in
            defer { steps.resume() }
            let model = Model(executor: LoadingBackend.makeCohereExecutor(steps, directory))
            let analyzer = SpeechAnalyzer(modules: [SpeechTranscriber(model: model)])
            let (url, file) = try audioFile()
            defer { try? FileManager.default.removeItem(at: url) }
            let analysis = Task { try await analyzer.analyzeSequence(from: file) }
            try await completing { await steps.waiting.wait() }
            let cancellation = Task { await analyzer.cancelAndFinishNow() }
            // The state changes together with the cancellation of the preparation.
            await eventually { await analyzer.state == .cancelled }
            let early = await finishing(within: .milliseconds(100)) { await cancellation.value }
            #expect(early == nil)
            steps.resume()
            try await completing { await cancellation.value }
            #expect(steps.started == [CoreMLCohereEngine.decoderName])
            #expect(steps.held == [])
            await #expect(throws: CancellationError.self) { try await analysis.value }
        }
    }

    /// The finish does not wait for the step that runs, and the change ends after it.
    @Test func finishingTheSessionStopsTheLoadOfAnAddedModule() async throws {
        let steps = LoadSteps(waitingStep: 0)
        try await LoadingBackend.cohere.withExecutor(steps) { _, directory in
            defer { steps.resume() }
            let kept = SpeechTranscriber(model: FakeModel(executor: FakeExecutor()))
            let model = Model(executor: LoadingBackend.makeCohereExecutor(steps, directory))
            let analyzer = SpeechAnalyzer(modules: [kept])
            let (url, file) = try audioFile()
            defer { try? FileManager.default.removeItem(at: url) }
            _ = try await analyzer.analyzeSequence(from: file)
            let change = Task { try await analyzer.setModules([kept, SpeechTranscriber(model: model)]) }
            try await completing { await steps.waiting.wait() }
            try await completing { try await analyzer.finalizeAndFinishThroughEndOfInput() }
            steps.resume()
            await #expect(throws: CancellationError.self) { try await change.value }
            #expect(steps.started == [CoreMLCohereEngine.decoderName])
            #expect(steps.held == [])
        }
    }
}
