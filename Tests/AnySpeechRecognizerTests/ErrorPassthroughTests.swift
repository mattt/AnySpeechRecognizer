import AVFoundation
import CoreML
import CoreMedia
import Foundation
import Speech
import Testing

@testable import AnySpeechRecognizer

private struct InputFailure: Error, Equatable { let id: Int }

/// The analyzer and its modules' results report the error of its source.
@Suite struct ErrorPassthroughTests {
    /// The input sequence's error reaches the input operation and the results.
    @Test func anInputErrorIsUnchanged() async throws {
        let transcriber = SpeechTranscriber(model: FakeModel(executor: FakeExecutor()))
        let analyzer = SpeechAnalyzer(modules: [transcriber])
        let (stream, continuation) = AsyncThrowingStream<AnalyzerInput, any Error>.makeStream()
        continuation.yield(input(frames: 16_000))
        continuation.finish(throwing: InputFailure(id: 7))
        await #expect(throws: InputFailure(id: 7)) { try await analyzer.analyzeSequence(stream) }
        #expect(await analyzer.state == .failed)
        await #expect(throws: InputFailure(id: 7)) { try await collect(transcriber) }
    }

    /// A custom model's preparation error reaches the caller and the results.
    @Test func aPreparationErrorIsUnchanged() async throws {
        let executor = FakeExecutor(preparationError: .backend)
        let transcriber = SpeechTranscriber(model: FakeModel(executor: executor))
        let analyzer = SpeechAnalyzer(modules: [transcriber])
        await #expect(throws: TestFailure.backend) { try await analyzer.prepareToAnalyze(in: nil) }
        await #expect(throws: TestFailure.backend) { try await collect(transcriber) }
    }

    /// An installation reports the provider's error.
    @Test func anInstallationErrorIsUnchanged() async throws {
        let request = AssetInstallationRequest(progress: Progress(totalUnitCount: 1)) {
            throw TestFailure.backend
        }
        await #expect(throws: TestFailure.backend) { try await request.downloadAndInstall() }
    }

    /// Core ML's error becomes a backend failure; the package's errors and cancellation do not.
    @Test func onlyOtherErrorsBecomeBackendFailures() throws {
        #expect(try reportingBackendFailures { 1 } == 1)
        let wrapped = #expect(throws: SpeechRecognitionError.self) {
            try reportingBackendFailures { throw TestFailure.backend }
        }
        #expect(wrapped?.kind == .backendFailure)
        #expect(wrapped?.underlyingError as? TestFailure == .backend)
        let kept = #expect(throws: SpeechRecognitionError.self) {
            try reportingBackendFailures { throw SpeechRecognitionError.missingAssets("a") }
        }
        #expect(kept?.kind == .missingAssets)
        #expect(throws: CancellationError.self) {
            try reportingBackendFailures { throw CancellationError() }
        }
    }

    /// A Sortformer directory that is not a Core ML model is a backend failure,
    /// and one that does not exist is a missing asset.
    @Test func sortformerReportsAModelThatDoesNotLoad() async throws {
        let directory = URL.temporaryDirectory.appending(path: "anyspeech-\(UUID()).mlmodelc")
        let model = SortformerDiarizationModel(assets: .compiledModel(directory))
        #expect(throws: SpeechRecognitionError.self) {
            try CoreMLSortformerEngine(contentsOf: directory, computeUnits: .cpuOnly)
        }
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let error = #expect(throws: SpeechRecognitionError.self) {
            try model.makeInference(directory, .cpuOnly)
        }
        #expect(error?.kind == .backendFailure)
        #expect(error?.underlyingError != nil)
    }

    /// Writes a staged directory with valid metadata and directories that are not Core ML models.
    private func stage(_ models: [String], _ files: [String: Data]) throws -> URL {
        let directory = URL.temporaryDirectory.appending(path: "anyspeech-\(UUID())")
        for name in models {
            let model = directory.appending(path: name)
            try FileManager.default.createDirectory(at: model, withIntermediateDirectories: true)
            try Data().write(to: model.appending(path: "model.mil"))
        }
        for (name, data) in files { try data.write(to: directory.appending(path: name)) }
        return directory
    }

    private func expectLoadFailure(of model: some SpeechRecognitionModel) async {
        let analyzer = SpeechAnalyzer(modules: [SpeechTranscriber(model: model)])
        let error = await #expect(throws: SpeechRecognitionError.self) {
            try await analyzer.prepareToAnalyze(in: nil)
        }
        #expect(error?.kind == .backendFailure)
        #expect((error?.underlyingError as NSError?)?.domain == MLModelErrorDomain)
    }

    @Test func parakeetReportsAModelThatDoesNotLoad() async throws {
        let defaults = ParakeetSpeechModel()
        let components = defaults.manifest.components
        let count = defaults.variant.modelDescription.vocabularySize
        let directory = try stage(
            [components.encoder, components.decoder, components.joint],
            [components.vocabulary: JSONEncoder().encode((0 ..< count).map { "\($0)" })]
        )
        defer { try? FileManager.default.removeItem(at: directory) }
        await expectLoadFailure(of: ParakeetSpeechModel(assets: .directory(directory)))
    }

    @Test func qwenReportsAModelThatDoesNotLoad() async throws {
        let directory = try stage(
            [CoreMLQwenEngine.encoderName, CoreMLQwenEngine.decoderName],
            [
                CoreMLQwenEngine.configurationName: Data(QwenTestSupport.configurationJSON().utf8),
                CoreMLQwenEngine.vocabularyName: JSONEncoder().encode(QwenTestSupport.strings),
            ]
        )
        defer { try? FileManager.default.removeItem(at: directory) }
        await expectLoadFailure(of: QwenSpeechModel(assets: .directory(directory)))
    }

    @Test func cohereReportsAModelThatDoesNotLoad() async throws {
        let fixture = try #require(
            Bundle.module.url(
                forResource: "alignment",
                withExtension: "json",
                subdirectory: "Fixtures"
            )
        )
        let contents = try JSONSerialization.jsonObject(with: Data(contentsOf: fixture))
        let tokenizers = try #require((contents as? [String: Any])?["tokenizers"])
        let directory = try stage(
            [CoreMLCohereEngine.encoderName, CoreMLCohereEngine.decoderName, CoreMLCohereEngine.alignerName],
            [
                CoreMLCohereEngine.configurationName: Data(CohereTestSupport.configurationJSON().utf8),
                CoreMLCohereEngine.tokenizersName: JSONSerialization.data(withJSONObject: tokenizers),
            ]
        )
        defer { try? FileManager.default.removeItem(at: directory) }
        await expectLoadFailure(of: CohereSpeechModel(assets: .directory(directory)))
    }

    @Test func tinyASRReportsAModelThatDoesNotLoad() async throws {
        let directory = URL.temporaryDirectory.appending(path: "anyspeech-\(UUID())")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        try TinyASRModelTests.stage(TinyASRTestSupport.configuration, in: directory)
        await expectLoadFailure(
            of: TinyASRSpeechModel(language: .init(identifier: "en"), assets: .directory(directory))
        )
    }

    /// The built-in executors with fake engines, and audio that gives each one a result.
    enum BuiltIn: CaseIterable {
        case parakeet, qwen, cohere, tinyASR

        func make() async throws -> (any SpeechRecognitionExecutor, [Float]) {
            switch self {
            case .parakeet:
                let executor = ParakeetExecutor(model: ParakeetSpeechModel())
                await executor.use(
                    FakeParakeetEngine(),
                    vocabulary: ToneSpeech.vocabulary,
                    request: .transcription(.init()),
                    configuration: ParakeetRecognizerTests.file
                )
                return (executor, ToneSpeech.script(count: 9, spacing: 12).samples)
            case .qwen:
                let executor = QwenExecutor(model: QwenExecutorTests.model)
                let engine = FakeQwenEngine(scripts: [QwenTestSupport.englishReply])
                await executor.use(
                    QwenRecognizer(
                        engine: engine,
                        vocabulary: QwenTestSupport.vocabulary,
                        prefill: nil
                    )
                )
                return (executor, QwenTestSupport.tone(seconds: 5))
            case .cohere:
                let executor = CohereExecutor(model: CohereExecutorTests.model)
                try await executor.use(
                    CohereRecognizer(
                        engine: CohereTestSupport.engine("Well um"),
                        tokenizers: CohereTestSupport.tokenizers,
                        timesWords: false
                    )
                )
                return (executor, CohereTestSupport.noise(count: 5 * 16_000))
            case .tinyASR:
                let executor = TinyASRExecutor(model: TinyASRExecutorTests.model)
                try await executor.use(TinyASRTestSupport.networks())
                return (executor, TinyASRTestSupport.speech([(0.5, 0), (1, 1)], tail: 1))
            }
        }
    }

    /// Reads one buffer of samples, then ends, or throws `error`.
    private func analysisInput(_ samples: [Float], throwing error: InputFailure? = nil) throws
        -> (SpeechAnalysisInput, end: CMTime)
    {
        let buffer = try #require(
            AVAudioPCMBuffer(
                pcmFormat: AudioFormats.monoFloat16k,
                frameCapacity: AVAudioFrameCount(samples.count)
            )
        )
        buffer.frameLength = AVAudioFrameCount(samples.count)
        for (index, sample) in samples.enumerated() { buffer.floatChannelData![0][index] = sample }
        let audio = TimedAudioBuffer(buffer: buffer, startTime: .zero)
        let (stream, continuation) = AsyncThrowingStream<TimedAudioBuffer, any Error>.makeStream()
        continuation.yield(audio)
        continuation.finish(throwing: error)
        return (SpeechAnalysisInput(stream), audio.endTime)
    }

    @Test(arguments: BuiltIn.allCases)
    func builtInModelsKeepInputAndSinkErrors(model: BuiltIn) async throws {
        let (reader, samples) = try await model.make()
        let (failing, _) = try analysisInput(samples, throwing: InputFailure(id: 1))
        await #expect(throws: InputFailure(id: 1)) {
            try await reader.analyze(failing, results: .init(emit: { _ in }))
        }
        let (publisher, _) = try await model.make()
        let (input, end) = try analysisInput(samples)
        await #expect(throws: InputFailure(id: 2)) {
            try await publisher.analyze(input, results: .init(emit: { _ in throw InputFailure(id: 2) }))
            try await publisher.finalize(through: end)
        }
    }

    @Test func sortformerKeepsInputAndSinkErrors() async throws {
        let samples = toneSamples(duration: 20, low: [(1, 6)], high: [(6.5, 11)])
        func executor() async throws -> SortformerExecutor {
            let executor = SortformerExecutor(model: try toneModel())
            try await executor.prepare(.init(request: .init(), audioFormat: AudioFormats.monoFloat16k))
            return executor
        }
        let (failing, _) = try analysisInput(samples, throwing: InputFailure(id: 1))
        let reader = try await executor()
        await #expect(throws: InputFailure(id: 1)) {
            try await reader.analyze(failing, results: .init(emit: { _ in }))
        }
        let (input, end) = try analysisInput(samples)
        let publisher = try await executor()
        await #expect(throws: InputFailure(id: 2)) {
            try await publisher.analyze(input, results: .init(emit: { _ in throw InputFailure(id: 2) }))
            try await publisher.finalize(through: end)
        }
    }

    enum Finish: CaseIterable { case endOfInput, after, through }

    /// Every finish reports the error of live input that has already failed,
    /// as the results and the session do.
    @Test(.timeLimit(.minutes(1)), arguments: Finish.allCases, [false, true])
    func aFinishReportsTheFailureOfLiveInput(finish: Finish, startsInInitializer: Bool)
        async throws
    {
        for id in 0 ..< 200 {
            let transcriber = SpeechTranscriber(model: FakeModel(executor: FakeExecutor()))
            let (stream, continuation) = AsyncThrowingStream<AnalyzerInput, any Error>.makeStream()
            continuation.yield(input(frames: 16_000))
            continuation.finish(throwing: InputFailure(id: id))
            let analyzer: SpeechAnalyzer
            if startsInInitializer {
                analyzer = SpeechAnalyzer(inputSequence: stream, modules: [transcriber])
            } else {
                analyzer = SpeechAnalyzer(modules: [transcriber])
                try await analyzer.start(inputSequence: stream)
            }
            _ = await analyzer.input.withLock { $0 }?.result
            await #expect(throws: InputFailure(id: id)) {
                switch finish {
                case .endOfInput: try await analyzer.finalizeAndFinishThroughEndOfInput()
                case .after: try await analyzer.finish(after: seconds(0.5))
                case .through: try await analyzer.finalizeAndFinish(through: seconds(0.5))
                }
            }
            #expect(await analyzer.state == .failed)
            await #expect(throws: InputFailure(id: id)) { try await collect(transcriber) }
        }
    }

    /// A finish that waits for `analyzeSequence` reports the failure that the method throws.
    @Test(.timeLimit(.minutes(1))) func aWaitingFinishReportsTheFailureOfTheInputOperation()
        async throws
    {
        for id in 0 ..< 200 {
            let transcriber = SpeechTranscriber(model: FakeModel(executor: FakeExecutor()))
            let analyzer = SpeechAnalyzer(modules: [transcriber])
            let (stream, continuation) = AsyncThrowingStream<AnalyzerInput, any Error>.makeStream()
            let analysis = Task { try await analyzer.analyzeSequence(stream) }
            await eventually { await analyzer.input.withLock { $0 != nil } }
            let finish = Task { try await analyzer.finalizeAndFinishThroughEndOfInput() }
            continuation.finish(throwing: InputFailure(id: id))
            await #expect(throws: InputFailure(id: id)) { try await analysis.value }
            await #expect(throws: InputFailure(id: id)) { try await finish.value }
            await #expect(throws: InputFailure(id: id)) { try await collect(transcriber) }
        }
    }

    /// An input that answers cancellation with its own error.
    private struct UncooperativeInput: AsyncSequence, AsyncIteratorProtocol, Sendable {
        let waiting: Gate
        func makeAsyncIterator() -> Self { self }
        mutating func next() async throws -> AnalyzerInput? {
            await waiting.open()
            do { try await Task.sleep(for: .seconds(60)) } catch { throw InputFailure(id: 0) }
            return nil
        }
    }

    /// Cancelling the caller is a cancellation, whatever the input then throws.
    @Test(.timeLimit(.minutes(1))) func aCancelledInputOperationThrowsCancellation() async throws {
        for _ in 0 ..< 100 {
            let transcriber = SpeechTranscriber(model: FakeModel(executor: FakeExecutor()))
            let analyzer = SpeechAnalyzer(modules: [transcriber])
            let waiting = Gate()
            let analysis = Task { try await analyzer.analyzeSequence(UncooperativeInput(waiting: waiting)) }
            await waiting.wait()
            analysis.cancel()
            await #expect(throws: CancellationError.self) { try await analysis.value }
            await analyzer.cancelAndFinishNow()
            #expect(await analyzer.state == .cancelled)
        }
    }

    /// An input that cancels the task that reads it, and then throws its own error.
    private struct SelfCancellingInput: AsyncSequence, AsyncIteratorProtocol, Sendable {
        func makeAsyncIterator() -> Self { self }
        mutating func next() async throws -> AnalyzerInput? {
            withUnsafeCurrentTask { $0?.cancel() }
            throw InputFailure(id: 3)
        }
    }

    enum Entry: CaseIterable { case initializer, start, analyzeSequence }

    /// Only the caller's cancellation hides the error of an input.
    @Test(.timeLimit(.minutes(1)), arguments: Entry.allCases)
    func anInputThatCancelsItsOwnTaskFailsTheSession(entry: Entry) async throws {
        let transcriber = SpeechTranscriber(model: FakeModel(executor: FakeExecutor()))
        let analyzer: SpeechAnalyzer
        switch entry {
        case .initializer:
            analyzer = SpeechAnalyzer(inputSequence: SelfCancellingInput(), modules: [transcriber])
        case .start:
            analyzer = SpeechAnalyzer(modules: [transcriber])
            try await analyzer.start(inputSequence: SelfCancellingInput())
        case .analyzeSequence:
            analyzer = SpeechAnalyzer(modules: [transcriber])
            await #expect(throws: InputFailure(id: 3)) {
                try await analyzer.analyzeSequence(SelfCancellingInput())
            }
        }
        _ = await analyzer.input.withLock { $0 }?.result
        await #expect(throws: InputFailure(id: 3)) {
            try await analyzer.finalizeAndFinishThroughEndOfInput()
        }
        #expect(await analyzer.state == .failed)
        await #expect(throws: InputFailure(id: 3)) { try await collect(transcriber) }
    }

    /// The input's own `CancellationError` ends the session, as the input's other errors do,
    /// whether or not a caller waits for the input operation.
    /// The session was left open only for input that the analyzer reads by itself.
    @Test(.timeLimit(.minutes(1)), arguments: Entry.allCases, [0, 1])
    func anInputThatThrowsCancellationCancelsTheSession(entry: Entry, buffers: Int) async throws {
        let transcriber = SpeechTranscriber(model: FakeModel(executor: FakeExecutor()))
        let (stream, continuation) = AsyncThrowingStream<AnalyzerInput, any Error>.makeStream()
        for _ in 0 ..< buffers { continuation.yield(input(frames: 16_000)) }
        continuation.finish(throwing: CancellationError())
        let analyzer: SpeechAnalyzer
        switch entry {
        case .initializer:
            analyzer = SpeechAnalyzer(inputSequence: stream, modules: [transcriber])
        case .start:
            analyzer = SpeechAnalyzer(modules: [transcriber])
            try await analyzer.start(inputSequence: stream)
        case .analyzeSequence:
            analyzer = SpeechAnalyzer(modules: [transcriber])
            await #expect(throws: CancellationError.self) {
                try await analyzer.analyzeSequence(stream)
            }
        }
        // The input's task records the cancellation before it ends.
        _ = await analyzer.input.withLock { $0 }?.result
        #expect(await analyzer.state == .cancelled)
        // Results that stay open do not end, so the wait for them has a limit.
        await #expect(throws: CancellationError.self) {
            try await completing(within: .seconds(5)) { try await collect(transcriber) }
        }
        await #expect(throws: CancellationError.self) {
            try await analyzer.finalizeAndFinishThroughEndOfInput()
        }
        // This also ends a wait for results that reached its limit.
        await analyzer.cancelAndFinishNow()
    }

    /// A finish that still waits for a module's input ends when the input throws
    /// `CancellationError`, also after another module has read through the time.
    @Test(.timeLimit(.minutes(1)), arguments: [false, true])
    func anInputThatThrowsCancellationEndsAWaitingFinish(anotherModuleHasFinished: Bool)
        async throws
    {
        let first = SpeechTranscriber(model: FakeModel(executor: FakeExecutor()))
        // This module does not read its input until cancellation opens the gate.
        let held = SpeechTranscriber(model: FakeModel(executor: FakeExecutor(analyzeGate: Gate())))
        let analyzer = SpeechAnalyzer(modules: anotherModuleHasFinished ? [first, held] : [first])
        let (stream, continuation) = AsyncThrowingStream<AnalyzerInput, any Error>.makeStream()
        try await analyzer.start(inputSequence: stream)
        continuation.yield(input(frames: 16_000))
        await eventually { await analyzer.inputs.first?.branch.pulled == 1 }
        // One finish waits for later input, and the other for the module that does not read.
        let time = seconds(anotherModuleHasFinished ? 1 : 2)
        let finish = Task { try await analyzer.finish(after: time) }
        await eventually {
            let branches = await analyzer.inputs.map(\.branch)
            guard branches.last?.waiterCount == 1 else { return false }
            return branches[0].isFinished == anotherModuleHasFinished
        }
        continuation.finish(throwing: CancellationError())
        await #expect(throws: CancellationError.self) {
            try await completing(within: .seconds(5)) { try await finish.value }
        }
        #expect(await analyzer.state == .cancelled)
        await analyzer.cancelAndFinishNow()
    }

    /// An input can throw `CancellationError` after a finish has ended the modules' input,
    /// while the finish waits for a module's cancellation. The session then still finishes.
    @Test(.timeLimit(.minutes(1))) func aCancellationAfterAFinishEndedTheInputLeavesTheSessionFinished()
        async throws
    {
        let gate = Gate()
        let executor = FakeExecutor(cancelGate: gate)
        let transcriber = SpeechTranscriber(model: FakeModel(executor: executor))
        let analyzer = SpeechAnalyzer(modules: [transcriber])
        let (stream, continuation) = AsyncThrowingStream<AnalyzerInput, any Error>.makeStream()
        try await analyzer.start(inputSequence: stream)
        continuation.yield(input(frames: 16_000))
        await eventually { await analyzer.inputs.first?.branch.pulled == 1 }
        let finish = Task { try await analyzer.finish(after: seconds(1)) }
        try await completing { await executor.cancelEntered.wait() }
        let reader = try #require(await analyzer.reader)
        continuation.finish(throwing: CancellationError())
        // The input's task records the cancellation before it ends.
        try await completing { _ = await reader.result }
        await gate.open()
        try await completing { try await finish.value }
        #expect(await analyzer.state == .finished)
        #expect(try await completing { try await collect(transcriber) }.isEmpty)
    }

    /// An input that gives one buffer, then waits, and throws `CancellationError`
    /// when the analyzer cancels the task that reads it.
    private struct CooperativeInput: AsyncSequence, AsyncIteratorProtocol, Sendable {
        let waiting: Gate
        var sent = false
        func makeAsyncIterator() -> Self { self }
        mutating func next() async throws -> AnalyzerInput? {
            if !sent {
                sent = true
                return input(frames: 16_000)
            }
            await waiting.open()
            try await Task.sleep(for: .seconds(60))
            return nil
        }
    }

    /// A finish cancels the input's task. An input that answers with `CancellationError`
    /// leaves the session finished, and the results end without an error.
    @Test(.timeLimit(.minutes(1))) func anInputThatAFinishCancelsLeavesTheSessionFinished()
        async throws
    {
        let transcriber = SpeechTranscriber(model: FakeModel(executor: FakeExecutor()))
        let analyzer = SpeechAnalyzer(modules: [transcriber])
        let waiting = Gate()
        try await analyzer.start(inputSequence: CooperativeInput(waiting: waiting))
        try await completing { await waiting.wait() }
        try await completing { try await analyzer.finish(after: seconds(1)) }
        _ = await analyzer.input.withLock { $0 }?.result
        #expect(await analyzer.state == .finished)
        #expect(try await completing { try await collect(transcriber) }.isEmpty)
    }

    /// Cancelling the caller of an input operation ends the results without an error,
    /// also when the input answers the cancellation with `CancellationError`.
    @Test(.timeLimit(.minutes(1))) func aCancelledCallerOfACooperativeInputEndsTheResults()
        async throws
    {
        let transcriber = SpeechTranscriber(model: FakeModel(executor: FakeExecutor()))
        let analyzer = SpeechAnalyzer(modules: [transcriber])
        let waiting = Gate()
        let analysis = Task {
            try await analyzer.analyzeSequence(CooperativeInput(waiting: waiting))
        }
        try await completing { await waiting.wait() }
        analysis.cancel()
        await #expect(throws: CancellationError.self) { try await analysis.value }
        await analyzer.cancelAndFinishNow()
        #expect(await analyzer.state == .cancelled)
        #expect(try await completing { try await collect(transcriber) }.isEmpty)
    }

    /// A cancelled installation reports cancellation, as URLSession reports it in another way.
    @Test func aCancelledInstallationThrowsCancellation() async throws {
        let entered = Gate()
        let release = Gate()
        let request = AssetInstallationRequest(progress: Progress(totalUnitCount: 1)) {
            await entered.open()
            await release.wait()
            throw URLError(.cancelled)
        }
        let installation = Task { try await request.downloadAndInstall() }
        await entered.wait()
        installation.cancel()
        await release.open()
        await #expect(throws: CancellationError.self) { try await installation.value }
        // Without a cancelled task, the error is the provider's.
        let failing = AssetInstallationRequest(progress: Progress(totalUnitCount: 1)) {
            throw URLError(.cancelled)
        }
        await #expect(throws: URLError.self) { try await failing.downloadAndInstall() }
    }

    private static var isOS27: Bool {
        if #available(macOS 27, iOS 27, *) { true } else { false }
    }

    /// A locale that Speech does not support fails with the error that Speech throws for it.
    ///
    /// Do not add a supported locale without assets here:
    /// preparing it with Speech starts a download of its assets.
    @Test(.enabled(if: isOS27), .timeLimit(.minutes(1)))
    func anUnsupportedLocaleFailsWithSpeechsError() async throws {
        let locale = Locale(identifier: "tlh-KL")
        let native = Speech.SpeechTranscriber(locale: locale, preset: .transcription)
        try #require(await Speech.AssetInventory.status(forModules: [native]) == .unsupported)
        let expected = await #expect(throws: (any Error).self) {
            try await Speech.SpeechAnalyzer(modules: [native]).prepareToAnalyze(in: nil)
        }
        let transcriber = SpeechTranscriber(locale: locale, preset: .transcription)
        let analyzer = SpeechAnalyzer(modules: [transcriber])
        let error = await #expect(throws: (any Error).self) {
            try await analyzer.prepareToAnalyze(in: nil)
        }
        let results = await #expect(throws: (any Error).self) { try await collect(transcriber) }
        let expectedError = try #require(expected) as NSError
        for error in [try #require(error) as NSError, try #require(results) as NSError] {
            #expect(error.domain == expectedError.domain)
            #expect(error.code == expectedError.code)
            #expect(error.localizedDescription == expectedError.localizedDescription)
        }

        let expectedRequest = await #expect(throws: (any Error).self) {
            try await Speech.AssetInventory.assetInstallationRequest(supporting: [native])
        }
        let model = await #expect(throws: (any Error).self) {
            try await SystemSpeechModel(locale: locale).assetInstallationRequest(supporting: [.transcription(.init())])
        }
        let inventory = await #expect(throws: (any Error).self) {
            try await AssetInventory.assetInstallationRequest(supporting: [transcriber])
        }
        let requestError = try #require(expectedRequest) as NSError
        var errors = [try #require(inventory) as NSError]
        if Speech.SpeechTranscriber.isAvailable {
            errors.append(try #require(model) as NSError)
        } else {
            // The package checks the hardware itself, such as in a virtual machine.
            #expect((model as? SpeechRecognitionError)?.kind == .unavailableProvider)
        }
        for error in errors {
            #expect(error.domain == requestError.domain)
            #expect(error.code == requestError.code)
        }
    }
}

extension SpeechAnalyzer {
    /// The task that reads the current or last input.
    fileprivate var reader: Task<CMTime?, any Error>? { input.withLock { $0 } }
}
