import AVFoundation
import CoreMedia
import Foundation
import Speech
import Synchronization
import Testing

@testable import AnySpeechRecognizer

/// Opt-in tests against installed Apple assets and a local speech recording.
@Suite(.enabled(if: ProcessInfo.processInfo.environment["ANYSPEECH_INTEGRATION_AUDIO"] != nil))
struct AppleIntegration {
    let url = URL(
        fileURLWithPath: ProcessInfo.processInfo.environment["ANYSPEECH_INTEGRATION_AUDIO"] ?? ""
    )
    let locale = Locale(identifier: "en-US")

    init() async throws {
        if ProcessInfo.processInfo.environment["ANYSPEECH_INSTALL_ASSETS"] == "1",
            let request = try await SystemSpeechModel(locale: locale).assetInstallationRequest(supporting: [
                .transcription(.init())
            ])
        {
            try await request.downloadAndInstall()
        }
    }

    @Test func fileTextMatchesDirectNativeAnalysis() async throws {
        let native = Speech.SpeechTranscriber(
            locale: locale,
            transcriptionOptions: [],
            reportingOptions: [],
            attributeOptions: [.audioTimeRange]
        )
        let nativeAnalyzer = Speech.SpeechAnalyzer(modules: [native])
        async let nativeText: String = {
            var text = ""
            for try await result in native.results { text += String(result.text.characters) }
            return text
        }()
        if let time = try await nativeAnalyzer.analyzeSequence(from: AVAudioFile(forReading: url)) {
            try await nativeAnalyzer.finalizeAndFinish(through: time)
        } else {
            await nativeAnalyzer.cancelAndFinishNow()
        }
        let direct = try await nativeText

        let transcriber = SpeechTranscriber(
            locale: locale,
            transcriptionOptions: [],
            reportingOptions: [],
            attributeOptions: [.audioTimeRange]
        )
        let analyzer = SpeechAnalyzer(modules: [transcriber])
        async let results = collect(transcriber)
        let time = try #require(
            try await analyzer.analyzeSequence(from: AVAudioFile(forReading: url))
        )
        try await analyzer.finalizeAndFinish(through: time)
        let values = try await results
        #expect(texts(values).joined() == direct)
        for result in values { try validateTiming(in: result.text, range: result.range) }
        #expect(await analyzer.state == .finished)
    }

    @Test func sourceOffsetStaysOnRecordingTimeline() async throws {
        let file = try AVAudioFile(forReading: url)
        file.framePosition = min(file.length / 3, Int64(file.processingFormat.sampleRate))
        let offset = try AudioTimeline.time(
            frame: file.framePosition,
            sampleRate: file.processingFormat.sampleRate
        )
        let transcriber = SpeechTranscriber(locale: locale, preset: .transcription)
        let analyzer = SpeechAnalyzer(modules: [transcriber])
        async let results = collect(transcriber)
        let last = try #require(try await analyzer.analyzeSequence(from: file))
        try await analyzer.finalizeAndFinish(through: last)
        let values = try await results
        #expect(!values.isEmpty)
        #expect(values.allSatisfy { $0.range.start >= offset })
    }

    @Test func liveInputProducesVolatileThenFinalResults() async throws {
        let transcriber = SpeechTranscriber(
            locale: locale,
            preset: .timeIndexedProgressiveTranscription
        )
        let ranges = RangeLog()
        let (stream, continuation) = AsyncStream<AnalyzerInput>.makeStream()
        let analyzer = SpeechAnalyzer(
            inputSequence: stream,
            modules: [transcriber],
            volatileRangeChangedHandler: { range, _, _ in Task { await ranges.append(range) } }
        )
        async let results = collect(transcriber)
        var end = CMTime.zero
        for input in try liveBlocks(url, seconds: 0.1) {
            continuation.yield(input)
            end =
                input.bufferStartTime!
                + CMTime(
                    value: CMTimeValue(input.buffer.frameLength),
                    timescale: 16_000
                )
        }
        try await analyzer.finalize(through: end - CMTime(value: 1, timescale: 16_000))
        continuation.finish()
        try await analyzer.finalizeAndFinishThroughEndOfInput()
        let values = try await results
        let finals = values.filter { $0.isFinal }
        #expect(values.contains { !$0.isFinal })
        #expect(!finals.isEmpty)
        #expect(zip(finals, finals.dropFirst()).allSatisfy { $0.range.end <= $1.range.start })
        #expect(await !ranges.values.isEmpty)
    }

    @Test func dictationAndDetectorShareOneNativeAnalyzer() async throws {
        let dictation = DictationTranscriber(locale: locale, preset: .longDictation)
        let detector = SpeechDetector(
            detectionOptions: .init(sensitivityLevel: .medium),
            reportResults: true
        )
        let analyzer = SpeechAnalyzer(modules: [dictation, detector])
        async let dictated = collect(dictation)
        async let detected = collect(detector)
        let time = try #require(
            try await analyzer.analyzeSequence(from: AVAudioFile(forReading: url))
        )
        try await analyzer.finalizeAndFinish(through: time)
        let text = try await dictated.map { String($0.text.characters) }.joined()
        #expect(!text.isEmpty)
        _ = try await detected
        #expect(await analyzer.state == .finished)
    }

    /// A prepared native engine with one module, whose later format queries a test controls.
    private func preparedEngine(
        _ query: @escaping NativeEngine.FormatQuery
    ) async throws -> (NativeEngine, (binding: ModuleBinding, member: NativeMember), SpeechTranscriber) {
        let transcriber = SpeechTranscriber(locale: locale, preset: .transcription)
        let member = try Self.member(transcriber)
        let engine = NativeEngine(
            members: [member],
            options: nil,
            events: .init(fail: { _ in }, volatileRangeChanged: { _, _ in })
        )
        await engine.use(findFormat: query)
        // Without a format, the assets are not installed, and preparation would download them.
        let format = try #require(
            await Speech.SpeechAnalyzer.bestAvailableAudioFormat(compatibleWith: [member.member.module])
        )
        try await engine.prepare(format: format, context: AnalysisContext())
        return (engine, member, transcriber)
    }

    private static func member(_ module: SpeechTranscriber) throws
        -> (binding: ModuleBinding, member: NativeMember)
    {
        guard case .native(let member) = module.binding.backend else {
            throw SpeechRecognitionError.unsupportedConfiguration("Not an Apple-backed module.")
        }
        return (module.binding, member)
    }

    /// A module without a format does not reach Speech, which could download its assets.
    @Test func anAddedModuleWithoutAFormatDoesNotReachSpeech() async throws {
        let (engine, first, transcriber) = try await preparedEngine { _, _ in nil }
        let added = SpeechTranscriber(locale: locale, preset: .transcription)
        let error = await #expect(throws: SpeechRecognitionError.self) {
            try await engine.setMembers([first, try Self.member(added)])
        }
        #expect(error?.kind == .missingAssets)
        #expect(await engine.members.map(\.binding.id) == [first.binding.id])
        #expect(await engine.forwarders.count == 1)
        await engine.cancel(error: nil)
        withExtendedLifetime(transcriber) {}
    }

    /// A module is not added to an engine that closes during the format query.
    @Test(arguments: [false, true])
    func anEngineThatClosesDuringTheFormatQueryAddsNoModule(findsFormat: Bool) async throws {
        let entered = Gate()
        let release = Gate()
        let (engine, first, transcriber) = try await preparedEngine { modules, natural in
            await entered.open()
            await release.wait()
            guard findsFormat else { return nil }
            return await Speech.SpeechAnalyzer.bestAvailableAudioFormat(
                compatibleWith: modules,
                considering: natural
            )
        }
        let added = SpeechTranscriber(locale: locale, preset: .transcription)
        let change = Task { try await engine.setMembers([first, try Self.member(added)]) }
        try await completing { await entered.wait() }
        await engine.cancel(error: nil)
        await release.open()
        #expect(try await completing { try await change.value } == false)
        #expect(await engine.members.map(\.binding.id) == [first.binding.id])
        #expect(await engine.forwarders.isEmpty)
        withExtendedLifetime(transcriber) {}
    }

    /// An engine keeps its modules when Speech rejects a change, or when it closes during one.
    @Test(arguments: [false, true])
    func anEngineKeepsItsModulesWhenSpeechDoesNotReplaceThem(closes: Bool) async throws {
        let (engine, first, transcriber) = try await preparedEngine { modules, natural in
            await Speech.SpeechAnalyzer.bestAvailableAudioFormat(
                compatibleWith: modules,
                considering: natural
            )
        }
        let entered = Gate()
        let release = Gate()
        await engine.use(replaceModules: { _, _ in
            await entered.open()
            await release.wait()
            throw TestFailure.backend
        })
        let added = SpeechTranscriber(locale: locale, preset: .transcription)
        let change = Task { try await engine.setMembers([first, try Self.member(added)]) }
        try await completing { await entered.wait() }
        #expect(await engine.members.map(\.binding.id) == [first.binding.id])
        if closes { await engine.cancel(error: nil) }
        await release.open()
        if closes {
            #expect(try await completing { try await change.value } == false)
            #expect(await engine.forwarders.isEmpty)
        } else {
            await #expect(throws: TestFailure.backend) {
                try await completing { try await change.value }
            }
        }
        #expect(await engine.members.map(\.binding.id) == [first.binding.id])
        await engine.cancel(error: nil)
        withExtendedLifetime(transcriber) {}
    }

    /// A finalization ends when another module fails, or when the session is cancelled,
    /// although Speech's own call has not returned.
    @Test(arguments: [false, true])
    func aFinalizationDoesNotWaitForSpeechAfterTheSessionEnds(fails: Bool) async throws {
        let gate = Gate()
        let failing = FakeExecutor(finalizeGate: gate, finalizationError: fails ? .backend : nil)
        let apple = SpeechTranscriber(locale: locale, preset: .transcription)
        let custom = SpeechTranscriber(model: FakeModel(executor: failing))
        let analyzer = SpeechAnalyzer(modules: [apple, custom])
        let time = try #require(
            try await analyzer.analyzeSequence(from: AVAudioFile(forReading: url))
        )
        let entered = Gate()
        let never = Gate()
        try await #require(analyzer.native).use(finalize: { _, _ in
            await entered.open()
            await never.wait()
        })
        let finalization = Task { try await analyzer.finalize(through: time) }
        try await completing { await entered.wait() }
        if fails {
            await gate.open()
            await #expect(throws: TestFailure.backend) {
                try await completing { try await finalization.value }
            }
            #expect(await analyzer.state == .failed)
        } else {
            let cancellation = Task { await analyzer.cancelAndFinishNow() }
            await #expect(throws: CancellationError.self) {
                try await completing { try await finalization.value }
            }
            await gate.open()
            await cancellation.value
        }
        await never.open()
    }

    /// A finalization whose caller has stopped waiting still fails the session
    /// when Speech's call fails later.
    @Test func aCancelledFinalizationReportsItsLaterFailure() async throws {
        let apple = SpeechTranscriber(locale: locale, preset: .transcription)
        let analyzer = SpeechAnalyzer(modules: [apple])
        let time = try #require(
            try await analyzer.analyzeSequence(from: AVAudioFile(forReading: url))
        )
        let entered = Gate()
        let release = Gate()
        try await #require(analyzer.native).use(finalize: { _, _ in
            await entered.open()
            await release.wait()
            throw TestFailure.backend
        })
        let finalization = Task { try await analyzer.finalize(through: time) }
        try await completing { await entered.wait() }
        finalization.cancel()
        await #expect(throws: CancellationError.self) {
            try await completing { try await finalization.value }
        }
        #expect(await analyzer.state != .failed)
        await release.open()
        await eventually { await analyzer.state == .failed }
        await #expect(throws: TestFailure.backend) {
            try await analyzer.finalizeAndFinishThroughEndOfInput()
        }
        await #expect(throws: TestFailure.backend) { try await collect(apple) }
    }

    /// Holds Speech's finish calls of an analyzer's native engine until `release` opens,
    /// then throws `error`, if any.
    private func holdSpeechFinishes(
        of analyzer: SpeechAnalyzer,
        entered: Gate,
        release: Gate,
        error: TestFailure? = nil
    ) async throws {
        try await #require(analyzer.native).use(
            finishThroughEndOfInput: { _ in
                await entered.open()
                await release.wait()
                if let error { throw error }
            },
            finishAfter: { _, _ in
                await entered.open()
                await release.wait()
                if let error { throw error }
            }
        )
    }

    /// Calls the analyzer's finish method that reaches one of Speech's two finish calls.
    private static func finish(
        _ analyzer: SpeechAnalyzer,
        throughEndOfInput: Bool,
        after time: CMTime
    ) async throws {
        if throughEndOfInput {
            try await analyzer.finalizeAndFinishThroughEndOfInput()
        } else {
            try await analyzer.finish(after: time)
        }
    }

    /// A finish ends when the session is cancelled, although Speech's own call has not returned,
    /// and Speech's later failure does not change how the session ended.
    @Test(arguments: [false, true])
    func aFinishDoesNotWaitForSpeechAfterTheSessionIsCancelled(throughEndOfInput: Bool)
        async throws
    {
        let apple = SpeechTranscriber(locale: locale, preset: .transcription)
        let analyzer = SpeechAnalyzer(modules: [apple])
        let time = try #require(
            try await analyzer.analyzeSequence(from: AVAudioFile(forReading: url))
        )
        let entered = Gate()
        let release = Gate()
        try await holdSpeechFinishes(
            of: analyzer,
            entered: entered,
            release: release,
            error: .backend
        )
        let finish = Task {
            try await Self.finish(analyzer, throughEndOfInput: throughEndOfInput, after: time)
        }
        try await completing { await entered.wait() }
        try await completing { await analyzer.cancelAndFinishNow() }
        await #expect(throws: CancellationError.self) {
            try await completing(within: .seconds(2)) { try await finish.value }
        }
        #expect(await analyzer.state == .cancelled)
        try await finishWorkEnds(analyzer)
        await release.open()
        try await speechCallReturns(analyzer)
        #expect(await analyzer.state == .cancelled)
        await #expect(throws: CancellationError.self) {
            try await analyzer.finalizeAndFinishThroughEndOfInput()
        }
    }

    /// A finish ends with another module's failure, although Speech's own call has not returned.
    @Test func aFinishDoesNotWaitForSpeechAfterAnotherModuleFails() async throws {
        let gate = Gate()
        let failing = FakeExecutor(finalizeGate: gate, finalizationError: .backend)
        let apple = SpeechTranscriber(locale: locale, preset: .transcription)
        let custom = SpeechTranscriber(model: FakeModel(executor: failing))
        let analyzer = SpeechAnalyzer(modules: [apple, custom])
        _ = try #require(try await analyzer.analyzeSequence(from: AVAudioFile(forReading: url)))
        let entered = Gate()
        let release = Gate()
        try await holdSpeechFinishes(of: analyzer, entered: entered, release: release)
        let finish = Task { try await analyzer.finalizeAndFinishThroughEndOfInput() }
        try await completing { await entered.wait() }
        await gate.open()
        await #expect(throws: TestFailure.backend) {
            try await completing(within: .seconds(2)) { try await finish.value }
        }
        #expect(await analyzer.state == .failed)
        await release.open()
    }

    /// A finish whose caller is cancelled ends, although Speech's own call has not returned,
    /// and the session does not finish when Speech's call fails later.
    @Test(arguments: [false, true])
    func aCancelledFinishDoesNotWaitForSpeech(throughEndOfInput: Bool) async throws {
        let apple = SpeechTranscriber(locale: locale, preset: .transcription)
        let analyzer = SpeechAnalyzer(modules: [apple])
        let time = try #require(
            try await analyzer.analyzeSequence(from: AVAudioFile(forReading: url))
        )
        let entered = Gate()
        let release = Gate()
        try await holdSpeechFinishes(
            of: analyzer,
            entered: entered,
            release: release,
            error: .backend
        )
        let finish = Task {
            try await Self.finish(analyzer, throughEndOfInput: throughEndOfInput, after: time)
        }
        try await completing { await entered.wait() }
        finish.cancel()
        await #expect(throws: CancellationError.self) {
            try await completing(within: .seconds(2)) { try await finish.value }
        }
        try await finishWorkEnds(analyzer)
        await release.open()
        try await speechCallReturns(analyzer)
        #expect(await analyzer.state == .cancelled)
        await #expect(throws: CancellationError.self) {
            try await analyzer.finalizeAndFinishThroughEndOfInput()
        }
    }

    /// A finish reports the error of Speech's finish call unchanged, and fails the session.
    @Test(arguments: [false, true])
    func aFinishReportsTheErrorOfSpeech(throughEndOfInput: Bool) async throws {
        let apple = SpeechTranscriber(locale: locale, preset: .transcription)
        let analyzer = SpeechAnalyzer(modules: [apple])
        let time = try #require(
            try await analyzer.analyzeSequence(from: AVAudioFile(forReading: url))
        )
        let entered = Gate()
        let release = Gate()
        await release.open()
        try await holdSpeechFinishes(
            of: analyzer,
            entered: entered,
            release: release,
            error: .backend
        )
        await #expect(throws: TestFailure.backend) {
            try await completing {
                try await Self.finish(analyzer, throughEndOfInput: throughEndOfInput, after: time)
            }
        }
        #expect(await analyzer.state == .failed)
        await #expect(throws: TestFailure.backend) {
            try await completing { try await collect(apple) }
        }
    }

    /// Expects the last finish's work on its modules to end, although Speech's call is held.
    private func finishWorkEnds(_ analyzer: SpeechAnalyzer) async throws {
        let work = try #require(await analyzer.lastFinishWork)
        let ended = await finishing(within: .seconds(2)) {
            _ = await work.result
            return true
        }
        #expect(ended != nil)
    }

    /// Waits until the last call to Speech's analyzer has returned and reported its result.
    private func speechCallReturns(_ analyzer: SpeechAnalyzer) async throws {
        let engine = try await #require(analyzer.native)
        let call = try #require(await engine.lastSpeechCall)
        let returned = await finishing(within: .seconds(10)) {
            _ = await call.result
            return true
        }
        #expect(returned != nil)
    }

    /// A finish ends when the session is cancelled or Speech's finish fails,
    /// although a custom module has not finished.
    @Test(arguments: [false, true])
    func aFinishDoesNotWaitForAnotherModuleAfterTheSessionEnds(speechFails: Bool) async throws {
        let gate = Gate()
        let held = FakeExecutor(finalizeGate: gate)
        let apple = SpeechTranscriber(locale: locale, preset: .transcription)
        let custom = SpeechTranscriber(model: FakeModel(executor: held))
        let analyzer = SpeechAnalyzer(modules: [apple, custom])
        _ = try #require(try await analyzer.analyzeSequence(from: AVAudioFile(forReading: url)))
        let entered = Gate()
        let release = Gate()
        if speechFails {
            try await holdSpeechFinishes(
                of: analyzer,
                entered: entered,
                release: release,
                error: .backend
            )
        }
        let finish = Task { try await analyzer.finalizeAndFinishThroughEndOfInput() }
        try await completing { await held.finalizeEntered.wait() }
        if speechFails {
            try await completing { await entered.wait() }
            await release.open()
            await #expect(throws: TestFailure.backend) {
                try await completing(within: .seconds(2)) { try await finish.value }
            }
            #expect(await analyzer.state == .failed)
        } else {
            try await completing { await analyzer.cancelAndFinishNow() }
            await #expect(throws: CancellationError.self) {
                try await completing(within: .seconds(2)) { try await finish.value }
            }
            #expect(await analyzer.state == .cancelled)
        }
        // The finish's work on its modules also ends, although the custom module is held.
        let work = try #require(await analyzer.lastFinishWork)
        let ended = await finishing(within: .seconds(2)) {
            _ = await work.result
            return true
        }
        #expect(ended != nil)
        await gate.open()
    }

    /// A finish ends when Speech's finish throws `CancellationError`
    /// while a custom module waits for input through the time.
    @Test func aFinishEndsWhenSpeechCancelsWhileAnotherModuleWaits() async throws {
        let apple = SpeechTranscriber(locale: locale, preset: .transcription)
        // The custom module does not read its input until cancellation opens the gate.
        let custom = SpeechTranscriber(model: FakeModel(executor: FakeExecutor(analyzeGate: Gate())))
        let analyzer = SpeechAnalyzer(modules: [apple, custom])
        // The limit below does not include the preparation.
        try await analyzer.prepareToAnalyze(in: nil)
        let (stream, continuation) = liveInput()
        try await analyzer.start(inputSequence: stream)
        continuation.yield(input(frames: 16_000))
        try await #require(analyzer.native).use(finishAfter: { _, _ in throw CancellationError() })
        await #expect(throws: CancellationError.self) {
            try await completing(within: .seconds(2)) { try await analyzer.finish(after: seconds(1)) }
        }
        #expect(await analyzer.state == .cancelled)
    }

    /// Cleanup ends a finalization's wait for Speech
    /// although a module that a change is adding is slow to cancel.
    @Test func aSlowCancellationDoesNotDelayAnotherModule() async throws {
        let apple = SpeechTranscriber(locale: locale, preset: .transcription)
        let analyzer = SpeechAnalyzer(modules: [apple])
        let time = try #require(
            try await analyzer.analyzeSequence(from: AVAudioFile(forReading: url))
        )
        let entered = Gate()
        let never = Gate()
        try await #require(analyzer.native).use(finalize: { _, _ in
            await entered.open()
            await never.wait()
        })
        let prepareGate = Gate()
        let cancelGate = Gate()
        let late = FakeExecutor(prepareGate: prepareGate, cancelGate: cancelGate)
        let added = SpeechTranscriber(model: FakeModel(executor: late))
        let change = Task { try await analyzer.setModules([apple, added]) }
        try await completing { await late.prepareEntered.wait() }
        let finalization = Task { try await analyzer.finalize(through: time) }
        try await completing { await entered.wait() }
        let cancellation = Task { await analyzer.cancelAndFinishNow() }
        await #expect(throws: CancellationError.self) {
            try await completing(within: .seconds(2)) { try await finalization.value }
        }
        await never.open()
        await cancelGate.open()
        try await completing { await cancellation.value }
        _ = try await completing { await change.result }
    }

    /// Cancelling a session ends a finalization's wait for Speech
    /// after Speech's analyzer has finished, while another module is still finishing.
    @Test func cancellationEndsAFinalizationAfterSpeechHasFinished() async throws {
        let gate = Gate()
        let held = FakeExecutor(finalizeGate: gate)
        let apple = SpeechTranscriber(locale: locale, preset: .transcription)
        let custom = SpeechTranscriber(model: FakeModel(executor: held))
        let analyzer = SpeechAnalyzer(modules: [apple, custom])
        let time = try #require(
            try await analyzer.analyzeSequence(from: AVAudioFile(forReading: url))
        )
        let entered = Gate()
        let never = Gate()
        let engine = try await #require(analyzer.native)
        await engine.use(finalize: { _, _ in
            await entered.open()
            await never.wait()
        })
        let finalization = Task { try await analyzer.finalize(through: time) }
        try await completing { await entered.wait() }
        let finish = Task { try await analyzer.finalizeAndFinishThroughEndOfInput() }
        await eventually { await engine.closed }
        let cancellation = Task { await analyzer.cancelAndFinishNow() }
        await #expect(throws: CancellationError.self) {
            try await completing(within: .seconds(2)) { try await finalization.value }
        }
        await #expect(throws: CancellationError.self) {
            try await completing(within: .seconds(2)) { try await finish.value }
        }
        await never.open()
        await gate.open()
        try await completing { await cancellation.value }
    }

    /// A finalization that is cancelled before it starts does not reach Speech.
    @Test func aFinalizationCancelledBeforeItStartsDoesNotReachSpeech() async throws {
        let (engine, _, transcriber) = try await preparedEngine { _, _ in nil }
        let entered = Gate()
        await engine.use(finalize: { _, _ in await entered.open() })
        let branch = AudioBranch(format: AudioFormats.monoFloat16k)
        for _ in 0 ..< 200 {
            let start = Gate()
            let finalization = Task {
                await start.wait()
                try await engine.finalize(through: seconds(1), branch: branch)
            }
            finalization.cancel()
            await start.open()
            await #expect(throws: CancellationError.self) { try await finalization.value }
        }
        #expect(await !entered.isOpen)
        await engine.cancel(error: nil)
        withExtendedLifetime(transcriber) {}
    }

    /// While a finish waits for another module, a request to finalize audio that Speech
    /// has already finalized succeeds.
    @Test func aFinalizationSucceedsAfterSpeechHasFinished() async throws {
        let gate = Gate()
        let apple = SpeechTranscriber(locale: locale, preset: .transcription)
        let held = SpeechTranscriber(model: FakeModel(executor: FakeExecutor(finalizeGate: gate)))
        let analyzer = SpeechAnalyzer(modules: [apple, held])
        let time = try #require(
            try await analyzer.analyzeSequence(from: AVAudioFile(forReading: url))
        )
        let finish = Task { try await analyzer.finalizeAndFinishThroughEndOfInput() }
        let engine = try #require(await analyzer.native)
        await eventually { await engine.closed }
        // The other module has not finished, so ask only the native engine.
        let branch = try #require(await analyzer.inputs.first).branch
        try await completing { try await engine.finalize(through: time, branch: branch) }
        await gate.open()
        try await completing { try await finish.value }
        #expect(await analyzer.state == .finished)
    }

    /// A finalization succeeds when the session finishes before Speech's answer
    /// has reached the call.
    @Test func aFinalizationSucceedsAfterTheSessionHasFinished() async throws {
        let apple = SpeechTranscriber(locale: locale, preset: .transcription)
        let analyzer = SpeechAnalyzer(modules: [apple])
        let time = try #require(
            try await analyzer.analyzeSequence(from: AVAudioFile(forReading: url))
        )
        let finalized = Gate()
        let answer = Gate()
        try await #require(analyzer.native).use(finalize: {
            try await $0.finalize(through: $1)
            await finalized.open()
            await answer.wait()
        })
        let finalization = Task { try await analyzer.finalize(through: time) }
        try await completing { await finalized.wait() }
        try await completing { try await analyzer.finalizeAndFinishThroughEndOfInput() }
        #expect(await analyzer.state == .finished)
        await answer.open()
        try await completing { try await finalization.value }
    }

    enum Ending: CaseIterable { case finish, failure, cancellation }

    /// A session that ends while a change adds an Apple-backed module keeps no added module,
    /// and the change and the module's results report how the session ended.
    @Test(arguments: Ending.allCases)
    func aSessionThatEndsDuringAChangeKeepsNoAddedModule(ending: Ending) async throws {
        let failing = FakeExecutor(finalizationError: ending == .failure ? .backend : nil)
        let apple = SpeechTranscriber(locale: locale, preset: .transcription)
        let custom = SpeechTranscriber(model: FakeModel(executor: failing))
        let analyzer = SpeechAnalyzer(modules: [apple, custom])
        let time = try #require(
            try await analyzer.analyzeSequence(from: AVAudioFile(forReading: url))
        )
        let engine = try #require(await analyzer.native)
        let entered = Gate()
        let release = Gate()
        await engine.use(findFormat: { modules, natural in
            await entered.open()
            await release.wait()
            return await Speech.SpeechAnalyzer.bestAvailableAudioFormat(
                compatibleWith: modules,
                considering: natural
            )
        })
        let late = FakeExecutor()
        let addedApple = SpeechTranscriber(locale: locale, preset: .transcription)
        let addedCustom = SpeechTranscriber(model: FakeModel(executor: late))
        let change = Task { try await analyzer.setModules([apple, custom, addedApple, addedCustom]) }
        try await completing { await entered.wait() }
        switch ending {
        case .finish: try await analyzer.finalizeAndFinishThroughEndOfInput()
        case .failure:
            await #expect(throws: TestFailure.backend) { try await analyzer.finalize(through: time) }
        case .cancellation: await analyzer.cancelAndFinishNow()
        }
        await eventually { await engine.closed }
        await release.open()
        if ending == .failure {
            await #expect(throws: TestFailure.backend) {
                try await completing { try await change.value }
            }
        } else {
            await #expect(throws: CancellationError.self) {
                try await completing { try await change.value }
            }
        }
        #expect(await analyzer.modules.count == 2)
        #expect(await late.prepareCount == 0)
        for module in [addedApple, addedCustom] {
            if ending == .failure {
                await #expect(throws: TestFailure.backend) {
                    try await completing { try await collect(module) }
                }
            } else {
                #expect(try await completing { try await collect(module) }.isEmpty)
            }
        }
    }

    /// A change that adds an Apple-backed module after a finish has closed the native engine
    /// throws `CancellationError`, and the finish, which waits for another module, succeeds.
    @Test func aModuleAddedAfterTheEngineClosesIsNotInstalled() async throws {
        let gate = Gate()
        let apple = SpeechTranscriber(locale: locale, preset: .transcription)
        let held = SpeechTranscriber(model: FakeModel(executor: FakeExecutor(finalizeGate: gate)))
        let analyzer = SpeechAnalyzer(modules: [apple, held])
        _ = try await analyzer.analyzeSequence(from: AVAudioFile(forReading: url))
        let finish = Task { try await analyzer.finalizeAndFinishThroughEndOfInput() }
        let engine = try #require(await analyzer.native)
        await eventually { await engine.closed }
        let added = SpeechTranscriber(locale: locale, preset: .transcription)
        await #expect(throws: CancellationError.self) {
            try await completing { try await analyzer.setModules([apple, held, added]) }
        }
        // The module is not installed, and its results have ended.
        #expect(await analyzer.modules.count == 2)
        #expect(try await completing { try await collect(added) }.isEmpty)
        // The analyzer does not accept it again, and the rejected change leaves the finish alone.
        await #expect(throws: SpeechRecognitionError.self) {
            try await completing { try await analyzer.setModules([apple, held, added]) }
        }
        await gate.open()
        try await completing { try await finish.value }
        #expect(await analyzer.state == .finished)
    }

    /// Speech ignores a change of the modules of an analyzer that has finished.
    /// A change that adds a module while Speech finishes therefore installs nothing,
    /// and the finish does not wait for that module, whichever call reaches Speech first.
    @Test(.timeLimit(.minutes(1)), arguments: [false, true])
    func aModuleAddedWhileSpeechFinishesIsNotInstalled(changeStartsFirst: Bool) async throws {
        let apple = SpeechTranscriber(locale: locale, preset: .transcription)
        let analyzer = SpeechAnalyzer(modules: [apple])
        _ = try await analyzer.analyzeSequence(from: AVAudioFile(forReading: url))
        let (changing, change) = (Gate(), Gate())
        let (finished, answer) = (Gate(), Gate())
        try await #require(analyzer.native).use(
            replaceModules: {
                await changing.open()
                await change.wait()
                try await $0.setModules($1)
            },
            finishThroughEndOfInput: {
                try await $0.finalizeAndFinishThroughEndOfInput()
                await finished.open()
                await answer.wait()
            }
        )
        let added = DictationTranscriber(locale: locale, preset: .longDictation)
        let modules: [any AnySpeechRecognizer.SpeechModule] = [apple, added]
        let add = { @Sendable in Task { try await analyzer.setModules(modules) } }
        var addition: Task<Void, any Error>?
        if changeStartsFirst {
            addition = add()
            try await completing { await changing.wait() }
        }
        let finish = Task { try await analyzer.finalizeAndFinishThroughEndOfInput() }
        try await completing { await finished.wait() }
        let task = addition ?? add()
        await change.open()
        await #expect(throws: CancellationError.self) {
            try await completing(within: .seconds(5)) { try await task.value }
        }
        await answer.open()
        try await completing(within: .seconds(5)) { try await finish.value }
        #expect(await analyzer.state == .finished)
        #expect(await analyzer.modules.count == 1)
        #expect(try await completing { try await collect(added) }.isEmpty)
        await analyzer.cancelAndFinishNow()
    }

    /// A change of Apple-backed modules, as the indexes of the modules
    /// that the analyzer has and that Speech's analyzer then gets.
    struct ModuleHistory: Sendable, CustomTestStringConvertible {
        var modules: [[Int]]
        var calls: [[Int]]
        /// The indexes of the dictation modules.
        var dictation: Set<Int> = []
        var testDescription: String { modules.map(\.description).joined(separator: " > ") }
    }

    /// A change first removes modules from Speech's analyzer and then adds the new ones.
    /// Speech's recognition service can stop if one call does both.
    ///
    /// Speech ends the process if a change names the modules that stay in another order
    /// than its own. It moves its last module to the place of a module that it removes.
    @Test(
        .timeLimit(.minutes(1)),
        arguments: [
            ModuleHistory(modules: [[0], [1]], calls: [[], [1]]),
            ModuleHistory(modules: [[0, 1], [0, 2]], calls: [[0], [0, 2]], dictation: [0]),
            ModuleHistory(modules: [[0, 1], [0, 2]], calls: [[0], [0, 2]], dictation: [1, 2]),
            ModuleHistory(
                modules: [[0, 1, 2], [1, 2, 3], [1, 2, 4]],
                calls: [[1, 2], [2, 1, 3], [2, 1], [2, 1, 4]]
            ),
            ModuleHistory(
                modules: [[0, 1, 2, 3], [1, 2, 3], [1, 2, 3, 4], [2, 3, 4]],
                calls: [[1, 2, 3], [3, 1, 2, 4], [3, 2, 4]]
            ),
            ModuleHistory(modules: [[0, 1, 2], [1, 2], [2], [2, 3]], calls: [[1, 2], [2], [2, 3]]),
        ]
    )
    func aChangeOfAppleModulesKeepsAnOrderThatSpeechAccepts(history: ModuleHistory) async throws {
        let count = try #require(history.modules.joined().max()) + 1
        let modules = (0 ..< count).map { index -> any AnySpeechRecognizer.SpeechModule in
            history.dictation.contains(index)
                ? DictationTranscriber(locale: locale, preset: .longDictation)
                : SpeechTranscriber(locale: locale, preset: .transcription)
        }
        let results = modules.map { module in
            Task {
                if let module = module as? DictationTranscriber {
                    _ = try await collect(module)
                } else if let module = module as? SpeechTranscriber {
                    _ = try await collect(module)
                }
            }
        }
        // Speech's own modules have no names, so the test finds each one by its first call.
        let analyzer = SpeechAnalyzer(modules: history.modules[0].map { modules[$0] })
        let (stream, continuation) = liveInput()
        try await analyzer.start(inputSequence: stream)
        continuation.yield(input(frames: 16_000))
        await eventually { await analyzer.inputs.first?.branch.processed == 1 }
        let native = try #require(await analyzer.native)
        var indexes: [ObjectIdentifier: Int] = [:]
        let calls = Mutex<[[ObjectIdentifier]]>([])
        await native.use(replaceModules: { speech, modules in
            calls.withLock { $0.append(modules.map { ObjectIdentifier($0) }) }
            try await speech.setModules(modules)
        })
        func record() async {
            for (binding, member) in await native.members {
                indexes[ObjectIdentifier(member.module)] =
                    modules.firstIndex { ObjectIdentifier($0) == binding.id }
            }
        }
        await record()
        for (before, after) in zip(history.modules, history.modules.dropFirst()) {
            try await completing { try await analyzer.setModules(after.map { modules[$0] }) }
            await record()
            for index in Set(before).subtracting(after) {
                try await completing { try await results[index].value }
            }
        }
        #expect(calls.withLock { $0 }.map { $0.map { indexes[$0] } } == history.calls)
        continuation.yield(input(frames: 16_000))
        continuation.finish()
        try await completing { try await analyzer.finalizeAndFinishThroughEndOfInput() }
        for result in results { try await completing { try await result.value } }
        #expect(await analyzer.state == .finished)
    }

    /// Apple does not document the order of the modules that Speech reports,
    /// so a list that does not name exactly the modules that stay loses none and adds none.
    @Test func aListOfModulesThatDoesNotMatchKeepsTheModulesThatStay() throws {
        let modules = try (0 ..< 4).map { _ in
            try Self.member(SpeechTranscriber(locale: locale, preset: .transcription)).member.module
        }
        func order(_ kept: [Int], reported: [Int]) -> [Int?] {
            NativeEngine.inSpeechOrder(kept.map { modules[$0] }, modules: reported.map { modules[$0] })
                .map { module in modules.firstIndex { $0 === module } }
        }
        #expect(order([0, 1, 2], reported: [2, 0, 1]) == [2, 0, 1])
        #expect(order([0, 1, 2], reported: [2, 3, 0]) == [2, 0, 1])
        #expect(order([0, 1], reported: []) == [0, 1])
        #expect(order([], reported: [0, 1]) == [])
    }

    /// The module that a change removes keeps the results that are final,
    /// and the modules that stay do not lose any.
    @Test(.timeLimit(.minutes(1)))
    func aRemovalBeforeOtherAppleModulesKeepsTheResults() async throws {
        let modules = (0 ..< 3).map { _ in
            SpeechTranscriber(locale: locale, preset: .transcription)
        }
        let analyzer = SpeechAnalyzer(modules: modules)
        let end = try #require(
            try await analyzer.analyzeSequence(from: AVAudioFile(forReading: url))
        )
        try await analyzer.finalize(through: end)
        try await completing { try await analyzer.setModules(Array(modules[1...])) }
        let removed = try await completing { try await collect(modules[0]) }
        try await completing { try await analyzer.finalizeAndFinishThroughEndOfInput() }
        #expect(!texts(removed).isEmpty)
        for module in modules[1...] {
            let kept = try await completing { try await collect(module) }
            #expect(texts(removed) == texts(kept))
        }
    }

    /// Finalizing calls after the last audio of a session.
    enum LateCall: CaseIterable, Sendable {
        case finalize, throughTime, throughEndOfInput

        func perform(on analyzer: SpeechAnalyzer, through end: CMTime) async throws {
            switch self {
            case .finalize: try await analyzer.finalize(through: end)
            case .throughTime: try await analyzer.finalizeAndFinish(through: end)
            case .throughEndOfInput: try await analyzer.finalizeAndFinishThroughEndOfInput()
            }
        }
    }

    /// Speech does not answer a finalization or a finish
    /// if a change added all of its modules after the last audio.
    /// Such a module has no results to finalize, so the call does not ask Speech.
    @Test(.timeLimit(.minutes(1)), arguments: LateCall.allCases, [1, 3])
    func aFinalizationWithoutAModuleThatHasAudioReturns(call: LateCall, added: Int) async throws {
        let first = SpeechTranscriber(locale: locale, preset: .transcription)
        let late = (0 ..< added).map { _ in
            DictationTranscriber(locale: locale, preset: .longDictation)
        }
        let analyzer = SpeechAnalyzer(modules: [first])
        let end = try #require(
            try await analyzer.analyzeSequence(from: AVAudioFile(forReading: url))
        )
        try await completing { try await analyzer.setModules([first] + late) }
        try await completing { try await analyzer.setModules(late) }
        do {
            try await completing {
                try await call.perform(on: analyzer, through: end)
            }
        } catch {
            await analyzer.cancelAndFinishNow()
            throw error
        }
        #expect(await (analyzer.state == .finished) == (call != .finalize))
        await analyzer.cancelAndFinishNow()
    }

    /// Speech's volatile range can keep the audio of a removed module, and Speech then
    /// does not answer a request for that audio. A second change with the same modules
    /// corrects the range, which matters only if no module that stays has read audio.
    @Test(.timeLimit(.minutes(1)), arguments: [false, true])
    func aRemovalOfTheModulesWithAudioNamesTheOthersTwice(audioFollows: Bool) async throws {
        let first = SpeechTranscriber(locale: locale, preset: .transcription)
        let late = DictationTranscriber(locale: locale, preset: .longDictation)
        let analyzer = SpeechAnalyzer(modules: [first])
        let (stream, continuation) = liveInput()
        defer { continuation.finish() }
        try await analyzer.start(inputSequence: stream)
        continuation.yield(input(frames: 16_000))
        await eventually { await analyzer.inputs.first?.branch.processed == 1 }
        let counts = Mutex<[Int]>([])
        try await #require(analyzer.native).use(replaceModules: { speech, modules in
            counts.withLock { $0.append(modules.count) }
            try await speech.setModules(modules)
        })
        try await completing { try await analyzer.setModules([first, late]) }
        if audioFollows {
            continuation.yield(input(frames: 16_000))
            await eventually { await analyzer.inputs.first?.branch.processed == 2 }
        }
        try await completing { try await analyzer.setModules([late]) }
        // A late result of the removed module can cause one more call.
        #expect(counts.withLock { $0.prefix(3) } == (audioFollows ? [2, 1] : [2, 1, 1]))
        await analyzer.cancelAndFinishNow()
    }

    /// A finalization that waits in Speech ends when a change removes the modules with audio,
    /// also if a module without audio stays.
    @Test(.timeLimit(.minutes(1)))
    func removingTheModulesWithAudioEndsARequestInSpeech() async throws {
        let first = SpeechTranscriber(locale: locale, preset: .transcription)
        let late = DictationTranscriber(locale: locale, preset: .longDictation)
        let analyzer = SpeechAnalyzer(modules: [first])
        let end = try #require(
            try await analyzer.analyzeSequence(from: AVAudioFile(forReading: url))
        )
        try await completing { try await analyzer.setModules([first, late]) }
        let native = try #require(await analyzer.native)
        let entered = Gate()
        let never = Gate()
        await native.use(finalize: { _, _ in
            await entered.open()
            await never.wait()
        })
        let pending = Task { try await analyzer.finalize(through: end) }
        try await completing { await entered.wait() }
        try await completing { try await analyzer.setModules([late]) }
        try await completing(within: .seconds(5)) { try await pending.value }
        await never.open()
        await analyzer.cancelAndFinishNow()
    }

    /// A module with the same configuration as another one takes over its results
    /// that are not final, also if no audio follows the addition.
    @Test(.timeLimit(.minutes(1)), arguments: LateCall.allCases)
    func aModuleThatTakesOverResultsFinalizesThem(call: LateCall) async throws {
        let modules = (0 ..< 2).map { _ in
            SpeechTranscriber(locale: locale, preset: .transcription)
        }
        let analyzer = SpeechAnalyzer(modules: [modules[0]])
        let end = try #require(
            try await analyzer.analyzeSequence(from: AVAudioFile(forReading: url))
        )
        try await completing { try await analyzer.setModules(modules) }
        try await completing { try await analyzer.setModules([modules[1]]) }
        let finalized = Gate()
        try await #require(analyzer.native).use(finalize: { speech, time in
            try await speech.finalize(through: time)
            await finalized.open()
        })
        let received = Mutex("")
        let reading = Task {
            for try await result in modules[1].results {
                received.withLock { $0 += String(result.text.characters) }
            }
        }
        try await completing {
            try await call.perform(on: analyzer, through: end)
        }
        // Speech can finalize the results later by itself, so their text alone proves less.
        if call == .finalize { #expect(await finalized.isOpen) }
        await eventually { !received.withLock { $0.isEmpty } }
        await analyzer.cancelAndFinishNow()
        _ = try await completing { await reading.result }
    }

    /// A finalization that waits in Speech goes on when a change removes the module with audio
    /// if a module that stays takes over the results.
    @Test(.timeLimit(.minutes(1)))
    func aModuleThatTakesOverResultsKeepsARequestInSpeech() async throws {
        let modules = (0 ..< 2).map { _ in
            SpeechTranscriber(locale: locale, preset: .transcription)
        }
        let analyzer = SpeechAnalyzer(modules: [modules[0]])
        let end = try #require(
            try await analyzer.analyzeSequence(from: AVAudioFile(forReading: url))
        )
        try await completing { try await analyzer.setModules(modules) }
        let entered = Gate()
        let release = Gate()
        try await #require(analyzer.native).use(finalize: { speech, time in
            await entered.open()
            await release.wait()
            try await speech.finalize(through: time)
        })
        let pending = Task { try await analyzer.finalize(through: end) }
        try await completing { await entered.wait() }
        try await completing { try await analyzer.setModules([modules[1]]) }
        let early = await finishing(within: .milliseconds(200)) { try await pending.value }
        #expect(early == nil)
        await release.open()
        try await completing { try await pending.value }
        try await completing { try await analyzer.finalizeAndFinishThroughEndOfInput() }
        #expect(!texts(try await completing { try await collect(modules[1]) }).isEmpty)
    }

    /// A late result of a removed module can raise Speech's volatile range after the change.
    /// No module that stays has the audio of that range, so the call does not ask Speech.
    @Test(.timeLimit(.minutes(1)), arguments: LateCall.allCases)
    func aRangeThatRisesAfterTheChangeDoesNotKeepARequest(call: LateCall) async throws {
        let first = SpeechTranscriber(locale: locale, preset: .transcription)
        let late = DictationTranscriber(locale: locale, preset: .longDictation)
        let analyzer = SpeechAnalyzer(modules: [first])
        let end = try #require(
            try await analyzer.analyzeSequence(from: AVAudioFile(forReading: url))
        )
        try await completing { try await analyzer.setModules([first, late]) }
        try await completing { try await analyzer.setModules([late]) }
        try await #require(analyzer.native).use(findVolatileRange: { _ in
            CMTimeRange(start: .zero, end: end)
        })
        let outcome = await finishing(within: .seconds(5)) {
            try await call.perform(on: analyzer, through: end)
        }
        #expect(throws: Never.self) { try #require(outcome).get() }
        await analyzer.cancelAndFinishNow()
    }

    /// Speech's answer about its volatile range can arrive after a change has removed
    /// the module that had taken over the results.
    /// A finalization asks for the range twice, and each answer can be the late one.
    @Test(
        .timeLimit(.minutes(1)),
        arguments: [
            (LateCall.finalize, 1), (.finalize, 2), (.throughTime, 1), (.throughTime, 2),
            (.throughEndOfInput, 1),
        ]
    )
    func aStaleRangeAnswerDoesNotKeepARequest(call: LateCall, lateAnswer: Int) async throws {
        let modules = (0 ..< 2).map { _ in
            SpeechTranscriber(locale: locale, preset: .transcription)
        }
        let other = DictationTranscriber(locale: locale, preset: .longDictation)
        let analyzer = SpeechAnalyzer(modules: [modules[0]])
        let end = try #require(
            try await analyzer.analyzeSequence(from: AVAudioFile(forReading: url))
        )
        try await completing { try await analyzer.setModules(modules + [other]) }
        try await completing { try await analyzer.setModules([modules[1], other]) }
        let entered = Gate()
        let release = Gate()
        let answers = Mutex(0)
        try await #require(analyzer.native).use(findVolatileRange: { speech in
            let answer = answers.withLock {
                $0 += 1
                return $0
            }
            guard answer == lateAnswer else { return await speech.volatileRange }
            await entered.open()
            await release.wait()
            return CMTimeRange(start: .zero, end: end)
        })
        let pending = Task { try await call.perform(on: analyzer, through: end) }
        try await completing { await entered.wait() }
        try await completing { try await analyzer.setModules([other]) }
        await release.open()
        let outcome = await finishing(within: .seconds(5)) { try await pending.value }
        #expect(throws: Never.self) { try #require(outcome).get() }
        await analyzer.cancelAndFinishNow()
    }

    /// The ways to end a finalization that waits for Speech's volatile range.
    enum RangeWaitEnding: CaseIterable, Sendable { case cancellation, inputError, cancelledCaller, removal }

    /// Speech might not report its volatile range, so the wait for it ends with the request.
    @Test(.timeLimit(.minutes(1)), arguments: RangeWaitEnding.allCases)
    func theWaitForSpeechsVolatileRangeEnds(ending: RangeWaitEnding) async throws {
        let first = SpeechTranscriber(locale: locale, preset: .transcription)
        let late = SpeechTranscriber(locale: locale, preset: .transcription)
        let analyzer = SpeechAnalyzer(modules: [first])
        let (stream, continuation) = AsyncThrowingStream<AnalyzerInput, any Error>.makeStream()
        defer { continuation.finish() }
        try await analyzer.start(inputSequence: stream)
        continuation.yield(input(frames: 16_000))
        await eventually { await analyzer.inputs.first?.branch.processed == 1 }
        try await completing { try await analyzer.setModules([first, late]) }
        try await completing { try await analyzer.setModules([late]) }
        let entered = Gate()
        let never = Gate()
        try await #require(analyzer.native).use(findVolatileRange: { _ in
            await entered.open()
            await never.wait()
            return nil
        })
        let pending = Task { try await analyzer.finalize(through: seconds(0.5)) }
        try await completing { await entered.wait() }
        switch ending {
        case .cancellation:
            try await completing(within: .seconds(5)) { await analyzer.cancelAndFinishNow() }
        case .inputError: continuation.finish(throwing: TestFailure.backend)
        case .cancelledCaller: pending.cancel()
        case .removal: try await completing { try await analyzer.setModules([]) }
        }
        let outcome = await finishing(within: .seconds(5)) { try await pending.value }
        if ending == .inputError {
            #expect(throws: TestFailure.backend) { try #require(outcome).get() }
        } else {
            #expect(throws: CancellationError.self) { try #require(outcome).get() }
        }
        let state: SpeechAnalyzer.State =
            switch ending {
            case .cancellation: .cancelled
            case .inputError: .failed
            case .cancelledCaller, .removal: .analyzing
            }
        #expect(await analyzer.state == state)
        await never.open()
        await analyzer.cancelAndFinishNow()
    }

    /// While a change adds the modules that replace every Apple-backed module,
    /// a request for a time that the input has passed has no module to wait for.
    @Test(.timeLimit(.minutes(1)), arguments: ["finalize", "through", "after"])
    func aRequestDuringAReplacementOfEveryAppleModuleSucceeds(request: String) async throws {
        let first = SpeechTranscriber(locale: locale, preset: .transcription)
        let second = SpeechTranscriber(locale: locale, preset: .transcription)
        let analyzer = SpeechAnalyzer(modules: [first])
        let (stream, continuation) = liveInput()
        defer { continuation.finish() }
        try await analyzer.start(inputSequence: stream)
        continuation.yield(input(frames: 16_000))
        await eventually { await analyzer.inputs.first?.branch.processed == 1 }
        let adding = Gate()
        let release = Gate()
        try await #require(analyzer.native).use(replaceModules: { speech, modules in
            if !modules.isEmpty {
                await adding.open()
                await release.wait()
            }
            try await speech.setModules(modules)
        })
        let change = Task { try await analyzer.setModules([second]) }
        try await completing { await adding.wait() }
        let answer = await finishing(within: .seconds(5)) {
            switch request {
            case "finalize": try await analyzer.finalize(through: seconds(0.5))
            case "through": try await analyzer.finalizeAndFinish(through: seconds(0.5))
            default: try await analyzer.finish(after: seconds(0.5))
            }
        }
        #expect(throws: Never.self) { try #require(answer).get() }
        #expect(await (analyzer.state == .finished) == (request != "finalize"))
        await release.open()
        _ = try await completing { await change.result }
        await analyzer.cancelAndFinishNow()
    }

    /// If Speech has no format for an added module, the session fails.
    /// A model module that the same change removes still finalizes first.
    @Test(.timeLimit(.minutes(1)))
    func aRemovedModelModuleKeepsItsLastResultsWhenAnAppleModuleCannotJoin() async throws {
        let apple = DictationTranscriber(locale: locale, preset: .longDictation)
        let gate = Gate()
        let executor = FakeExecutor(deferred: [snapshot("Last.")], finalizeGate: gate)
        let model = SpeechTranscriber(model: FakeModel(executor: executor))
        let analyzer = SpeechAnalyzer(modules: [apple, model])
        let (stream, continuation) = liveInput()
        defer { continuation.finish() }
        try await analyzer.start(inputSequence: stream)
        continuation.yield(input(frames: 16_000))
        await eventually { await executor.pulledFrames == 16_000 }
        try await #require(analyzer.native).use(findFormat: { _, _ in nil })
        let added = SpeechTranscriber(locale: locale, preset: .transcription)
        let change = Task { try await analyzer.setModules([apple, added]) }
        try await completing { await executor.finalizeEntered.wait() }
        // The change does not fail while the removed module finalizes.
        try await Task.sleep(for: .milliseconds(50))
        await gate.open()
        await #expect(throws: SpeechRecognitionError.self) {
            try await completing { try await change.value }
        }
        #expect(texts(try await completing { try await collect(model) }) == ["Last."])
        #expect(await analyzer.state == .failed)
        await analyzer.cancelAndFinishNow()
    }

    /// Speech's analysis can stay suspended after its analyzer is cancelled,
    /// for example while Speech prepares for audio after a gap in the start times.
    /// The cancellation returns, also when that analysis ends later, with or without an error.
    @Test(.timeLimit(.minutes(1)), arguments: [nil, TestFailure.backend])
    func aCancellationDoesNotWaitForSpeechsAnalysis(lateError: TestFailure?) async throws {
        let apple = SpeechTranscriber(locale: locale, preset: .transcription)
        let analyzer = SpeechAnalyzer(modules: [apple])
        try await analyzer.prepareToAnalyze(in: nil)
        let entered = Gate()
        let release = Gate()
        let returned = Gate()
        try await #require(analyzer.native).use(analyze: { _, _ in
            await entered.open()
            await release.wait()
            await returned.open()
            if let lateError { throw lateError }
        })
        let (stream, continuation) = liveInput()
        defer { continuation.finish() }
        try await analyzer.start(inputSequence: stream)
        continuation.yield(input(frames: 16_000))
        try await completing { await entered.wait() }
        let cancellation = await finishing(within: .seconds(5)) {
            await analyzer.cancelAndFinishNow()
        }
        #expect(cancellation != nil)
        #expect(await analyzer.state == .cancelled)
        await #expect(throws: Never.self) { try await completing { try await collect(apple) } }
        await release.open()
        try await completing { await returned.wait() }
        try? await Task.sleep(for: .milliseconds(50))
        #expect(await analyzer.state == .cancelled)
    }

    /// A cancellation returns while Speech reads audio with gaps in the start times.
    @Test(.timeLimit(.minutes(1))) func aCancellationDuringAGapReturns() async throws {
        for delay in [1, 2, 4, 7] {
            let apple = SpeechTranscriber(locale: locale, preset: .progressiveTranscription)
            let analyzer = SpeechAnalyzer(modules: [apple])
            try await analyzer.prepareToAnalyze(in: nil)
            let (stream, continuation) = liveInput()
            defer { continuation.finish() }
            try await analyzer.start(inputSequence: stream)
            for index in 0 ..< 30 {
                let buffer = input(frames: 4_800).buffer
                let start = index == 5 ? seconds(2) : nil
                continuation.yield(AnalyzerInput(buffer: buffer, bufferStartTime: start))
            }
            try await Task.sleep(for: .milliseconds(delay))
            try await completing(within: .seconds(5)) { await analyzer.cancelAndFinishNow() }
            #expect(await analyzer.state == .cancelled)
        }
    }

    /// When Speech answers a finish, relative to an error of its analysis.
    enum FinishAnswer: CaseIterable { case successFirst, successLater, failureLater, never }

    /// The error of an analysis when Speech closes the connection to its service.
    private static let closedConnection = NSError(
        domain: NSCocoaErrorDomain,
        code: NSXPCConnectionInvalid
    )

    /// Speech can close the connection to its service while it finishes, or after that,
    /// and its analysis then throws an error.
    /// The error does not fail the session if the finish succeeds.
    /// If the finish fails, or does not answer in time, the session fails.
    /// The error ends a finalization that Speech has not answered in every case.
    @Test(.timeLimit(.minutes(1)), arguments: FinishAnswer.allCases)
    func anErrorOfSpeechsAnalysisWaitsForTheFinish(answer: FinishAnswer) async throws {
        let apple = SpeechTranscriber(locale: locale, preset: .transcription)
        let analyzer = SpeechAnalyzer(modules: [apple])
        try await analyzer.prepareToAnalyze(in: nil)
        let asked = Gate()
        let finished = Gate()
        let requested = Gate()
        let answered = Gate()
        let never = Gate()
        try await #require(analyzer.native).use(
            analyze: { speech, segment in
                Task { _ = try? await speech.analyzeSequence(segment) }
                await (answer == .successFirst ? finished : asked).wait()
                throw Self.closedConnection
            },
            finalize: { _, _ in
                await requested.open()
                await answered.wait()
            },
            finishAfter: { speech, time in
                if answer == .never {
                    await asked.open()
                    return await never.wait()
                }
                if answer != .failureLater { try await speech.finish(after: time) }
                await asked.open()
                // The analysis throws before this call returns, or after that.
                let pause = Task { try await Task.sleep(for: .milliseconds(50)) }
                if answer == .successFirst {
                    Task {
                        try? await pause.value
                        await finished.open()
                    }
                } else {
                    try await pause.value
                }
                if answer == .failureLater { throw Self.closedConnection }
            },
            finishLimit: answer == .never ? .milliseconds(100) : .seconds(30)
        )
        let (stream, continuation) = liveInput()
        defer { continuation.finish() }
        try await analyzer.start(inputSequence: stream)
        continuation.yield(input(frames: 16_000))
        let finalization = Task { try await analyzer.finalize(through: seconds(1)) }
        await requested.wait()
        let result = await finishing(within: .seconds(5)) {
            try await analyzer.finish(after: seconds(1))
        }
        let finalized = await finishing(within: .seconds(5)) { try await finalization.value }
        for gate in [answered, never] { await gate.open() }
        if answer == .successFirst || answer == .successLater {
            #expect(throws: Never.self) { try #require(result).get() }
            #expect(throws: CancellationError.self) { try #require(finalized).get() }
            #expect(await analyzer.state == .finished)
        } else {
            for outcome in [result, finalized] {
                let error = #expect(throws: NSError.self) { try #require(outcome).get() }
                #expect(error == Self.closedConnection)
            }
            #expect(await analyzer.state == .failed)
        }
        await analyzer.cancelAndFinishNow()
    }

    /// Another error of Speech's analysis can mean that results are missing,
    /// so it fails the session although the finish succeeds.
    @Test(.timeLimit(.minutes(1)))
    func anotherErrorOfSpeechsAnalysisFailsTheFinish() async throws {
        let apple = SpeechTranscriber(locale: locale, preset: .transcription)
        let analyzer = SpeechAnalyzer(modules: [apple])
        try await analyzer.prepareToAnalyze(in: nil)
        let finished = Gate()
        try await #require(analyzer.native).use(
            analyze: { speech, segment in
                Task { _ = try? await speech.analyzeSequence(segment) }
                await finished.wait()
                throw TestFailure.backend
            },
            finishAfter: { speech, time in
                try await speech.finish(after: time)
                await finished.open()
            }
        )
        let (stream, continuation) = liveInput()
        defer { continuation.finish() }
        try await analyzer.start(inputSequence: stream)
        continuation.yield(input(frames: 16_000))
        await #expect(throws: TestFailure.backend) {
            try await completing { try await analyzer.finish(after: seconds(1)) }
        }
        #expect(await analyzer.state == .failed)
    }

    /// The cancellation of a session ends the wait of an analysis error for Speech's finish.
    @Test(.timeLimit(.minutes(1)))
    func aCancellationEndsTheWaitForSpeechsFinish() async throws {
        let apple = SpeechTranscriber(locale: locale, preset: .transcription)
        let analyzer = SpeechAnalyzer(modules: [apple])
        try await analyzer.prepareToAnalyze(in: nil)
        let asked = Gate()
        let never = Gate()
        try await #require(analyzer.native).use(
            analyze: { speech, segment in
                Task { _ = try? await speech.analyzeSequence(segment) }
                await asked.wait()
                throw Self.closedConnection
            },
            finishAfter: { _, _ in
                await asked.open()
                await never.wait()
            },
            finishLimit: .seconds(50)
        )
        let (stream, continuation) = liveInput()
        defer { continuation.finish() }
        try await analyzer.start(inputSequence: stream)
        continuation.yield(input(frames: 16_000))
        let finish = Task { try await analyzer.finish(after: seconds(1)) }
        try await completing { await asked.wait() }
        try await Task.sleep(for: .milliseconds(50))
        #expect(await analyzer.state != .failed)
        try await completing(within: .seconds(5)) { await analyzer.cancelAndFinishNow() }
        await #expect(throws: CancellationError.self) { try await finish.value }
        #expect(await analyzer.state == .cancelled)
        await never.open()
    }

    /// A finalization can wait for audio that Speech has read and not processed yet
    /// when the analysis throws an error after Speech's finish.
    @Test(.timeLimit(.minutes(1)))
    func anErrorOfSpeechsAnalysisEndsAFinalizationOfLaterAudio() async throws {
        let apple = SpeechTranscriber(locale: locale, preset: .transcription)
        let analyzer = SpeechAnalyzer(modules: [apple])
        try await analyzer.prepareToAnalyze(in: nil)
        let native = try #require(await analyzer.native)
        let (stream, continuation) = liveInput()
        defer { continuation.finish() }
        let read = Gate()
        let finished = Gate()
        await native.use(
            analyze: { speech, segment in
                var iterator = segment.makeAsyncIterator()
                let first = try #require(await iterator.next())
                let audio = AsyncStream { $0.yield(first) }
                Task { _ = try? await speech.analyzeSequence(audio) }
                _ = try await iterator.next()
                await read.open()
                await finished.wait()
                throw Self.closedConnection
            },
            finishAfter: { speech, time in
                // Speech reads one more buffer while it finishes.
                continuation.yield(input(frames: 8_000))
                await read.wait()
                try await speech.finish(after: time)
                Task {
                    try? await Task.sleep(for: .milliseconds(50))
                    await finished.open()
                }
            }
        )
        try await analyzer.start(inputSequence: stream)
        continuation.yield(input(frames: 8_000))
        let finalization = Task { try await analyzer.finalize(through: seconds(1)) }
        try await analyzer.finish(after: seconds(0.5))
        let finalized = await finishing(within: .seconds(5)) { try await finalization.value }
        #expect(throws: CancellationError.self) { try #require(finalized).get() }
        #expect(await analyzer.state == .finished)
        await analyzer.cancelAndFinishNow()
        finalization.cancel()
    }

    /// The end of the input can be later than the last audio that Speech gets:
    /// the last buffer can start after a gap and have no frames after its conversion.
    @Test(
        .timeLimit(.minutes(1)),
        arguments: [(16_000.0, 0), (48_000, 0), (48_000, 1)],
        [false, true]
    )
    func aLastBufferWithoutFramesAfterAGapEndsTheInput(
        last: (rate: Double, frames: Int),
        starts: Bool
    ) async throws {
        let apple = SpeechTranscriber(locale: locale, preset: .transcription)
        let analyzer = SpeechAnalyzer(modules: [apple])
        // Speech's preparation can take seconds on a busy Mac, so it is not in the limits below.
        try await analyzer.prepareToAnalyze(in: nil)
        let (stream, continuation) = liveInput()
        continuation.yield(input(frames: Int(last.rate), sampleRate: last.rate))
        let buffer = input(frames: last.frames, sampleRate: last.rate).buffer
        continuation.yield(AnalyzerInput(buffer: buffer, bufferStartTime: seconds(2)))
        continuation.finish()
        do {
            if starts {
                try await analyzer.start(inputSequence: stream)
            } else {
                _ = try await completing(within: .seconds(20)) {
                    try await analyzer.analyzeSequence(stream)
                }
            }
            try await completing(within: .seconds(20)) {
                try await analyzer.finalizeAndFinishThroughEndOfInput()
            }
        } catch {
            await analyzer.cancelAndFinishNow()
            throw error
        }
        #expect(await analyzer.state == .finished)
    }

    /// Ways to finish a session after its last input.
    enum Finish: CaseIterable, Sendable { case throughEndOfInput, throughTime }

    /// After the last Apple-backed module is removed during live input,
    /// both finalizing finishes end the session with the other module's results.
    @Test(.timeLimit(.minutes(1)), arguments: Finish.allCases, [false, true])
    func aFinishAfterTheLastAppleModuleIsRemovedDoesNotStall(
        finish: Finish,
        audioFollows: Bool
    ) async throws {
        let apple = SpeechTranscriber(locale: locale, preset: .transcription)
        let executor = FakeExecutor(snapshots: [snapshot("Kept.")])
        let kept = SpeechTranscriber(model: FakeModel(executor: executor))
        let blocks = try liveBlocks(url, seconds: 0.1)
        let half = blocks.count / 2
        let analyzer = SpeechAnalyzer(modules: [apple, kept])
        let (stream, continuation) = AsyncStream<AnalyzerInput>.makeStream()
        try await analyzer.start(inputSequence: stream)
        for block in blocks[..<half] { continuation.yield(block) }
        await eventually { await !executor.pulled.isEmpty }
        try await completing { try await analyzer.setModules([kept]) }
        if audioFollows { for block in blocks[half...] { continuation.yield(block) } }
        continuation.finish()
        let last = audioFollows ? blocks[blocks.count - 1] : blocks[half - 1]
        let end = last.bufferStartTime!
        do {
            switch finish {
            case .throughEndOfInput:
                try await completing { try await analyzer.finalizeAndFinishThroughEndOfInput() }
            case .throughTime:
                try await completing { try await analyzer.finalizeAndFinish(through: end) }
            }
        } catch {
            await analyzer.cancelAndFinishNow()
            throw error
        }
        #expect(await analyzer.state == .finished)
        #expect(texts(try await completing { try await collect(kept) }) == ["Kept."])
    }

    /// Speech can report a range just before a change removes the last Apple-backed module.
    /// The analyzer ignores the range if it arrives after the change.
    @Test(.timeLimit(.minutes(1))) func aLateRangeOfARemovedAppleModuleIsIgnored() async throws {
        let apple = SpeechTranscriber(locale: locale, preset: .transcription)
        let kept = SpeechTranscriber(model: FakeModel(executor: FakeExecutor()))
        let analyzer = SpeechAnalyzer(modules: [apple, kept])
        try await analyzer.prepareToAnalyze(in: nil)
        let native = try #require(await analyzer.native)
        let range = CMTimeRange(start: .zero, end: seconds(1))
        await analyzer.updateVolatileRange(native.id, range)
        #expect(await analyzer.volatileRange == range)
        try await completing { try await analyzer.setModules([kept]) }
        #expect(await analyzer.volatileRange == nil)
        await analyzer.updateVolatileRange(native.id, range)
        #expect(await analyzer.volatileRange == nil)
        await analyzer.cancelAndFinishNow()
    }

    /// A finalization that waits in Speech ends when the last Apple-backed module is removed,
    /// and then waits only for the module that remains.
    @Test(.timeLimit(.minutes(1)))
    func removingTheLastAppleModuleEndsItsPendingFinalization() async throws {
        let apple = SpeechTranscriber(locale: locale, preset: .transcription)
        let executor = FakeExecutor()
        let kept = SpeechTranscriber(model: FakeModel(executor: executor))
        let analyzer = SpeechAnalyzer(modules: [apple, kept])
        let (stream, continuation) = liveInput()
        try await analyzer.start(inputSequence: stream)
        continuation.yield(input(frames: 32_000))
        await eventually { await !executor.pulled.isEmpty }
        let native = try #require(await analyzer.native)
        await native.use(finalize: { speech, _ in try await speech.finalize(through: seconds(60)) })
        let finalization = Task { try await analyzer.finalize(through: seconds(2)) }
        await eventually { await native.lastSpeechCall != nil }
        try await completing { try await analyzer.setModules([kept]) }
        try await completing { try await finalization.value }
        #expect(await executor.finalizeTimes == [seconds(2)])
        continuation.finish()
        try await completing { try await analyzer.finalizeAndFinishThroughEndOfInput() }
        #expect(await analyzer.state == .finished)
    }

    /// A prepared session finishes without audio, also when it has received no input operation.
    @Test(.timeLimit(.minutes(1)), arguments: [nil, [], [0]])
    func aPreparedSessionFinishesWithoutAudio(buffers: [Int]?) async throws {
        let transcriber = SpeechTranscriber(locale: locale, preset: .transcription)
        let analyzer = SpeechAnalyzer(modules: [transcriber])
        try await analyzer.prepareToAnalyze(in: nil)
        let (stream, continuation) = liveInput()
        for frames in buffers ?? [] { continuation.yield(input(frames: frames)) }
        continuation.finish()
        do {
            if buffers != nil {
                _ = try await completing { try await analyzer.analyzeSequence(stream) }
            }
            try await completing { try await analyzer.finalizeAndFinishThroughEndOfInput() }
        } catch {
            await analyzer.cancelAndFinishNow()
            throw error
        }
        #expect(await analyzer.state == .finished)
        #expect(try await completing { try await collect(transcriber) }.isEmpty)
    }

    /// A change that replaces every module of a call ends the call with `CancellationError`,
    /// also without more audio. After a finalization the session continues with the new module,
    /// and after ``SpeechAnalyzer/finish(after:)`` it is cancelled,
    /// as with modules that are not Apple-backed.
    @Test(
        .timeLimit(.minutes(1)),
        arguments: [TimedCall.finalize, .finalizeAndFinish, .finish],
        [false, true]
    )
    func replacingEveryModuleEndsACallThatWaitsForInput(call: TimedCall, hasCustom: Bool)
        async throws
    {
        let apple = SpeechTranscriber(locale: locale, preset: .transcription)
        let custom = SpeechTranscriber(model: FakeModel(executor: FakeExecutor()))
        let executor = FakeExecutor(deferred: [snapshot("Kept.", start: 16_000, end: 32_000)])
        let added = SpeechTranscriber(model: FakeModel(executor: executor))
        let analyzer = SpeechAnalyzer(modules: hasCustom ? [apple, custom] : [apple])
        let (stream, continuation) = liveInput()
        defer { continuation.finish() }
        try await analyzer.prepareToAnalyze(in: nil)
        try await analyzer.start(inputSequence: stream)
        continuation.yield(input(frames: 16_000))
        await eventually { await analyzer.inputs.first?.branch.pulled == 1 }
        let pending = Task {
            switch call {
            case .finalizeAll, .finalize: try await analyzer.finalize(through: seconds(2))
            case .finalizeAndFinish: try await analyzer.finalizeAndFinish(through: seconds(2))
            case .finish: try await analyzer.finish(after: seconds(2))
            }
        }
        await eventually { await analyzer.inputs.allSatisfy { $0.branch.waiterCount == 1 } }
        let change = Task { try await analyzer.setModules([added]) }
        await #expect(throws: CancellationError.self) {
            try await completing(within: .seconds(5)) { try await pending.value }
        }
        guard call != .finish else {
            // The change can return just before the finish cancels the session.
            _ = try await completing { await change.result }
            #expect(await analyzer.state == .cancelled)
            return
        }
        try await completing { try await change.value }
        #expect(await analyzer.state == .analyzing)
        continuation.yield(input(frames: 16_000))
        continuation.finish()
        try await completing { try await analyzer.finalizeAndFinishThroughEndOfInput() }
        #expect(texts(try await completing { try await collect(added) }) == ["Kept."])
    }

    /// The same holds when the input arrives just after the change has removed the module.
    /// The request then has nothing to ask Speech, but it has not succeeded.
    @Test(.timeLimit(.minutes(1)), arguments: [false, true])
    func inputThatArrivesWithTheRemovalDoesNotCompleteTheRequest(finishes: Bool) async throws {
        let (engine, _, transcriber) = try await preparedEngine { modules, natural in
            await Speech.SpeechAnalyzer.bestAvailableAudioFormat(
                compatibleWith: modules,
                considering: natural
            )
        }
        let branch = AudioBranch(format: input(frames: 1).buffer.format)
        try await branch.send(Self.item(from: .zero))
        let run = Task<Void, Never> { _ = try? await engine.run(branch) }
        await eventually { branch.processed == 1 }
        let request = Task {
            if finishes {
                try await engine.finish(after: seconds(2), branch: branch, run: run)
            } else {
                try await engine.finalize(through: seconds(2), branch: branch)
            }
        }
        await eventually { branch.waiterCount == 1 }
        let removed = Gate()
        let answer = Latch()
        await engine.use(replaceModules: {
            try await $0.setModules($1)
            await removed.open()
            await answer.wait()
        })
        let removal = Task { try await engine.setMembers([]) }
        try await completing { await removed.wait() }
        await engine.occupy {
            answer.open()
            // The change now waits for the engine, before the request does.
            Thread.sleep(forTimeInterval: 0.1)
            branch.advance(sourceEnd: seconds(2))
        }
        await #expect(throws: ModulesRemoved.self) {
            try await completing { try await request.value }
        }
        _ = try await completing { try await removal.value }
        branch.finish()
        await run.value
        await engine.cancel(error: nil)
        withExtendedLifetime(transcriber) {}
    }

    /// The same holds for a request that already waits in Speech.
    @Test(.timeLimit(.minutes(1)))
    func replacingTheOnlyAppleModuleEndsItsRequestInSpeech() async throws {
        let apple = SpeechTranscriber(locale: locale, preset: .transcription)
        let added = SpeechTranscriber(locale: locale, preset: .transcription)
        let analyzer = SpeechAnalyzer(modules: [apple])
        let (stream, continuation) = liveInput()
        try await analyzer.prepareToAnalyze(in: nil)
        try await analyzer.start(inputSequence: stream)
        continuation.yield(input(frames: 16_000))
        await eventually { await analyzer.inputs.first?.branch.processed == 1 }
        let native = try #require(await analyzer.native)
        await native.use(finalize: { speech, _ in try await speech.finalize(through: seconds(60)) })
        let pending = Task { try await analyzer.finalizeAndFinish(through: seconds(1)) }
        await eventually { await native.lastSpeechCall != nil }
        try await completing { try await analyzer.setModules([added]) }
        await #expect(throws: CancellationError.self) {
            try await completing(within: .seconds(5)) { try await pending.value }
        }
        #expect(await analyzer.state == .analyzing)
        continuation.finish()
        try await completing { try await analyzer.finalizeAndFinishThroughEndOfInput() }
        #expect(await analyzer.state == .finished)
    }

    /// A finish after a time goes on with the modules that remain
    /// when a change removes the Apple-backed one, and it still closes Speech's analyzer.
    @Test(.timeLimit(.minutes(1)))
    func aFinishGoesOnWithoutARemovedAppleModule() async throws {
        let apple = SpeechTranscriber(locale: locale, preset: .transcription)
        let kept = SpeechTranscriber(model: FakeModel(executor: FakeExecutor()))
        let analyzer = SpeechAnalyzer(modules: [apple, kept])
        let (stream, continuation) = liveInput()
        defer { continuation.finish() }
        try await analyzer.prepareToAnalyze(in: nil)
        try await analyzer.start(inputSequence: stream)
        continuation.yield(input(frames: 16_000))
        await eventually { await analyzer.inputs.first?.branch.pulled == 1 }
        let native = try #require(await analyzer.native)
        let finish = Task { try await analyzer.finish(after: seconds(2)) }
        await eventually { await analyzer.inputs.allSatisfy { $0.branch.waiterCount == 1 } }
        try await completing { try await analyzer.setModules([kept]) }
        #expect(await analyzer.state == .analyzing)
        continuation.yield(input(frames: 16_000))
        try await completing { try await finish.value }
        #expect(await analyzer.state == .finished)
        #expect(await native.closed)
    }

    /// A finish after a time cancels Speech's analyzer if a change has removed the Apple-backed
    /// module that the finish waited for. A finalization for the module that replaced it
    /// then ends with an error, because its results are lost.
    @Test(.timeLimit(.minutes(1)))
    func aFinishThatCancelsSpeechEndsItsFinalizations() async throws {
        let apple = SpeechTranscriber(locale: locale, preset: .transcription)
        let added = SpeechTranscriber(locale: locale, preset: .transcription)
        let kept = SpeechTranscriber(model: FakeModel(executor: FakeExecutor()))
        let analyzer = SpeechAnalyzer(modules: [apple, kept])
        let (stream, continuation) = liveInput()
        defer { continuation.finish() }
        try await analyzer.prepareToAnalyze(in: nil)
        try await analyzer.start(inputSequence: stream)
        continuation.yield(input(frames: 16_000))
        await eventually { await analyzer.inputs.allSatisfy { $0.branch.processed == 1 } }
        let finish = Task { try await analyzer.finish(after: seconds(3)) }
        await eventually { await analyzer.inputs.allSatisfy { $0.branch.waiterCount == 1 } }
        try await completing { try await analyzer.setModules([kept, added]) }
        continuation.yield(input(frames: 16_000))
        await eventually { await analyzer.inputs.allSatisfy { $0.branch.processed == 2 } }
        let native = try #require(await analyzer.native)
        let branch = try #require(await analyzer.inputs.first).branch
        let entered = Gate()
        let answer = Gate()
        await native.use(finalize: { _, _ in
            await entered.open()
            await answer.wait()
        })
        let finalization = Task { try await analyzer.finalize(through: seconds(2)) }
        try await completing { await entered.wait() }
        continuation.yield(input(frames: 16_000))
        try await completing { try await finish.value }
        await answer.open()
        await #expect(throws: CancellationError.self) {
            try await completing { try await finalization.value }
        }
        // A request that reaches Speech later has no results either.
        await #expect(throws: CancellationError.self) {
            try await completing { try await native.finalize(through: seconds(2), branch: branch) }
        }
        #expect(await analyzer.state == .finished)
    }

    /// The call that waits in Speech when the last Apple-backed module is removed
    /// does not keep Speech's analyzer in memory after the session has finished.
    @Test(.timeLimit(.minutes(1))) func aFinishReleasesSpeechAfterAnAbandonedFinalization() async throws {
        weak var speech: Speech.SpeechAnalyzer?
        do {
            let apple = SpeechTranscriber(locale: locale, preset: .transcription)
            let kept = SpeechTranscriber(model: FakeModel(executor: FakeExecutor()))
            let analyzer = SpeechAnalyzer(modules: [apple, kept])
            _ = try await analyzer.analyzeSequence(from: AVAudioFile(forReading: url))
            let native = try #require(await analyzer.native)
            speech = await native.analyzer
            await native.use(finalize: { try await $0.finalize(through: $1 + seconds(60)) })
            let finalization = Task { try await analyzer.finalize(through: nil) }
            await eventually { await native.lastSpeechCall != nil }
            try await completing { try await analyzer.setModules([kept]) }
            try await completing { try await finalization.value }
            try await completing { try await analyzer.finalizeAndFinishThroughEndOfInput() }
            #expect(await analyzer.state == .finished)
        }
        for _ in 0 ..< 200 where speech != nil { try await Task.sleep(for: .milliseconds(10)) }
        #expect(speech == nil)
    }

    /// A finalization of all input so far does not wait for more input,
    /// after a file and in a pause of live input, whatever the sample rate is.
    @Test(.timeLimit(.minutes(1)), arguments: [16_000.0, 22_050, 44_100, 48_000], [false, true])
    func aFinalizationOfTheLastInputNeedsNoMoreInput(sampleRate: Double, isLive: Bool) async throws {
        let apple = SpeechTranscriber(locale: locale, preset: .transcription)
        let analyzer = SpeechAnalyzer(modules: [apple])
        let (fileURL, _) = try audioFile(sampleRate: sampleRate, frames: Int(sampleRate) * 2)
        defer { try? FileManager.default.removeItem(at: fileURL) }
        let (stream, continuation) = liveInput()
        if isLive {
            try await analyzer.start(inputSequence: stream)
            for _ in 0 ..< 4 {
                continuation.yield(input(frames: Int(sampleRate) / 2, sampleRate: sampleRate))
            }
            await eventually { await analyzer.inputs.first?.assignedEnd == seconds(2) }
        } else {
            _ = try await analyzer.analyzeSequence(from: AVAudioFile(forReading: fileURL))
        }
        try await completing { try await analyzer.finalize(through: nil) }
        try await completing { try await analyzer.finalize(through: seconds(2)) }
        try await completing { try await analyzer.finalizeAndFinish(through: seconds(2)) }
        #expect(await analyzer.state == .finished)
        #expect(try await completing { try await collect(apple) }.allSatisfy(\.isFinal))
    }

    /// Speech can leave a request without an answer if its input sequence ends just after it,
    /// so the engine repeats the request, which also ends the first one.
    @Test(.timeLimit(.minutes(1))) func aRequestThatTheEndOfInputInterruptsIsRepeated() async throws {
        let apple = SpeechTranscriber(locale: locale, preset: .transcription)
        let analyzer = SpeechAnalyzer(modules: [apple])
        let (stream, continuation) = liveInput()
        try await analyzer.start(inputSequence: stream)
        continuation.yield(input(frames: 16_000))
        await eventually { await analyzer.inputs.first?.branch.pulled == 1 }
        let first = Gate()
        let answer = Gate()
        try await #require(analyzer.native).use(finalize: { _, _ in
            if await first.isOpen { await answer.open() }
            await first.open()
            await answer.wait()
        })
        let finalization = Task { try await analyzer.finalize(through: nil) }
        try await completing { await first.wait() }
        #expect(await !answer.isOpen)
        continuation.finish()
        try await completing { try await finalization.value }
        await analyzer.cancelAndFinishNow()
    }

    /// An Apple-backed module that is added after the last audio has no results,
    /// and neither a finalization nor a finish waits for it.
    @Test(.timeLimit(.minutes(1)), arguments: [false, true], [0, 1, 2])
    func anAppleModuleAddedAfterTheLastAudioDoesNotWait(replacesApple: Bool, finish: Int) async throws {
        let executor = FakeExecutor(snapshots: [snapshot("Kept.")])
        let kept = SpeechTranscriber(model: FakeModel(executor: executor))
        let first = SpeechTranscriber(locale: locale, preset: .transcription)
        let analyzer = SpeechAnalyzer(modules: replacesApple ? [kept, first] : [kept])
        _ = try await analyzer.analyzeSequence(from: AVAudioFile(forReading: url))
        if replacesApple { try await completing { try await analyzer.setModules([kept]) } }
        let added = SpeechTranscriber(locale: locale, preset: .transcription)
        try await completing { try await analyzer.setModules([kept, added]) }
        switch finish {
        case 0:
            try await completing { try await analyzer.finalize(through: nil) }
            try await completing { try await analyzer.finalizeAndFinishThroughEndOfInput() }
        case 1: try await completing { try await analyzer.finalizeAndFinish(through: seconds(1)) }
        default: try await completing { try await analyzer.finish(after: seconds(1)) }
        }
        #expect(await analyzer.state == .finished)
        #expect(texts(try await completing { try await collect(kept) }) == ["Kept."])
        #expect(try await completing { try await collect(added) }.isEmpty)
    }

    /// A buffer of one second for a native engine's branch.
    private static func item(from start: CMTime) throws -> AudioBranch.Item {
        let audio = TimedAudioBuffer(
            buffer: input(frames: 16_000).buffer,
            startTime: start
        )
        return .init(audio: audio, sourceEnd: audio.endTime)
    }

    /// A finish at a time before a module's first audio does not ask Speech to finish.
    /// Audio that Speech reads after that does not make the finish wait for the module's results.
    @Test(.timeLimit(.minutes(1))) func aFinishBeforeTheFirstModuleAudioEndsWithQueuedAudio()
        async throws
    {
        let (engine, _, _) = try await preparedEngine { modules, natural in
            await Speech.SpeechAnalyzer.bestAvailableAudioFormat(
                compatibleWith: modules,
                considering: natural
            )
        }
        let branch = AudioBranch(format: input(frames: 1).buffer.format)
        branch.advance(sourceEnd: seconds(1))
        try await branch.send(Self.item(from: seconds(1)))
        let gate = Gate()
        let run = Task<Void, Never> {
            await gate.wait()
            _ = try? await engine.run(branch)
        }
        let finish = Task { try await engine.finish(after: seconds(1), branch: branch, run: run) }
        await eventually { branch.isFinished }
        await gate.open()
        try await completing { try await finish.value }
        #expect(await engine.closed)
        await engine.cancel(error: nil)
    }

    /// The sample at the end of one buffer is the first sample of the next one.
    /// If Speech has the next buffer, the request waits until Speech has processed it.
    @Test(.timeLimit(.minutes(1)), arguments: [false, true])
    func aRequestWaitsForTheBufferThatContainsItsTime(finishes: Bool) async throws {
        let (engine, _, _) = try await preparedEngine { modules, natural in
            await Speech.SpeechAnalyzer.bestAvailableAudioFormat(
                compatibleWith: modules,
                considering: natural
            )
        }
        let branch = AudioBranch(format: input(frames: 1).buffer.format)
        let called = Gate()
        await engine.use(
            finalize: { _, _ in await called.open() },
            finishAfter: { speech, _ in
                await called.open()
                await speech.cancelAndFinishNow()
            }
        )
        try await branch.send(Self.item(from: .zero))
        try await branch.send(Self.item(from: seconds(1)))
        _ = try await branch.next()
        let reading = Gate()
        let run = Task<Void, Never> {
            await reading.wait()
            _ = try? await branch.next()
        }
        let request = Task {
            if finishes {
                try await engine.finish(after: seconds(1), branch: branch, run: run)
            } else {
                try await engine.finalize(through: seconds(1), branch: branch)
            }
        }
        await eventually { branch.waiterCount == 1 }
        // This ends the processing of the first buffer and takes the second one.
        _ = try await branch.next()
        #expect(await finishing(within: .milliseconds(200)) { await called.wait() } == nil)
        await reading.open()
        try await completing { try await request.value }
        #expect(await called.isOpen)
        branch.finish()
        await run.value
        await engine.cancel(error: nil)
    }

    @Test func assetStatusCoversNativeModules() async throws {
        let transcriber = SpeechTranscriber(locale: locale, preset: .transcription)
        let detector = SpeechDetector()
        let native = Speech.SpeechTranscriber(locale: locale, preset: .transcription)
        let status = await Speech.AssetInventory.status(forModules: [native, Speech.SpeechDetector()])
        // Speech reports installed assets as `supported` until the process reserves the locale.
        #expect(
            await AssetInventory.status(forModules: [transcriber, detector])
                == AssetInventory.Status(status)
        )
        let expected = try await Speech.AssetInventory.assetInstallationRequest(supporting: [native])
        let request = try await AssetInventory.assetInstallationRequest(supporting: [transcriber])
        #expect((request == nil) == (expected == nil))
        #expect(
            await Speech.SpeechAnalyzer.bestAvailableAudioFormat(compatibleWith: [native]) != nil
        )
    }
}

private actor RangeLog {
    var values: [CMTimeRange] = []
    func append(_ range: CMTimeRange) { values.append(range) }
}

/// Reads a file as 16 kHz mono Int16 blocks with explicit start times, as live input.
func liveBlocks(_ url: URL, seconds: Double) throws -> [AnalyzerInput] {
    let file = try AVAudioFile(forReading: url)
    let target = AVAudioFormat(
        commonFormat: .pcmFormatInt16,
        sampleRate: 16_000,
        channels: 1,
        interleaved: true
    )!
    let converter = StreamConverter(output: target)
    var timeline = InputTimeline(lastEnd: nil)
    var converted: [TimedAudioBuffer] = []
    let block = AVAudioFrameCount(file.processingFormat.sampleRate * seconds)
    while file.framePosition < file.length {
        let buffer = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: block)!
        try file.read(into: buffer, frameCount: block)
        converted += try converter.convert(timeline.stamp(buffer, startTime: nil))
    }
    converted += try converter.flush()
    return converted.map { AnalyzerInput(buffer: $0.buffer, bufferStartTime: $0.startTime) }
}

extension NativeEngine {
    /// Runs work on the engine's actor, which nothing else can use until the work returns.
    fileprivate func occupy(_ work: @Sendable () -> Void) { work() }
}
