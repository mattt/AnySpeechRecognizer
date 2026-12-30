import AVFoundation
import CoreMedia
import Foundation
import Speech
import Synchronization
import Testing

@testable import AnySpeechRecognizer

struct CohereExecutorTests {
    typealias T = CohereTestSupport

    final class Received: Sendable {
        let results = Mutex<[SpeechRecognitionResult]>([])
        var all: [SpeechRecognitionResult] { results.withLock { $0 } }
        var texts: [String] { all.map { String($0.text.characters) } }
    }

    static let model = CohereSpeechModel(
        assets: .directory(URL(fileURLWithPath: "/nonexistent/cohere"))
    )

    func executor(_ engine: FakeCohereEngine, timesWords: Bool = true) async throws
        -> CohereExecutor
    {
        let executor = CohereExecutor(model: Self.model)
        try await executor.use(
            CohereRecognizer(engine: engine, tokenizers: T.tokenizers, timesWords: timesWords)
        )
        return executor
    }

    func buffer(_ samples: some Collection<Float>, start: Double) throws -> TimedAudioBuffer {
        let buffer = try #require(
            AVAudioPCMBuffer(
                pcmFormat: AudioFormats.monoFloat16k,
                frameCapacity: AVAudioFrameCount(samples.count)
            )
        )
        buffer.frameLength = AVAudioFrameCount(samples.count)
        for (index, sample) in samples.enumerated() { buffer.floatChannelData![0][index] = sample }
        return TimedAudioBuffer(
            buffer: buffer,
            startTime: CMTime(seconds: start, preferredTimescale: 16_000)
        )
    }

    /// Runs the executor over buffers, then finalizes through the end of the last one.
    func run(_ executor: CohereExecutor, _ buffers: [TimedAudioBuffer]) async throws -> Received {
        let received = Received()
        let sink = SpeechRecognitionResultSink(
            publish: { result in
                try validateTiming(in: result.text, range: result.range)
                received.results.withLock { $0.append(result) }
            },
            volatile: { _ in Issue.record("Cohere Transcribe reported a volatile range.") }
        )
        let branch = AudioBranch(format: AudioFormats.monoFloat16k)
        let analysis = Task {
            try await executor.analyze(SpeechAnalysisInput(branch: branch), results: sink)
        }
        for buffer in buffers {
            try await branch.send(.init(audio: buffer, sourceEnd: buffer.endTime))
        }
        // A pulled buffer is appended afterward; finalize once the executor has appended it.
        let end = try #require(buffers.last).endTime
        await eventually { await executor.inputEnd == end }
        try await executor.finalize(through: end)
        branch.finish()
        try await analysis.value
        return received
    }

    func timedWords(_ text: AttributedString) -> [(text: String, range: CMTimeRange)] {
        text.runs.compactMap { run in
            run[AttributeScopes.SpeechAttributes.TimeRangeAttribute.self].map {
                (String(text[run.range].characters), $0)
            }
        }
    }

    /// Long audio becomes one final result per segment, and word times stay on the source
    /// timeline, which here starts at 2 seconds.
    @Test func publishesOneFinalResultPerSegment() async throws {
        let engine = T.engine("Well um", "don't stop")
        let executor = try await executor(engine)
        let samples = T.noise(count: 41 * 16_000)
        let received = try await run(
            executor,
            [
                try buffer(samples[..<400_000], start: 2),
                try buffer(samples[400_000...], start: 27),
            ]
        )
        #expect(received.texts == ["Well um", " don't stop"])
        let cut = T.audio.segments[0].lengths[0]
        let boundary = CMTime(value: CMTimeValue(32_000 + cut), timescale: 16_000)
        #expect(received.all.map(\.range.start) == [CMTime(value: 2, timescale: 1), boundary])
        #expect(received.all.map(\.range.end) == [boundary, CMTime(value: 43, timescale: 1)])
        #expect(
            received.all.allSatisfy { $0.isFinal && $0.resultsFinalizationTime == $0.range.end }
        )
        let words = received.all.flatMap { timedWords($0.text) }
        #expect(words.map(\.text) == ["Well", "um", "don't", "stop"])
        #expect(words[0].range.start.seconds >= 2)
        #expect(words[1].range.end <= boundary)
        #expect(words[2].range.start >= boundary)
    }

    /// Audio of 35 to 39 seconds is not cut until it ends or more of it arrives.
    @Test func waitsForAudioAfterACut() async throws {
        let engine = T.engine("Well")
        let executor = try await executor(engine)
        let received = try await run(
            executor,
            [try buffer(T.noise(count: 36 * 16_000), start: 0)]
        )
        #expect(received.all.count == 2)
        #expect(received.all.last!.range.duration.seconds >= 4)
    }

    /// A gap in the input ends the segment before it, and times continue after the gap.
    @Test func endsASegmentAtAGap() async throws {
        let engine = T.engine("Well um")
        let executor = try await executor(engine)
        let received = try await run(
            executor,
            [
                try buffer(T.noise(count: 48_000), start: 0),
                try buffer(T.noise(count: 32_000), start: 10),
            ]
        )
        #expect(received.all.map(\.range.start.seconds) == [0, 10])
        #expect(received.all.map(\.range.end.seconds) == [3, 12])
        #expect(timedWords(received.all[1].text).allSatisfy { $0.range.start.seconds >= 10 })
    }

    /// Words without a time stay in the text.
    @Test func keepsUntimedWords() async throws {
        let engine = T.engine("Well - um")
        let received = try await run(
            try await executor(engine),
            [try buffer(T.noise(count: 48_000), start: 0)]
        )
        #expect(received.texts == ["Well - um"])
        #expect(timedWords(received.all[0].text).map(\.text) == ["Well", "um"])
    }

    /// Speech too fast to align has text without times: here, two tokens and more labels.
    @Test func keepsTextThatCannotBeAligned() async throws {
        let text = "Well um don't stop it okay yes"
        let received = try await run(
            try await executor(T.engine(text)),
            [try buffer(T.noise(count: 1_700), start: 0)]
        )
        #expect(received.texts == [text])
        #expect(timedWords(received.all[0].text).isEmpty)
    }

    /// A segment whose transcript does not fit the context is transcribed in two parts,
    /// whose words keep their times.
    @Test func splitsDenseSegments() async throws {
        let engine = T.engine("Well um")
        engine.endless = 1_500
        let received = try await run(
            try await executor(engine),
            [try buffer(T.noise(count: 20 * 16_000), start: 0)]
        )
        #expect(engine.frameCounts.count == 3)
        #expect(received.all.count == 1)
        let words = timedWords(received.all[0].text)
        #expect(words.map(\.text) == ["Well", "um", "Well", "um"])
        #expect(words[2].range.start.seconds >= 4)
    }

    /// The shortest segment that is split becomes two parts of 4 seconds.
    @Test func splitsEightSeconds() async throws {
        let engine = T.engine("Well um")
        engine.endless = 600
        _ = try await run(
            try await executor(engine),
            [try buffer([Float](repeating: 0, count: 8 * 16_000), start: 0)]
        )
        #expect(engine.frameCounts == [800, 400, 400])
    }

    /// A finalization that is cancelled while it decodes keeps its samples,
    /// so that a later finalization through the same time publishes the transcript once.
    @Test func keepsTheSamplesOfACancelledDecoding() async throws {
        let engine = T.engine("Well um")
        let executor = try await executor(engine)
        let received = Received()
        let sink = SpeechRecognitionResultSink(
            publish: { result in received.results.withLock { $0.append(result) } },
            volatile: { _ in }
        )
        let branch = AudioBranch(format: AudioFormats.monoFloat16k)
        let analysis = Task {
            try await executor.analyze(SpeechAnalysisInput(branch: branch), results: sink)
        }
        let audio = try buffer(T.noise(count: 48_000), start: 0)
        try await branch.send(.init(audio: audio, sourceEnd: audio.endTime))
        await eventually { await executor.inputEnd == audio.endTime }

        // The finalization runs in its own task, so that cancelling it leaves the test's task running.
        engine.willPredict = { withUnsafeCurrentTask { $0?.cancel() } }
        let cancelled = Task { try await executor.finalize(through: audio.endTime) }
        await #expect(throws: CancellationError.self) { try await cancelled.value }
        #expect(received.all.isEmpty)

        engine.willPredict = nil
        try await executor.finalize(through: audio.endTime)
        branch.finish()
        try await analysis.value
        #expect(received.texts == ["Well um"])
        #expect(received.all.map(\.range) == [CMTimeRange(start: .zero, end: audio.endTime)])
    }

    /// A finalization that is cancelled during its last prediction has the transcript,
    /// and it publishes the transcript although no other call follows.
    @Test func publishesTheTranscriptOfACancelledFinalization() async throws {
        let engine = T.engine("Well um")
        let executor = try await executor(engine)
        let sink = HeldSink()
        let branch = AudioBranch(format: AudioFormats.monoFloat16k)
        let analysis = Task {
            try await executor.analyze(SpeechAnalysisInput(branch: branch), results: sink.speech)
        }
        let audio = try buffer(T.noise(count: 48_000), start: 0)
        try await branch.send(.init(audio: audio, sourceEnd: audio.endTime))
        try await branch.waitUntilProcessed(mark: branch.sent)

        let last = T.promptCount + T.tokens("Well um").count
        engine.willPredict = { [unowned engine] in
            if engine.sequences.last?.count == last - 1 { withUnsafeCurrentTask { $0?.cancel() } }
        }
        let finalization = Task { try await executor.finalize(through: audio.endTime) }
        _ = await finalization.result
        #expect(engine.sequences.map(\.count) == [last])
        #expect(sink.results.map(\.text) == ["Well um"])
        branch.finish()
        try await analysis.value
    }

    /// A finalization whose cutoff rounds to no sample past the buffered audio ends,
    /// and the rest of the audio is transcribed once at the next finalization.
    @Test(.timeLimit(.minutes(1)))
    func endsAFinalizationThatRoundsToNoSample() async throws {
        typealias P = PartialFinalization
        let engine = T.engine("Well um")
        let executor = try await executor(engine)
        let received = Received()
        let sink = SpeechRecognitionResultSink(
            publish: { result in received.results.withLock { $0.append(result) } },
            volatile: { _ in }
        )
        let branch = AudioBranch(format: AudioFormats.monoFloat16k)
        let analysis = Task {
            try await executor.analyze(SpeechAnalysisInput(branch: branch), results: sink)
        }
        let noise = try buffer(T.noise(count: P.count), start: 0)
        let input = TimedAudioBuffer(buffer: noise.buffer, startTime: P.start)
        try await branch.send(.init(audio: input, sourceEnd: input.endTime))
        await eventually { await executor.inputEnd == input.endTime }
        let partial = await finishing(within: .seconds(5)) {
            try await executor.finalize(through: P.time)
        }
        guard let partial else {
            Issue.record("The partial finalization did not end.")
            return
        }
        try partial.get()
        try await executor.finalize(through: input.endTime)
        branch.finish()
        try await analysis.value
        #expect(engine.frameCounts.count == 2)
        #expect(
            received.all.map(\.range.start) == [P.start, P.start + SegmentedAudio.time(16_000)]
        )
        #expect(received.all.last?.range.end == input.endTime)
    }

    /// The halves of a split segment are joined with a space, except in unspaced scripts.
    /// Full-width Latin letters are spaced as Latin text is.
    @Test(arguments: [
        ("Hello.", "World", "Hello. World"),
        ("ＦＯＯ", "ＢＡＲ", "ＦＯＯ ＢＡＲ"),
        ("你好。", "世界", "你好。世界"),
        ("你好！", "Hello", "你好！Hello"),
        ("ｺﾝﾆﾁﾊ", "ｾｶｲ", "ｺﾝﾆﾁﾊｾｶｲ"),
    ])
    func spacesTextBetweenTheHalvesOfASegment(first: String, second: String, joined: String) {
        func transcript(_ text: String) -> CohereRecognizer.Transcript {
            .init(text: text, words: [], reachedContextLimit: false)
        }
        #expect(transcript(first).joined(with: transcript(second), at: 16_000).text == joined)
    }

    /// Segments with an empty transcript publish nothing.
    @Test func publishesNothingForSilence() async throws {
        let received = try await run(
            try await executor(T.engine("")),
            [try buffer([Float](repeating: 0, count: 32_000), start: 0)]
        )
        #expect(received.all.isEmpty)
    }

    /// Volatile and fast results, confidence, alternatives, and dictation fail preparation
    /// before the executor loads models.
    @Test(arguments: [
        SpeechRecognitionRequest.transcription(.init(reportingOptions: [.volatileResults])),
        .transcription(.init(reportingOptions: [.fastResults])),
        .transcription(.init(reportingOptions: [.alternativeTranscriptions])),
        .transcription(.init(attributeOptions: [.transcriptionConfidence])),
        .dictation(.init()),
    ])
    func rejectsUnsupportedRequests(request: SpeechRecognitionRequest) async {
        let error = await #expect(throws: SpeechRecognitionError.self) {
            try await CohereExecutor(model: Self.model).prepare(
                .init(request: request, audioFormat: AudioFormats.monoFloat16k)
            )
        }
        // Not the missing models.
        #expect(error?.kind == .unsupportedConfiguration)
    }
}

struct CohereSpeechModelTests {
    static let request = SpeechRecognitionRequest.transcription(.init())

    func withStagedFiles(_ names: [String], _ body: (URL) async throws -> Void) async throws {
        let directory = FileManager.default.temporaryDirectory.appending(
            path: "anyspeech-cohere-\(UUID())"
        )
        defer { try? FileManager.default.removeItem(at: directory) }
        for name in names {
            let url = directory.appending(path: name)
            try FileManager.default.createDirectory(
                at: url.deletingLastPathComponent(),
                withIntermediateDirectories: true
            )
            try Data().write(to: url)
        }
        try await body(directory)
    }

    static let files = [
        "AudioEncoder.mlmodelc/model.mil", "TextDecoder.mlmodelc/model.mil",
        "WordAligner.mlmodelc/model.mil", "tokenizers.json", "cohere_transcribe_config.json",
    ]

    #if arch(arm64)
        @Test func reportsStagedAssets() async throws {
            try await withStagedFiles(Self.files) { directory in
                let model = CohereSpeechModel(assets: .directory(directory))
                #expect(await model.availability(for: Self.request) == .available)
                #expect(await model.assetStatus(for: Self.request) == .installed)
                let installation = try await model.assetInstallationRequest(supporting: [Self.request])
                #expect(installation == nil)
            }
            try await withStagedFiles(Array(Self.files.dropLast())) { directory in
                let model = CohereSpeechModel(assets: .directory(directory))
                #expect(await model.availability(for: Self.request) == .unavailable(.assetsNotInstalled))
                #expect(await model.assetStatus(for: Self.request) == .supported)
                await #expect(throws: SpeechRecognitionError.self) {
                    _ = try await model.assetInstallationRequest(supporting: [Self.request])
                }
            }
        }
    #endif

    /// Only the language code selects the language; unsupported codes are reported.
    @Test func checksTheLanguage() async throws {
        try await withStagedFiles(Self.files) { directory in
            let german = CohereSpeechModel(
                assets: .directory(directory),
                language: Locale.Language(identifier: "de-AT")
            )
            #expect(german.languageCode == "de")
            let swedish = CohereSpeechModel(
                assets: .directory(directory),
                language: Locale.Language(identifier: "sv")
            )
            #expect(swedish.languageCode == "sv")
            // Without Apple silicon, the model reports unsupported hardware first.
            #if arch(arm64)
                #expect(await german.availability(for: Self.request) == .available)
                #expect(
                    await swedish.availability(for: Self.request)
                        == .unavailable(.unsupportedLanguage)
                )
                #expect(await swedish.assetStatus(for: Self.request) == .unsupported)
            #endif
        }
        #expect(CohereSpeechModel().languageCode == nil)
    }

    /// Every variant pins a conversion with the tensor contract that the runtime reads.
    @Test(arguments: CohereSpeechModel.Variant.allCases)
    func pinsEveryVariant(variant: CohereSpeechModel.Variant) throws {
        let manifest = try #require(CohereModelManifest.builtIn[variant])
        try manifest.validate()
        #expect(manifest.contractVersion == CohereModelConfiguration.contractVersion)
        #expect(manifest.identifier == variant.identifier)
        #expect(manifest.license == "Apache-2.0")
        #expect(manifest.attribution.contains("huggingface.co/\(variant.repository))"))
        #expect(manifest.files.contains { $0.path == "LICENSE" })
        #expect(CohereSpeechModel(variant: variant).manifest == manifest)
    }

    /// Built-in assets of a variant without a manifest are missing and cannot be installed.
    @Test func needsAManifestForBuiltInAssets() async throws {
        let model = CohereSpeechModel(
            variant: .transcribe2Nano,
            assets: .builtIn,
            manifest: nil,
            store: .shared
        )
        #expect(model.directory == nil)
        let transcriber = SpeechTranscriber(model: model)
        // Without Apple silicon, the model reports unsupported hardware first.
        #if arch(arm64)
            #expect(
                await model.availability(for: Self.request) == .unavailable(.assetsNotInstalled)
            )
            #expect(await AssetInventory.status(forModules: [transcriber]) == .supported)
        #endif
        await #expect(throws: SpeechRecognitionError.self) {
            _ = try await AssetInventory.assetInstallationRequest(supporting: [transcriber])
        }
        await #expect(throws: SpeechRecognitionError.self) {
            try await CohereExecutor(model: model).prepare(
                .init(request: Self.request, audioFormat: AudioFormats.monoFloat16k)
            )
        }
    }

    /// The pinned files of a stub conversion, with distinct contents.
    static var pinnedFiles: [String: Data] {
        Dictionary(
            uniqueKeysWithValues: files.enumerated().map { index, path in
                (path, ModelFixture.bytes(5_000, seed: UInt8(index + 1)))
            }
        )
    }

    static func pinnedManifest(_ files: [String: Data]) -> CohereModelManifest {
        CohereModelManifest(
            identifier: "cohere-test",
            repository: "Example/cohere-test",
            revision: "0123456789abcdef0123456789abcdef01234567",
            contractVersion: 1,
            files: files.keys.sorted().map { path in
                .init(
                    path: path,
                    size: Int64(files[path]!.count),
                    sha256: ModelFixture.sha256(files[path]!)
                )
            },
            license: "Apache-2.0",
            attribution: "Test fixture."
        )
    }

    #if arch(arm64)
        /// Pinned files install through `AssetInventory`, from a stub server.
        @Test func installsPinnedFiles() async throws {
            var files = Self.pinnedFiles
            func manifest() -> CohereModelManifest { Self.pinnedManifest(files) }
            let complete = manifest()
            try complete.validate()
            try await withTemporaryModelRoot { root in
                let model = CohereSpeechModel(
                    variant: .transcribe2Nano,
                    assets: .builtIn,
                    manifest: complete,
                    store: StubModelServer(files: files).makeStore(root: root)
                )
                let transcriber = SpeechTranscriber(
                    model: model,
                    attributeOptions: [.audioTimeRange]
                )
                let request = try #require(
                    try await AssetInventory.assetInstallationRequest(supporting: [transcriber])
                )
                try await request.downloadAndInstall()
                #expect(await AssetInventory.status(forModules: [transcriber]) == .installed)
                #expect(await model.availability(for: Self.request) == .available)
                #expect(model.attribution == "Test fixture.")
            }
            files["tokenizers.json"] = nil
            #expect(throws: SpeechRecognitionError.self) { try manifest().validate() }
        }
    #endif

    #if arch(arm64)
        /// Verified files stay available while another request installs them.
        @Test func verifiedFilesStayAvailableWhileAnotherRequestInstallsThem() async throws {
            let files = Self.pinnedFiles
            let manifest = Self.pinnedManifest(files)
            try await withTemporaryModelRoot { root in
                try await whileInstallingVerifiedPart(manifest, files: files, root: root) {
                    store in
                    let model = CohereSpeechModel(
                        variant: .transcribe2Nano,
                        assets: .builtIn,
                        manifest: manifest,
                        store: store
                    )
                    #expect(await model.availability(for: Self.request) == .available)
                    #expect(await model.assetStatus(for: Self.request) == .installed)
                }
            }
        }
    #endif

    @Test func describesVariants() throws {
        #expect(CohereSpeechModel().variant == .transcribe2Nano)
        #expect(CohereSpeechModel.Variant(rawValue: "2.0-nano") == .transcribe2Nano)
        #expect(CohereSpeechModel.Variant(rawValue: "3.0") == nil)
        let model = CohereSpeechModel(variant: .transcribe2Nano)
        #expect(model.modelID == "cohere-transcribe-2.0-nano")
        #expect(
            model.attribution.contains("huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)")
        )
        let encoded = try JSONEncoder().encode([CohereSpeechModel.Variant.transcribe2])
        #expect(
            try JSONDecoder().decode([CohereSpeechModel.Variant].self, from: encoded)
                == [.transcribe2]
        )
    }

    /// The model supports file transcription with word times only.
    @Test func declaresFileModeCapabilities() throws {
        let capabilities = CohereSpeechModel().capabilities
        let transcription = try #require(capabilities.transcription)
        #expect(transcription.reportingOptions.isEmpty)
        #expect(transcription.attributeOptions == [.audioTimeRange])
        #expect(capabilities.dictation == nil)
        #expect(!capabilities.liveInput)
        #expect(capabilities.languageControl)
    }
}

struct CohereModelFilesTests {
    typealias T = CohereTestSupport

    /// A change to a valid file: the file's JSON object, and the path of a value in it.
    struct Change: Sendable, CustomTestStringConvertible {
        let file: String
        let path: [String]
        let value: any Sendable
        let problem: String
        var testDescription: String { "\(path.joined(separator: ".")) = \(value)" }

        init(_ path: String..., value: any Sendable, _ problem: String) {
            let isTokenizer = path[0] == "tokenizer"
            file =
                isTokenizer
                ? CoreMLCohereEngine.tokenizersName : CoreMLCohereEngine.configurationName
            self.path = isTokenizer ? ["alignment"] + path.dropFirst() : path
            self.value = value
            self.problem = problem
        }
    }

    static let changes: [Change] = [
        Change("context_length", value: 0, "size"),
        Change("decoder_layers", value: -1, "size"),
        Change("attention_heads", value: 0, "size"),
        Change("head_size", value: 0, "size"),
        Change("encoder_hidden_size", value: 0, "size"),
        Change("vocabulary_size", value: Int.max, "size"),
        Change("audio", "subsampling_factor", value: 0, "size"),
        Change("audio", "subsampling_factor", value: Int.max, "size"),
        Change("audio", "frames", value: Int.max, "size"),
        Change("alignment", "classes", value: Int.max, "size"),
        Change("audio", "subsampling_factor", value: 4, "audio"),
        Change("audio", "tokens", value: 437, "audio"),
        Change("audio", "frames", value: 3_500, "audio"),
        Change("audio", "mel_bins", value: 80, "audio"),
        Change("audio", "sample_rate", value: 8_000, "audio"),
        Change("end_token", value: T.endToken + 1, "vocabulary"),
        Change("prompt", "prefix", value: [Int.max], "vocabulary"),
        Change("prompt", "modes", value: ["clean": -1], "vocabulary"),
        Change("prompt", "languages", value: ["en": T.endToken + 1], "vocabulary"),
        Change("prompt", "automatic_language", value: -1, "vocabulary"),
        Change("audio", "windows", value: [501, 1501], "audio.windows"),
        Change("audio", "windows", value: [1501, 501, 3501], "audio.windows"),
        Change("audio", "windows", value: [0, 3501], "audio.windows"),
        Change("audio", "windows", value: [Int](), "audio.windows"),
        Change("contract_version", value: 1, "tensor contract 1"),
        Change("context_length", value: 3, "context"),
        Change("alignment", "blank", value: 1 << 20, "class"),
        Change("alignment", "blank", value: -1, "class"),
        Change("tokenizer", "pieces", value: T.tokenizers.alignment.pieces + ["\u{10000}"], "class"),
        Change("tokenizer", "unknown", value: -1, "class"),
        Change("tokenizer", "merges", value: [0, 1, 1 << 20], "class"),
        Change("alignment", "window_frames", value: -1, "alignment settings"),
        Change("alignment", "minimum_frames", value: Int.max, "alignment settings"),
    ]

    /// Loads the test configuration and tokenizers, with an optional mutation, from a directory.
    func load(
        _ change: Change? = nil,
        mutateConfiguration: ((inout [String: Any]) throws -> Void)? = nil
    ) throws {
        let directory = FileManager.default.temporaryDirectory.appending(
            path: "anyspeech-cohere-\(UUID())"
        )
        defer { try? FileManager.default.removeItem(at: directory) }
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let fixture = try #require(
            Bundle.module.url(
                forResource: "alignment",
                withExtension: "json",
                subdirectory: "Fixtures"
            )
        )
        func object(_ data: Data) throws -> [String: Any] {
            try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
        }
        func set(_ value: Any, at path: ArraySlice<String>, in object: inout [String: Any]) throws {
            let key = try #require(path.first)
            if path.count > 1 {
                var child = try #require(object[key] as? [String: Any])
                try set(value, at: path.dropFirst(), in: &child)
                object[key] = child
            } else {
                #expect(object[key] != nil)
                object[key] = value
            }
        }
        let files = [
            CoreMLCohereEngine.configurationName: try object(Data(T.configurationJSON().utf8)),
            CoreMLCohereEngine.tokenizersName: try #require(
                try object(Data(contentsOf: fixture))["tokenizers"] as? [String: Any]
            ),
        ]
        for (name, var contents) in files {
            if let change, change.file == name {
                try set(change.value, at: change.path[...], in: &contents)
            }
            if let mutateConfiguration, name == CoreMLCohereEngine.configurationName {
                try mutateConfiguration(&contents)
            }
            try JSONSerialization.data(withJSONObject: contents)
                .write(to: directory.appending(path: name))
        }
        _ = try CohereModelFiles(directory: directory)
    }

    @Test func loadsValidFiles() throws { try load() }

    @Test(arguments: changes)
    func rejectsMalformedFiles(change: Change) throws {
        let error = #expect(throws: SpeechRecognitionError.self) { try load(change) }
        #expect(error?.kind == .missingAssets)
        #expect(error?.message.contains(change.problem) == true)
        if change.path == ["audio", "windows"] {
            #expect(error?.message.contains("3501") == true)
        }
    }

    /// A contract 2 configuration without `audio.windows` names the missing key and expected size.
    @Test func rejectsMissingAudioWindows() throws {
        let error = #expect(throws: SpeechRecognitionError.self) {
            try load { configuration in
                var audio = try #require(configuration["audio"] as? [String: Any])
                #expect(audio.removeValue(forKey: "windows") != nil)
                configuration["audio"] = audio
            }
        }
        #expect(error?.kind == .missingAssets)
        #expect(error?.message.contains("audio.windows") == true)
        #expect(error?.message.contains("3501") == true)
    }

    /// A real contract 1 configuration (omitting `contract_version` and `audio.windows`, as
    /// `9ad3eba:Tools/CohereConversion/convert.py` writes it) reports the contract mismatch before
    /// decoding `audio.windows`.
    @Test func rejectsRealContract1Configuration() throws {
        let error = #expect(throws: SpeechRecognitionError.self) {
            try load { configuration in
                #expect(configuration.removeValue(forKey: "contract_version") != nil)
                var audio = try #require(configuration["audio"] as? [String: Any])
                #expect(audio.removeValue(forKey: "windows") != nil)
                configuration["audio"] = audio
            }
        }
        #expect(error?.kind == .missingAssets)
        #expect(error?.message.contains("tensor contract 1") == true)
        #expect(error?.message.contains("audio.windows") == false)
    }
}
