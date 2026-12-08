import AVFoundation
import CoreML
import CoreMedia
import Foundation
import Speech

/// A Cohere Transcribe 2 model run by the package's own runtime on Core ML,
/// for file transcription with word times.
///
/// Cohere Transcribe recognizes the 14 languages in ``supportedLanguageCodes``.
/// It identifies the language automatically unless ``language`` sets one.
/// The model card advises against automatic identification for clips shorter than 4 seconds,
/// so set the language of short recordings.
///
/// The model transcribes audio in segments of up to 35 seconds, cut at quiet points,
/// and publishes one final result for each segment, with the segment's source range.
/// A segment without speech gives no result.
/// Results arrive when a segment is complete: at a cut, at a gap in the input, or at
/// finalization. The attribute option `audioTimeRange` adds the time of each word, or in
/// Chinese and Japanese, of each token. Punctuation that stands alone, and all words of a
/// segment whose speech is too fast to align, have no time.
/// The model does not support volatile or fast results, confidence, alternatives,
/// or dictation; requests for them fail before the analyzer reads audio.
///
/// The package does not pin a published conversion yet, so built-in assets cannot be installed.
/// Convert a model with `Tools/CohereConversion` and pass the output directory
/// as ``Assets/directory(_:)``.
///
/// - Note: This API is exclusive to AnySpeechRecognizer
///   and using it means your code is no longer drop-in compatible
///   with the Speech framework.
public struct CohereSpeechModel: SpeechRecognitionModel {
    /// A Cohere Transcribe model.
    public struct Variant: RawRepresentable, CaseIterable, Sendable, Hashable, Codable {
        /// Cohere Transcribe 2 Nano, with about 0.45 billion parameters. The default.
        public static let transcribe2Nano = Self(
            rawValue: "2.0-nano",
            title: "Cohere Transcribe 2 Nano",
            repository: "CohereLabs/cohere-transcribe-2.0-nano"
        )
        /// Cohere Transcribe 2, with about 2 billion parameters,
        /// which needs much more memory than Nano.
        public static let transcribe2 = Self(
            rawValue: "2.0",
            title: "Cohere Transcribe 2",
            repository: "CohereLabs/cohere-transcribe-2.0"
        )

        /// Every variant that the package supports.
        public static let allCases: [Self] = [.transcribe2Nano, .transcribe2]

        /// The variant's name, such as `2.0-nano`, which is also its coded form.
        public let rawValue: String
        let title: String
        /// The Hugging Face repository of the original model.
        let repository: String

        /// Returns the variant with a name, or `nil` if no variant has that name.
        public init?(rawValue: String) {
            guard let variant = Self.allCases.first(where: { $0.rawValue == rawValue }) else {
                return nil
            }
            self = variant
        }

        private init(rawValue: String, title: String, repository: String) {
            self.rawValue = rawValue
            self.title = title
            self.repository = repository
        }

        var identifier: String { "cohere-transcribe-\(rawValue)" }

        public static func == (lhs: Self, rhs: Self) -> Bool { lhs.rawValue == rhs.rawValue }

        public func hash(into hasher: inout Hasher) { hasher.combine(rawValue) }
    }

    /// The source of model files.
    public enum Assets: Sendable, Hashable {
        /// The variant's pinned files from its published conversion, installed with
        /// ``AssetInventory`` into the Hugging Face cache and loaded from there.
        /// A variant that the package does not pin, which is every variant in this version,
        /// reports missing assets, and its installation fails.
        case builtIn
        /// A directory that `Tools/CohereConversion/convert.py` wrote, used as is,
        /// without download or digest verification.
        case directory(URL)
    }

    /// Whether the transcript keeps fillers and repetitions.
    public enum TranscriptMode: String, Sendable, Codable, CaseIterable {
        /// The transcript keeps fillers and repetitions.
        case verbatim
        /// The transcript leaves out fillers and repetitions.
        case clean
    }

    /// Core ML compute units.
    ///
    /// Version 0.3.0 replaces this type with Core ML's `MLComputeUnits`, which has the same cases,
    /// so do not depend on the string raw values or the `Codable` conformance.
    public enum ComputeUnits: String, Sendable, Codable {
        case cpuOnly, cpuAndNeuralEngine, cpuAndGPU, all

        var coreML: MLComputeUnits {
            switch self {
            case .cpuOnly: .cpuOnly
            case .cpuAndNeuralEngine: .cpuAndNeuralEngine
            case .cpuAndGPU: .cpuAndGPU
            case .all: .all
            }
        }
    }

    /// The codes of the languages that the model recognizes.
    public static let supportedLanguageCodes: Set<String> = [
        "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh",
    ]

    /// The selected model.
    public let variant: Variant
    /// The source of model files.
    public let assets: Assets
    /// The language of the audio, or `nil` to identify the language of each segment automatically.
    public let language: Locale.Language?
    /// Whether the transcript keeps fillers and repetitions.
    public let transcriptMode: TranscriptMode
    /// The compute units for the audio encoder.
    public let encoderComputeUnits: ComputeUnits
    /// The compute units for the text decoder.
    public let decoderComputeUnits: ComputeUnits
    /// The pinned files of the variant's published conversion, or `nil` when none is pinned.
    let manifest: CohereModelManifest?
    /// The store that installs and checks built-in assets.
    let store: ModelAssetStore

    public var modelID: String { manifest?.identifier ?? variant.identifier }

    /// The license and attribution text that applications show for the selected variant:
    /// the pinned manifest's text for built-in assets, and otherwise a text that
    /// applies to every conversion that `Tools/CohereConversion` makes.
    public var attribution: String {
        if case .builtIn = assets, let manifest { return manifest.attribution }
        return "\(variant.title) by Cohere and Cohere Labs "
            + "(https://huggingface.co/\(variant.repository)), licensed under the Apache License, "
            + "Version 2.0 (https://www.apache.org/licenses/LICENSE-2.0). Converted to Core ML for "
            + "AnySpeechRecognizer: the model is split into an audio encoder, a text decoder with "
            + "a KV cache, and a word aligner, and encoder and decoder weights are stored in float16 "
            + "or int8."
    }

    public let capabilities = SpeechRecognitionCapabilities(
        transcription: .init(reportingOptions: [], attributeOptions: [.audioTimeRange]),
        liveInput: false,
        languageControl: true
    )

    /// Creates a configuration without loading, inference, or downloads.
    /// - Parameters:
    ///   - variant: The model. The default is Nano.
    ///   - assets: The source of model files.
    ///   - language: The language of the audio, such as `Locale.Language(identifier: "de")`,
    ///     or `nil` to identify it automatically. Only the language code is used.
    ///   - transcriptMode: Whether the transcript keeps fillers and repetitions.
    ///   - encoderComputeUnits: The compute units for the audio encoder.
    ///   - decoderComputeUnits: The compute units for the text decoder.
    public init(
        variant: Variant = .transcribe2Nano,
        assets: Assets = .builtIn,
        language: Locale.Language? = nil,
        transcriptMode: TranscriptMode = .verbatim,
        encoderComputeUnits: ComputeUnits = .cpuAndGPU,
        decoderComputeUnits: ComputeUnits = .cpuOnly
    ) {
        self.init(
            variant: variant,
            assets: assets,
            language: language,
            transcriptMode: transcriptMode,
            encoderComputeUnits: encoderComputeUnits,
            decoderComputeUnits: decoderComputeUnits,
            manifest: CohereModelManifest.builtIn[variant],
            store: .shared
        )
    }

    /// Creates a configuration with a specific manifest and store, for tests.
    init(
        variant: Variant,
        assets: Assets,
        language: Locale.Language? = nil,
        transcriptMode: TranscriptMode = .verbatim,
        encoderComputeUnits: ComputeUnits = .cpuAndGPU,
        decoderComputeUnits: ComputeUnits = .cpuOnly,
        manifest: CohereModelManifest?,
        store: ModelAssetStore
    ) {
        self.variant = variant
        if case .directory(let url) = assets {
            self.assets = .directory(url.standardizedFileURL)
        } else {
            self.assets = assets
        }
        self.language = language
        self.transcriptMode = transcriptMode
        self.encoderComputeUnits = encoderComputeUnits
        self.decoderComputeUnits = decoderComputeUnits
        self.manifest = manifest
        self.store = store
    }

    /// The directory of model files: the verified snapshot of built-in assets,
    /// or `nil` for built-in assets of a variant that the package does not pin.
    var directory: URL? {
        switch assets {
        case .builtIn: manifest.map { store.directory(for: $0) }
        case .directory(let url): url
        }
    }

    /// The selected language's code, such as `de`, or `nil` for automatic identification.
    var languageCode: String? { language?.languageCode?.identifier }

    public func makeExecutor() -> any SpeechRecognitionExecutor { CohereExecutor(model: self) }

    /// Reports the language, and the installed or staged files without reading their contents.
    /// Every request needs the same files.
    public func availability(for request: SpeechRecognitionRequest) async
        -> SpeechRecognitionAvailability
    {
        await availability()
    }

    /// Reports the language, and the installed or staged files without reading their contents.
    public func availability() async -> SpeechRecognitionAvailability {
        #if !arch(arm64)
            return .unsupportedHardware
        #else
            if let languageCode, !Self.supportedLanguageCodes.contains(languageCode) {
                return .unsupportedLanguage
            }
            switch assets {
            case .builtIn:
                guard let manifest else { return .missingAssets }
                if store.isInstalling(manifest) { return .preparing }
                return store.status(of: manifest) == .installed ? .ready : .missingAssets
            case .directory(let url):
                return CohereModelManifest.components.allSatisfy {
                    FileManager.default.fileExists(atPath: url.appending(path: $0).path)
                } ? .ready : .missingAssets
            }
        #endif
    }

    /// Reports how complete the installation of the variant's files is.
    public func assetStatus(for request: SpeechRecognitionRequest) async -> AssetInventory.Status {
        switch await availability(for: request) {
        case .ready: .installed
        case .preparing: .downloading
        case .missingAssets: .supported
        case .unsupportedHardware, .unsupportedLanguage: .unsupported
        }
    }

    /// Creates a request that installs the pinned files, which every request uses,
    /// or returns `nil` when they are installed or staged.
    /// Throws for a staged directory without the files, and for built-in assets of a variant
    /// that the package does not pin.
    public func assetInstallationRequest(supporting requests: [SpeechRecognitionRequest])
        async throws -> AssetInstallationRequest?
    {
        try await assetInstallationRequest()
    }

    /// Creates a request that installs the pinned files, or returns `nil` when they are
    /// installed or staged.
    /// Throws for a staged directory without the files, and for built-in assets of a variant
    /// that the package does not pin.
    public func assetInstallationRequest() async throws -> AssetInstallationRequest? {
        switch await availability() {
        case .ready: return nil
        case .unsupportedHardware:
            throw SpeechRecognitionError.unavailableProvider(
                "The Cohere Transcribe runtime requires Apple silicon."
            )
        case .unsupportedLanguage:
            throw SpeechRecognitionError.unsupportedLanguage(
                "Cohere Transcribe does not support the language \(languageCode ?? "")."
            )
        default: break
        }
        guard case .builtIn = assets, let manifest else {
            let location = directory.map { " in \($0.path)" } ?? ""
            throw SpeechRecognitionError.missingAssets(
                "No published conversion of \(variant.title) is pinned. Convert the model with "
                    + "Tools/CohereConversion and stage its files\(location)."
            )
        }
        let store = store
        // The request owns its progress object, which follows the shared install.
        let progress = store.summedProgress(for: manifest, parts: [.base])
        return AssetInstallationRequest(progress: progress.progress) {
            try await store.install(manifest, parts: [.base])
            withExtendedLifetime(progress) {}
        }
    }

    /// Reports the repository and revision of built-in assets or the staged directory,
    /// the compute units, and the language and transcript settings.
    public func diagnostics() async -> SpeechRecognitionDiagnostics {
        let builtIn = assets == .builtIn
        return .init(
            provider: "AnySpeechRecognizer Cohere Transcribe",
            modelID: modelID,
            runtimeVersion: "Core ML",
            modelRepository: builtIn ? manifest?.repository : directory?.path,
            modelRevision: builtIn ? manifest?.revision : nil,
            computeConfiguration:
                "encoder \(encoderComputeUnits.rawValue); decoder \(decoderComputeUnits.rawValue); "
                + "greedy decoding; segments of up to "
                + "\(CohereSegmenter.maximumSamples / CohereSegmenter.sampleRate) s; "
                + "\(transcriptMode.rawValue) transcript; "
                + (languageCode.map { "language set to \($0)" } ?? "automatic language"),
            requestedLocale: language?.minimalIdentifier,
            effectiveLocale: languageCode,
            capabilities: capabilities
        )
    }
}

/// Runs one Cohere Transcribe recognizer for one module: buffers input, transcribes segments,
/// and publishes one final result per segment that has text.
actor CohereExecutor: SpeechRecognitionExecutor {
    let model: CohereSpeechModel
    private var recognizer: CohereRecognizer?
    private var results: SpeechRecognitionResultSink?
    /// Samples of the current segment that no result covers yet.
    private var buffered: [Float] = []
    /// The source time of `buffered[0]`.
    private var origin = CMTime.zero
    /// The next expected buffer start.
    private var expected: CMTime?
    /// The last character of the latest published text, for spacing between results.
    private var lastCharacter: Character?
    /// The emission of the latest result; see `ParakeetExecutor.emission`.
    private var emission: Task<Void, any Error>?
    private var cancelled = false

    init(model: CohereSpeechModel) { self.model = model }

    /// The end of the latest appended buffer, for tests.
    var inputEnd: CMTime? { expected }

    func prepare(
        request: SpeechRecognitionRequest,
        format: AVAudioFormat,
        context: AnalysisContext
    ) async throws {
        guard case .transcription(let options) = request else {
            throw SpeechRecognitionError.unsupportedConfiguration(
                "Cohere Transcribe does not support DictationTranscriber."
            )
        }
        try request.validate(for: model.capabilities)
        guard format.sampleRate == 16_000, format.channelCount == 1,
            format.commonFormat == .pcmFormatFloat32, !format.isInterleaved
        else {
            throw SpeechRecognitionError.unsupportedConfiguration(
                "Cohere Transcribe requires 16 kHz mono Float32 input."
            )
        }
        guard let directory = model.directory else {
            throw SpeechRecognitionError.missingAssets(
                "No published conversion of \(model.variant.title) is pinned; stage a directory."
            )
        }
        let model = model
        let timesWords = options.attributeOptions.contains(.audioTimeRange)
        let loaded = try await Task.detached {
            let files = try CohereModelFiles(directory: directory)
            let engine = try CoreMLCohereEngine(
                directory: directory,
                configuration: files.configuration,
                encoderComputeUnits: model.encoderComputeUnits.coreML,
                decoderComputeUnits: model.decoderComputeUnits.coreML,
                loadsAligner: timesWords
            )
            return try UncheckedRecognizer(
                value: CohereRecognizer(
                    engine: engine,
                    tokenizers: files.tokenizers,
                    mode: model.transcriptMode,
                    language: model.languageCode,
                    timesWords: timesWords
                )
            )
        }.value
        try Task.checkCancellation()
        guard !cancelled else { throw CancellationError() }
        use(loaded.value)
    }

    /// Serves a loaded recognizer. Tests call this method directly with a fake engine.
    func use(_ recognizer: sending CohereRecognizer) {
        self.recognizer = recognizer
    }

    func analyze(_ input: SpeechAnalysisInput, results: SpeechRecognitionResultSink) async throws {
        self.results = results
        for try await buffer in input {
            guard !cancelled else { throw CancellationError() }
            try await append(buffer)
        }
    }

    private func append(_ buffer: TimedAudioBuffer) async throws {
        guard let samples = buffer.buffer.floatChannelData?[0] else {
            throw SpeechRecognitionError.invalidAudio("Cohere Transcribe requires Float32 samples.")
        }
        // A gap in the input ends the current segment.
        if let expected, buffer.startTime > expected + Self.time(1) {
            try await transcribe(before: origin + Self.time(buffered.count))
        }
        if buffered.isEmpty { origin = buffer.startTime }
        buffered += UnsafeBufferPointer(start: samples, count: Int(buffer.buffer.frameLength))
        expected = buffer.endTime
        // A cut waits for audio after it, so that the next segment is not too short.
        while buffered.count > CohereSegmenter.maximumSamples + CohereSegmenter.minimumSamples {
            try await transcribeSegment(
                length: buffered.withUnsafeBufferPointer { CohereSegmenter.boundary(in: $0) }
            )
        }
    }

    func finalize(through time: CMTime) async throws {
        guard !cancelled else { return }
        // Finalization is inclusive, so finalize through the sample after `time`.
        try await transcribe(before: time + Self.time(1))
    }

    /// Transcribes buffered samples before a time.
    ///
    /// Publishing suspends the executor, and another call can transcribe samples meanwhile,
    /// so each segment is found anew.
    private func transcribe(before time: CMTime) async throws {
        while !buffered.isEmpty, time > origin {
            let offset = CMTimeConvertScale(
                time - origin,
                timescale: 16_000,
                method: .roundTowardPositiveInfinity
            )
            let count = min(Int(offset.value), buffered.count)
            guard count > CohereSegmenter.maximumSamples else {
                try await transcribeSegment(length: count)
                return
            }
            try await transcribeSegment(
                length: buffered[..<count].withUnsafeBufferPointer {
                    CohereSegmenter.boundary(in: $0)
                }
            )
        }
    }

    /// Transcribes and removes the first `length` buffered samples, and publishes their text.
    private func transcribeSegment(length: Int) async throws {
        guard !cancelled else { throw CancellationError() }
        let transcript = try transcribe(Array(buffered[..<length]))
        let range = CMTimeRange(start: origin, duration: Self.time(length))
        // Update the buffer before publishing suspends the executor, so that a finalization
        // that runs meanwhile does not transcribe the same samples again.
        buffered.removeFirst(length)
        origin = range.end
        try await publish(transcript, range: range)
    }

    private static func time(_ samples: Int) -> CMTime {
        CMTime(value: CMTimeValue(samples), timescale: 16_000)
    }

    /// Transcribes one segment, and splits it in two near the middle when decoding reaches the
    /// end of the decoder's context, which only unusually dense speech does.
    private func transcribe(_ samples: [Float]) throws -> CohereRecognizer.Transcript {
        guard let recognizer else { throw CancellationError() }
        let transcript = try recognizer.transcribe(samples)
        guard transcript.reachedContextLimit, samples.count >= CohereSegmenter.splitSamples else {
            return transcript
        }
        let middle = samples.withUnsafeBufferPointer { CohereSegmenter.middle(of: $0) }
        return try transcribe(Array(samples[..<middle])).joined(
            with: transcribe(Array(samples[middle...])),
            at: middle
        )
    }

    private func publish(_ transcript: CohereRecognizer.Transcript, range: CMTimeRange) async throws {
        guard let results, let first = transcript.text.first else { return }
        let separated =
            lastCharacter.map { QwenExecutor.needsSpace(between: $0, and: first) } ?? false
        lastCharacter = transcript.text.last
        var text = AttributedString(separated ? " " : "")
        var end = transcript.text.startIndex
        for word in transcript.words {
            text += AttributedString(transcript.text[end ..< word.range.lowerBound])
            var run = AttributedString(transcript.text[word.range])
            run[AttributeScopes.SpeechAttributes.TimeRangeAttribute.self] = CMTimeRange(
                start: range.start + Self.time(word.samples.lowerBound),
                end: range.start + Self.time(word.samples.upperBound)
            )
            text += run
            end = word.range.upperBound
        }
        text += AttributedString(transcript.text[end...])
        let result = SpeechRecognitionResult(
            text: text,
            range: range,
            resultsFinalizationTime: range.end
        )
        let previous = emission
        let task = Task {
            _ = await previous?.result
            try await results.emit(result)
        }
        emission = task
        try await withTaskCancellationHandler {
            try await task.value
        } onCancel: {
            task.cancel()
        }
    }

    func cancel() async {
        cancelled = true
        recognizer = nil
        results = nil
        buffered = []
    }
}

extension CohereRecognizer.Transcript {
    /// Joins the transcript of audio that starts at sample `offset` of the same segment.
    func joined(with other: Self, at offset: Int) -> Self {
        let separator: String =
            if let last = text.last, let next = other.text.first,
                QwenExecutor.needsSpace(between: last, and: next)
            { " " } else { "" }
        // The character offsets of the joined text are found again, because joining text can
        // change where its characters end.
        let prefix = (text + separator).utf8.count
        let joined = text + separator + other.text
        func index(_ position: Int) -> String.Index {
            joined.utf8.index(joined.startIndex, offsetBy: position)
        }
        func word(_ word: CohereRecognizer.Word, in text: String, at start: Int, samples: Int)
            -> CohereRecognizer.Word
        {
            let lower = text.utf8.distance(from: text.startIndex, to: word.range.lowerBound)
            let upper = text.utf8.distance(from: text.startIndex, to: word.range.upperBound)
            return .init(
                range: index(start + lower) ..< index(start + upper),
                samples: word.samples.lowerBound + samples ..< word.samples.upperBound + samples
            )
        }
        return .init(
            text: joined,
            words: words.map { word($0, in: text, at: 0, samples: 0) }
                + other.words.map { word($0, in: other.text, at: prefix, samples: offset) },
            reachedContextLimit: other.reachedContextLimit
        )
    }
}

/// Moves a newly loaded recognizer to its owning executor.
/// The recognizer is created on a background task and used only by that executor afterward.
private struct UncheckedRecognizer: @unchecked Sendable {
    let value: CohereRecognizer
}
