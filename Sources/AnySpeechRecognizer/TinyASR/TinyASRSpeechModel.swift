import AVFoundation
import CoreML
import CoreMedia
import Foundation
import Speech

/// A TinyASR language pack run by the package's own runtime on Core ML,
/// for file and live input, volatile results, and word times.
///
/// TinyASR has small models for many languages, in packs of one to seven languages.
/// The caller names the language, which selects the pack; the model does not identify it.
/// ``supportedLanguages`` lists the languages and the variants that have their own output, such as
/// Uzbek in Latin and in Cyrillic script, and regional varieties of Arabic.
///
/// The model transcribes audio sentence by sentence and publishes one final result for each piece.
/// A piece ends at a pause where the model finds that the speaker has finished, after 3 seconds of
/// silence, or 20 seconds after its first speech. The input and finalization can also end a piece.
/// Audio without speech gives no result.
/// The attribute option `audioTimeRange` adds the time of each word, or in Chinese and Korean, of each
/// character, and in Khmer, of each syllable.
/// With the reporting option `volatileResults`, the model also publishes the words so far of the piece
/// that has not ended, and replaces them about every third of a second. The final results are the same
/// with and without this option.
/// The model does not support fast results, confidence, alternatives, or dictation;
/// requests for them fail before the model processes audio.
/// It ignores contextual strings.
///
/// ``AssetInventory-enum`` installs the pinned files of the language's pack.
/// To use a pack that you converted with `Tools/TinyASRConversion`,
/// pass the output directory as ``Assets/directory(_:)``.
///
/// - Note: This API is exclusive to AnySpeechRecognizer
///   and using it means your code is no longer drop-in compatible
///   with the Speech framework.
public struct TinyASRSpeechModel: SpeechRecognitionModel {
    /// The source of model files.
    ///
    /// More sources can be added, so a `switch` over them needs an `@unknown default`.
    @nonexhaustive
    public enum Assets: Sendable, Hashable {
        /// The pinned files of the language's pack from its published conversion, installed with
        /// ``AssetInventory-enum`` into the Hugging Face cache and loaded from there.
        case builtIn
        /// A directory that `Tools/TinyASRConversion/convert.py` wrote for one pack, or a copy of the
        /// pack's folder from the published conversion, used as is, without download or digest
        /// verification. The pack must have the language.
        case directory(URL)
    }

    /// The languages that the packs recognize.
    ///
    /// A language with several scripts is listed once for each script.
    /// Arabic is listed without a region and with one region for each variety that the model has;
    /// `ar-SY` stands for Levantine Arabic and `ar-SA` for Gulf Arabic.
    public static let supportedLanguages: [Locale.Language] = TinyASRLanguage.identifiers.map {
        Locale.Language(identifier: $0)
    }

    /// The language of the audio.
    public let language: Locale.Language
    /// The source of model files.
    public let assets: Assets
    /// The compute units for the audio encoder. The other parts of the model run on the CPU.
    ///
    /// The conversions were verified on the GPU and on the CPU. The CPU is slower, and its output differs
    /// more from the reference. The Cantonese pack, `yue`, did not pass the verification on the CPU:
    /// the encoder's output for one of 8 clips had an error of up to 8.9%, over the limit of 5%.
    /// In the shortest window that holds each clip, which is the window that the model uses,
    /// the tokens of all 8 clips were the same. In the longest window, one other clip had different tokens.
    public let encoderComputeUnits: MLComputeUnits
    /// The pack and the code of the language, or `nil` if no pack has it.
    let packLanguage: TinyASRLanguage?
    /// The pinned files of the pack's published conversion, or `nil` when none is pinned.
    let manifest: TinyASRModelManifest?
    /// The store that installs and checks built-in assets.
    let store: ModelAssetStore

    /// The name of the pack for the language, such as `en-es-it-pt`, or `nil` if no pack has the
    /// language.
    public var pack: String? { packLanguage?.pack }

    public var modelID: String { pack.map { "tinyasr-\($0)" } ?? "tinyasr" }

    /// The license and attribution text that applications show.
    ///
    /// An application that contains or distributes the files of a pack must also include
    /// the pack's `LICENSE` and `NOTICE` files, which are among the installed and staged files.
    /// They have the Apache License, the MIT License of Silero VAD, and the changes to the files.
    public var attribution: String {
        "TinyASR by its authors (https://huggingface.co/TelegramMessenger/TinyASR), licensed under the "
            + "Apache License, Version 2.0 (https://www.apache.org/licenses/LICENSE-2.0). Converted to "
            + "Core ML for AnySpeechRecognizer: the audio encoder is a Core ML model with the pack's INT4 "
            + "weights, and the other weights are in a separate file. Includes the weights of Silero VAD "
            + "by Silero Team (https://github.com/snakers4/silero-vad), licensed under the MIT License."
    }

    public let capabilities = SpeechRecognitionCapabilities(
        transcription: .init(
            reportingOptions: [.volatileResults],
            attributeOptions: [.audioTimeRange]
        ),
        liveInput: true,
        languageControl: true
    )

    /// Creates a configuration without loading, inference, or downloads.
    /// - Parameters:
    ///   - language: The language of the audio, such as `Locale.Language(identifier: "uz-Cyrl")`.
    ///     The script selects a variant that is written in it, and the region selects a variety of
    ///     Arabic. A language that no pack has makes the model unavailable.
    ///   - assets: The source of model files.
    ///   - encoderComputeUnits: The compute units for the audio encoder. When Core ML cannot use the
    ///     GPU, as in an iOS app in the background, the model uses the CPU and later tries the GPU again.
    ///     The model is unavailable with `cpuAndNeuralEngine`, which gives wrong transcripts with some
    ///     packs.
    public init(
        language: Locale.Language,
        assets: Assets = .builtIn,
        encoderComputeUnits: MLComputeUnits = .cpuAndGPU
    ) {
        self.init(
            language: language,
            assets: assets,
            encoderComputeUnits: encoderComputeUnits,
            manifest: TinyASRLanguage(language).flatMap { TinyASRModelManifest.builtIn[$0.pack] },
            store: .shared
        )
    }

    /// Creates a configuration with a specific manifest and store, for tests.
    init(
        language: Locale.Language,
        assets: Assets,
        encoderComputeUnits: MLComputeUnits = .cpuAndGPU,
        manifest: TinyASRModelManifest?,
        store: ModelAssetStore
    ) {
        self.language = language
        packLanguage = TinyASRLanguage(language)
        if case .directory(let url) = assets {
            self.assets = .directory(url.standardizedFileURL)
        } else {
            self.assets = assets
        }
        self.encoderComputeUnits = encoderComputeUnits
        self.manifest = manifest
        self.store = store
    }

    /// The directory of the pack's files, or `nil` for built-in assets that the package does not pin.
    var directory: URL? {
        switch assets {
        case .builtIn: manifest.map { store.directory(for: $0).appending(path: $0.pack) }
        case .directory(let url): url
        }
    }

    var unsupportedLanguage: SpeechRecognitionError {
        .unsupportedLanguage("TinyASR does not support the language \(language.minimalIdentifier).")
    }

    public func makeExecutor() -> any SpeechRecognitionExecutor { TinyASRExecutor(model: self) }

    /// Reports the language, the compute units, and the installed or staged files without reading their
    /// contents. Every request needs the same files.
    ///
    /// The reason for the compute units `cpuAndNeuralEngine` is
    /// ``SpeechRecognitionAvailability/UnavailableReason/unsupportedHardware``.
    public func availability(for request: SpeechRecognitionRequest) async
        -> SpeechRecognitionAvailability
    {
        guard packLanguage == nil || supportsComputeUnits else {
            return .unavailable(.unsupportedHardware)
        }
        return fileAvailability()
    }

    /// Whether the encoder's output is correct on the compute units.
    ///
    /// Core ML loads the encoder for the CPU and the Neural Engine without an error, but the output of a
    /// Zapformer pack is wrong, and a Zipformer pack runs on the CPU after a load of minutes.
    var supportsComputeUnits: Bool { encoderComputeUnits != .cpuAndNeuralEngine }

    private func fileAvailability() -> SpeechRecognitionAvailability {
        #if !arch(arm64)
            return .unavailable(.unsupportedHardware)
        #else
            guard packLanguage != nil else { return .unavailable(.unsupportedLanguage) }
            switch assets {
            case .builtIn:
                guard let manifest else { return .unavailable(.assetsNotInstalled) }
                // Read whether the files are installing before the marker, so that an
                // installation that finishes between the reads reports verified files.
                let installing = store.isInstalling(manifest)
                if store.status(of: manifest) == .installed { return .available }
                return installing
                    ? .unavailable(.assetsInstalling) : .unavailable(.assetsNotInstalled)
            case .directory(let url):
                return TinyASRModelManifest.components.allSatisfy {
                    FileManager.default.fileExists(atPath: url.appending(path: $0).path)
                } ? .available : .unavailable(.assetsNotInstalled)
            }
        #endif
    }

    /// Creates a request that installs the pinned files of the language's pack, which every request
    /// uses, or returns `nil` when they are installed or staged.
    /// Throws for a language that no pack has, for a staged directory without the files, and for
    /// built-in assets of a pack that the package does not pin.
    public func assetInstallationRequest(supporting requests: [SpeechRecognitionRequest])
        async throws -> AssetInstallationRequest?
    {
        switch fileAvailability() {
        case .available: return nil
        case .unavailable(.unsupportedHardware):
            throw SpeechRecognitionError.unavailableProvider(
                "The TinyASR runtime requires Apple silicon."
            )
        case .unavailable(.unsupportedLanguage): throw unsupportedLanguage
        default: break
        }
        if case .directory(let url) = assets {
            throw SpeechRecognitionError.missingAssets(
                "\(url.path) does not have the files of a TinyASR pack. Use the built-in assets, "
                    + "or convert the pack \(pack ?? "") with Tools/TinyASRConversion."
            )
        }
        guard let manifest else {
            throw SpeechRecognitionError.missingAssets(
                "No published conversion of the TinyASR pack \(pack ?? "") is pinned. Convert the pack "
                    + "with Tools/TinyASRConversion and use its directory."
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
    /// the compute units, and the pack's language.
    public func diagnostics() async -> SpeechRecognitionDiagnostics {
        let builtIn = assets == .builtIn
        let settings = [
            "encoder \(encoderComputeUnits.name)",
            "beam search of width \(TinyASRRecognizer.defaultBeamWidth)",
            packLanguage.map { "pack \($0.pack)" } ?? "unsupported language",
        ]
        return .init(
            provider: "AnySpeechRecognizer TinyASR",
            modelID: modelID,
            runtimeVersion: "Core ML",
            modelRepository: builtIn ? manifest?.repository : directory?.path,
            modelRevision: builtIn ? manifest?.revision : nil,
            computeConfiguration: settings.joined(separator: "; "),
            requestedLocale: language.minimalIdentifier,
            effectiveLocale: packLanguage?.identifier,
            capabilities: capabilities
        )
    }
}

/// Runs the recognizers of one module: feeds them input, and publishes one final result for each
/// piece of audio that has words, and volatile results before it if the module requests them.
actor TinyASRExecutor: SpeechRecognitionExecutor {
    /// Audio without a gap, and its recognizer.
    ///
    /// Only the last run receives input. A gap in the input ends a run, and so does finalization.
    private struct Run {
        let recognizer: TinyASRRecognizer
        /// The source time of the first sample.
        let origin: CMTime
        /// Whether the run follows the one before without a gap, so that a sentence can continue.
        let continues: Bool
    }

    /// A result, if any, and the volatile range from then on.
    private struct Publication {
        var result: SpeechRecognitionResult?
        var volatileRange: CMTimeRange?
    }

    let model: TinyASRSpeechModel
    private var networks: TinyASRRecognizer.Networks?
    private var timesWords = false
    private var reportsVolatileResults = false
    private var runs: [Run] = []
    private var results: SpeechRecognitionResultSink?
    /// The end of the latest appended buffer.
    private(set) var inputEnd: CMTime?
    /// Whether the audio before the first run ended a sentence.
    private var endedSentence = true
    /// The last character of the latest final text, for spacing between results.
    private var lastCharacter: Character?
    /// What the sink has not accepted yet, in order. A final result stays here until the sink accepts it.
    private var pending: [Publication] = []
    /// The number of publications that have left ``pending``.
    private var published = 0
    /// The attempt to publish the first element of ``pending``.
    private var delivery: Task<Void, any Error>?
    /// Whether the range of the last publication, pending or not, is a volatile one.
    private var showsVolatileRange = false
    private var cancelled = false

    init(model: TinyASRSpeechModel) { self.model = model }

    func prepare(_ preparation: SpeechRecognitionPreparation) async throws {
        let request = preparation.request
        let format = preparation.audioFormat
        guard case .transcription(let options) = request else {
            throw SpeechRecognitionError.unsupportedConfiguration(
                "TinyASR does not support DictationTranscriber."
            )
        }
        try request.validate(for: model.capabilities)
        guard format.sampleRate == 16_000, format.channelCount == 1,
            format.commonFormat == .pcmFormatFloat32, !format.isInterleaved
        else {
            throw SpeechRecognitionError.unsupportedConfiguration(
                "TinyASR requires 16 kHz mono Float32 input."
            )
        }
        guard let language = model.packLanguage else { throw model.unsupportedLanguage }
        guard model.supportsComputeUnits else {
            throw SpeechRecognitionError.unsupportedConfiguration(
                "TinyASR's encoder does not support the compute units cpuAndNeuralEngine; "
                    + "use cpuAndGPU, all, or cpuOnly."
            )
        }
        guard let directory = model.directory else {
            throw SpeechRecognitionError.missingAssets(
                "No published conversion of the TinyASR pack \(language.pack) is pinned; "
                    + "stage a directory."
            )
        }
        let computeUnits = model.encoderComputeUnits
        let loaded = try await Task.detached {
            let files = try TinyASRModelFiles(directory: directory)
            let configuration = files.configuration
            guard
                let index = configuration.languages.firstIndex(where: {
                    $0.code.caseInsensitiveCompare(language.code) == .orderedSame
                })
            else {
                throw SpeechRecognitionError.unsupportedLanguage(
                    "The TinyASR pack \(configuration.pack) in \(directory.path) does not have the "
                        + "language \(language.identifier)."
                )
            }
            let encoder = try reportingBackendFailures {
                try CoreMLTinyASREncoder(
                    directory: directory,
                    configuration: configuration,
                    weights: files.weights,
                    language: index,
                    computeUnits: computeUnits
                )
            }
            if request.includesVolatileResults {
                try reportingBackendFailures { try encoder.loadWindows() }
            }
            return try UncheckedNetworks(
                value: .init(
                    encoder: encoder,
                    weights: files.weights,
                    configuration: configuration,
                    language: index
                )
            )
        }.value
        try Task.checkCancellation()
        guard !cancelled else { throw CancellationError() }
        use(
            loaded.value,
            timesWords: options.attributeOptions.contains(.audioTimeRange),
            reportsVolatileResults: request.includesVolatileResults
        )
    }

    /// Serves loaded networks. Tests call this method directly with a fake encoder.
    func use(
        _ networks: sending TinyASRRecognizer.Networks,
        timesWords: Bool = true,
        reportsVolatileResults: Bool = false
    ) {
        self.networks = networks
        self.timesWords = timesWords
        self.reportsVolatileResults = reportsVolatileResults
    }

    func analyze(_ input: SpeechAnalysisInput, results: SpeechRecognitionResultSink) async throws {
        self.results = results
        for try await buffer in input {
            guard !cancelled else { throw CancellationError() }
            try append(buffer)
            try await transcribe()
        }
    }

    private func append(_ buffer: TimedAudioBuffer) throws {
        guard let networks else { throw CancellationError() }
        guard let channel = buffer.buffer.floatChannelData?[0] else {
            throw SpeechRecognitionError.invalidAudio("TinyASR requires Float32 samples.")
        }
        let startsAfterGap = inputEnd.map { buffer.startTime > $0 + SegmentedAudio.time(1) } ?? true
        if startsAfterGap { runs.last?.recognizer.finish() }
        if runs.last?.recognizer.isFinished ?? true {
            runs.append(
                Run(
                    recognizer: TinyASRRecognizer(
                        networks: networks,
                        endedSentence: startsAfterGap || endedSentence
                    ),
                    origin: buffer.startTime,
                    continues: !startsAfterGap
                )
            )
        }
        runs[runs.count - 1].recognizer.append(
            UnsafeBufferPointer(start: channel, count: Int(buffer.buffer.frameLength))
        )
        inputEnd = buffer.endTime
    }

    func finalize(through time: CMTime) async throws {
        guard !cancelled else { return }
        if let networks, let run = runs.last, !run.recognizer.isFinished {
            // Finalization is inclusive, so finalize through the sample after `time`.
            let offset = CMTimeConvertScale(
                time + SegmentedAudio.time(1) - run.origin,
                timescale: CMTimeScale(TinyASRRecognizer.sampleRate),
                method: .roundTowardPositiveInfinity
            )
            let count = min(Int(offset.value), run.recognizer.sampleCount)
            if count > 0, let rest = run.recognizer.finish(at: count), !rest.isEmpty {
                let next = TinyASRRecognizer(networks: networks)
                next.append(rest)
                runs.append(
                    Run(
                        recognizer: next,
                        origin: run.origin + SegmentedAudio.time(count),
                        continues: true
                    )
                )
            }
        }
        try await transcribe()
    }

    /// Publishes the pieces that are complete, and then the words so far of the piece that is not.
    /// Returns when the sink has accepted them and everything before them.
    ///
    /// Decoding is synchronous, and a recognizer changes its state only when a piece succeeds.
    /// So after a failed or cancelled decoding, a later call decodes the same audio again,
    /// and a result that the sink did not accept is still pending for a later call.
    /// Publishing suspends the executor, and another call can decode the next piece meanwhile,
    /// so each iteration reads the first run anew.
    private func transcribe() async throws {
        while let run = runs.first {
            guard !cancelled else { throw CancellationError() }
            if let segment = try reportingBackendFailures({ try run.recognizer.next() }) {
                publish(segment, of: run, isFinal: true)
                try await deliver()
            } else if run.recognizer.isFinished {
                runs.removeFirst()
                if let next = runs.first, next.continues {
                    next.recognizer.endedSentence = run.recognizer.endedSentence
                }
                endedSentence = run.recognizer.endedSentence
                clearVolatileRange()
            } else {
                if reportsVolatileResults,
                    let segment = try reportingBackendFailures({ try run.recognizer.openSegment() })
                {
                    publish(segment, of: run, isFinal: false)
                }
                // The words of the last volatile result can be gone without a final result.
                if !run.recognizer.hasOpenWords { clearVolatileRange() }
                break
            }
        }
        try await deliver()
    }

    private func clearVolatileRange() {
        guard showsVolatileRange else { return }
        showsVolatileRange = false
        pending.append(Publication())
    }

    /// Waits until the sink has accepted everything that is pending now.
    ///
    /// One attempt runs at a time. Its caller cancels it, and other callers wait for its end and then
    /// make their own attempt at what is left.
    private func deliver() async throws {
        let target = published + pending.count
        while published < target {
            guard !cancelled else { throw CancellationError() }
            if let delivery {
                try await CancellableWait.value(of: Task { _ = await delivery.result })
                continue
            }
            try Task.checkCancellation()
            let task = Task { try await publishFirst() }
            delivery = task
            try await withTaskCancellationHandler {
                try await task.value
            } onCancel: {
                task.cancel()
            }
        }
    }

    private func publishFirst() async throws {
        defer { delivery = nil }
        try Task.checkCancellation()
        guard let results, let publication = pending.first else { throw CancellationError() }
        if let result = publication.result {
            do {
                try await results.emit(result)
            } catch {
                // Newer words replace a volatile result, so only a final one is worth another attempt.
                if !cancelled, !result.isFinal { removeFirst() }
                throw error
            }
        }
        guard !cancelled else { throw CancellationError() }
        removeFirst()
        if reportsVolatileResults { results.setVolatileRange(publication.volatileRange) }
    }

    private func removeFirst() {
        pending.removeFirst()
        published += 1
    }

    private func publish(_ segment: TinyASRRecognizer.Segment, of run: Run, isFinal: Bool) {
        guard let first = segment.words.first?.text.first else { return }
        var text = ""
        if let lastCharacter, segment.words[0].joinsPrevious == false,
            TextSpacing.needsSpace(between: lastCharacter, and: first)
        {
            text = " "
        }
        var ranges: [Range<Int>] = []
        for (index, word) in segment.words.enumerated() {
            if index > 0, !word.joinsPrevious { text += " " }
            let start = text.utf8.count
            text += word.text
            ranges.append(start ..< text.utf8.count)
        }
        let joined = text
        func time(_ sample: Int) -> CMTime { run.origin + SegmentedAudio.time(sample) }
        func index(_ offset: Int) -> String.Index {
            joined.utf8.index(joined.startIndex, offsetBy: offset)
        }
        let words =
            timesWords
            ? zip(ranges, segment.words).map { range, word in
                (
                    range: index(range.lowerBound) ..< index(range.upperBound),
                    time: CMTimeRange(
                        start: time(word.samples.lowerBound),
                        end: time(word.samples.upperBound)
                    )
                )
            } : []
        let range = CMTimeRange(
            start: time(segment.samples.lowerBound),
            end: time(segment.samples.upperBound)
        )
        if isFinal { lastCharacter = joined.last }
        let result = SpeechRecognitionResult(
            text: TimedText.attributed(joined, words: words),
            range: range,
            // The runs before this one have ended, so the audio before the boundary is final.
            resultsFinalizationTime: isFinal ? range.end : time(run.recognizer.boundary)
        )
        showsVolatileRange = !isFinal
        pending.append(Publication(result: result, volatileRange: isFinal ? nil : range))
    }

    func cancel() async {
        cancelled = true
        delivery?.cancel()
        networks = nil
        results = nil
        runs = []
        pending = []
    }
}

/// Moves newly loaded networks to their owning executor.
/// The networks are created on a background task and used only by that executor afterward.
private struct UncheckedNetworks: @unchecked Sendable {
    let value: TinyASRRecognizer.Networks
}
