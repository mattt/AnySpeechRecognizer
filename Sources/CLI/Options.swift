import AnySpeechRecognizer
import ArgumentParser
import Foundation

enum Backend: String, CaseIterable, ExpressibleByArgument {
    case apple, parakeet, qwen, cohere, openai
}

/// Options that select a speech recognition model.
struct ModelOptions: ParsableArguments {
    /// The names that `--version` accepts for each backend, such as `v3, ultra, unified`.
    static let parakeetVariants = ParakeetSpeechModel.Variant.allCases.map(\.rawValue)
        .joined(separator: ", ")
    static let qwenSizes = QwenSpeechModel.Variant.allCases.map(\.rawValue)
        .joined(separator: ", ")
    static let cohereVariants = CohereSpeechModel.Variant.allCases.map(\.rawValue)
        .joined(separator: ", ")

    @Option(help: "The speech recognition backend.")
    var backend: Backend

    @Option(
        help: ArgumentHelp(
            "Apple recognition locale (default: en-US), or a language that Qwen3-ASR, "
                + "Cohere Transcribe, or an OpenAI-compatible server must use (default: automatic).",
            valueName: "identifier"
        )
    )
    var locale: String?

    @Option(
        help: ArgumentHelp(
            "Parakeet variant (\(Self.parakeetVariants); default: v3), "
                + "Qwen3-ASR size (\(Self.qwenSizes); default: 1.7b), "
                + "or Cohere Transcribe variant (\(Self.cohereVariants); default: 2.0-nano).",
            valueName: "version"
        )
    )
    var version: String?

    @Option(
        help: ArgumentHelp(
            "A staged Parakeet, Qwen3-ASR, or Cohere Transcribe directory, used without download.",
            valueName: "path"
        )
    )
    var modelDirectory: String?

    @Option(
        help: ArgumentHelp(
            "The base URL of an OpenAI-compatible API "
                + "(default: \(OpenAISpeechModel.defaultBaseURL.absoluteString)).",
            valueName: "url"
        )
    )
    var baseURL: String?

    @Option(
        name: .customLong("model"),
        help: ArgumentHelp(
            "The model that an OpenAI-compatible server runs, such as gpt-4o-transcribe "
                + "(required for openai). The API key is read from OPENAI_API_KEY.",
            valueName: "id"
        )
    )
    var modelName: String?

    @Flag(
        help: """
            Ask an OpenAI-compatible server for word times (verbose_json), \
            which not every model supports.
            """
    )
    var wordTimes = false

    func validate() throws {
        if backend != .openai, baseURL != nil || modelName != nil || wordTimes {
            throw ValidationError(
                "--base-url, --model, and --word-times apply only to --backend openai."
            )
        }
        switch backend {
        case .apple:
            if modelDirectory != nil || version != nil {
                throw ValidationError("Model directories and versions do not apply to Apple.")
            }
        case .parakeet:
            if locale != nil {
                throw ValidationError(
                    "Parakeet selects language automatically and does not accept --locale."
                )
            }
            if let version, ParakeetSpeechModel.Variant(rawValue: version) == nil {
                throw ValidationError("Parakeet variants are \(Self.parakeetVariants).")
            }
        case .qwen:
            if let version, QwenSpeechModel.Variant(rawValue: version) == nil {
                throw ValidationError("Qwen3-ASR sizes are \(Self.qwenSizes).")
            }
        case .cohere:
            if let version, CohereSpeechModel.Variant(rawValue: version) == nil {
                throw ValidationError("Cohere Transcribe variants are \(Self.cohereVariants).")
            }
        case .openai:
            if modelDirectory != nil || version != nil {
                throw ValidationError(
                    "Model directories and versions do not apply to openai; use --model."
                )
            }
            if modelName?.isEmpty ?? true {
                throw ValidationError("--backend openai requires --model.")
            }
            if let baseURL, !Self.isServerURL(baseURL) {
                throw ValidationError("--base-url must be an http or https URL with a host.")
            }
        }
    }

    /// Whether text is an http or https URL, with the scheme in any case, and has a host.
    static func isServerURL(_ text: String) -> Bool {
        guard let url = URL(string: text), let scheme = url.scheme?.lowercased(),
            ["http", "https"].contains(scheme)
        else { return false }
        return !(url.host(percentEncoded: false) ?? "").isEmpty
    }

    /// Checks that speaker turns can be printed: they need word times,
    /// which an OpenAI-compatible server sends only with `--word-times`.
    /// Without word times, every word would print as one turn of an unknown speaker.
    func validateSpeakerTurns(diarize: Bool) throws {
        guard backend == .openai, diarize, !wordTimes else { return }
        throw ValidationError(
            "Speaker turns with --backend openai require --word-times, "
                + "and a server model that returns word times, such as whisper-1. "
                + "--json writes speaker segments without word times."
        )
    }

    /// The transcriber's reporting options.
    /// An OpenAI-compatible server gives only final results, one per segment,
    /// so `--live` reads blocks from it without asking for volatile results.
    func reportingOptions(_ results: ResultOptions) -> Set<SpeechTranscriber.ReportingOption> {
        var options = results.reportingOptions
        if backend == .openai { options.remove(.volatileResults) }
        return options
    }

    /// The transcriber's attribute options: word times from a local model that reports them,
    /// and from an OpenAI-compatible server only with `--word-times`.
    func attributeOptions(for model: any SpeechRecognitionModel)
        -> Set<SpeechTranscriber.ResultAttributeOption>
    {
        if backend == .openai { return wordTimes ? [.audioTimeRange] : [] }
        let timing = model.capabilities.transcription?.attributeOptions.contains(.audioTimeRange)
        return timing == true ? [.audioTimeRange] : []
    }

    /// The transcriber that `transcribe` and `evaluate` analyze with,
    /// and whose request `status` checks.
    func transcriber(for model: any SpeechRecognitionModel, results: ResultOptions)
        -> SpeechTranscriber
    {
        SpeechTranscriber(
            model: model,
            reportingOptions: reportingOptions(results),
            attributeOptions: attributeOptions(for: model)
        )
    }

    func model() -> any SpeechRecognitionModel {
        switch backend {
        case .apple:
            SystemSpeechModel(locale: Locale(identifier: locale ?? "en-US"))
        case .parakeet:
            ParakeetSpeechModel(
                variant: version.flatMap(ParakeetSpeechModel.Variant.init(rawValue:)) ?? .v3,
                assets: modelDirectory.map { .directory(URL(fileURLWithPath: $0)) } ?? .builtIn
            )
        case .qwen:
            QwenSpeechModel(
                variant: version.flatMap(QwenSpeechModel.Variant.init(rawValue:)) ?? .large,
                assets: modelDirectory.map { .directory(URL(fileURLWithPath: $0)) } ?? .builtIn,
                language: locale.map { Locale.Language(identifier: $0) }
            )
        case .cohere:
            CohereSpeechModel(
                variant: version.flatMap(CohereSpeechModel.Variant.init(rawValue:))
                    ?? .transcribe2Nano,
                assets: modelDirectory.map { .directory(URL(fileURLWithPath: $0)) } ?? .builtIn,
                language: locale.map { Locale.Language(identifier: $0) }
            )
        case .openai:
            OpenAISpeechModel(
                baseURL: baseURL.flatMap(URL.init(string:)) ?? OpenAISpeechModel.defaultBaseURL,
                apiKey: ProcessInfo.processInfo.environment["OPENAI_API_KEY"],
                model: modelName ?? "",
                language: locale.map { Locale.Language(identifier: $0) }
            )
        }
    }
}

/// Options that select the transcriber's reporting options.
struct ResultOptions: ParsableArguments {
    @Flag(
        help: """
            Request volatile results, as for live audio; transcribe and evaluate read the file \
            in 100 ms blocks. With --backend openai, results stay final, one per segment.
            """
    )
    var live = false

    @Flag(help: "Request fast results, which trade accuracy for latency.")
    var fast = false

    var reportingOptions: Set<SpeechTranscriber.ReportingOption> {
        var options: Set<SpeechTranscriber.ReportingOption> = live ? [.volatileResults] : []
        if fast { options.insert(.fastResults) }
        return options
    }
}

/// Options that add and configure a Sortformer speaker diarizer.
struct DiarizerOptions: ParsableArguments {
    @Flag(help: "Add a Sortformer speaker diarizer.")
    var diarize = false

    @Option(
        help: ArgumentHelp(
            "Sortformer model version (default: v2). v2.1 is under the NVIDIA Open Model License.",
            valueName: "version"
        )
    )
    var diarizerVersion: SortformerDiarizationModel.Version?

    @Option(
        help: ArgumentHelp(
            "A staged compiled Sortformer model (.mlmodelc) of the selected version.",
            valueName: "path"
        )
    )
    var diarizerModel: String?

    @Option(
        help: ArgumentHelp(
            "Core ML compute units for the diarizer (default: cpuAndNeuralEngine).",
            valueName: "units"
        )
    )
    var diarizerComputeUnits: ComputeUnitsArgument?

    @Option(
        help: ArgumentHelp(
            "Diarizer post-processing (default: callHome); none uses 0.5 thresholds.",
            valueName: "preset"
        )
    )
    var diarizerPostProcessing: PostProcessingPreset?

    func validate() throws {
        guard
            diarize
                || (diarizerModel == nil && diarizerVersion == nil
                    && diarizerComputeUnits == nil && diarizerPostProcessing == nil)
        else {
            throw ValidationError(
                "--diarizer-model, --diarizer-version, --diarizer-compute-units, "
                    + "and --diarizer-post-processing require --diarize."
            )
        }
    }

    /// A speaker diarizer with a built-in Sortformer model or a staged compiled model,
    /// or `nil` without `--diarize`.
    func diarizer(live: Bool) -> SpeakerDiarizer? {
        guard diarize else { return nil }
        let model = SortformerDiarizationModel(
            version: diarizerVersion ?? .v2,
            assets: diarizerModel.map { .compiledModel(URL(fileURLWithPath: $0)) } ?? .builtIn,
            computeUnits: (diarizerComputeUnits ?? .cpuAndNeuralEngine).computeUnits,
            postProcessing: (diarizerPostProcessing ?? .callHome).postProcessing
        )
        return SpeakerDiarizer(model: model, reportingOptions: live ? [.volatileResults] : [])
    }
}

enum PostProcessingPreset: String, CaseIterable, ExpressibleByArgument {
    case callHome, dihard3, none

    var postProcessing: SortformerDiarizationModel.PostProcessing {
        switch self {
        case .callHome: .callHome
        case .dihard3: .dihard3
        case .none: .none
        }
    }
}

extension SortformerDiarizationModel.Version: ExpressibleByArgument {}

/// A compute-units argument, named as `MLComputeUnits` names its cases.
enum ComputeUnitsArgument: String, CaseIterable, ExpressibleByArgument {
    case cpuOnly, cpuAndNeuralEngine, cpuAndGPU, all

    var computeUnits: MLComputeUnits {
        switch self {
        case .cpuOnly: .cpuOnly
        case .cpuAndNeuralEngine: .cpuAndNeuralEngine
        case .cpuAndGPU: .cpuAndGPU
        case .all: .all
        }
    }
}
