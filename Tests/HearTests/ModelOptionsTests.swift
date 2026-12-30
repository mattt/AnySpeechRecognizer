import AnySpeechRecognizer
import Foundation
import Testing

@testable import hear

struct ModelOptionsTests {
    func parse(_ arguments: [String]) throws -> (ModelOptions, ResultOptions) {
        (
            try ModelOptions.parse(arguments.filter { $0 != "--live" }),
            try ResultOptions.parse(arguments.filter { $0 == "--live" })
        )
    }

    /// Plain transcription asks an OpenAI-compatible server for text alone,
    /// which sends `json`.
    @Test func asksForNoWordTimesByDefault() throws {
        let (options, _) = try parse(["--backend", "openai", "--model", "whisper-1"])
        #expect(options.attributeOptions(for: options.model()).isEmpty)
    }

    @Test func asksForWordTimesWhenRequested() throws {
        let (options, _) = try parse(["--backend", "openai", "--model", "whisper-1", "--word-times"])
        #expect(options.attributeOptions(for: options.model()) == [.audioTimeRange])
    }

    /// `--live` with an OpenAI-compatible server reads blocks without volatile results.
    @Test func readsLiveInputWithFinalResults() throws {
        let (options, results) = try parse(["--backend", "openai", "--model", "m", "--live"])
        #expect(results.live)
        #expect(options.reportingOptions(results).isEmpty)
    }

    /// Other backends keep their options: word times when the model reports them,
    /// and volatile results with `--live`.
    @Test func keepsOtherBackendsOptions() throws {
        let (cohere, _) = try parse(["--backend", "cohere"])
        #expect(cohere.attributeOptions(for: cohere.model()) == [.audioTimeRange])
        let (qwen, _) = try parse(["--backend", "qwen"])
        #expect(qwen.attributeOptions(for: qwen.model()).isEmpty)
        let (parakeet, results) = try parse(["--backend", "parakeet", "--live"])
        #expect(parakeet.reportingOptions(results) == [.volatileResults])
    }

    /// `prepare` loads what `transcribe` needs, such as Cohere Transcribe's word aligner,
    /// which only a request for word times loads.
    @Test(arguments: [
        ["cohere"], ["qwen"], ["parakeet", "--live"], ["tinyasr", "--locale", "it", "--live"],
    ])
    func preparesTheRequestThatTranscribeAnalyzes(arguments: [String]) throws {
        let prepare = try Prepare.parse(["--backend"] + arguments)
        let model = prepare.model.model()
        let prepared = prepare.transcriber(for: model).configuration
        let analyzed = prepare.model.transcriber(for: model, results: prepare.results).configuration
        #expect(prepared == analyzed)
    }

    /// Speaker turns from an OpenAI-compatible server need `--word-times`,
    /// and fail before any audio is sent without it.
    /// Plain transcription and JSON output need no word times.
    @Test func requiresWordTimesForSpeakerTurns() throws {
        let openai = ["recording.wav", "--backend", "openai", "--model", "whisper-1"]
        #expect(throws: (any Error).self) { try Transcribe.parse(openai + ["--diarize"]) }
        let timed = try Transcribe.parse(openai + ["--diarize", "--word-times"])
        #expect(timed.model.attributeOptions(for: timed.model.model()) == [.audioTimeRange])
        let json = try Transcribe.parse(openai + ["--diarize", "--json"])
        #expect(json.model.attributeOptions(for: json.model.model()).isEmpty)
        let plain = try Transcribe.parse(openai)
        #expect(plain.model.attributeOptions(for: plain.model.model()).isEmpty)
        _ = try Transcribe.parse(["recording.wav", "--backend", "cohere", "--diarize"])
    }

    /// `--request-timeout` reaches the model of a hosted backend, and no other backend takes it.
    @Test func passesTheRequestTimeout() throws {
        let timeout = ["--request-timeout", "900"]
        let (openai, _) = try parse(["--backend", "openai", "--model", "m"] + timeout)
        let openaiModel = try #require(openai.model() as? OpenAISpeechModel)
        #expect(openaiModel.options.requestTimeout == .seconds(900))
        let (gemini, _) = try parse(["--backend", "gemini"] + timeout)
        let geminiModel = try #require(gemini.model() as? GeminiSpeechModel)
        #expect(geminiModel.options.requestTimeout == .seconds(900))
        #expect(throws: (any Error).self) { try parse(["--backend", "cohere"] + timeout) }
        #expect(throws: (any Error).self) {
            try parse(["--backend", "gemini", "--request-timeout", "0"])
        }
    }

    /// `--backend tinyasr` needs a language, which selects the pack, and has no versions.
    @Test func selectsATinyASRPack() throws {
        let (options, _) = try parse([
            "--backend", "tinyasr", "--locale", "uz-Cyrl", "--model-directory", "/tmp/uz",
        ])
        let model = try #require(options.model() as? TinyASRSpeechModel)
        #expect(model.language == Locale.Language(identifier: "uz-Cyrl"))
        #expect(model.pack == "uz")
        #expect(model.assets == .directory(URL(fileURLWithPath: "/tmp/uz")))
        #expect(options.attributeOptions(for: model) == [.audioTimeRange])
        for arguments in [[], ["--locale", ""], ["--locale", "en", "--version", "1"]] {
            #expect(throws: (any Error).self) {
                try ModelOptions.parse(["--backend", "tinyasr"] + arguments)
            }
        }
    }

    /// Apple's framework traps on a locale without a language,
    /// so every command rejects one for every backend before it creates a model.
    @Test(arguments: ["", " ", "\t\n", "_", "_US"])
    func rejectsALocaleWithoutALanguage(locale: String) throws {
        for backend in Backend.allCases {
            let options = ["--backend", backend.rawValue, "--locale", locale]
            let model = backend == .openai ? ["--model", "m"] : []
            #expect(throws: (any Error).self) { try Status.parse(options + model) }
            #expect(throws: (any Error).self) { try Prepare.parse(options + model) }
            #expect(throws: (any Error).self) { try Transcribe.parse(["a.wav"] + options + model) }
            #expect(throws: (any Error).self) { try Evaluate.parse(["a.wav"] + options + model) }
        }
        let error = #expect(throws: (any Error).self) {
            try Status.parse(["--backend", "apple", "--locale", locale])
        }
        #expect(error.map { Status.message(for: $0) }?.contains("--locale") == true)
    }

    @Test(arguments: ["en", "en-US", "en_US", "uz-Cyrl", "yue", "zh-Hant-TW"])
    func acceptsALocaleWithALanguage(locale: String) throws {
        _ = try Status.parse(["--backend", "apple", "--locale", locale])
    }

    /// `--backend gemini` has a default model, and otherwise takes the options of `openai`.
    @Test func selectsGemini() throws {
        let (options, results) = try parse(["--backend", "gemini", "--live"])
        let model = try #require(options.model() as? GeminiSpeechModel)
        #expect(model.model == "gemini-transcribe-1")
        #expect(model.baseURL.host() == "generativelanguage.googleapis.com")
        #expect(model.language == nil)
        #expect(options.attributeOptions(for: model).isEmpty)
        #expect(options.reportingOptions(results).isEmpty)

        let (custom, _) = try parse([
            "--backend", "gemini", "--model", "m", "--base-url", "http://127.0.0.1:8080",
            "--locale", "de-DE", "--word-times",
        ])
        let customModel = try #require(custom.model() as? GeminiSpeechModel)
        #expect(customModel.model == "m")
        #expect(customModel.baseURL.host() == "127.0.0.1")
        #expect(customModel.language == Locale.Language(identifier: "de-DE"))
        #expect(custom.attributeOptions(for: customModel) == [.audioTimeRange])

        for arguments in [["--model", ""], ["--version", "1"], ["--base-url", "/v1"]] {
            #expect(throws: (any Error).self) {
                try ModelOptions.parse(["--backend", "gemini"] + arguments)
            }
        }
        let gemini = ["recording.wav", "--backend", "gemini", "--diarize"]
        #expect(throws: (any Error).self) { try Transcribe.parse(gemini) }
        _ = try Transcribe.parse(gemini + ["--word-times"])
    }

    /// Qwen3-ASR gives no word times, so speaker turns fail before the analysis,
    /// with an error that names the JSON output.
    @Test func rejectsSpeakerTurnsFromAModelWithoutWordTimes() throws {
        let qwen = ["recording.wav", "--backend", "qwen"]
        let error = #expect(throws: (any Error).self) { try Transcribe.parse(qwen + ["--diarize"]) }
        let message = error.map { Transcribe.message(for: $0) } ?? ""
        #expect(message.contains("--backend qwen") && message.contains("--json"))
        _ = try Transcribe.parse(qwen + ["--diarize", "--json"])
        _ = try Transcribe.parse(qwen)
    }

    /// `--diarizer-compute-units` accepts Core ML's case names and passes the units to the model.
    @Test func mapsDiarizerComputeUnitsToCoreML() throws {
        let cases: [(String, MLComputeUnits)] = [
            ("cpuOnly", .cpuOnly), ("cpuAndNeuralEngine", .cpuAndNeuralEngine),
            ("cpuAndGPU", .cpuAndGPU), ("all", .all),
        ]
        for (argument, units) in cases {
            let options = try DiarizerOptions.parse(["--diarize", "--diarizer-compute-units", argument])
            let diarizer = try #require(options.diarizer(live: false))
            let model = try #require(diarizer.model as? SortformerDiarizationModel)
            #expect(model.computeUnits == units)
        }
        let defaults = try DiarizerOptions.parse(["--diarize"])
        let model = try #require(defaults.diarizer(live: false)?.model as? SortformerDiarizationModel)
        #expect(model.computeUnits == .cpuAndNeuralEngine)
        #expect(throws: (any Error).self) {
            try DiarizerOptions.parse(["--diarize", "--diarizer-compute-units", "gpu"])
        }
    }

    /// `--diarizer-compute-units` without `--diarize` fails, as the other diarizer options do,
    /// instead of being ignored.
    @Test func rejectsDiarizerComputeUnitsWithoutDiarization() {
        #expect(throws: (any Error).self) {
            try DiarizerOptions.parse(["--diarizer-compute-units", "cpuAndGPU"])
        }
    }

    /// `status` checks the request that `transcribe` analyzes,
    /// so it rejects an option that the model does not support instead of reporting it ready.
    @Test func statusRejectsAnUnsupportedRequest() async throws {
        let status = try Status.parse(["--backend", "openai", "--model", "whisper-1", "--fast"])
        let error = await #expect(throws: SpeechRecognitionError.self) {
            try await status.report()
        }
        #expect(error?.kind == .unsupportedConfiguration)

        let supported = try Status.parse(["--backend", "openai", "--model", "whisper-1"])
        #expect(try await supported.report() == ["available; assets installed"])
    }

    /// A base URL needs an http or https scheme, in any case, and a host.
    @Test func checksTheBaseURL() {
        func parse(_ url: String) throws -> ModelOptions {
            try ModelOptions.parse(["--backend", "openai", "--model", "m", "--base-url", url])
        }
        for url in ["https://example.test/v1", "HTTPS://example.test/v1", "Http://127.0.0.1:8080/v1"] {
            #expect(throws: Never.self, "\(url)") { try parse(url) }
        }
        for url in ["https:/v1", "https:///v1", "http:example.test", "ftp://example.test/v1", "/v1"] {
            #expect(throws: (any Error).self, "\(url)") { try parse(url) }
        }
    }

    @Test func rejectsWordTimesForOtherBackends() {
        #expect(throws: (any Error).self) {
            try ModelOptions.parse(["--backend", "cohere", "--word-times"])
        }
    }
}
