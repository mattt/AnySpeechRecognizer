import AnySpeechRecognizer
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

    @Test func rejectsWordTimesForOtherBackends() {
        #expect(throws: (any Error).self) {
            try ModelOptions.parse(["--backend", "cohere", "--word-times"])
        }
    }
}
