import Foundation
import Testing

@testable import AnySpeechRecognizer

/// Tests that the session's URL cache gets no API key, audio, or transcript.
@Suite(.timeLimit(.minutes(1)))
struct OpenAICacheTests {
    static let key = "sk-cache-test-key"
    static let transcript = "A transcript that no cache keeps."
    /// What a request and its answer contain: the key, the WAV file, and the transcript.
    static let secrets = [key, "WAVEfmt ", transcript]

    /// The answers that URLSession stores by default: a transcript, an error,
    /// and a permanent redirect, which it stores with the request that it answers.
    @Test(arguments: ["transcript", "error", "redirect"])
    func storesNothingInTheURLCache(answer: String) async throws {
        let server = try await LoopbackServer { request in
            if request.path == "/marker" { return .json("{}") }
            if request.path == "/moved" || answer == "transcript" {
                return .json(#"{"text": "\#(Self.transcript)"}"#)
            }
            if answer == "redirect" { return .redirect(to: "/moved", status: 308) }
            var response = LoopbackServer.Response.json(#"{"error": "\#(Self.transcript)"}"#)
            response.status = 404
            return response
        }
        let probe = try URLCacheProbe()
        let model = OpenAISpeechModel(
            baseURL: try #require(URL(string: server.origin + "/v1")),
            apiKey: Self.key,
            model: "whisper-1",
            session: probe.session
        )
        _ = try? await model.client.transcribe(
            [Float](repeating: 0.25, count: 16_000),
            contextualStrings: [],
            timesWords: false
        )
        #expect(server.requests.count == (answer == "redirect" ? 2 : 1))
        #expect(server.requests.first?.headers["authorization"] == "Bearer \(Self.key)")
        let stored = try await probe.stored(Self.secrets, flushingWith: server)
        #expect(stored == [])
    }
}
