import Foundation
import Testing

@testable import AnySpeechRecognizer

/// The models that send audio to a server, for tests that they share.
enum HostedModel: CaseIterable {
    case openAI, gemini

    /// The header field that has the API key.
    var keyHeader: String { self == .openAI ? "authorization" : "x-goog-api-key" }

    /// The value of the header field for a key.
    func keyValue(_ key: String) -> String { self == .openAI ? "Bearer \(key)" : key }

    /// The JSON of a successful answer with a transcript.
    func answer(_ text: String) -> String {
        self == .openAI ? #"{"text": "\#(text)"}"# : GeminiFixtures.segment(text)
    }

    /// A client that sends requests to a server.
    func client(_ origin: String, key: String, session: URLSession) throws
        -> any HostedTranscriptionClient
    {
        let url = try #require(URL(string: origin))
        return switch self {
        case .openAI:
            OpenAISpeechModel(baseURL: url, apiKey: key, model: "whisper-1", session: session).client
        case .gemini:
            GeminiSpeechModel(baseURL: url, apiKey: key, model: "m", session: session).client
        }
    }
}

extension HostedTranscriptionClient {
    /// Sends one second of audio.
    func transcribeOneSecond() async throws -> HostedTranscription {
        try await transcribe(
            [Float](repeating: 0.25, count: 16_000),
            contextualStrings: [],
            timesWords: false
        )
    }
}

/// Tests that the session's URL cache gets no API key, audio, or transcript.
@Suite(.timeLimit(.minutes(1)))
struct HostedCacheTests {
    static let key = "cache-test-key"
    static let transcript = "A transcript that no cache keeps."
    /// What a request and its answer contain: the key, the WAV file,
    /// also the start of one in base64, and the transcript.
    static let secrets = [key, "WAVEfmt ", "UklGR", transcript]

    /// The answers that URLSession stores by default: a transcript, an error,
    /// and a permanent redirect, which it stores with the request that it answers.
    @Test(arguments: HostedModel.allCases, ["transcript", "error", "redirect"])
    func storesNothingInTheURLCache(model: HostedModel, answer: String) async throws {
        let server = try await LoopbackServer { request in
            if request.path == "/marker" { return .json("{}") }
            if request.path == "/moved" || answer == "transcript" {
                return .json(model.answer(Self.transcript))
            }
            if answer == "redirect" { return .redirect(to: "/moved", status: 308) }
            var response = LoopbackServer.Response.json(#"{"error": "\#(Self.transcript)"}"#)
            response.status = 404
            return response
        }
        let probe = try URLCacheProbe()
        let client = try model.client(server.origin, key: Self.key, session: probe.session)
        _ = try? await client.transcribeOneSecond()
        #expect(server.requests.count == (answer == "redirect" ? 2 : 1))
        #expect(server.requests.first?.headers[model.keyHeader] == model.keyValue(Self.key))
        let stored = try await probe.stored(Self.secrets, flushingWith: server)
        #expect(stored == [])
    }
}
