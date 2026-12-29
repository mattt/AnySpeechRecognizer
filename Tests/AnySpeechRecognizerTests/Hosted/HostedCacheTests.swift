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
    /// The session's delegate can replace a redirected request with a new one,
    /// which has the key but not the header fields of the first request.
    @Test(
        arguments: HostedModel.allCases,
        [
            ([200], false), ([404], false), ([308, 200], false),
            ([308, 200], true), ([308, 308, 200], true), ([302, 301, 200], true),
        ]
    )
    func storesNothingInTheURLCache(model: HostedModel, answers: (statuses: [Int], areReplaced: Bool))
        async throws
    {
        let statuses = answers.statuses
        let server = try await LoopbackServer { request in
            if request.path == "/marker" { return .json("{}") }
            // The path of a redirected request is its number.
            let number = Int(request.path.dropFirst()) ?? 0
            let status = statuses[number]
            if status / 100 == 3 { return .redirect(to: "/\(number + 1)", status: status) }
            var response = LoopbackServer.Response.json(
                status == 200 ? model.answer(Self.transcript) : #"{"error": "\#(Self.transcript)"}"#
            )
            response.status = status
            return response
        }
        let delegate = RedirectDelegate { request in
            guard answers.areReplaced, let url = request.url else { return request }
            var request = URLRequest(url: url)
            request.httpMethod = "POST"
            request.setValue(model.keyValue(Self.key), forHTTPHeaderField: model.keyHeader)
            request.httpBody = Data("WAVEfmt ".utf8)
            return request
        }
        let probe = try URLCacheProbe(delegate: delegate)
        let client = try model.client(server.origin, key: Self.key, session: probe.session)
        _ = try? await client.transcribeOneSecond()
        #expect(server.requests.count == statuses.count)
        #expect(server.requests.first?.headers[model.keyHeader] == model.keyValue(Self.key))
        let stored = try await probe.stored(Self.secrets, flushingWith: server)
        #expect(stored == [])
    }

    /// A redirect can change the request to a `GET` of a URL that has an old entry.
    /// URLSession validates that entry and, by default, writes it again with the new key,
    /// although the request has the header that stops the storage.
    @Test(arguments: HostedModel.allCases)
    func keepsTheKeyFromAnOldEntryThatIsStillValid(model: HostedModel) async throws {
        let server = try await LoopbackServer { request in
            if request.path == "/marker" { return .json("{}") }
            if request.path != "/final" { return .redirect(to: "/final", status: 303) }
            var response = LoopbackServer.Response.json(model.answer("Old."))
            if request.headers["if-none-match"] != nil { response = .init(status: 304) }
            response.headers["ETag"] = "\"1\""
            response.headers["Cache-Control"] = "no-cache"
            return response
        }
        let probe = try URLCacheProbe()
        var old = URLRequest(url: try #require(URL(string: server.origin + "/final")))
        old.setValue(model.keyValue("old-key"), forHTTPHeaderField: model.keyHeader)
        _ = try await probe.session.data(for: old)
        try #require(try await probe.stored(["old-key"], flushingWith: server) == ["old-key"])

        let client = try model.client(server.origin, key: Self.key, session: probe.session)
        #expect(try await client.transcribeOneSecond().text == "Old.")
        let validation = server.requests.last { $0.path == "/final" }
        #expect(validation?.headers["if-none-match"] == "\"1\"")
        #expect(validation?.headers[model.keyHeader] == model.keyValue(Self.key))
        let stored = try await probe.stored(Self.secrets, flushingWith: server)
        #expect(stored == [])
    }

    /// A protocol class of the session can allow storage, whatever the request's header says.
    @Test(arguments: HostedModel.allCases)
    func storesNothingThatAProtocolClassAllows(model: HostedModel) async throws {
        let server = try await LoopbackServer { _ in .json("{}") }
        let probe = try URLCacheProbe(protocolClasses: [StoringProtocol.self])
        let client = try model.client(server.origin, key: Self.key, session: probe.session)
        #expect(try await client.transcribeOneSecond().text == Self.transcript)
        #expect(server.requests.isEmpty)
        let stored = try await probe.stored(Self.secrets, flushingWith: server)
        #expect(stored == [])
    }
}

/// Answers each request except the probe's with a transcript that the cache can store.
private final class StoringProtocol: URLProtocol, @unchecked Sendable {
    override class func canInit(with request: URLRequest) -> Bool {
        request.url?.path() != "/marker"
    }

    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        let model = HostedModel.allCases.first {
            request.value(forHTTPHeaderField: $0.keyHeader) != nil
        }
        guard let model, let url = request.url,
            let response = HTTPURLResponse(
                url: url,
                statusCode: 200,
                httpVersion: "HTTP/1.1",
                headerFields: ["Content-Type": "application/json", "Cache-Control": "max-age=3600"]
            )
        else { return }
        client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .allowed)
        client?.urlProtocol(
            self,
            didLoad: Data(model.answer(HostedCacheTests.transcript).utf8)
        )
        client?.urlProtocolDidFinishLoading(self)
    }

    override func stopLoading() {}
}
