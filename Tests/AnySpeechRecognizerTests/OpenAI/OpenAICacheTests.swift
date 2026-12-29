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

    /// Sends one second of audio with a model that uses the session of a probe.
    private func transcribe(_ server: LoopbackServer, _ probe: URLCacheProbe) async throws {
        let model = OpenAISpeechModel(
            baseURL: try #require(URL(string: server.origin + "/v1")),
            apiKey: Self.key,
            model: "whisper-1",
            session: probe.session
        )
        _ = try await model.client.transcribe(
            [Float](repeating: 0.25, count: 16_000),
            prompt: nil,
            timesWords: false
        )
    }

    /// The answers that URLSession stores by default: a transcript, an error,
    /// and a permanent redirect, which it stores with the request that it answers.
    /// The session's delegate can replace a redirected request with a new one,
    /// which has the key but not the header fields of the first request.
    @Test(arguments: [
        ([200], false), ([404], false), ([308, 200], false),
        ([308, 200], true), ([308, 308, 200], true), ([302, 301, 200], true),
    ])
    func storesNothingInTheURLCache(statuses: [Int], replacesRequests: Bool) async throws {
        let server = try await LoopbackServer { request in
            if request.path == "/marker" { return .json("{}") }
            // The path of a redirected request is its number.
            let number = Int(request.path.dropFirst()) ?? 0
            let status = statuses[number]
            if status / 100 == 3 { return .redirect(to: "/\(number + 1)", status: status) }
            let field = status == 200 ? "text" : "error"
            var response = LoopbackServer.Response.json(#"{"\#(field)": "\#(Self.transcript)"}"#)
            response.status = status
            return response
        }
        let delegate = RedirectDelegate { request in
            guard replacesRequests, let url = request.url else { return request }
            var request = URLRequest(url: url)
            request.httpMethod = "POST"
            request.setValue("Bearer \(Self.key)", forHTTPHeaderField: "Authorization")
            request.httpBody = Data("WAVEfmt ".utf8)
            return request
        }
        let probe = try URLCacheProbe(delegate: delegate)
        try? await transcribe(server, probe)
        #expect(server.requests.count == statuses.count)
        #expect(server.requests.first?.headers["authorization"] == "Bearer \(Self.key)")
        let stored = try await probe.stored(Self.secrets, flushingWith: server)
        #expect(stored == [])
    }

    /// A redirect can change the request to a `GET` of a URL that has an old entry.
    /// URLSession validates that entry and, by default, writes it again with the new key,
    /// although the request has the header that stops the storage.
    @Test func keepsTheKeyFromAnOldEntryThatIsStillValid() async throws {
        let server = try await LoopbackServer { request in
            if request.path == "/marker" { return .json("{}") }
            if request.path != "/final" { return .redirect(to: "/final", status: 303) }
            var response = LoopbackServer.Response.json(#"{"text": "Old."}"#)
            if request.headers["if-none-match"] != nil { response = .init(status: 304) }
            response.headers["ETag"] = "\"1\""
            response.headers["Cache-Control"] = "no-cache"
            return response
        }
        // URLSession takes the key out of a redirected request, and a delegate can put it back.
        let delegate = RedirectDelegate { request in
            var request = request
            request.setValue("Bearer \(Self.key)", forHTTPHeaderField: "Authorization")
            return request
        }
        let probe = try URLCacheProbe(delegate: delegate)
        var old = URLRequest(url: try #require(URL(string: server.origin + "/final")))
        old.setValue("Bearer old-key", forHTTPHeaderField: "Authorization")
        _ = try await probe.session.data(for: old)
        try #require(try await probe.stored(["old-key"], flushingWith: server) == ["old-key"])

        try await transcribe(server, probe)
        let validation = server.requests.last { $0.path == "/final" }
        #expect(validation?.headers["if-none-match"] == "\"1\"")
        #expect(validation?.headers["authorization"] == "Bearer \(Self.key)")
        let stored = try await probe.stored(Self.secrets, flushingWith: server)
        #expect(stored == [])
    }

    /// A protocol class of the session can allow storage, whatever the request's header says.
    @Test func storesNothingThatAProtocolClassAllows() async throws {
        let server = try await LoopbackServer { _ in .json("{}") }
        let probe = try URLCacheProbe(protocolClasses: [StoringProtocol.self])
        try await transcribe(server, probe)
        #expect(server.requests.isEmpty)
        let stored = try await probe.stored(Self.secrets, flushingWith: server)
        #expect(stored == [])
    }

    /// The session's delegate still decides about a redirect,
    /// also when its class does not declare the protocol of the method.
    @Test(
        arguments: [
            RedirectDelegate { _ in nil }, UndeclaredRedirectDelegate(),
            ForwardingDelegate(target: RedirectDelegate { _ in nil }),
        ] as [any URLSessionDelegate]
    )
    func followsNoRedirectThatTheDelegateRefuses(delegate: any URLSessionDelegate) async throws {
        let server = try await LoopbackServer { request in
            request.path == "/moved" ? .json(#"{"text": "Hello."}"#) : .redirect(to: "/moved")
        }
        let probe = try URLCacheProbe(delegate: delegate)
        let error = await #expect(throws: OpenAISpeechModelError.self) {
            try await transcribe(server, probe)
        }
        #expect(error?.statusCode == 307)
        #expect(server.requests.count == 1)
    }
}

/// Answers each request except the probe's with a transcript that the cache can store.
private final class StoringProtocol: URLProtocol, @unchecked Sendable {
    override class func canInit(with request: URLRequest) -> Bool {
        request.url?.path() != "/marker"
    }

    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        guard let url = request.url,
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
            didLoad: Data(#"{"text": "\#(OpenAICacheTests.transcript)"}"#.utf8)
        )
        client?.urlProtocolDidFinishLoading(self)
    }

    override func stopLoading() {}
}
