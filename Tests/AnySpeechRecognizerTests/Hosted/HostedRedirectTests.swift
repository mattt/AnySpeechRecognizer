import Foundation
import Synchronization
import Testing

@testable import AnySpeechRecognizer

/// Tests of redirects with a real server, because URLSession changes the headers
/// of a redirected request and a `URLProtocol` stub does not.
@Suite(.timeLimit(.minutes(1)))
struct HostedRedirectTests {
    static let key = "redirect-test-key"

    private func session(delegate: (any URLSessionDelegate)? = nil) -> URLSession {
        URLSession(configuration: .ephemeral, delegate: delegate, delegateQueue: nil)
    }

    /// The message and the status of a model's error.
    private func failure(of error: any Error) -> (message: String?, statusCode: Int?)? {
        switch error {
        case let error as OpenAISpeechModelError: (error.message, error.statusCode)
        case let error as GeminiSpeechModelError: (error.message, error.statusCode)
        default: nil
        }
    }

    /// A redirect to another path of the server gets the key and the whole audio.
    @Test(arguments: HostedModel.allCases, [307, 308])
    func sendsTheKeyToAnotherPathOfTheServer(model: HostedModel, status: Int) async throws {
        let server = try await LoopbackServer { request in
            request.path.hasSuffix("/moved")
                ? .json(model.answer("Hello.")) : .redirect(to: "/moved", status: status)
        }
        let session = session()
        defer { session.invalidateAndCancel() }
        let client = try model.client(server.origin, key: Self.key, session: session)
        #expect(try await client.transcribeOneSecond().text == "Hello.")
        let requests = server.requests
        try #require(requests.count == 2)
        let keys = requests.map { $0.headers[model.keyHeader] }
        #expect(keys == Array(repeating: model.keyValue(Self.key), count: 2))
        #expect(requests[1].body == requests[0].body)
    }

    /// Another port or another scheme is another origin, also on the same host.
    @Test(arguments: HostedModel.allCases)
    func refusesAnotherPortAndAnotherScheme(model: HostedModel) async throws {
        let other = try await LoopbackServer { _ in .json(model.answer("Hello.")) }
        let session = session()
        defer { session.invalidateAndCancel() }
        for scheme in ["http", "https"] {
            // The scheme changes alone, on the server's own port, or the port changes alone.
            let server = try await LoopbackServer { request in
                let host = scheme == "https" ? request.headers["host"] : nil
                return .redirect(to: host.map { "https://\($0)/moved" } ?? "\(other.origin)/moved")
            }
            let target =
                scheme == "https"
                ? server.origin.replacing("http://", with: "https://") : other.origin
            let client = try model.client(server.origin, key: Self.key, session: session)
            let error = await #expect(throws: (any Error).self) {
                try await client.transcribeOneSecond()
            }
            let failure = error.flatMap { failure(of: $0) }
            #expect(failure?.statusCode == 307)
            #expect(failure?.message?.contains(target) == true)
            #expect(server.requests.count == 1)
        }
        #expect(other.requests.isEmpty)
    }

    /// A delegate of the session still decides about a redirect on the same origin.
    @Test(arguments: HostedModel.allCases)
    func asksTheDelegateOfTheSession(model: HostedModel) async throws {
        let server = try await LoopbackServer { request in
            request.path == "/moved" ? .json(model.answer("Hello.")) : .redirect(to: "/moved")
        }
        let delegate = RefusingDelegate()
        let session = session(delegate: delegate)
        defer { session.invalidateAndCancel() }
        let client = try model.client(server.origin, key: Self.key, session: session)
        let error = await #expect(throws: (any Error).self) {
            try await client.transcribeOneSecond()
        }
        #expect(error.flatMap { failure(of: $0) }?.statusCode == 307)
        #expect(delegate.paths.withLock { $0 } == ["/moved"])
        #expect(server.requests.count == 1)
    }
}

/// A delegate that follows no redirect.
private final class RefusingDelegate: NSObject, URLSessionTaskDelegate {
    /// The paths of the redirects that it refused.
    let paths = Mutex<[String]>([])

    func urlSession(
        _ session: URLSession,
        task: URLSessionTask,
        willPerformHTTPRedirection response: HTTPURLResponse,
        newRequest request: URLRequest,
        completionHandler: @escaping @Sendable (URLRequest?) -> Void
    ) {
        paths.withLock { $0.append(request.url?.path() ?? "") }
        completionHandler(nil)
    }
}
