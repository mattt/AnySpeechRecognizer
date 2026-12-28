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
        let delegate = RedirectDelegate { _ in nil }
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

    /// A delegate that sends the request to another server does not send the key there,
    /// also not after a redirect on that server, whether or not the delegate removes the key.
    @Test(arguments: HostedModel.allCases, [false, true])
    func keepsTheKeyFromAnotherServerOfTheDelegate(model: HostedModel, removesKey: Bool) async throws {
        let other = try await LoopbackServer { request in
            request.path == "/last" ? .json(model.answer("Hello.")) : .redirect(to: "/last")
        }
        let server = try await LoopbackServer { _ in .redirect(to: "/moved") }
        let delegate = RedirectDelegate { request in
            guard request.url?.path() == "/moved" else { return request }
            var request = request
            request.url = URL(string: "\(other.origin)/first")
            if removesKey { request.setValue(nil, forHTTPHeaderField: model.keyHeader) }
            return request
        }
        let session = session(delegate: delegate)
        defer { session.invalidateAndCancel() }
        let client = try model.client(server.origin, key: Self.key, session: session)
        #expect(try await client.transcribeOneSecond().text == "Hello.")
        #expect(other.requests.map(\.path) == ["/first", "/last"])
        #expect(other.requests.allSatisfy { !$0.headers.values.joined().contains(Self.key) })
    }

    /// A delegate that changes the path on the same server keeps the key.
    @Test(arguments: HostedModel.allCases)
    func sendsTheKeyToAnotherPathOfTheDelegate(model: HostedModel) async throws {
        let server = try await LoopbackServer { request in
            request.path == "/changed" ? .json(model.answer("Hello.")) : .redirect(to: "/moved")
        }
        let origin = server.origin
        let delegate = RedirectDelegate { request in
            var request = request
            request.url = URL(string: "\(origin)/changed")
            return request
        }
        let session = session(delegate: delegate)
        defer { session.invalidateAndCancel() }
        let client = try model.client(origin, key: Self.key, session: session)
        #expect(try await client.transcribeOneSecond().text == "Hello.")
        #expect(server.requests.last?.headers[model.keyHeader] == model.keyValue(Self.key))
    }

    /// The error names an IPv6 server with brackets, as a URL needs them.
    @Test(arguments: HostedModel.allCases)
    func namesAnIPv6Server(model: HostedModel) async throws {
        let server = try await LoopbackServer { _ in .redirect(to: "http://[::1]:9/moved") }
        let session = session()
        defer { session.invalidateAndCancel() }
        let client = try model.client(server.origin, key: Self.key, session: session)
        let error = await #expect(throws: (any Error).self) {
            try await client.transcribeOneSecond()
        }
        let message = error.flatMap { failure(of: $0) }?.message
        #expect(message?.contains(" http://[::1]:9, ") == true)
    }
}

/// A delegate that decides about each redirect with a closure.
private final class RedirectDelegate: NSObject, URLSessionTaskDelegate {
    /// The paths of the redirects that it was asked about.
    let paths = Mutex<[String]>([])
    private let decide: @Sendable (URLRequest) -> URLRequest?

    init(decide: @escaping @Sendable (URLRequest) -> URLRequest?) {
        self.decide = decide
    }

    func urlSession(
        _ session: URLSession,
        task: URLSessionTask,
        willPerformHTTPRedirection response: HTTPURLResponse,
        newRequest request: URLRequest,
        completionHandler: @escaping @Sendable (URLRequest?) -> Void
    ) {
        paths.withLock { $0.append(request.url?.path() ?? "") }
        completionHandler(decide(request))
    }
}
