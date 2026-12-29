import Foundation
import Synchronization

@testable import AnySpeechRecognizer

/// An in-memory server reached through `URLProtocol`,
/// one unique host name per server.
/// It records each request and answers with the next queued response,
/// or with a transcription of `{"text": "…"}` when none is queued.
final class StubServer: Sendable {
    /// A request that the server received.
    struct Request: Sendable {
        let method: String
        let url: URL
        let headers: [String: String]
        let body: Data
        /// How long the client waits for data, in seconds.
        let timeout: TimeInterval

        /// The body's form fields, in order.
        var fields: [MultipartField] { MultipartField.parse(body, contentType: headers["Content-Type"]) }

        /// The value of the first form field with a name, if it is text.
        func field(_ name: String) -> String? {
            fields.first { $0.name == name }.map { String(decoding: $0.data, as: UTF8.self) }
        }
    }

    /// How the server answers a request.
    enum Response: Sendable {
        /// An HTTP response.
        case http(status: Int, headers: [String: String], body: Data)
        /// A failure on the way, such as a dropped connection.
        case failure(URLError.Code)
        /// A 307 redirect of the same request to another URL.
        case redirect(URL)
        /// No answer until ``StubServer/release(_:)`` or until the request is stopped.
        case hold
        /// The start of an HTTP response whose body never ends:
        /// the server sends the status, the headers, and these bytes, and then nothing.
        case unfinished(status: Int, headers: [String: String], body: Data)
    }

    private struct State {
        var responses: [Response] = []
        var requests: [Request] = []
        var stopped = 0
        var held: [StubServerProtocol] = []
    }

    private static let servers = Mutex<[String: StubServer]>([:])
    let host = "stub-\(UUID().uuidString.lowercased()).test"
    private let state = Mutex(State())

    init() { Self.servers.withLock { $0[host] = self } }

    static func server(for host: String?) -> StubServer? {
        servers.withLock { servers in host.flatMap { servers[$0] } }
    }

    /// The base URL, with the `/v1` path that OpenAI's API has.
    var baseURL: URL { URL(string: "https://\(host)/v1")! }

    /// A session whose requests reach the stub.
    var session: URLSession {
        let configuration = URLSessionConfiguration.ephemeral
        configuration.protocolClasses = [StubServerProtocol.self]
        return URLSession(configuration: configuration)
    }

    var requests: [Request] { state.withLock { $0.requests } }
    /// The number of requests that the session stopped before they were answered,
    /// such as cancelled ones.
    var stoppedCount: Int { state.withLock { $0.stopped } }

    /// Queues responses for the next requests, in order.
    func enqueue(_ responses: Response...) { state.withLock { $0.responses += responses } }

    /// Queues JSON responses for the next requests.
    func enqueueJSON(_ bodies: String..., status: Int = 200, headers: [String: String] = [:]) {
        for body in bodies {
            enqueue(
                .http(
                    status: status,
                    headers: headers.merging(["Content-Type": "application/json"]) { $1 },
                    body: Data(body.utf8)
                )
            )
        }
    }

    fileprivate func handle(_ request: URLRequest) -> Response {
        let body = request.httpBody ?? request.httpBodyStream.map(Self.read) ?? Data()
        return state.withLock { state in
            state.requests.append(
                Request(
                    method: request.httpMethod ?? "GET",
                    url: request.url!,
                    headers: request.allHTTPHeaderFields ?? [:],
                    body: body,
                    timeout: request.timeoutInterval
                )
            )
            guard !state.responses.isEmpty else { return Self.defaultResponse }
            return state.responses.removeFirst()
        }
    }

    fileprivate func stopped() { state.withLock { $0.stopped += 1 } }

    fileprivate func hold(_ stub: StubServerProtocol) { state.withLock { $0.held.append(stub) } }

    /// The number of held requests that wait for an answer.
    var heldCount: Int { state.withLock { $0.held.count } }

    /// Answers the oldest held request.
    func release(_ response: Response = StubServer.defaultResponse) {
        let stub = state.withLock { $0.held.isEmpty ? nil : $0.held.removeFirst() }
        stub?.respond(response)
    }

    static let defaultResponse = Response.http(
        status: 200,
        headers: ["Content-Type": "application/json"],
        body: Data(#"{"text":"Hello."}"#.utf8)
    )

    private static func read(_ stream: InputStream) -> Data {
        var data = Data()
        stream.open()
        defer { stream.close() }
        var buffer = [UInt8](repeating: 0, count: 16_384)
        while stream.hasBytesAvailable {
            let count = stream.read(&buffer, maxLength: buffer.count)
            guard count > 0 else { break }
            data.append(buffer, count: count)
        }
        return data
    }
}

final class StubServerProtocol: URLProtocol, @unchecked Sendable {
    /// Whether the request was answered or stopped; either ends it.
    private let ended = Mutex(false)

    override class func canInit(with request: URLRequest) -> Bool {
        StubServer.server(for: request.url?.host()) != nil
    }

    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        guard let server = StubServer.server(for: request.url?.host()) else {
            client?.urlProtocol(self, didFailWithError: URLError(.cannotFindHost))
            return
        }
        let response = server.handle(request)
        switch response {
        case .hold: server.hold(self)
        case .unfinished(let status, let headers, let body):
            // The request does not end, so that stopping it counts as stopped.
            let response = HTTPURLResponse(
                url: request.url!,
                statusCode: status,
                httpVersion: "HTTP/1.1",
                headerFields: headers
            )!
            client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
            client?.urlProtocol(self, didLoad: body)
        case .http, .failure, .redirect: respond(response)
        }
    }

    fileprivate func respond(_ response: StubServer.Response) {
        // A request ends once: an answer after the session stopped it is dropped.
        guard
            ended.withLock({ ended in
                defer { ended = true }; return !ended
            })
        else { return }
        switch response {
        case .http(let status, let headers, let body):
            let response = HTTPURLResponse(
                url: request.url!,
                statusCode: status,
                httpVersion: "HTTP/1.1",
                headerFields: headers
            )!
            client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
            client?.urlProtocol(self, didLoad: body)
            client?.urlProtocolDidFinishLoading(self)
        case .failure(let code):
            client?.urlProtocol(self, didFailWithError: URLError(code))
        case .redirect(let url):
            var redirected = request
            redirected.url = url
            let response = HTTPURLResponse(
                url: request.url!,
                statusCode: 307,
                httpVersion: "HTTP/1.1",
                headerFields: ["Location": url.absoluteString]
            )!
            client?.urlProtocol(self, wasRedirectedTo: redirected, redirectResponse: response)
            // A client that refuses the redirect reads its answer instead.
            client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
            client?.urlProtocolDidFinishLoading(self)
        case .hold, .unfinished:
            break
        }
    }

    /// URLSession also calls this method after an answer, which does not count as stopping.
    override func stopLoading() {
        let unanswered = ended.withLock { ended in
            defer { ended = true }; return !ended
        }
        if unanswered { StubServer.server(for: request.url?.host())?.stopped() }
    }
}

/// A part of a `multipart/form-data` body.
struct MultipartField: Sendable, Equatable {
    let name: String
    let filename: String?
    let contentType: String?
    let data: Data

    static func parse(_ body: Data, contentType: String?) -> [MultipartField] {
        guard let contentType, let range = contentType.range(of: "boundary=") else { return [] }
        let delimiter = Data("--\(contentType[range.upperBound...])".utf8)
        var fields: [MultipartField] = []
        var parts: [Data] = []
        var start = body.startIndex
        while let match = body.range(of: delimiter, in: start ..< body.endIndex) {
            parts.append(body[start ..< match.lowerBound])
            start = match.upperBound
        }
        for part in parts.dropFirst() {
            // Each part starts with CRLF and ends with CRLF before the next delimiter.
            guard let separator = part.range(of: Data("\r\n\r\n".utf8)) else { continue }
            let header = String(decoding: part[part.startIndex ..< separator.lowerBound], as: UTF8.self)
            var data = Data(part[separator.upperBound...])
            if data.suffix(2) == Data("\r\n".utf8) { data.removeLast(2) }
            func parameter(_ name: String) -> String? {
                guard let range = header.range(of: "\(name)=\"") else { return nil }
                let rest = header[range.upperBound...]
                return rest.firstIndex(of: "\"").map { String(rest[..<$0]) }
            }
            let type = header.components(separatedBy: "\r\n")
                .first { $0.lowercased().hasPrefix("content-type:") }
                .map { $0.dropFirst("content-type:".count).trimmingCharacters(in: .whitespaces) }
            fields.append(
                MultipartField(
                    name: parameter("name") ?? "",
                    filename: parameter("filename"),
                    contentType: type,
                    data: data
                )
            )
        }
        return fields
    }
}
