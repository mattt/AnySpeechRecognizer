import Foundation
import Network
import Synchronization

/// An HTTP server on a free port of 127.0.0.1, for what `URLProtocol` does not show:
/// how URLSession stores answers, and which headers it sends after a redirect.
final class LoopbackServer: Sendable {
    /// A request that the server received.
    struct Request: Sendable {
        let path: String
        /// The header fields, with lowercase names.
        let headers: [String: String]
        let body: Data
    }

    /// An answer: a status, header fields, and a body.
    struct Response: Sendable {
        var status = 200
        var headers: [String: String] = [:]
        var body = Data()

        static func json(_ text: String) -> Response {
            Response(headers: ["Content-Type": "application/json"], body: Data(text.utf8))
        }

        static func redirect(to url: String, status: Int = 307) -> Response {
            Response(status: status, headers: ["Location": url])
        }
    }

    private struct State {
        var requests: [Request] = []
        var port: UInt16 = 0
    }

    private let listener: NWListener
    private let queue = DispatchQueue(label: "LoopbackServer")
    private let state = Mutex(State())
    private let answer: @Sendable (Request) -> Response

    /// Starts a server that answers each request with the result of a closure.
    init(answer: @escaping @Sendable (Request) -> Response) async throws {
        self.answer = answer
        let parameters = NWParameters.tcp
        parameters.requiredLocalEndpoint = .hostPort(host: "127.0.0.1", port: .any)
        listener = try NWListener(using: parameters)
        listener.newConnectionHandler = { [weak self] connection in self?.serve(connection) }
        let states = AsyncStream<NWListener.State> { continuation in
            listener.stateUpdateHandler = { continuation.yield($0) }
        }
        listener.start(queue: queue)
        for await listenerState in states {
            if case .failed(let error) = listenerState { throw error }
            if case .ready = listenerState { break }
        }
        let port = listener.port?.rawValue ?? 0
        state.withLock { $0.port = port }
    }

    deinit { listener.cancel() }

    /// The scheme, the host, and the port, such as `http://127.0.0.1:50000`.
    var origin: String { "http://127.0.0.1:\(state.withLock { $0.port })" }

    var requests: [Request] { state.withLock { $0.requests } }

    private func serve(_ connection: NWConnection) {
        connection.start(queue: queue)
        receive(on: connection, buffered: Data())
    }

    /// Reads requests until the client closes the connection.
    private func receive(on connection: NWConnection, buffered: Data) {
        connection.receive(minimumIncompleteLength: 1, maximumLength: 1 << 20) {
            [weak self] data, _, isComplete, error in
            guard let self, error == nil else { return connection.cancel() }
            var buffer = buffered + (data ?? Data())
            while let (request, length) = Self.parse(buffer) {
                buffer = Data(buffer.dropFirst(length))
                state.withLock { $0.requests.append(request) }
                connection.send(content: Self.encode(answer(request)), completion: .idempotent)
            }
            if isComplete { connection.cancel() } else { receive(on: connection, buffered: buffer) }
        }
    }

    /// The first whole request in the data, and its length in bytes.
    private static func parse(_ data: Data) -> (Request, Int)? {
        guard let end = data.range(of: Data("\r\n\r\n".utf8)) else { return nil }
        let lines = String(decoding: data[..<end.lowerBound], as: UTF8.self)
            .components(separatedBy: "\r\n")
        var headers: [String: String] = [:]
        for line in lines.dropFirst() {
            let parts = line.split(separator: ":", maxSplits: 1)
            guard parts.count == 2 else { continue }
            headers[parts[0].lowercased()] = parts[1].trimmingCharacters(in: .whitespaces)
        }
        let length = headers["content-length"].flatMap { Int($0) } ?? 0
        guard data.endIndex - end.upperBound >= length else { return nil }
        let start = lines[0].split(separator: " ")
        let request = Request(
            path: start.count > 1 ? String(start[1]) : "",
            headers: headers,
            body: Data(data[end.upperBound ..< end.upperBound + length])
        )
        return (request, end.upperBound + length - data.startIndex)
    }

    private static func encode(_ response: Response) -> Data {
        var text = "HTTP/1.1 \(response.status) Status\r\n"
        for (name, value) in response.headers { text += "\(name): \(value)\r\n" }
        return Data("\(text)Content-Length: \(response.body.count)\r\n\r\n".utf8) + response.body
    }
}
