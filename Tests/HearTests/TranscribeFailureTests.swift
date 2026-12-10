import AVFoundation
import Foundation
import Network
import Synchronization
import Testing

@testable import hear

/// A loopback HTTP server that answers every request with 400.
private final class BadRequestServer: Sendable {
    private let listener: NWListener
    private let queue = DispatchQueue(label: "BadRequestServer")

    /// Starts the server on a free loopback port.
    init() async throws {
        let parameters = NWParameters.tcp
        parameters.requiredLocalEndpoint = .hostPort(host: .ipv4(.loopback), port: .any)
        let listener = try NWListener(using: parameters)
        self.listener = listener
        let queue = queue
        listener.newConnectionHandler = { connection in
            connection.start(queue: queue)
            Self.answer(connection, received: Data())
        }
        try await withCheckedThrowingContinuation {
            (continuation: CheckedContinuation<Void, any Error>) in
            listener.stateUpdateHandler = { state in
                switch state {
                case .ready: continuation.resume()
                case .failed(let error): continuation.resume(throwing: error)
                default: return
                }
                listener.stateUpdateHandler = nil
            }
            listener.start(queue: queue)
        }
    }

    deinit { listener.cancel() }

    var baseURL: String { "http://127.0.0.1:\(listener.port?.rawValue ?? 0)/v1" }

    /// Reads one whole request, then sends the response and closes the connection.
    private static func answer(_ connection: NWConnection, received: Data) {
        connection.receive(minimumIncompleteLength: 1, maximumLength: 1 << 20) {
            data,
            _,
            isComplete,
            error in
            let received = received + (data ?? Data())
            guard !isComplete, error == nil, !isWhole(received) else {
                let body = Data(#"{"error":{"message":"The audio is invalid."}}"#.utf8)
                let head =
                    "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\n"
                    + "Content-Length: \(body.count)\r\nConnection: close\r\n\r\n"
                connection.send(
                    content: Data(head.utf8) + body,
                    completion: .contentProcessed { _ in connection.cancel() }
                )
                return
            }
            answer(connection, received: received)
        }
    }

    /// Whether the data holds the request's head and all of its body.
    private static func isWhole(_ request: Data) -> Bool {
        guard let end = request.range(of: Data("\r\n\r\n".utf8)) else { return false }
        let head = String(decoding: request[..<end.lowerBound], as: UTF8.self)
        let length = head.split(separator: "\r\n").lazy.compactMap { line -> Int? in
            let parts = line.split(separator: ":", maxSplits: 1)
            guard parts.count == 2, parts[0].lowercased() == "content-length" else { return nil }
            return Int(parts[1].trimmingCharacters(in: .whitespaces))
        }.first
        return request.count - end.upperBound >= length ?? 0
    }
}

/// `hear transcribe` reports a server's error and returns.
///
/// The session fails while the command's result consumer waits and is then cancelled,
/// which deadlocked when the result channel resumed the consumer while holding its lock.
/// The commands run in a task that the test does not wait for,
/// so that blocked threads cannot stall the suite.
@Test(.timeLimit(.minutes(2))) func transcribeReturnsWhenTheServerRejectsTheAudio() async throws {
    let url = FileManager.default.temporaryDirectory.appendingPathComponent(
        "hear-test-\(UUID()).wav"
    )
    defer { try? FileManager.default.removeItem(at: url) }
    do {
        let format = try #require(AVAudioFormat(standardFormatWithSampleRate: 16_000, channels: 1))
        let buffer = try #require(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 16_000))
        buffer.frameLength = 16_000
        for frame in 0 ..< 16_000 { buffer.floatChannelData![0][frame] = 0.25 }
        try AVAudioFile(forWriting: url, settings: format.settings).write(from: buffer)
    }
    let server = try await BadRequestServer()
    let arguments = [url.path, "--backend", "openai", "--model", "m", "--base-url", server.baseURL]
    let runs = 25
    let failures = Mutex<[String]>([])
    let finished = Mutex(false)
    Task.detached {
        for _ in 0 ..< runs {
            do {
                try await Transcribe.parse(arguments).execute()
                failures.withLock { $0.append("no error") }
            } catch {
                failures.withLock { $0.append("\(error)") }
            }
        }
        finished.withLock { $0 = true }
    }
    let deadline = ContinuousClock.now + .seconds(60)
    while ContinuousClock.now < deadline, !finished.withLock({ $0 }) {
        try? await Task.sleep(for: .milliseconds(10))
    }
    let reported = failures.withLock { $0 }
    #expect(finished.withLock { $0 }, "The command stopped after \(reported.count) of \(runs) runs.")
    #expect(reported.allSatisfy { $0.contains("400") }, "\(Set(reported))")
}
