import Foundation
import Synchronization

/// A server's successful answer to a request, with the secret of the request
/// kept out of every failure that is made from it.
struct HostedResponse {
    /// The most bytes of a response that a client reads and can keep in an error.
    /// A transcription of the longest segment is far smaller.
    static let maximumResponseBytes = 4 * 1024 * 1024

    let data: Data
    let statusCode: Int
    /// The header fields, without the secret.
    let headerFields: [String: String]
    let redactor: SecretRedactor

    /// Sends a request and reads the answer.
    /// A redirect to another origin is not followed and fails the request.
    /// Neither the request nor the answer goes into the session's URL cache,
    /// which would store the secret, the audio, and the transcript on disk.
    ///
    /// - Parameters:
    ///   - request: The request.
    ///   - session: The session that sends the request.
    ///   - secret: The API key that the request sends, or `nil`.
    /// - Throws: `URLError` for a request that fails on the way, `CancellationError`,
    ///   or ``HostedRequestFailure``.
    static func response(to request: URLRequest, session: URLSession, secret: String?) async throws
        -> HostedResponse
    {
        let redactor = SecretRedactor(secret: secret)
        let delegate = HostedRequestDelegate()
        // URLSession stores neither the request nor an answer to it, also not a redirect.
        var request = request
        request.setValue("no-store", forHTTPHeaderField: "Cache-Control")
        // The body is `nil` when it is larger than the limit.
        let data: Data?
        let response: URLResponse
        do {
            let bytes: URLSession.AsyncBytes
            (bytes, response) = try await session.bytes(for: request, delegate: delegate)
            data = try await read(bytes, expectedLength: response.expectedContentLength)
        } catch {
            if Task.isCancelled { throw CancellationError() }
            if let refusal = delegate.refusal { throw Self.failure(refusal, redactor: redactor) }
            throw error
        }
        try Task.checkCancellation()
        if let refusal = delegate.refusal { throw Self.failure(refusal, redactor: redactor) }
        guard let response = response as? HTTPURLResponse else {
            throw HostedRequestFailure(kind: .invalidResponse)
        }
        let headers = redactor.headers(response.allHeaderFields)
        let succeeded = (200 ..< 300).contains(response.statusCode)
        guard let data else {
            throw HostedRequestFailure(
                kind: succeeded ? .decodingError : .httpError,
                statusCode: response.statusCode,
                headerFields: headers,
                message: "The response is larger than \(maximumResponseBytes) bytes."
            )
        }
        guard succeeded else {
            let failure = failure(in: data, redactor: redactor)
            throw HostedRequestFailure(
                kind: .httpError,
                statusCode: response.statusCode,
                headerFields: headers,
                message: failure.message,
                code: failure.code,
                body: keptBody(data, redactor: redactor)
            )
        }
        return HostedResponse(
            data: data,
            statusCode: response.statusCode,
            headerFields: headers,
            redactor: redactor
        )
    }

    /// The failure for a redirect that was not followed.
    private static func failure(_ refusal: HostedRequestDelegate.Refusal, redactor: SecretRedactor)
        -> HostedRequestFailure
    {
        let message =
            "The server redirected the request to another origin, \(refusal.origin), "
            + "which does not get the audio. To use that server, set the base URL to it."
        return HostedRequestFailure(
            kind: .httpError,
            statusCode: refusal.response.statusCode,
            headerFields: redactor.headers(refusal.response.allHeaderFields),
            message: redactor.text(message)
                ?? "The server redirected the request to another origin."
        )
    }

    /// The body for an error, without the secret, or `nil` when it cannot be kept.
    var redactedBody: Data? { Self.keptBody(data, redactor: redactor) }

    /// Decodes the body as JSON.
    /// - Throws: ``HostedRequestFailure`` of the kind ``HostedRequestFailure/Kind/decodingError``.
    func decode<Value: Decodable>(_ type: Value.Type) throws -> Value {
        do {
            return try JSONDecoder().decode(type, from: data)
        } catch {
            throw HostedRequestFailure(
                kind: .decodingError,
                statusCode: statusCode,
                headerFields: headerFields,
                body: redactedBody,
                underlyingError: error
            )
        }
    }

    /// Reads a response's body up to ``maximumResponseBytes``.
    ///
    /// - Returns: The body, or `nil` when it is larger than the limit.
    ///   The request is then cancelled, and the rest of the body is not read.
    private static func read(_ bytes: URLSession.AsyncBytes, expectedLength: Int64) async throws -> Data? {
        let limit = maximumResponseBytes
        guard expectedLength <= Int64(limit) else {
            bytes.task.cancel()
            return nil
        }
        var body: [UInt8] = []
        body.reserveCapacity(Int(max(0, expectedLength)))
        for try await byte in bytes {
            guard body.count < limit else {
                bytes.task.cancel()
                return nil
            }
            body.append(byte)
        }
        return Data(body)
    }

    /// The body for an error, with the secret replaced.
    ///
    /// Replacing a short secret can make the body larger than the response was,
    /// so a redacted body larger than ``maximumResponseBytes`` is left out.
    private static func keptBody(_ body: Data, redactor: SecretRedactor) -> Data? {
        redactor.body(body).flatMap { $0.count <= maximumResponseBytes ? $0 : nil }
    }

    /// The message and code of an error response, without the secret:
    /// OpenAI's `{"error": {"message": …, "code": …, "type": …}}`,
    /// an `error`, `message`, or `detail` string, or else the start of the body,
    /// which is left out when the secret remains in it in an encoded form.
    private static func failure(in body: Data, redactor: SecretRedactor) -> (message: String?, code: String?) {
        func string(_ value: Any?) -> String? {
            let text: String? =
                switch value {
                case let value as String: redactor.text(value)
                case let value as NSNumber: redactor.text(value.stringValue)
                default: nil
                }
            // Replacing a short secret can make a message larger than the response was.
            return text.flatMap { $0.utf8.count <= maximumResponseBytes ? $0 : nil }
        }
        if let object = try? JSONSerialization.jsonObject(with: body) as? [String: Any] {
            if let error = object["error"] as? [String: Any] {
                return (string(error["message"]), string(error["code"]) ?? string(error["type"]))
            }
            if let message = string(object["error"]) ?? string(object["message"])
                ?? string(object["detail"])
            {
                return (message, string(object["code"]))
            }
        }
        // The start of the text is shown only when the whole text passes the check of a body,
        // which also looks for the secret behind JSON escapes, and is redacted first,
        // because shortening could cut the secret.
        guard let cleared = redactor.body(Data(String(decoding: body, as: UTF8.self).utf8)) else {
            return (nil, nil)
        }
        let start = String(String(decoding: cleared, as: UTF8.self).prefix(500))
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return (start.isEmpty ? nil : start, nil)
    }
}

/// Keeps a request and its answer from other places:
/// from a redirect to another origin, which would get the audio and could get the secret,
/// and from the session's URL cache.
private final class HostedRequestDelegate: NSObject, URLSessionDataDelegate {
    /// A redirect that was refused: its answer, and the origin that it names.
    struct Refusal {
        let response: HTTPURLResponse
        let origin: String
    }

    /// The header fields that have a hosted model's key.
    private static let keyFields = ["Authorization", "x-goog-api-key"]

    private let state = Mutex<Refusal?>(nil)

    /// The redirect that the request ended with, if one was refused.
    var refusal: Refusal? { state.withLock { $0 } }

    func urlSession(
        _ session: URLSession,
        task: URLSessionTask,
        willPerformHTTPRedirection response: HTTPURLResponse,
        newRequest request: URLRequest,
        completionHandler: @escaping @Sendable (URLRequest?) -> Void
    ) {
        let origin = Self.origin(request.url)
        guard origin == Self.origin(response.url) else {
            state.withLock { $0 = Refusal(response: response, origin: origin) }
            completionHandler(nil)
            return
        }
        // URLSession takes the key out of `Authorization` only. The key is out of every field
        // here, because the session's delegate can send the request to another origin.
        var request = request
        for field in Self.keyFields { request.setValue(nil, forHTTPHeaderField: field) }
        let original = task.originalRequest
        let follow: @Sendable (URLRequest?) -> Void = { decided in
            guard var decided else { return completionHandler(nil) }
            // The session's delegate can give a new request, which does not have this header.
            decided.setValue("no-store", forHTTPHeaderField: "Cache-Control")
            // The first server still needs the key, and no other server gets it.
            if Self.origin(decided.url) == Self.origin(original?.url) {
                for field in Self.keyFields where decided.value(forHTTPHeaderField: field) == nil {
                    decided.setValue(
                        original?.value(forHTTPHeaderField: field),
                        forHTTPHeaderField: field
                    )
                }
            }
            completionHandler(decided)
        }
        // This delegate replaces the method of the session's delegate, which still decides.
        // A call on `AnyObject` asks whether it responds to the message, as URLSession does.
        // Its class can have the method without declaring `URLSessionTaskDelegate`.
        let decided: Void? = (session.delegate as AnyObject?)?.urlSession?(
            session,
            task: task,
            willPerformHTTPRedirection: response,
            newRequest: request,
            completionHandler: follow
        )
        if decided == nil { follow(request) }
    }

    /// Refuses to store an answer.
    ///
    /// URLSession does not ask a delegate about a permanent redirect, which it also stores,
    /// so a request needs the header `Cache-Control: no-store` too.
    func urlSession(
        _ session: URLSession,
        dataTask: URLSessionDataTask,
        willCacheResponse proposedResponse: CachedURLResponse,
        completionHandler: @escaping @Sendable (CachedURLResponse?) -> Void
    ) {
        completionHandler(nil)
    }

    /// The scheme, the host, and the port of a URL, such as `https://example.com:443`.
    private static func origin(_ url: URL?) -> String {
        let scheme = url?.scheme?.lowercased() ?? ""
        let port = url?.port ?? (scheme == "https" ? 443 : 80)
        let host = url?.host()?.lowercased() ?? ""
        // `host()` gives an IPv6 address without the brackets that a URL needs.
        return "\(scheme)://\(host.contains(":") ? "[\(host)]" : host):\(port)"
    }
}

/// Why a request to a hosted model failed, without the request's secret.
/// Each model's client throws it as the model's public error.
struct HostedRequestFailure: Error {
    enum Kind {
        /// The server answered with an error status.
        case httpError
        /// The answer was not an HTTP response.
        case invalidResponse
        /// A successful answer could not be read as a transcription.
        case decodingError
    }

    let kind: Kind
    var statusCode: Int?
    var headerFields: [String: String] = [:]
    var message: String?
    var code: String?
    var body: Data?
    var underlyingError: (any Error)?
}

extension URL {
    /// The URL without a user, a password, a query, or a fragment, which can hold credentials.
    var withoutCredentials: String {
        guard var components = URLComponents(url: self, resolvingAgainstBaseURL: false) else {
            return "(invalid URL)"
        }
        components.user = nil
        components.password = nil
        components.query = nil
        components.fragment = nil
        return components.string ?? "(invalid URL)"
    }
}
