import Foundation

/// A delegate of a session that decides about each redirect with a closure.
final class RedirectDelegate: NSObject, URLSessionTaskDelegate {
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
        completionHandler(decide(request))
    }
}
