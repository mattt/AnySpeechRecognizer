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

/// A delegate that refuses each redirect but declares only `URLSessionDelegate`,
/// as an Objective-C class can. URLSession still calls its method.
final class UndeclaredRedirectDelegate: NSObject, URLSessionDelegate {
    @objc(URLSession:task:willPerformHTTPRedirection:newRequest:completionHandler:)
    func refuse(
        _ session: URLSession,
        task: URLSessionTask,
        response: HTTPURLResponse,
        request: URLRequest,
        completionHandler: @escaping @Sendable (URLRequest?) -> Void
    ) {
        completionHandler(nil)
    }
}

/// A delegate that forwards every message that it does not know to another delegate.
final class ForwardingDelegate: NSObject, URLSessionDelegate {
    private let target: any URLSessionDelegate

    init(target: any URLSessionDelegate) {
        self.target = target
    }

    override func responds(to selector: Selector!) -> Bool {
        super.responds(to: selector) || target.responds(to: selector)
    }

    override func forwardingTarget(for selector: Selector!) -> Any? { target }
}
