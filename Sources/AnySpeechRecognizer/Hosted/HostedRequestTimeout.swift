import Foundation

/// How long a request to a hosted model waits for data from the server.
///
/// A server sends nothing while it transcribes a segment,
/// so the 60 seconds of a `URLRequest` can end a request that is still in work.
enum HostedRequestTimeout {
    /// The timeouts that a caller can set: 1 second to 24 hours.
    static let supported = Duration.seconds(1) ... .seconds(86_400)

    /// The seconds that a request waits: the caller's timeout, or without one,
    /// five times the longest segment, at least 60 seconds,
    /// or the session's own timeout when that is longer.
    static func seconds(
        _ timeout: Duration?,
        maximumSegmentSamples: Int,
        session: URLSession
    ) -> TimeInterval {
        if let timeout, supported.contains(timeout) { return timeout / .seconds(1) }
        let segment = Double(maximumSegmentSamples) / Double(AudioSegmenter.sampleRate)
        return max(60, 5 * segment, session.configuration.timeoutIntervalForRequest)
    }

    /// Why a timeout cannot be used, or `nil` when it can.
    static func problem(with timeout: Duration?) -> String? {
        guard let timeout, !supported.contains(timeout) else { return nil }
        return "The request timeout must be 1 to 86,400 seconds, not \(timeout)."
    }
}
