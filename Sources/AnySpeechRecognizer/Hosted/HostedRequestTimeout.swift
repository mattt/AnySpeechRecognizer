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
        let seconds: TimeInterval
        if let timeout, supported.contains(timeout) {
            seconds = timeout / .seconds(1)
        } else {
            let segment = Double(maximumSegmentSamples) / Double(AudioSegmenter.sampleRate)
            seconds = max(60, 5 * segment, session.configuration.timeoutIntervalForRequest)
        }
        // URLSession reads a request's timeout of exactly 60 seconds, the default,
        // as not set, and uses the session's timeout instead.
        return seconds == 60 ? 60.001 : seconds
    }

    /// Why a timeout cannot be used, or `nil` when it can.
    static func problem(with timeout: Duration?) -> String? {
        guard let timeout, !supported.contains(timeout) else { return nil }
        return "The request timeout must be 1 to 86,400 seconds, not \(timeout)."
    }
}
