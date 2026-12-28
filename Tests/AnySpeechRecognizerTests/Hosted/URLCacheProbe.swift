import Foundation
import Testing

/// A URL cache in a temporary directory, and what a session writes to it.
final class URLCacheProbe {
    let directory: URL
    let cache: URLCache
    /// A session that stores answers as `URLSession.shared` does.
    let session: URLSession

    init(delegate: (any URLSessionDelegate)? = nil, protocolClasses: [AnyClass] = []) throws {
        directory = FileManager.default.temporaryDirectory
            .appending(path: "URLCacheProbe-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        cache = URLCache(
            memoryCapacity: 50_000_000,
            diskCapacity: 200_000_000,
            directory: directory
        )
        let configuration = URLSessionConfiguration.default
        configuration.urlCache = cache
        configuration.protocolClasses = protocolClasses + (configuration.protocolClasses ?? [])
        session = URLSession(configuration: configuration, delegate: delegate, delegateQueue: nil)
    }

    deinit {
        session.invalidateAndCancel()
        try? FileManager.default.removeItem(at: directory)
    }

    /// The texts that the cache's files contain, after the cache wrote everything before this call.
    ///
    /// The probe sends a request of its own, whose answer the cache stores,
    /// and waits until the files contain it.
    func stored(_ texts: [String], flushingWith server: LoopbackServer) async throws -> [String] {
        let marker = "marker-\(UUID().uuidString)"
        var request = URLRequest(url: try #require(URL(string: server.origin + "/marker")))
        request.httpMethod = "POST"
        request.httpBody = Data(marker.utf8)
        _ = try await session.data(for: request)
        for _ in 0 ..< 200 where !contains(marker) { try await Task.sleep(for: .milliseconds(50)) }
        try #require(contains(marker), "The cache did not store the probe's own request.")
        return texts.filter(contains)
    }

    private func contains(_ text: String) -> Bool {
        let files = FileManager.default.enumerator(at: directory, includingPropertiesForKeys: nil)
        return files?.contains { file in
            guard let url = file as? URL, let data = try? Data(contentsOf: url) else { return false }
            return data.range(of: Data(text.utf8)) != nil
        } ?? false
    }
}
