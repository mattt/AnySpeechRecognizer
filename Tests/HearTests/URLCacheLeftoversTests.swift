import Foundation
import Testing

@testable import hear

/// `URLCacheLeftovers` deletes the four items of a URL cache and nothing else.
struct URLCacheLeftoversTests {
    private static let names = ["Cache.db", "Cache.db-shm", "Cache.db-wal", "fsCachedData"]

    /// Runs the body with a temporary directory, which it deletes afterward.
    private func withRoot(_ body: (URL) throws -> Void) throws {
        let root = FileManager.default.temporaryDirectory.appending(
            path: "URLCacheLeftovers-\(UUID().uuidString)"
        )
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try body(root)
    }

    /// Creates a folder with a URL cache and with a file of Core ML.
    private func makeCache(at folder: URL) throws {
        let files = FileManager.default
        for name in ["fsCachedData", "com.apple.e5rt.e5bundlecache"] {
            let directory = folder.appending(path: name)
            try files.createDirectory(at: directory, withIntermediateDirectories: true)
            try Data("body".utf8).write(to: directory.appending(path: "item"))
        }
        for name in ["Cache.db", "Cache.db-wal", "Cache.db-shm", "Cache.db-other"] {
            try Data("key".utf8).write(to: folder.appending(path: name))
        }
    }

    private func contents(of folder: URL) throws -> [String] {
        try FileManager.default.contentsOfDirectory(atPath: folder.path).sorted()
    }

    @Test func `Only a process named hear outside a bundle has folders`() {
        let folders = URLCacheLeftovers.folders(bundleIdentifier: nil, processName: "hear")
        #expect(folders.count == 2)
        #expect(folders.first?.path == URL.cachesDirectory.path + "/hear")
        // The Darwin cache directory is `/var/folders/<x>/<y>/C`.
        #expect(folders.last?.pathComponents.suffix(2) == ["C", "hear"])
        for (identifier, name) in [
            ("com.example.host", "hear"), ("hear", "hear"), ("", "hear"),
            (nil, "hear2"), (nil, "Hear"), (nil, ""),
        ] {
            #expect(
                URLCacheLeftovers.folders(bundleIdentifier: identifier, processName: name).isEmpty
            )
        }
    }

    @Test func `Only the four items of the URL cache are deleted, in every folder`() throws {
        try withRoot { root in
            let folders = ["a/hear", "b/hear"].map { root.appending(path: $0) }
            let other = root.appending(path: "a/other")
            for folder in folders + [other] { try makeCache(at: folder) }

            #expect(URLCacheLeftovers.remove(from: folders).isEmpty)

            for folder in folders {
                let remaining = try contents(of: folder)
                #expect(remaining == ["Cache.db-other", "com.apple.e5rt.e5bundlecache"])
                let model = folder.appending(path: "com.apple.e5rt.e5bundlecache/item")
                #expect(try Data(contentsOf: model) == Data("body".utf8))
            }
            #expect(try contents(of: other).count == 6)
        }
    }

    @Test func `A missing folder is not reported and not created`() throws {
        try withRoot { root in
            let folder = root.appending(path: "Library/Caches/hear")
            #expect(URLCacheLeftovers.remove(from: [folder]).isEmpty)
            let created = try contents(of: root)
            #expect(created.isEmpty)
        }
    }

    @Test func `A cache behind a linked folder stays and is reported`() throws {
        try withRoot { root in
            let target = root.appending(path: "target")
            let link = root.appending(path: "hear", directoryHint: .isDirectory)
            try makeCache(at: target)
            try FileManager.default.createSymbolicLink(at: link, withDestinationURL: target)

            let remaining = URLCacheLeftovers.remove(from: [link])

            #expect(remaining.map(\.lastPathComponent).sorted() == Self.names)
            #expect(try contents(of: target).count == 6)
        }
    }

    @Test func `A linked item and its target stay, and the item is reported`() throws {
        try withRoot { root in
            let folder = root.appending(path: "hear")
            let target = root.appending(path: "target")
            try makeCache(at: folder)
            try makeCache(at: target)
            for name in ["Cache.db", "fsCachedData"] {
                let item = folder.appending(path: name)
                try FileManager.default.removeItem(at: item)
                try FileManager.default.createSymbolicLink(
                    at: item,
                    withDestinationURL: target.appending(path: name)
                )
            }

            let remaining = URLCacheLeftovers.remove(from: [folder])

            #expect(remaining.map(\.lastPathComponent) == ["Cache.db", "fsCachedData"])
            #expect(try contents(of: target).count == 6)
            #expect(try contents(of: target.appending(path: "fsCachedData")) == ["item"])
        }
    }

    @Test func `A directory in place of a file stays and is reported`() throws {
        try withRoot { root in
            let item = root.appending(path: "Cache.db")
            try makeCache(at: item)
            #expect(URLCacheLeftovers.remove(from: [root]).map(\.path) == [item.path])
            #expect(try contents(of: item).count == 6)
        }
    }

    @Test func `A link inside the stored bodies is deleted without its target`() throws {
        try withRoot { root in
            let folder = root.appending(path: "hear")
            let target = root.appending(path: "target")
            try makeCache(at: folder)
            try makeCache(at: target)
            try FileManager.default.createSymbolicLink(
                at: folder.appending(path: "fsCachedData/link"),
                withDestinationURL: target
            )

            #expect(URLCacheLeftovers.remove(from: [folder]).isEmpty)
            #expect(try contents(of: target).count == 6)
        }
    }

    @Test func `Items in a folder that cannot be read are not reported`() throws {
        try withRoot { root in
            let parent = root.appending(path: "Caches")
            try FileManager.default.createDirectory(at: parent, withIntermediateDirectories: true)
            chmod(parent.path, 0)
            defer { chmod(parent.path, 0o755) }

            #expect(URLCacheLeftovers.remove(from: [parent.appending(path: "hear")]).isEmpty)
        }
    }

    @Test(.disabled(if: geteuid() == 0, "root ignores the permissions"))
    func `Items that cannot be deleted are reported`() throws {
        try withRoot { root in
            let folder = root.appending(path: "hear")
            try makeCache(at: folder)
            let files = FileManager.default
            try files.setAttributes([.posixPermissions: 0o555], ofItemAtPath: folder.path)
            defer {
                try? files.setAttributes([.posixPermissions: 0o755], ofItemAtPath: folder.path)
            }

            let remaining = URLCacheLeftovers.remove(from: [folder])

            #expect(remaining.map(\.lastPathComponent).sorted() == Self.names)
        }
    }

    @Test func `Deletions at the same time report nothing`() async throws {
        let folder = FileManager.default.temporaryDirectory.appending(
            path: "URLCacheLeftovers-\(UUID().uuidString)"
        )
        defer { try? FileManager.default.removeItem(at: folder) }
        for _ in 0 ..< 20 {
            try makeCache(at: folder)
            for index in 0 ..< 50 {
                try Data().write(to: folder.appending(path: "fsCachedData/\(index)"))
            }
            let remaining = await withTaskGroup(of: [URL].self) { group in
                for _ in 0 ..< 4 {
                    group.addTask { URLCacheLeftovers.remove(from: [folder]) }
                }
                return await group.reduce(into: []) { $0 += $1 }
            }
            #expect(remaining.isEmpty)
        }
    }
}
