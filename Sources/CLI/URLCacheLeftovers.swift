import Darwin
import Foundation

/// The files that an earlier version of `hear` left in its URL cache.
///
/// Versions 0.3.0 to 0.5.0 stored requests to an OpenAI-compatible server there,
/// with the API key and the audio.
enum URLCacheLeftovers {
    /// The folders that URLSession used for `hear`, or none for another process.
    ///
    /// URLSession names the folder after the main bundle or, without one, the process,
    /// so any other name can belong to a different program.
    /// A renamed copy or a copy in an app does not clean up; delete its files by hand.
    static func folders(bundleIdentifier: String?, processName: String) -> [URL] {
        guard bundleIdentifier == nil, processName == "hear" else { return [] }
        var parents = [URL.cachesDirectory]
        // URLSession uses the Darwin cache directory if the home has no `Library/Caches`.
        // An earlier run can have had another home, so both are cleaned.
        var path = [CChar](repeating: 0, count: Int(PATH_MAX))
        if confstr(_CS_DARWIN_USER_CACHE_DIR, &path, path.count) > 0 {
            parents.append(
                URL(fileURLWithFileSystemRepresentation: path, isDirectory: true, relativeTo: nil)
            )
        }
        return parents.map { $0.appending(path: processName) }
    }

    /// Deletes the files in the folders and returns those that it finds but cannot delete.
    ///
    /// Everything else in the folders stays, such as Core ML's compiled models.
    /// A symbolic link stays too, because its target can belong to something else.
    static func remove(from folders: [URL]) -> [URL] {
        var remaining: [URL] = []
        for folder in folders {
            let isFolder = type(of: folder) == S_IFDIR
            for name in ["Cache.db", "Cache.db-wal", "Cache.db-shm", "fsCachedData"] {
                let item = folder.appending(path: name)
                if isFolder, type(of: item) == (name == "fsCachedData" ? S_IFDIR : S_IFREG) {
                    try? FileManager.default.removeItem(at: item)
                }
                if type(of: item) != nil { remaining.append(item) }
            }
        }
        return remaining
    }

    /// The type of the item itself, or `nil` if `lstat` does not find it.
    private static func type(of item: URL) -> mode_t? {
        var status = stat()
        return lstat(item.path, &status) == 0 ? status.st_mode & S_IFMT : nil
    }
}
