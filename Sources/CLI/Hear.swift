import AnySpeechRecognizer
import ArgumentParser
import Darwin
import Foundation

typealias SpeechTranscriber = AnySpeechRecognizer.SpeechTranscriber
typealias SpeechAnalyzer = AnySpeechRecognizer.SpeechAnalyzer
typealias AssetInventory = AnySpeechRecognizer.AssetInventory
typealias SpeechModule = AnySpeechRecognizer.SpeechModule

@main
struct Hear: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "hear",
        abstract:
            "Recognize speech in local audio files with Apple, Parakeet, Qwen3-ASR, Cohere, or TinyASR "
            + "models, or with an OpenAI-compatible server or Google's Gemini API.",
        discussion: "SIGINT and SIGTERM cancel the operation and wait for analyzer cleanup.",
        subcommands: [Status.self, Prepare.self, Transcribe.self, Evaluate.self]
    )

    static func main() async {
        discardURLCache()
        await main(nil)
    }

    /// Deletes the URL cache of earlier versions and keeps this process's cache off the disk.
    ///
    /// This must run before the first request, which opens the files of `URLCache.shared`.
    /// A file that stays can hold an API key, so a warning names it, and the command continues.
    private static func discardURLCache() {
        let remaining = URLCacheLeftovers.remove(
            from: URLCacheLeftovers.folders(
                bundleIdentifier: Bundle.main.bundleIdentifier,
                processName: ProcessInfo.processInfo.processName
            )
        )
        URLCache.shared = URLCache(memoryCapacity: 0, diskCapacity: 0)
        guard !remaining.isEmpty else { return }
        let warning =
            "warning: Could not delete these files, where an earlier version of hear "
            + "can have stored your API key and audio. Delete them yourself.\n"
            + remaining.map { "  \($0.path)\n" }.joined()
        writeMessage(warning)
    }
}

/// A subcommand whose operation SIGINT and SIGTERM cancel.
///
/// Cancellation prints "Cancelled." and exits with status 130;
/// other errors print `error: <description>` and exit with status 1.
protocol CancellableCommand: AsyncParsableCommand, Sendable {
    func execute() async throws
}

extension CancellableCommand {
    mutating func run() async throws {
        let command = self
        let operation = Task { try await command.execute() }
        signal(SIGINT, SIG_IGN)
        signal(SIGTERM, SIG_IGN)
        let signals = [SIGINT, SIGTERM].map { number in
            let source = DispatchSource.makeSignalSource(signal: number, queue: .global())
            source.setEventHandler { @Sendable in operation.cancel() }
            source.activate()
            return source
        }
        defer { for source in signals { source.cancel() } }
        do { try await operation.value } catch is CancellationError {
            writeMessage("Cancelled.\n")
            throw ExitCode(130)
        } catch {
            writeMessage("error: \(error.localizedDescription)\n")
            throw ExitCode.failure
        }
    }
}

struct CLIError: LocalizedError {
    let message: String
    init(_ message: String) { self.message = message }
    var errorDescription: String? { message }
}

/// Writes a result to standard output, and throws an error if it cannot, such as on a full disk.
///
/// `FileHandle.write(_:)` raises an exception instead, which ends the process,
/// and `print` loses the text without an error.
func writeOutput(_ data: Data, to output: FileHandle = .standardOutput) throws {
    do { try output.write(contentsOf: data) } catch {
        throw CLIError("Cannot write the output: \(error.localizedDescription)")
    }
}

/// Writes a message to standard error, or drops it if standard error is closed or full.
func writeMessage(_ message: String, to output: FileHandle = .standardError) {
    try? output.write(contentsOf: Data(message.utf8))
}

func writeJSON(_ value: some Encodable) throws {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
    var data = try encoder.encode(value)
    data.append(10)
    try writeOutput(data)
}
