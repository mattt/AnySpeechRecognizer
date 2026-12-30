import Foundation
import Testing

@testable import hear

struct OutputTests {
    /// A handle whose writes fail, as they do on a full disk.
    private let unwritable: FileHandle

    init() throws {
        unwritable = try FileHandle(forReadingFrom: URL(filePath: "/dev/null"))
    }

    /// `FileHandle.write(_:)` raised an exception here, which ended the process.
    @Test func reportsOutputThatCannotBeWritten() {
        let error = #expect(throws: CLIError.self) {
            try writeOutput(Data("text".utf8), to: unwritable)
        }
        #expect(error?.message.hasPrefix("Cannot write the output: ") == true)
    }

    @Test func dropsAMessageThatCannotBeWritten() {
        writeMessage("error: text\n", to: unwritable)
    }
}
