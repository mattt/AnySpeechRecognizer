import AnySpeechRecognizer
import CoreMedia
import Foundation
import Testing

@testable import hear

struct DiarizationScoreTests {
    @Test func rejectsMultipleRecordingIDs() throws {
        let contents = """
            SPEAKER first 1 0 1 <NA> <NA> A <NA> <NA>
            SPEAKER second 1 0 1 <NA> <NA> A <NA> <NA>
            """
        let url = try writeReference(contents)
        defer { try? FileManager.default.removeItem(at: url) }
        #expect(throws: CLIError.self) { try RTTM.read(url.path) }
    }

    @Test func acceptsOneRecordingIDRegardlessOfFilename() throws {
        let contents = """
            SPEAKER recording 1 0 1 <NA> <NA> A <NA> <NA>
            SPEAKER recording 1 1 1 <NA> <NA> B <NA> <NA>
            """
        let url = try writeReference(contents)
        defer { try? FileManager.default.removeItem(at: url) }
        #expect(try RTTM.read(url.path).map(\.speaker) == ["A", "B"])
    }

    /// A time that cannot be scored fails when the file is read, before the analysis.
    @Test(arguments: ["inf 1", "0 inf", "nan 1", "0 nan", "1e300 1", "0 1e9", "-1e300 1", "1 -1"])
    func rejectsTimesThatCannotBeScored(times: String) throws {
        let url = try writeReference("SPEAKER recording 1 \(times) <NA> <NA> A <NA> <NA>")
        defer { try? FileManager.default.removeItem(at: url) }
        #expect(throws: CLIError.self) { try RTTM.read(url.path) }
    }

    @Test func rejectsACollarThatCannotBeScored() throws {
        func parse(_ collar: String) throws {
            _ = try Evaluate.parse([
                "meeting.wav", "--backend", "parakeet", "--diarize", "--rttm", "meeting.rttm",
                "--collar=\(collar)",
            ])
        }
        for collar in ["inf", "nan", "1e300", "-1"] {
            #expect(throws: (any Error).self, "\(collar)") { try parse(collar) }
        }
        for collar in ["0", "0.25", "3600"] {
            #expect(throws: Never.self, "\(collar)") { try parse(collar) }
        }
    }

    /// A reference file that cannot be read fails before the audio file is opened,
    /// so that no audio is analyzed or sent for a score that cannot be computed.
    @Test(arguments: [["--reference"], ["--diarize", "--rttm"]])
    func readsTheReferenceBeforeTheAudio(options: [String]) async throws {
        let command = try Evaluate.parse(
            ["/missing/audio.wav", "--backend", "parakeet"] + options + ["/missing/reference"]
        )
        let error = try await #require(throws: CocoaError.self) { try await command.execute() }
        #expect(error.filePath == "/missing/reference")
    }

    /// A file without a speaker has no error rate, so it fails before the audio file is opened.
    @Test(arguments: [
        "", "\n", "Hello, this is a transcript.\nSPEAKERS talk.",
        ";; A comment\nSPKR-INFO recording 1 <NA> <NA> <NA> unknown A <NA> <NA>",
    ])
    func rejectsAReferenceWithoutSpeakers(contents: String) async throws {
        let url = try writeReference(contents)
        defer { try? FileManager.default.removeItem(at: url) }
        let command = try Evaluate.parse([
            "/missing/audio.wav", "--backend", "parakeet", "--diarize", "--rttm", url.path,
        ])
        let error = await #expect(throws: CLIError.self) { try await command.execute() }
        #expect(error?.message == "The RTTM file '\(url.path)' has no SPEAKER line.")
    }

    private func writeReference(_ contents: String) throws -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("\(UUID().uuidString).rttm")
        try contents.write(to: url, atomically: true, encoding: .utf8)
        return url
    }

    @Test func collarChangesTheOptimalSpeakerAssignment() {
        // Speaker 0 covers all of A and B. Only B has frames outside the collar.
        let reference: [RTTM.Segment] = [
            .init(speaker: "A", start: 0, end: 1),
            .init(speaker: "A", start: 1, end: 2),
            .init(speaker: "A", start: 2, end: 3),
            .init(speaker: "B", start: 3, end: 5),
        ]
        let hypothesis = SpeakerDiarizer.Segment(
            speaker: .init(id: 0),
            range: CMTimeRange(start: .zero, duration: CMTime(value: 5, timescale: 1))
        )
        let score = DiarizationScore(reference: reference, hypothesis: [hypothesis], collar: 0.5)
        #expect(score.withCollar.scoredSpeakerSeconds == 1)
        #expect(score.withCollar.confusionSeconds == 0)
        #expect(score.withCollar.diarizationErrorRate == 0)
        #expect(score.withoutCollar.scoredSpeakerSeconds == 5)
        #expect(score.withoutCollar.confusionSeconds == 2)
        #expect(score.withoutCollar.diarizationErrorRate == 0.4)
        #expect(score.mapping == ["0": "A"])
    }
}
