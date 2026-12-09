import AVFoundation
import CoreMedia
import Testing

@testable import AnySpeechRecognizer

/// Times where a finalization cutoff is later than the buffered audio's new origin,
/// but by less than half a sample at 16 kHz.
enum PartialFinalization {
    /// The start of the input, which is not on the 16 kHz grid.
    static let start = CMTime(value: 100, timescale: 44_100)
    /// The inclusive finalization time.
    static let time = CMTime(value: 1_002_205_074, timescale: 1_000_000_000)
    /// The samples of the input: 2 seconds.
    static let count = 32_000
}

@Suite(.timeLimit(.minutes(1)))
struct SegmentedAudioTests {
    typealias P = PartialFinalization

    func buffer(count: Int, start: CMTime) throws -> TimedAudioBuffer {
        let buffer = try #require(
            AVAudioPCMBuffer(
                pcmFormat: AudioFormats.monoFloat16k,
                frameCapacity: AVAudioFrameCount(count)
            )
        )
        buffer.frameLength = AVAudioFrameCount(count)
        for index in 0 ..< count { buffer.floatChannelData![0][index] = 0.25 }
        return TimedAudioBuffer(buffer: buffer, startTime: start)
    }

    /// A cutoff that rounds to no sample past the origin gives no segment,
    /// and the rest of the audio can still be finalized through its end.
    @Test func endsAFinalizationThatRoundsToNoSample() throws {
        var audio = SegmentedAudio(
            segmenter: AudioSegmenter(maximumSamples: 60 * 16_000, minimumSamples: 4 * 16_000)
        )
        let input = try buffer(count: P.count, start: P.start)
        try audio.append(input)
        // Finalization is inclusive, so executors finalize through the sample after the time.
        let cutoff = P.time + SegmentedAudio.time(1)
        let removed = audio.removeSegment(before: cutoff)
        let first = try #require(removed)
        #expect(first.samples.count == 16_000)
        #expect(first.range.start == P.start)
        let empty = audio.removeSegment(before: cutoff)
        #expect(empty == nil, "A segment of \(empty?.samples.count ?? 0) samples")
        let end = input.endTime + SegmentedAudio.time(1)
        let remaining = audio.removeSegment(before: end)
        let rest = try #require(remaining)
        #expect(rest.samples.count == 16_000)
        #expect(rest.range.start == first.range.end)
        #expect(rest.range.end == input.endTime)
        let none = audio.removeSegment(before: end)
        #expect(none == nil)
    }
}
