import CoreMedia

/// Chooses where to cut 16 kHz mono audio into segments of a longest length,
/// as the feature extractor in transformers cuts long audio for Cohere Transcribe:
/// where the quietest 100 ms of the last 5 seconds of the longest segment starts.
struct AudioSegmenter: Sendable, Hashable {
    static let sampleRate = 16_000
    /// How much of the end of the longest segment is searched for a quiet point.
    static let searchSamples = 5 * sampleRate
    /// The length of the windows whose loudness is compared.
    static let windowSamples = sampleRate / 10

    /// The longest segment.
    let maximumSamples: Int
    /// The shortest segment that a cut leaves.
    let minimumSamples: Int

    /// The sample at which to end the first segment of audio that is longer than one segment.
    func boundary(in samples: UnsafeBufferPointer<Float>) -> Int {
        let end = min(maximumSamples, samples.count - minimumSamples)
        return Self.quietest(in: samples, range: end - Self.searchSamples ..< end)
    }

    /// The sample at which to split a segment of at least twice `minimumSamples` in two:
    /// a quiet point in the middle half that leaves `minimumSamples` on both sides.
    func middle(of samples: UnsafeBufferPointer<Float>) -> Int {
        let start = max(samples.count / 4, minimumSamples)
        let end = min(samples.count * 3 / 4, samples.count - minimumSamples)
        return Self.quietest(in: samples, range: start ..< end)
    }

    /// The start of the window with the least energy in a range, or the middle of a short range.
    static func quietest(in samples: UnsafeBufferPointer<Float>, range: Range<Int>) -> Int {
        guard range.count > windowSamples else { return (range.lowerBound + range.upperBound) / 2 }
        var quietest = range.lowerBound
        var least = Float.infinity
        for start in stride(
            from: range.lowerBound,
            to: range.upperBound - windowSamples,
            by: windowSamples
        ) {
            let energy = samples[start ..< start + windowSamples].reduce(0) { $0 + $1 * $1 }
            if energy < least {
                least = energy
                quietest = start
            }
        }
        return quietest
    }
}

/// 16 kHz mono samples that wait to be cut into segments, with their source times.
///
/// An executor appends input, reads the next segment, and removes the segment
/// before anything else can read it: before the executor suspends.
/// An executor that transcribes synchronously removes the segment after it transcribes it,
/// so that a failed or cancelled transcription keeps the samples for a later attempt.
/// A segment ends at a cut, at a gap in the input, or at finalization.
struct SegmentedAudio {
    /// Samples and their source range.
    struct Segment {
        let samples: [Float]
        let range: CMTimeRange
    }

    let segmenter: AudioSegmenter
    /// Samples that no segment covers yet.
    private var samples: [Float] = []
    /// The source time of `samples[0]`.
    private var origin = CMTime.zero
    /// The end of the latest appended buffer.
    private(set) var inputEnd: CMTime?

    init(segmenter: AudioSegmenter) { self.segmenter = segmenter }

    /// The source time after the last sample.
    var end: CMTime { origin + Self.time(samples.count) }

    /// Whether a buffer starts after a gap in the input, which ends the current segment.
    func startsAfterGap(_ buffer: TimedAudioBuffer) -> Bool {
        guard let inputEnd else { return false }
        return buffer.startTime > inputEnd + Self.time(1)
    }

    /// Appends the samples of a 16 kHz mono Float32 buffer.
    mutating func append(_ buffer: TimedAudioBuffer) throws {
        guard let channel = buffer.buffer.floatChannelData?[0] else {
            throw SpeechRecognitionError.invalidAudio("Segmented recognition requires Float32 samples.")
        }
        if samples.isEmpty { origin = buffer.startTime }
        samples += UnsafeBufferPointer(start: channel, count: Int(buffer.buffer.frameLength))
        inputEnd = buffer.endTime
    }

    /// The first segment when it ends at a cut and enough audio follows the cut
    /// that the next segment is not too short, or `nil`.
    func completeSegment() -> Segment? {
        guard samples.count > segmenter.maximumSamples + segmenter.minimumSamples else { return nil }
        return first(samples.withUnsafeBufferPointer { segmenter.boundary(in: $0) })
    }

    /// The first segment of the samples before a time,
    /// or `nil` when no sample starts before the time.
    /// Samples before the time that are longer than one segment are cut at a quiet point.
    func segment(before time: CMTime) -> Segment? {
        guard !samples.isEmpty, time > origin else { return nil }
        let offset = CMTimeConvertScale(
            time - origin,
            timescale: CMTimeScale(AudioSegmenter.sampleRate),
            method: .roundTowardPositiveInfinity
        )
        let count = min(Int(offset.value), samples.count)
        // CoreMedia can find a time later than the origin, but round their difference
        // to no sample. A segment has at least one sample, so that a loop over segments ends.
        guard count > 0 else { return nil }
        guard count > segmenter.maximumSamples else { return first(count) }
        return first(samples[..<count].withUnsafeBufferPointer { segmenter.boundary(in: $0) })
    }

    /// Removes the samples of a segment that `completeSegment()` or `segment(before:)`
    /// returned, when no other change came between.
    mutating func remove(_ segment: Segment) {
        precondition(segment.range.start == origin && segment.samples.count <= samples.count)
        samples.removeFirst(segment.samples.count)
        origin = segment.range.end
    }

    /// Removes and returns the first complete segment, or returns `nil`.
    mutating func removeCompleteSegment() -> Segment? {
        guard let segment = completeSegment() else { return nil }
        remove(segment)
        return segment
    }

    /// Removes and returns the first segment before a time, or returns `nil`.
    mutating func removeSegment(before time: CMTime) -> Segment? {
        guard let segment = segment(before: time) else { return nil }
        remove(segment)
        return segment
    }

    /// Discards every sample.
    mutating func removeAll() { samples = [] }

    private func first(_ count: Int) -> Segment {
        Segment(
            samples: Array(samples[..<count]),
            range: CMTimeRange(start: origin, duration: Self.time(count))
        )
    }

    static func time(_ samples: Int) -> CMTime {
        CMTime(value: CMTimeValue(samples), timescale: CMTimeScale(AudioSegmenter.sampleRate))
    }
}
