import Foundation

/// Transcribes 16 kHz audio sentence by sentence with a TinyASR pack.
///
/// The segmentation follows TinyASR's `src/file.rs`. A piece of audio starts at the end of the piece
/// before. It ends at a pause where the end-of-turn head finds that the speaker has finished, after
/// 3 seconds of silence, or 20 seconds after its first speech. A piece that ends at the limit keeps its
/// words up to the last sentence end, or up to its longest pause, and the next piece decodes the rest
/// again after some earlier audio.
///
/// Two parts differ from the reference:
///
/// - A piece starts at most 1 second before its first speech, so that the transcript does not depend on
///   how the audio is divided into buffers. The reference drops the silence that it has received, up to
///   the end of a buffer.
/// - A piece that ends at the limit keeps all of its words when no speech follows the cut. The reference
///   decodes the words after the cut only if more speech comes, and otherwise loses them.
///
/// Append samples, and call ``next()`` until it returns `nil`. For live input, ``openSegment()`` then gives
/// the words so far of the piece that has not ended. It decodes the piece again as the audio grows, as
/// the reference's `src/session.rs` does, and it does not change what ``next()`` returns.
/// The pieces are those of file mode, so live input differs from the reference's session on purpose:
///
/// - The session keeps words that two decodings in a row wrote. Here each decoding replaces the last one.
/// - The session shows an ellipsis at a pause after which the speaker goes on. Here an open piece has none.
/// - The session asks the head a second time, at 0.48 seconds of a pause. Here one answer counts.
/// - Without the head, the session ends a sentence after 1.6 seconds of silence, and here after 3 seconds.
/// - Quotation marks are balanced in an open piece too, so one that is still open is not shown.
/// - Times end at the end of the received audio, and words never start before ``boundary``.
///
/// One owner uses an instance at a time.
final class TinyASRRecognizer {
    /// The parts of a pack that recognizers of one language share.
    struct Networks {
        let encoder: any TinyASREncoder
        let transducer: TinyASRTransducer
        let turnDetector: TinyASRTurnDetector?
        let voiceDetector: SileroVoiceDetector
        let configuration: TinyASRConfiguration
        let language: TinyASRConfiguration.Language
        let beamWidth: Int

        init(
            encoder: any TinyASREncoder,
            weights: TinyASRWeights,
            configuration: TinyASRConfiguration,
            language: Int,
            beamWidth: Int = defaultBeamWidth
        ) throws {
            try configuration.validate()
            self.encoder = encoder
            self.configuration = configuration
            self.language = configuration.languages[language]
            self.beamWidth = beamWidth
            transducer = try TinyASRTransducer(
                weights: weights,
                configuration: configuration,
                language: language
            )
            turnDetector = try TinyASRTurnDetector(weights: weights, transducer: transducer)
            voiceDetector = try SileroVoiceDetector(weights: weights)
        }
    }

    /// The words of one piece of audio.
    struct Segment: Sendable, Equatable {
        var words: [Word]
        /// The samples from the start of the piece to the end of its last word.
        /// The next segment starts at or after their end.
        var samples: Range<Int>
    }

    struct Word: Sendable, Equatable {
        var text: String
        /// The samples of the word.
        var samples: Range<Int>
        /// Whether the word follows the one before without a space.
        var joinsPrevious: Bool
    }

    static let sampleRate = 16_000
    /// The samples in an encoder frame.
    static let frameLength = 640
    static let defaultBeamWidth = 4
    private static let framesPerSecond = 25
    /// The longest piece after its first speech.
    private static let maximumFrames = 20 * framesPerSecond
    /// The silence that ends a sentence without the head.
    private static let sentenceSilence = 3 * framesPerSecond
    /// The silence after which the head is asked, and again after which its answer ends the sentence.
    private static let pause = 6
    /// The longest audio that the head reads.
    private static let maximumTurn = 30 * framesPerSecond
    /// The earlier audio that a piece reads after a cut at a pause.
    private static let maximumContext = 4 * framesPerSecond
    /// The silence that follows the audio of each piece.
    private static let tailSamples = 12_800
    /// The most silence before the first speech of a piece.
    private static let leadingSilence = framesPerSecond
    /// The fewest feature frames that the encoder accepts.
    private static let minimumFeatureFrames = 16
    /// The least new audio after which the open piece is decoded again.
    private static let refresh = 8
    /// The speech that the open piece waits for when a sound begins,
    /// because the model guesses whole words from less.
    private static let onset = 5

    private let networks: Networks
    private let features = TinyASRFeatures()

    /// Where the voice detector is after a frame.
    ///
    /// The recognizer keeps one for each frame of its audio, so that a cut can take the detector back
    /// to the frame before it.
    private struct Hearing {
        var state: SileroVoiceDetector.State
        var isSpeech = false
        /// The number of samples that the detector has read.
        var samples = 0
    }

    /// The piece that has not ended.
    ///
    /// The next piece replaces the whole value, so nothing that was found for one piece applies to another.
    private struct OpenPiece {
        /// The first frame.
        var start = 0
        /// The earlier frames that the piece also reads.
        ///
        /// They are there only when the piece before was cut inside speech, so speech follows `start`.
        var context = 0
        /// The frame up to which the head has answered that the speaker goes on.
        var asked = 0
        /// The frame up to which ``TinyASRRecognizer/openSegment()`` has decoded the piece.
        var shown = 0
    }

    /// The samples from `baseFrame` on.
    private var samples: [Float] = []
    private var baseFrame = 0
    /// The detector before `baseFrame`, and after each frame from there on, as far as it has read.
    private var firstHearing: Hearing
    private var hearings: [Hearing] = []
    private var piece = OpenPiece()
    private(set) var isFinished = false
    /// The sample at or after which the next segment and its words start: the end of the last segment,
    /// or the point up to which the caller has asked for the words, whichever is later.
    private(set) var boundary = 0
    /// Whether the last words that ``openSegment()`` returned can still change.
    private(set) var hasOpenWords = false
    /// Whether the last words ended a sentence.
    var endedSentence: Bool
    /// The new frames that the open piece waits for, so that decoding it takes a third of the time at most.
    private var openInterval = 0
    /// The number of samples in the audio, without the silence that fills its last frame.
    private(set) var sampleCount = 0
    /// The number of samples in memory.
    var retainedSampleCount: Int { samples.count }

    /// Creates a recognizer for the start of a recording, or for audio that follows other audio.
    /// - Parameter endedSentence: Whether the audio starts a sentence, whose first word is capitalized.
    init(networks: Networks, endedSentence: Bool = true) {
        self.networks = networks
        self.endedSentence = endedSentence
        firstHearing = Hearing(state: networks.voiceDetector.initialState)
    }

    /// Appends samples. Call this method only before ``finish()``.
    func append(_ new: some Sequence<Float>) {
        precondition(!isFinished)
        let count = samples.count
        samples += new
        sampleCount += samples.count - count
    }

    /// Marks the end of the audio, so that ``next()`` returns the words that remain.
    func finish() {
        guard !isFinished else { return }
        isFinished = true
        let remainder = samples.count % Self.frameLength
        if remainder > 0 {
            samples += [Float](repeating: 0, count: Self.frameLength - remainder)
        }
    }

    /// Ends the audio after a number of samples, and returns the samples that follow.
    ///
    /// Returns `nil` and does not end the audio if nothing remains to be read before that point,
    /// because the pieces that have ended cover it or it is in silence. Words can still come from sound
    /// shortly before the point, but no later segment or word starts before it.
    func finish(at count: Int) -> [Float]? {
        guard !isFinished else { return nil }
        guard count > max(piece.start * Self.frameLength, boundary) else {
            boundary = max(boundary, count)
            return nil
        }
        let kept = count - baseFrame * Self.frameLength
        var rest: [Float] = []
        if kept < samples.count {
            rest = Array(samples[kept...])
            samples.removeSubrange(kept...)
            sampleCount = count
            // The detector and the head can have read the audio that is no longer there.
            hearings.removeSubrange(min(kept / Self.frameLength, hearings.count)...)
            piece.asked = 0
        }
        finish()
        return rest
    }

    /// The words of the next piece, or `nil` if the piece needs more audio or no speech remains.
    func next() throws -> Segment? {
        while true {
            switch try decodePiece() {
            case .needsAudio: return nil
            case .silent: continue
            case .segment(let segment): return segment
            }
        }
    }

    /// The words so far of the piece that has not ended, or `nil` if there are none
    /// or if no new audio needs a decoding yet.
    ///
    /// Call this method after ``next()`` returns `nil`. Later calls and ``next()`` can change the words,
    /// or remove them; ``hasOpenWords`` is then false.
    func openSegment() throws -> Segment? {
        let count = frameCount
        guard !isFinished,
            count - max(piece.shown, piece.start) >= max(Self.refresh, openInterval)
        else {
            return nil
        }
        hear(to: count)
        let recent = (count - Self.onset ..< count).map { isSpeech($0) == true }
        guard let first = firstSpeech(from: piece.start),
            (max(piece.shown, first) ..< count).contains(where: { isSpeech($0) == true }),
            recent.last == false || recent.allSatisfy({ $0 })
        else { return nil }
        let clock = ContinuousClock()
        let began = clock.now
        let start = max(
            piece.start - piece.context,
            baseFrame,
            piece.context == 0 ? first - Self.leadingSilence : 0
        )
        guard let encoding = try encode(from: start, to: count, addsTail: true) else { return nil }
        var words = try words(encoding)
        piece.shown = count
        let seconds = (clock.now - began) / .seconds(1)
        openInterval = Int((2 * seconds * Double(Self.framesPerSecond)).rounded(.up))
        hasOpenWords = false
        guard !words.isEmpty else { return nil }
        if endedSentence { words[0].text = TinyASRText.capitalized(words[0].text) }
        let segment = timed(TinyASRText.balancingQuotes(words))
        guard !segment.samples.isEmpty else { return nil }
        hasOpenWords = true
        return segment
    }

    // MARK: Pieces

    private enum Step {
        case needsAudio
        case silent
        case segment(Segment)
    }

    /// The audio of a piece as the encoder reads it, and what the encoder made of it.
    private struct Encoding {
        /// The source frame of each frame of the audio.
        let frames: [Int]
        let values: [Float]
    }

    private enum Ending {
        /// The head ended the sentence, and the piece is already encoded unless it has context.
        case finished(Encoding?, heardUntil: Double?)
        case silence
        case limit
        case audio
    }

    private var language: TinyASRConfiguration.Language { networks.language }
    private var frameCount: Int { baseFrame + samples.count / Self.frameLength }

    private func decodePiece() throws -> Step {
        try Task.checkCancellation()
        let count = frameCount
        var speech = firstSpeech(from: piece.start)
        if speech == nil, isFinished, piece.context > 0, piece.start < count {
            // The audio ended before the speech after a cut, but words before it can remain.
            speech = piece.start
        }
        guard let first = speech else {
            if !isFinished {
                // Earlier silence is not read again.
                piece = OpenPiece(start: max(piece.start, count - Self.leadingSilence))
                discardOldAudio()
            }
            return .needsAudio
        }
        if piece.context == 0 { piece.start = max(piece.start, first - Self.leadingSilence) }
        guard let (end, quiet, ending) = try findEnd(first: first) else { return .needsAudio }
        let encoding: Encoding?
        var heardUntil: Double?
        if case .finished(let turn?, let time) = ending {
            encoding = turn
            heardUntil = time
        } else {
            encoding = try encode(
                from: max(piece.start - piece.context, baseFrame),
                to: end,
                addsTail: true
            )
        }
        var words: [TinyASRText.Word] = []
        if let encoding { words = try self.words(encoding) }
        if let heardUntil, let last = words.indices.last {
            // The model wrote the last word early, because its audio stops in the pause.
            words[last].soundEnd = max(
                words[last].soundEnd,
                heardUntil + TinyASRText.delay - TinyASRText.frameDuration
            )
        }
        var next = OpenPiece(start: end)
        if case .limit = ending, let cut = cut(words, end: end) {
            words.removeSubrange((cut.kept + 1)...)
            next = cut.next
        } else if let last = words.indices.last {
            switch ending {
            case .finished, .silence:
                words[last].text = TinyASRText.closed(words[last].text, language)
            case .audio where TinyASRText.isOpen(words[last].text, language):
                let start = max(piece.start, end - Self.maximumTurn)
                let silence = (Self.pause - min(quiet, Self.pause)) * Self.frameLength
                let turn = audio(start, end) + [Float](repeating: 0, count: silence)
                if let probability = try turnProbability(encode(turn)) {
                    words[last].text = TinyASRText.closed(
                        words[last].text,
                        finished: probability > 0.5,
                        language
                    )
                }
            case .audio, .limit: break
            }
        }
        var segment: Segment?
        if let last = words.last {
            if endedSentence { words[0].text = TinyASRText.capitalized(words[0].text) }
            endedSentence = TinyASRText.endsSentence(last.text, language)
            let timed = timed(TinyASRText.balancingQuotes(words))
            boundary = timed.samples.upperBound
            segment = timed
        }
        next.start = max(next.start, piece.start + 1)
        piece = next
        hasOpenWords = false
        discardOldAudio()
        return segment.map { .segment($0) } ?? .silent
    }

    /// Where to cut a piece that ends at the limit: after its last sentence end, or in its longest pause.
    ///
    /// Returns `nil` when the piece has no speech after that point. The piece then has all of the sound of
    /// its words, and the next piece would have no speech from which to find the words after the cut.
    private func cut(_ words: [TinyASRText.Word], end: Int) -> (kept: Int, next: OpenPiece)? {
        guard words.count >= 2 else { return nil }
        let sentence = words.dropLast().lastIndex { TinyASRText.endsSentence($0.text, language) }
        let kept = sentence ?? Self.longestPause(words) ?? words.count - 2
        let middle = (words[kept].end + words[kept + 1].start) / 2
        let start = Int(middle / TinyASRText.frameDuration + 0.5)
        guard start < end, (start ..< end).contains(where: { isSpeech($0) == true }) else { return nil }
        let context = sentence == nil ? Self.maximumContext : Self.framesPerSecond
        return (kept, OpenPiece(start: start, context: context))
    }

    /// The words of an encoded piece, without those of its context.
    private func words(_ encoding: Encoding) throws -> [TinyASRText.Word] {
        let start = Double(piece.start) * TinyASRText.frameDuration - 0.02
        return TinyASRText.words(
            try networks.transducer.search(encoding.values, beamWidth: networks.beamWidth),
            vocabulary: networks.configuration.tokens,
            frames: encoding.frames
        ).filter { $0.start >= start }
    }

    /// Finds the end of the piece whose first speech is at a frame, or returns `nil` if that needs more audio.
    private func findEnd(first: Int) throws -> (end: Int, quiet: Int, ending: Ending)? {
        let count = frameCount
        let limit = first + Self.maximumFrames
        hear(to: limit + Self.pause + Self.framesPerSecond)
        var end = first
        var quiet = 0
        var finished: Ending?
        while end < count, end < limit, quiet < Self.sentenceSilence {
            quiet = isSpeech(end) == true ? 0 : quiet + 1
            end += 1
            guard quiet == Self.pause, let turnDetector = networks.turnDetector else { continue }
            guard isFinished || end + Self.pause + Self.framesPerSecond <= count else { return nil }
            guard end > piece.asked,
                (end ..< min(end + Self.pause, count)).allSatisfy({ isSpeech($0) != true })
            else { continue }
            let encoding =
                piece.context == 0
                ? try encode(from: piece.start, to: end, addsTail: false)
                : try encode(audio(max(piece.start, end - Self.maximumTurn), end)).map {
                    Encoding(frames: [], values: $0)
                }
            guard let encoding,
                try turnDetector.probability(encoding.values, transducer: networks.transducer) > 0.5
            else {
                // Only an answer moves this on, so a check that fails is repeated.
                piece.asked = end
                continue
            }
            let time = Double(end) * TinyASRText.frameDuration
            finished =
                piece.context == 0
                ? .finished(encoding, heardUntil: time) : .finished(nil, heardUntil: nil)
            end = min(end + Self.pause, count)
            break
        }
        let ending: Ending
        if let finished {
            ending = finished
        } else if quiet >= Self.sentenceSilence {
            ending = .silence
        } else if end >= limit, end < count || !isFinished {
            ending = .limit
        } else if isFinished {
            ending = .audio
        } else {
            return nil
        }
        // The times of the words need the speech of one more second.
        guard isFinished || end + Self.framesPerSecond <= count else { return nil }
        return (end, quiet, ending)
    }

    private static func longestPause(_ words: [TinyASRText.Word]) -> Int? {
        var longest: Int?
        var length = 0.0
        for index in words.indices.dropLast() where words[index + 1].start - words[index].end > length {
            length = words[index + 1].start - words[index].end
            longest = index
        }
        return longest
    }

    /// The segment of a piece's words.
    private func timed(_ words: [TinyASRText.Word]) -> Segment {
        let units = TinyASRText.units(of: words, language)
        let times = TinyASRText.times(
            of: units,
            after: Double(boundary) / Double(Self.sampleRate),
            isSpeech: isSpeech
        )
        func sample(_ time: Double) -> Int { Int((time * Double(Self.sampleRate)).rounded()) }
        // A word can start a little before its piece, because the piece before ends between words.
        let first = max(
            min(times.first.map { sample($0.lowerBound) } ?? 0, piece.start * Self.frameLength),
            boundary
        )
        let end = times.last.map { sample($0.upperBound) } ?? first
        let range = first ..< max(first, min(end, sampleCount))
        let output = zip(units, times).map { unit, time in
            var unit = unit
            unit.text = TinyASRText.showingQuotes(unit.text, language)
            return Word(
                text: unit.string,
                samples: (sample(time.lowerBound) ..< sample(time.upperBound)).clamped(to: range),
                joinsPrevious: unit.joinsPrevious
            )
        }
        return Segment(words: output, samples: range)
    }

    // MARK: Encoding

    /// Encodes frames of the audio without their long pauses.
    private func encode(from start: Int, to end: Int, addsTail: Bool) throws -> Encoding? {
        let frames = Self.framesToKeep(count: end - start) { isSpeech(start + $0) == true }
        var input: [Float] = []
        input.reserveCapacity(frames.count * Self.frameLength + Self.tailSamples)
        for frame in frames { input += audio(start + frame, start + frame + 1) }
        if addsTail { input += [Float](repeating: 0, count: Self.tailSamples) }
        return try encode(input).map { Encoding(frames: frames.map { start + $0 }, values: $0) }
    }

    private func encode(_ samples: [Float]) throws -> [Float]? {
        let input = features.compute(samples)
        guard input.count >= Self.minimumFeatureFrames * TinyASRFeatures.binCount else { return nil }
        return try networks.encoder.encode(input)
    }

    private func turnProbability(_ encoded: [Float]?) throws -> Float? {
        guard let encoded, let turnDetector = networks.turnDetector else { return nil }
        return try turnDetector.probability(encoded, transducer: networks.transducer)
    }

    /// The frames that remain when the silence before the first speech is cut to 1 second,
    /// and each pause of more than 1.6 seconds to 0.8 seconds at both of its ends.
    static func framesToKeep(count: Int, isSpeech: (Int) -> Bool) -> [Int] {
        var kept: [Int] = []
        var hasSpeech = false
        var start = 0
        while start < count {
            if isSpeech(start) {
                kept.append(start)
                hasSpeech = true
                start += 1
                continue
            }
            var end = start
            while end < count, !isSpeech(end) { end += 1 }
            for frame in start ..< end {
                let isNearEdge =
                    hasSpeech
                    ? end - start <= 40 || frame - start < 20 || end - frame <= 20
                    : end - frame <= 25
                if isNearEdge || end == count && frame - start < 20 { kept.append(frame) }
            }
            start = end
        }
        return kept
    }

    // MARK: Audio

    private func audio(_ start: Int, _ end: Int) -> [Float] {
        let upper = min((end - baseFrame) * Self.frameLength, samples.count)
        return Array(samples[min((start - baseFrame) * Self.frameLength, upper) ..< upper])
    }

    private func isSpeech(_ frame: Int) -> Bool? {
        let index = frame - baseFrame
        return hearings.indices.contains(index) ? hearings[index].isSpeech : nil
    }

    /// Reads audio up to a frame with the voice detector.
    private func hear(to frame: Int) {
        let base = baseFrame * Self.frameLength
        while baseFrame + hearings.count < min(frame, frameCount) {
            let end = (baseFrame + hearings.count + 1) * Self.frameLength
            var hearing = hearings.last ?? firstHearing
            while hearing.samples + SileroVoiceDetector.chunkLength <= end {
                let start = hearing.samples - base
                let probability = networks.voiceDetector.probability(
                    of: samples[start ..< start + SileroVoiceDetector.chunkLength],
                    state: &hearing.state
                )
                hearing.isSpeech =
                    probability > networks.configuration.speechStart
                    || hearing.isSpeech && probability > networks.configuration.speechEnd
                hearing.samples += SileroVoiceDetector.chunkLength
            }
            hearings.append(hearing)
        }
    }

    private func firstSpeech(from start: Int) -> Int? {
        var frame = start
        while frame < frameCount {
            if frame >= baseFrame + hearings.count { hear(to: frame + 10 * Self.framesPerSecond) }
            if isSpeech(frame) == true { return frame }
            frame += 1
        }
        return nil
    }

    /// Discards the audio that no later piece can read.
    private func discardOldAudio() {
        // The detector reads chunks that do not end with a frame, so it can still need the last frame.
        let heard = (hearings.last ?? firstHearing).samples / Self.frameLength
        let keep = min(piece.start - max(piece.context, Self.maximumContext), heard)
        let count = min(keep - baseFrame, hearings.count)
        guard count > 0 else { return }
        firstHearing = hearings[count - 1]
        samples.removeFirst(count * Self.frameLength)
        hearings.removeFirst(count)
        baseFrame += count
    }
}
