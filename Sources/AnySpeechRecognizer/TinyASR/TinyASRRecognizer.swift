import Foundation

/// Transcribes 16 kHz audio sentence by sentence with a TinyASR pack.
///
/// The segmentation follows TinyASR's `src/file.rs`. A piece of audio starts at the end of the piece
/// before. It ends at a pause where the end-of-turn head finds that the speaker has finished, after
/// 3 seconds of silence, or 20 seconds after its first speech. A piece that ends at the limit keeps its
/// words up to the last sentence end, or up to its longest pause, and the next piece decodes the rest
/// again after some earlier audio.
///
/// One part differs from the reference, so that the transcript does not depend on how the audio is
/// divided into buffers. A piece starts at most 1 second before its first speech, but the reference
/// drops the silence that it has received, up to the end of a buffer.
///
/// Append samples, and call ``next()`` until it returns `nil`. For live input, ``openSegment()`` then gives
/// the words so far of the piece that has not ended. It decodes the piece again as the audio grows, as
/// the reference's `src/session.rs` does, and it does not change what ``next()`` returns.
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

    /// The samples from `baseFrame` on.
    private var samples: [Float] = []
    /// Whether each frame from `baseFrame` on has speech, as far as the detector has read.
    private var speech: [Bool] = []
    private var baseFrame = 0
    private(set) var isFinished = false
    private var voiceState: SileroVoiceDetector.State
    private var isInSpeech = false
    /// The number of samples that the voice detector has read.
    private var heardSamples = 0
    /// The frame at which the next piece starts.
    private var pieceStart = 0
    /// The earlier frames that the next piece also reads.
    private var context = 0
    /// The frame up to which the head has been asked for the current piece.
    private var askedFrame = 0
    /// Whether the last words ended a sentence.
    var endedSentence: Bool
    /// The end of the last word, in seconds.
    private var lastEnd = 0.0
    /// The end of the last segment, in samples.
    private var segmentEnd = 0
    /// The frame up to which the open piece has been decoded.
    private var openEnd = 0
    /// The new frames that the open piece waits for, so that decoding it takes a third of the time at most.
    private var openInterval = 0
    /// The number of samples in the audio, without the silence that fills its last frame.
    private(set) var sampleCount = 0

    /// Creates a recognizer for the start of a recording, or for audio that follows other audio.
    /// - Parameter endedSentence: Whether the audio starts a sentence, whose first word is capitalized.
    init(networks: Networks, endedSentence: Bool = true) {
        self.networks = networks
        self.endedSentence = endedSentence
        voiceState = networks.voiceDetector.initialState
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
    /// Returns `nil` and changes nothing if a segment already covers the samples up to that point
    /// or if they are silent, because then nothing remains to be read before it.
    func finish(at count: Int) -> [Float]? {
        guard !isFinished, count > max(pieceStart * Self.frameLength, segmentEnd) else { return nil }
        let kept = count - baseFrame * Self.frameLength
        var rest: [Float] = []
        if kept < samples.count {
            rest = Array(samples[kept...])
            samples.removeSubrange(kept...)
            sampleCount = count
            speech.removeSubrange(min(kept / Self.frameLength, speech.count)...)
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
    /// Call this method after ``next()`` returns `nil`. Later calls and ``next()`` can change the words.
    func openSegment() throws -> Segment? {
        let count = frameCount
        guard !isFinished, count - max(openEnd, pieceStart) >= max(Self.refresh, openInterval) else {
            return nil
        }
        hear(to: count)
        let recent = (count - Self.onset ..< count).map { isSpeech($0) == true }
        guard let first = firstSpeech(from: pieceStart),
            (max(openEnd, first) ..< count).contains(where: { isSpeech($0) == true }),
            recent.last == false || recent.allSatisfy({ $0 })
        else { return nil }
        let clock = ContinuousClock()
        let began = clock.now
        let start = max(pieceStart - context, baseFrame, context == 0 ? first - Self.leadingSilence : 0)
        guard let encoding = try encode(from: start, to: count, addsTail: true) else { return nil }
        var words = try words(encoding)
        openEnd = count
        let seconds = (clock.now - began) / .seconds(1)
        openInterval = Int((2 * seconds * Double(Self.framesPerSecond)).rounded(.up))
        guard !words.isEmpty else { return nil }
        if endedSentence { words[0].text = TinyASRText.capitalized(words[0].text) }
        let segment = timed(TinyASRText.balancingQuotes(words)).segment
        return segment.samples.isEmpty ? nil : segment
    }

    // MARK: Pieces

    private enum Piece {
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

    private func decodePiece() throws -> Piece {
        try Task.checkCancellation()
        let count = frameCount
        guard let first = firstSpeech(from: pieceStart) else {
            if !isFinished, context == 0 {
                // Earlier silence is not read again.
                pieceStart = max(pieceStart, count - Self.leadingSilence)
                askedFrame = 0
                discardOldAudio()
            }
            return .needsAudio
        }
        if context == 0 { pieceStart = max(pieceStart, first - Self.leadingSilence) }
        guard let (end, quiet, ending) = try findEnd(first: first) else { return .needsAudio }
        let encoding: Encoding?
        var heardUntil: Double?
        if case .finished(let turn?, let time) = ending {
            encoding = turn
            heardUntil = time
        } else {
            encoding = try encode(from: max(pieceStart - context, baseFrame), to: end, addsTail: true)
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
        var next = end
        var nextContext = 0
        if case .limit = ending, words.count >= 2 {
            let candidates = words.dropLast()
            let kept: Int
            if let sentence = candidates.lastIndex(where: { TinyASRText.endsSentence($0.text, language) }) {
                kept = sentence
                nextContext = Self.framesPerSecond
            } else {
                kept = Self.longestPause(words) ?? words.count - 2
                nextContext = Self.maximumContext
            }
            let middle = (words[kept].end + words[kept + 1].start) / 2
            next = Int(middle / TinyASRText.frameDuration + 0.5)
            words.removeSubrange((kept + 1)...)
        } else if let last = words.indices.last {
            switch ending {
            case .finished, .silence:
                words[last].text = TinyASRText.closed(words[last].text, language)
            case .audio where TinyASRText.isOpen(words[last].text, language):
                let start = max(pieceStart, end - Self.maximumTurn)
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
        defer {
            pieceStart = max(next, pieceStart + 1)
            openEnd = pieceStart
            context = nextContext
            askedFrame = 0
            discardOldAudio()
        }
        guard let last = words.last else { return .silent }
        if endedSentence { words[0].text = TinyASRText.capitalized(words[0].text) }
        endedSentence = TinyASRText.endsSentence(last.text, language)
        let (segment, wordsEnd) = timed(TinyASRText.balancingQuotes(words))
        lastEnd = wordsEnd
        segmentEnd = segment.samples.upperBound
        return .segment(segment)
    }

    /// The words of an encoded piece, without those of its context.
    private func words(_ encoding: Encoding) throws -> [TinyASRText.Word] {
        let start = Double(pieceStart) * TinyASRText.frameDuration - 0.02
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
            guard end > askedFrame,
                (end ..< min(end + Self.pause, count)).allSatisfy({ isSpeech($0) != true })
            else { continue }
            askedFrame = end
            let encoding =
                context == 0
                ? try encode(from: pieceStart, to: end, addsTail: false)
                : try encode(audio(max(pieceStart, end - Self.maximumTurn), end)).map {
                    Encoding(frames: [], values: $0)
                }
            guard let encoding,
                try turnDetector.probability(encoding.values, transducer: networks.transducer) > 0.5
            else { continue }
            let time = Double(end) * TinyASRText.frameDuration
            finished =
                context == 0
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

    /// The segment of a piece's words, and the end of its last word in seconds.
    private func timed(_ words: [TinyASRText.Word]) -> (segment: Segment, end: Double) {
        let units = TinyASRText.units(of: words, language)
        let times = TinyASRText.times(of: units, after: lastEnd, isSpeech: isSpeech)
        let end = times.last?.upperBound ?? lastEnd
        func sample(_ time: Double) -> Int { Int((time * Double(Self.sampleRate)).rounded()) }
        // A word can start a little before its piece, because the piece before ends between words.
        let first = min(times.first.map { sample($0.lowerBound) } ?? 0, pieceStart * Self.frameLength)
        let range = max(first, segmentEnd) ..< max(first, segmentEnd, min(sample(end), sampleCount))
        let output = zip(units, times).map { unit, time in
            var unit = unit
            unit.text = TinyASRText.showingQuotes(unit.text, language)
            return Word(
                text: unit.string,
                samples: (sample(time.lowerBound) ..< sample(time.upperBound)).clamped(to: range),
                joinsPrevious: unit.joinsPrevious
            )
        }
        return (Segment(words: output, samples: range), end)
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
        speech.indices.contains(frame - baseFrame) ? speech[frame - baseFrame] : nil
    }

    /// Reads audio up to a frame with the voice detector.
    private func hear(to frame: Int) {
        let base = baseFrame * Self.frameLength
        while baseFrame + speech.count < min(frame, frameCount) {
            let end = (baseFrame + speech.count + 1) * Self.frameLength
            while heardSamples + SileroVoiceDetector.chunkLength <= end {
                let start = heardSamples - base
                let probability = networks.voiceDetector.probability(
                    of: samples[start ..< start + SileroVoiceDetector.chunkLength],
                    state: &voiceState
                )
                isInSpeech =
                    probability > networks.configuration.speechStart
                    || isInSpeech && probability > networks.configuration.speechEnd
                heardSamples += SileroVoiceDetector.chunkLength
            }
            speech.append(isInSpeech)
        }
    }

    private func firstSpeech(from start: Int) -> Int? {
        var frame = start
        while frame < frameCount {
            if frame >= baseFrame + speech.count { hear(to: frame + 10 * Self.framesPerSecond) }
            if isSpeech(frame) == true { return frame }
            frame += 1
        }
        return nil
    }

    /// Discards the audio that no later piece can read.
    private func discardOldAudio() {
        let keep = min(
            pieceStart - max(context, Self.maximumContext),
            heardSamples / Self.frameLength
        )
        let count = min(keep - baseFrame, speech.count)
        guard count > 0 else { return }
        samples.removeFirst(count * Self.frameLength)
        speech.removeFirst(count)
        baseFrame += count
    }
}
