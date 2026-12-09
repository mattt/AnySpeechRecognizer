import AVFoundation
import CoreMedia
import Foundation
import Speech

/// Sends one module's input to an OpenAI-compatible server, one segment per request,
/// and publishes one final result per segment that has text.
actor OpenAIExecutor: SpeechRecognitionExecutor {
    let model: OpenAISpeechModel
    private let client: OpenAITranscriptionClient
    private var results: SpeechRecognitionResultSink?
    /// Input that no request covers yet.
    private var audio: SegmentedAudio
    /// Whether requests ask for word times.
    private var timesWords = false
    /// The prompt from the analysis context's contextual strings.
    private var prompt: String?
    /// The last character of the latest published text, for spacing between results.
    private var lastCharacter: Character?
    /// The request and publication of the latest segment.
    /// Each waits for the one before it, so that requests go one at a time in source order.
    private var latest: Task<Void, any Error>?
    private var cancelled = false

    init(model: OpenAISpeechModel) {
        self.model = model
        client = model.client
        audio = SegmentedAudio(
            segmenter: AudioSegmenter(
                maximumSamples: model.maximumSegmentSamples,
                minimumSamples: 4 * AudioSegmenter.sampleRate
            )
        )
    }

    /// The end of the latest appended buffer, for tests.
    var inputEnd: CMTime? { audio.inputEnd }

    /// The prompt of the next request, for tests.
    var currentPrompt: String? { prompt }

    func prepare(_ preparation: SpeechRecognitionPreparation) async throws {
        guard case .transcription(let configuration) = preparation.request else {
            throw SpeechRecognitionError.unsupportedConfiguration(
                "OpenAISpeechModel does not support DictationTranscriber."
            )
        }
        try preparation.request.validate(for: model.capabilities)
        let format = preparation.audioFormat
        guard format.sampleRate == 16_000, format.channelCount == 1,
            format.commonFormat == .pcmFormatFloat32, !format.isInterleaved
        else {
            throw SpeechRecognitionError.unsupportedConfiguration(
                "OpenAISpeechModel requires 16 kHz mono Float32 input."
            )
        }
        try model.validateOptions()
        guard !cancelled else { throw CancellationError() }
        timesWords = configuration.attributeOptions.contains(.audioTimeRange)
        prompt = Self.prompt(from: preparation.context)
    }

    func prepare(
        request: SpeechRecognitionRequest,
        format: AVAudioFormat,
        context: AnalysisContext
    ) async throws {
        try await prepare(.init(request: request, audioFormat: format, context: context))
    }

    /// Uses the new contextual strings as the prompt of later requests.
    func setContext(_ context: AnalysisContext) async throws {
        prompt = Self.prompt(from: context)
    }

    /// The contextual strings, in the order of their tags, separated by commas,
    /// or `nil` when there are none.
    static func prompt(from context: AnalysisContext) -> String? {
        let strings = context.contextualStrings
            .sorted { $0.key.rawValue < $1.key.rawValue }
            .flatMap(\.value)
            .filter { !$0.isEmpty }
        return strings.isEmpty ? nil : strings.joined(separator: ", ")
    }

    func analyze(_ input: SpeechAnalysisInput, results: SpeechRecognitionResultSink) async throws {
        self.results = results
        for try await buffer in input {
            guard !cancelled else { throw CancellationError() }
            // A gap in the input ends the current segment.
            if audio.startsAfterGap(buffer) { try await transcribe(before: audio.end) }
            try audio.append(buffer)
            while let segment = audio.removeCompleteSegment() { try await transcribe(segment) }
        }
    }

    func finalize(through time: CMTime) async throws {
        guard !cancelled else { return }
        // Finalization is inclusive, so finalize through the sample after `time`.
        try await transcribe(before: time + SegmentedAudio.time(1))
    }

    private func transcribe(before time: CMTime) async throws {
        while let segment = audio.removeSegment(before: time) { try await transcribe(segment) }
    }

    /// Sends a segment after the segments before it, and publishes its text.
    ///
    /// The segment is removed from the input before the request suspends the executor,
    /// so that another call does not send the same samples again.
    private func transcribe(_ segment: SegmentedAudio.Segment) async throws {
        guard !cancelled else { throw CancellationError() }
        let previous = latest
        let task = Task {
            try await withTaskCancellationHandler {
                try await previous?.value
            } onCancel: {
                previous?.cancel()
            }
            try await self.send(segment)
        }
        latest = task
        try await withTaskCancellationHandler {
            try await task.value
        } onCancel: {
            task.cancel()
        }
    }

    private func send(_ segment: SegmentedAudio.Segment) async throws {
        // Servers reject audio shorter than 0.1 seconds, which holds no word.
        guard segment.samples.count >= AudioSegmenter.windowSamples else { return }
        guard !cancelled else { throw CancellationError() }
        let transcription = try await client.transcribe(
            segment.samples,
            prompt: prompt,
            timesWords: timesWords
        )
        guard !cancelled, let results else { throw CancellationError() }
        let text = transcription.text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let first = text.first else { return }
        let separated =
            lastCharacter.map { QwenExecutor.needsSpace(between: $0, and: first) } ?? false
        lastCharacter = text.last
        var attributed = AttributedString(separated ? " " : "")
        attributed += OpenAIWordTiming.attributedText(
            text,
            words: timesWords ? transcription.words ?? [] : [],
            range: segment.range
        )
        try await results.emit(
            SpeechRecognitionResult(
                text: attributed,
                range: segment.range,
                resultsFinalizationTime: segment.range.end
            )
        )
    }

    func cancel() async {
        cancelled = true
        latest?.cancel()
        results = nil
        audio.removeAll()
    }
}

/// Puts the times of a server's words on the matching runs of its text.
///
/// Servers return words without the punctuation of the text,
/// so each word is found in the text after the previous match.
enum OpenAIWordTiming {
    /// How many words of the text a match can skip, such as words that the server
    /// wrote differently in `text` and in `words`.
    static let maximumSkippedWords = 3

    /// The text with the time of each word that matches it, on the source timeline.
    /// A word that does not match keeps its text without a time, and so does a word
    /// whose time is invalid or starts before the time of the word before it.
    static func attributedText(
        _ text: String,
        words: [OpenAITranscriptionClient.Transcription.Word],
        range: CMTimeRange
    ) -> AttributedString {
        var attributed = AttributedString()
        var end = text.startIndex
        var lastStart = CMTime.zero
        for (word, match) in zip(words, matches(of: words.map(\.word), in: text)) {
            guard let match, let time = time(of: word, in: range.duration),
                time.start >= lastStart
            else { continue }
            lastStart = time.start
            attributed += AttributedString(text[end ..< match.lowerBound])
            var run = AttributedString(text[match])
            run[AttributeScopes.SpeechAttributes.TimeRangeAttribute.self] = CMTimeRange(
                start: range.start + time.start,
                end: range.start + time.end
            )
            attributed += run
            end = match.upperBound
        }
        attributed += AttributedString(text[end...])
        return attributed
    }

    /// The range of each word in the text, in order, or `nil` for a word that does not match.
    ///
    /// A match ignores case, diacritics, and width,
    /// does not start or end inside a word of a spaced script,
    /// and skips at most ``maximumSkippedWords`` words of the text.
    static func matches(of words: [String], in text: String) -> [Range<String.Index>?] {
        var cursor = text.startIndex
        return words.map { word in
            let word = word.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !word.isEmpty else { return nil }
            var start = cursor
            while let match = text.range(
                of: word,
                options: [.caseInsensitive, .diacriticInsensitive, .widthInsensitive],
                range: start ..< text.endIndex
            ) {
                guard wordCount(text[cursor ..< match.lowerBound]) <= maximumSkippedWords else {
                    break
                }
                if isBoundary(in: text, at: match.lowerBound),
                    isBoundary(in: text, at: match.upperBound)
                {
                    cursor = match.upperBound
                    return match
                }
                start = text.index(after: match.lowerBound)
            }
            return nil
        }
    }

    /// Whether a match can start or end at an index: not between two letters or digits
    /// of a script that separates words with spaces.
    private static func isBoundary(in text: String, at index: String.Index) -> Bool {
        guard index > text.startIndex, index < text.endIndex else { return true }
        let before = text[text.index(before: index)]
        let after = text[index]
        guard isWordCharacter(before), isWordCharacter(after) else { return true }
        return !QwenExecutor.needsSpace(between: before, and: after)
    }

    private static func isWordCharacter(_ character: Character) -> Bool {
        character.isLetter || character.isNumber
    }

    /// The number of runs of letters and digits.
    private static func wordCount(_ text: Substring) -> Int {
        var count = 0
        var inWord = false
        for character in text {
            let isWord = isWordCharacter(character)
            if isWord, !inWord { count += 1 }
            inWord = isWord
        }
        return count
    }

    /// A word's time from the segment's start, clamped to the segment,
    /// or `nil` when its times are not finite or end before they start.
    private static func time(
        of word: OpenAITranscriptionClient.Transcription.Word,
        in duration: CMTime
    ) -> (start: CMTime, end: CMTime)? {
        guard word.start.isFinite, word.end.isFinite, word.end >= word.start else { return nil }
        func clamped(_ seconds: Double) -> CMTime {
            let time = CMTime(
                seconds: seconds,
                preferredTimescale: CMTimeScale(AudioSegmenter.sampleRate)
            )
            return min(max(time, .zero), duration)
        }
        return (clamped(word.start), clamped(word.end))
    }
}
