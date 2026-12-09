import AVFoundation
import CoreMedia
import Foundation
import Speech
import Synchronization

/// Sends one module's input to an OpenAI-compatible server, one segment per request,
/// and publishes one final result per segment that has text.
///
/// Each segment is removed from the input once and becomes one upload,
/// which the executor owns until it publishes or fails.
/// Uploads run one at a time, in source order.
/// Analysis and finalization wait for uploads, and a cancelled wait does not cancel them,
/// so that a cancelled finalization neither loses a segment nor stops the ones after it.
/// Only ``cancel()`` cancels uploads.
/// When an upload fails, analysis throws its error at once, also while it waits for input,
/// so that the analyzer fails the session without more input or another call.
actor OpenAIExecutor: SpeechRecognitionExecutor {
    /// A segment's upload and publication.
    private struct Upload {
        let id: Int
        let range: CMTimeRange
        let task: Task<Void, any Error>
    }

    let model: OpenAISpeechModel
    private let client: OpenAITranscriptionClient
    private var results: SpeechRecognitionResultSink?
    /// Input that no upload covers yet.
    private var audio: SegmentedAudio
    /// Whether requests ask for word times.
    private var timesWords = false
    /// The prompt from the analysis context's contextual strings.
    private var prompt: String?
    /// The last character of the latest published text, for spacing between results.
    private var lastCharacter: Character?
    /// Whether the latest response ended with whitespace, which separates it from the next.
    private var endsWithSeparator = false
    /// The uploads that have not finished, in source order.
    private var uploads: [Upload] = []
    /// The latest upload, which the next one waits for.
    private var latest: Task<Void, any Error>?
    private var nextID = 0
    /// The error of the first upload that failed; no upload is sent after it.
    private var failure: (any Error)?
    /// Tells the running analysis about the first upload that fails.
    private var failureSignal: FailureSignal?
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

    /// Analysis throws the error of the first upload that fails, when the upload fails,
    /// and ends when the input ends and the uploads finish.
    ///
    /// Analysis ends without an error after ``cancel()``, which the analyzer also calls
    /// when it finishes after a time while an upload holds analysis back:
    /// the analyzer has ended the input then, and nothing failed.
    func analyze(_ input: SpeechAnalysisInput, results: SpeechRecognitionResultSink) async throws {
        self.results = results
        let signal = FailureSignal()
        if let failure { signal.fail(failure) }
        failureSignal = signal
        defer { failureSignal = nil }
        do {
            // The input ends first, or an upload fails first and cancels reading the input.
            try await withThrowingTaskGroup(of: Void.self) { group in
                group.addTask { try await self.analyzeInput(input) }
                group.addTask { try await signal.wait() }
                try await group.next()
                group.cancelAll()
            }
        } catch {
            if cancelled { return }
            throw error
        }
    }

    private func analyzeInput(_ input: SpeechAnalysisInput) async throws {
        for try await buffer in input {
            guard !cancelled else { return }
            if let failure { throw failure }
            // A gap in the input ends the current segment.
            if audio.startsAfterGap(buffer) {
                try await wait(for: enqueueSegments(before: audio.end))
            }
            try audio.append(buffer)
            // Waiting for each upload keeps one request at a time and holds back input.
            while let segment = audio.removeCompleteSegment() {
                try await wait(for: enqueue(segment))
            }
        }
        // An upload that a finalization started can still fail.
        try await wait(for: latest)
    }

    /// Sends the segments through a time, and waits until the results of every segment
    /// that starts at or before it are published, including segments already in flight.
    func finalize(through time: CMTime) async throws {
        guard !cancelled else { return }
        if let failure { throw failure }
        // Finalization is inclusive, so finalize through the sample after `time`.
        _ = enqueueSegments(before: time + SegmentedAudio.time(1))
        // Uploads publish in order, so the last one through `time` is the last to wait for.
        try await wait(for: uploads.last { $0.range.start <= time }?.task)
    }

    /// Enqueues the uploads of the buffered segments before a time, and returns the last one.
    private func enqueueSegments(before time: CMTime) -> Task<Void, any Error>? {
        var last: Task<Void, any Error>?
        while let segment = audio.removeSegment(before: time) { last = enqueue(segment) }
        return last
    }

    /// Starts a segment's upload after the uploads before it.
    private func enqueue(_ segment: SegmentedAudio.Segment) -> Task<Void, any Error> {
        let previous = latest
        let id = nextID
        nextID += 1
        let task = Task {
            defer { self.uploads.removeAll { $0.id == id } }
            _ = await previous?.result
            do {
                try await self.send(segment)
            } catch {
                self.record(error)
                throw error
            }
        }
        latest = task
        uploads.append(Upload(id: id, range: segment.range, task: task))
        return task
    }

    /// Records the first upload error, other than cancellation, and tells analysis about it.
    private func record(_ error: any Error) {
        guard !(error is CancellationError), failure == nil else { return }
        failure = error
        failureSignal?.fail(error)
    }

    /// Waits for an upload; cancelling the caller ends the wait but not the upload.
    private func wait(for upload: Task<Void, any Error>?) async throws {
        guard let upload else { return }
        let waiter = CancellableWait()
        try await withTaskCancellationHandler {
            try await waiter.wait(for: upload)
        } onCancel: {
            waiter.cancel()
        }
    }

    private func send(_ segment: SegmentedAudio.Segment) async throws {
        if let failure { throw failure }
        guard !cancelled else { throw CancellationError() }
        // Servers reject audio shorter than 0.1 seconds, which holds no word.
        guard segment.samples.count >= AudioSegmenter.windowSamples else { return }
        let transcription = try await client.transcribe(
            segment.samples,
            prompt: prompt,
            timesWords: timesWords
        )
        guard !cancelled, let results else { throw CancellationError() }
        let response = transcription.text
        let text = response.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let first = text.first, let last = text.last else {
            // A response of whitespace alone still separates the texts around it.
            if !response.isEmpty { endsWithSeparator = true }
            return
        }
        // A separator that a response sends at the boundary is kept;
        // otherwise, texts are separated unless the boundary is in an unspaced script.
        let separated =
            lastCharacter.map { previous in
                endsWithSeparator || response.first?.isWhitespace == true
                    || !(OpenAIWordTiming.isUnspaced(previous) || OpenAIWordTiming.isUnspaced(first))
            } ?? false
        lastCharacter = last
        endsWithSeparator = response.last?.isWhitespace == true
        var attributed = AttributedString(separated ? " " : "")
        attributed += OpenAIWordTiming.attributedText(
            text,
            words: transcription.words ?? [],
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
        for upload in uploads { upload.task.cancel() }
        results = nil
        audio.removeAll()
    }
}

/// Waits until an upload fails, and throws its error.
/// Cancelling the waiter ends the wait without an error.
final class FailureSignal: Sendable {
    private enum State {
        case idle
        case waiting(CheckedContinuation<Void, any Error>)
        case failed(any Error)
        case stopped
    }

    private let state = Mutex(State.idle)

    func wait() async throws {
        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                state.withLock { state in
                    switch state {
                    case .idle: state = .waiting(continuation)
                    case .failed(let error): continuation.resume(throwing: error)
                    case .waiting, .stopped: continuation.resume()
                    }
                }
            }
        } onCancel: {
            let continuation = state.withLock { state -> CheckedContinuation<Void, any Error>? in
                switch state {
                case .idle:
                    state = .stopped
                    return nil
                case .waiting(let continuation):
                    state = .stopped
                    return continuation
                case .failed, .stopped: return nil
                }
            }
            continuation?.resume()
        }
    }

    func fail(_ error: any Error) {
        let continuation = state.withLock { state -> CheckedContinuation<Void, any Error>? in
            switch state {
            case .idle:
                state = .failed(error)
                return nil
            case .waiting(let continuation):
                state = .failed(error)
                return continuation
            case .failed, .stopped: return nil
            }
        }
        continuation?.resume(throwing: error)
    }
}

/// Waits for a task's result, until the waiter is cancelled.
/// Cancelling the waiter resumes it with `CancellationError` and does not cancel the task.
final class CancellableWait: Sendable {
    private enum State {
        case idle
        case waiting(CheckedContinuation<Void, any Error>)
        case done
    }

    private let state = Mutex(State.idle)

    func wait(for task: Task<Void, any Error>) async throws {
        try await withCheckedThrowingContinuation { continuation in
            let started = state.withLock { state -> Bool in
                guard case .idle = state else { return false }
                state = .waiting(continuation)
                return true
            }
            guard started else {
                continuation.resume(throwing: CancellationError())
                return
            }
            Task { [self] in resume(with: await task.result) }
        }
    }

    func cancel() { resume(with: .failure(CancellationError())) }

    private func resume(with result: Result<Void, any Error>) {
        let continuation = state.withLock { state -> CheckedContinuation<Void, any Error>? in
            defer { state = .done }
            if case .waiting(let continuation) = state { return continuation }
            return nil
        }
        continuation?.resume(with: result)
    }
}

/// Puts the times of a server's words on the matching runs of its text.
///
/// Servers return words without the punctuation of the text,
/// so each word is found in the text after the previous match.
enum OpenAIWordTiming {
    /// How many words of the text a match can skip, such as words that the server
    /// wrote differently in `text` and in `words`.
    /// Each word that did not match since the last match allows two more,
    /// so that matching catches up after a run of words that differ.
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
    /// does not start or end inside a word of a script that separates words with spaces,
    /// and skips at most ``maximumSkippedWords`` words of the text,
    /// and two more for each word that did not match since the last match.
    static func matches(of words: [String], in text: String) -> [Range<String.Index>?] {
        var cursor = text.startIndex
        var misses = 0
        return words.map { word in
            let word = word.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !word.isEmpty else { return nil }
            let skippable = maximumSkippedWords + 2 * misses
            var start = cursor
            while let match = text.range(
                of: word,
                options: [.caseInsensitive, .diacriticInsensitive, .widthInsensitive],
                range: start ..< text.endIndex
            ) {
                guard wordCount(text[cursor ..< match.lowerBound]) <= skippable else { break }
                if isBoundary(in: text, at: match.lowerBound),
                    isBoundary(in: text, at: match.upperBound)
                {
                    cursor = match.upperBound
                    misses = 0
                    return match
                }
                start = text.index(after: match.lowerBound)
            }
            misses += 1
            return nil
        }
    }

    /// Whether a match can start or end at an index: not between two letters or digits
    /// unless one of them is in a script that does not separate words with spaces.
    private static func isBoundary(in text: String, at index: String.Index) -> Bool {
        guard index > text.startIndex, index < text.endIndex else { return true }
        let before = text[text.index(before: index)]
        let after = text[index]
        guard isWordCharacter(before), isWordCharacter(after) else { return true }
        return isUnspaced(before) || isUnspaced(after)
    }

    /// Whether a character is in a script that writes words without spaces between them:
    /// Chinese, Japanese, Thai, Lao, Khmer, Myanmar, or Tibetan.
    static func isUnspaced(_ character: Character) -> Bool {
        character.unicodeScalars.contains { scalar in
            switch scalar.value {
            case 0x0E00 ... 0x0EFF,  // Thai and Lao
                0x0F00 ... 0x0FFF,  // Tibetan
                0x1000 ... 0x109F, 0xAA60 ... 0xAA7F, 0xA9E0 ... 0xA9FF,  // Myanmar
                0x1780 ... 0x17FF, 0x19E0 ... 0x19FF,  // Khmer
                0x3000 ... 0x303F,  // CJK symbols and punctuation
                0x3040 ... 0x30FF, 0x31F0 ... 0x31FF,  // Hiragana and katakana
                0x3400 ... 0x4DBF, 0x4E00 ... 0x9FFF, 0xF900 ... 0xFAFF,  // CJK ideographs
                0x20000 ... 0x323AF,
                0xFF66 ... 0xFF9F:  // Half-width katakana
                true
            default: false
            }
        }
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
    /// or `nil` when its times are missing, are not finite, or end before they start.
    private static func time(
        of word: OpenAITranscriptionClient.Transcription.Word,
        in duration: CMTime
    ) -> (start: CMTime, end: CMTime)? {
        guard let start = word.start, let end = word.end, start.isFinite, end.isFinite,
            end >= start
        else { return nil }
        func clamped(_ seconds: Double) -> CMTime {
            let time = CMTime(
                seconds: seconds,
                preferredTimescale: CMTimeScale(AudioSegmenter.sampleRate)
            )
            return min(max(time, .zero), duration)
        }
        return (clamped(start), clamped(end))
    }
}
