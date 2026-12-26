import AVFoundation
import CoreMedia
import Foundation
import Speech
import Synchronization

/// Sends one module's input to a hosted model's server, one segment per request,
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
actor HostedTranscriptionExecutor<Model: HostedSpeechModel>: SpeechRecognitionExecutor {
    /// A segment's upload and publication.
    private struct Upload {
        let id: Int
        let range: CMTimeRange
        let task: Task<Void, any Error>
    }

    let model: Model
    private let client: Model.Client
    private var results: SpeechRecognitionResultSink?
    /// Input that no upload covers yet.
    private var audio: SegmentedAudio
    /// Whether requests ask for word times.
    private var timesWords = false
    /// The analysis context's contextual strings, which later requests send.
    private(set) var contextualStrings: [String] = []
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

    init(model: Model) {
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

    func prepare(_ preparation: SpeechRecognitionPreparation) async throws {
        guard case .transcription(let configuration) = preparation.request else {
            throw SpeechRecognitionError.unsupportedConfiguration(
                "\(Model.self) does not support DictationTranscriber."
            )
        }
        try preparation.request.validate(for: model.capabilities)
        let format = preparation.audioFormat
        guard format.sampleRate == 16_000, format.channelCount == 1,
            format.commonFormat == .pcmFormatFloat32, !format.isInterleaved
        else {
            throw SpeechRecognitionError.unsupportedConfiguration(
                "\(Model.self) requires 16 kHz mono Float32 input."
            )
        }
        try model.validateOptions()
        guard !cancelled else { throw CancellationError() }
        timesWords = configuration.attributeOptions.contains(.audioTimeRange)
        contextualStrings = try contextualStrings(in: preparation.context)
    }

    /// Uses the new contextual strings in later requests.
    func setContext(_ context: AnalysisContext) async throws {
        contextualStrings = try contextualStrings(in: context)
    }

    /// The contextual strings that are not empty, in the order of their tags.
    /// - Throws: An error if the model cannot send them.
    private func contextualStrings(in context: AnalysisContext) throws -> [String] {
        let strings = context.contextualStrings
            .sorted { $0.key.rawValue < $1.key.rawValue }
            .flatMap(\.value)
            .filter { !$0.isEmpty }
        try model.validate(contextualStrings: strings)
        return strings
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
        try await CancellableWait.value(of: upload)
    }

    private func send(_ segment: SegmentedAudio.Segment) async throws {
        if let failure { throw failure }
        guard !cancelled else { throw CancellationError() }
        // Servers reject audio shorter than 0.1 seconds, which holds no word.
        guard segment.samples.count >= AudioSegmenter.windowSamples else { return }
        let transcription = try await client.transcribe(
            segment.samples,
            contextualStrings: contextualStrings,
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
                    || TextSpacing.needsSpace(between: previous, and: first)
            } ?? false
        lastCharacter = last
        endsWithSeparator = response.last?.isWhitespace == true
        // The words' places count the whitespace that the text no longer starts with.
        let trimmed = String(
            String.UnicodeScalarView(
                response.unicodeScalars.prefix { CharacterSet.whitespacesAndNewlines.contains($0) }
            )
        ).utf8.count
        let words = (transcription.words ?? []).map { word in
            var word = word
            word.textRange = word.textRange.flatMap { range in
                range.lowerBound < trimmed
                    ? nil : range.lowerBound - trimmed ..< range.upperBound - trimmed
            }
            return word
        }
        var attributed = AttributedString(separated ? " " : "")
        attributed += HostedWordTiming.attributedText(
            text,
            words: words,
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
                // The continuation is resumed after the lock is released.
                let ready: Result<Void, any Error>? = state.withLock { state in
                    switch state {
                    case .idle:
                        state = .waiting(continuation)
                        return nil
                    case .failed(let error): return .failure(error)
                    case .waiting, .stopped: return .success(())
                    }
                }
                if let ready { continuation.resume(with: ready) }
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
