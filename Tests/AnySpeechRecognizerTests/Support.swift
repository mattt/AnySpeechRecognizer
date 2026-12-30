import AVFoundation
import CoreMedia
import Foundation
import Synchronization
import Testing

@testable import AnySpeechRecognizer

typealias SpeechTranscriber = AnySpeechRecognizer.SpeechTranscriber
typealias SpeechAnalyzer = AnySpeechRecognizer.SpeechAnalyzer
typealias AnalyzerInput = AnySpeechRecognizer.AnalyzerInput
typealias DictationTranscriber = AnySpeechRecognizer.DictationTranscriber
typealias SpeechDetector = AnySpeechRecognizer.SpeechDetector
typealias AssetInventory = AnySpeechRecognizer.AssetInventory

enum TestFailure: Error, Equatable { case backend }

actor Gate {
    private var opened = false
    private var waiters: [CheckedContinuation<Void, Never>] = []
    var isOpen: Bool { opened }
    func wait() async {
        if opened { return }
        await withCheckedContinuation { waiters.append($0) }
    }
    func open() {
        opened = true
        let pending = waiters
        waiters.removeAll()
        for waiter in pending { waiter.resume() }
    }
}

struct FakeModel: SpeechRecognitionModel {
    let modelID = "test/fake"
    var capabilities = SpeechRecognitionCapabilities(
        transcription: .init(reportingOptions: [.volatileResults], attributeOptions: [.audioTimeRange]),
        liveInput: true
    )
    let executor: FakeExecutor
    func makeExecutor() -> any SpeechRecognitionExecutor { executor }
}

/// Emits scripted results once it has pulled audio through each result's end.
actor FakeExecutor: SpeechRecognitionExecutor {
    let prepareEntered = Gate()
    /// Opens when the analyzer first cancels the executor.
    let cancelEntered = Gate()
    let analyzeEntered = Gate()
    let finalizeEntered = Gate()
    let prepareGate: Gate?
    let analyzeGate: Gate?
    /// Holds finalization until a test opens it; cancellation does not open it.
    let finalizeGate: Gate?
    /// Holds the first cancellation until a test opens it.
    let cancelGate: Gate?
    let backendError: TestFailure?
    let preparationError: TestFailure?
    let finalizationError: TestFailure?
    private var pending: [SpeechRecognitionResult]
    private var deferred: [SpeechRecognitionResult]
    private(set) var prepareCount = 0
    private(set) var analyzeCount = 0
    private(set) var cancelCount = 0
    private(set) var finalizeTimes: [CMTime] = []
    private(set) var cancelledBefore: [CMTime] = []
    private(set) var pulled: [TimedAudioBuffer] = []
    private(set) var format: AVAudioFormat?
    private(set) var contexts: [AnalysisContext] = []
    private var sink: SpeechRecognitionResultSink?
    /// The input branch of the analysis, once analysis has started.
    private(set) var branch: AudioBranch?

    init(
        snapshots: [SpeechRecognitionResult] = [],
        deferred: [SpeechRecognitionResult] = [],
        prepareGate: Gate? = nil,
        analyzeGate: Gate? = nil,
        finalizeGate: Gate? = nil,
        cancelGate: Gate? = nil,
        backendError: TestFailure? = nil,
        preparationError: TestFailure? = nil,
        finalizationError: TestFailure? = nil
    ) {
        self.pending = snapshots
        self.deferred = deferred
        self.prepareGate = prepareGate
        self.analyzeGate = analyzeGate
        self.finalizeGate = finalizeGate
        self.cancelGate = cancelGate
        self.backendError = backendError
        self.preparationError = preparationError
        self.finalizationError = finalizationError
    }

    func prepare(_ preparation: SpeechRecognitionPreparation) async throws {
        prepareCount += 1
        self.format = preparation.audioFormat
        await prepareEntered.open()
        await prepareGate?.wait()
        try Task.checkCancellation()
        if let preparationError { throw preparationError }
    }

    func analyze(_ input: SpeechAnalysisInput, results: SpeechRecognitionResultSink) async throws {
        analyzeCount += 1
        sink = results
        branch = input.branch
        await analyzeEntered.open()
        await analyzeGate?.wait()
        try Task.checkCancellation()
        for try await buffer in input {
            pulled.append(buffer)
            if let backendError { throw backendError }
            while let next = pending.first, next.range.end <= buffer.endTime {
                pending.removeFirst()
                try await results.emit(next)
            }
        }
    }

    func finalize(through time: CMTime) async throws {
        finalizeTimes.append(time)
        await finalizeEntered.open()
        await finalizeGate?.wait()
        if let finalizationError { throw finalizationError }
        let ready = deferred.filter { $0.range.start <= time }
        deferred.removeAll { $0.range.start <= time }
        for result in ready { try await sink?.emit(result) }
    }

    func cancelAnalysis(before time: CMTime) async { cancelledBefore.append(time) }

    func setContext(_ context: AnalysisContext) async throws { contexts.append(context) }

    func publishLater(_ result: SpeechRecognitionResult) async throws {
        try await sink?.emit(result)
    }

    func reportVolatile(_ range: CMTimeRange?) { sink?.setVolatileRange(range) }

    func cancel() async {
        cancelCount += 1
        // The first call is selected before it suspends,
        // so a concurrent second call cannot make it skip the gate.
        if cancelCount == 1 {
            await cancelEntered.open()
            await cancelGate?.wait()
        }
        await prepareGate?.open()
        await analyzeGate?.open()
        sink = nil
    }

    var pulledFrames: Int { pulled.reduce(0) { $0 + Int($1.buffer.frameLength) } }
}

func snapshot(
    _ text: String = "Hello.",
    start: Int64 = 0,
    end: Int64 = 16_000,
    final: Bool = true
) -> SpeechRecognitionResult {
    let range = CMTimeRange(
        start: CMTime(value: start, timescale: 16_000),
        end: CMTime(value: end, timescale: 16_000)
    )
    return .init(
        text: AttributedString(text),
        range: range,
        resultsFinalizationTime: final ? range.end : range.start
    )
}

func audioFile(
    sampleRate: Double = 16_000,
    channels: AVAudioChannelCount = 1,
    frames: Int = 16_000,
    samples: [Float] = [0.25]
) throws -> (URL, AVAudioFile) {
    let url = FileManager.default.temporaryDirectory.appendingPathComponent(
        "anyspeech-test-\(UUID()).wav"
    )
    let format = try #require(
        AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: sampleRate,
            channels: channels,
            interleaved: false
        )
    )
    do {
        var settings = format.settings
        settings[AVLinearPCMIsNonInterleaved] = false
        let output = try AVAudioFile(forWriting: url, settings: settings)
        let buffer = try #require(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 2048))
        let data = try #require(buffer.floatChannelData)
        var remaining = frames
        while remaining > 0 {
            buffer.frameLength = AVAudioFrameCount(min(remaining, 2048))
            for channel in 0 ..< Int(channels) {
                for frame in 0 ..< Int(buffer.frameLength) {
                    data[channel][frame] = samples[channel % samples.count]
                }
            }
            try output.write(from: buffer)
            remaining -= Int(buffer.frameLength)
        }
    }
    return (url, try AVAudioFile(forReading: url))
}

/// A mono Float32 buffer with a constant value.
func pcmBuffer(
    frames: Int,
    sampleRate: Double = 16_000,
    channels: AVAudioChannelCount = 1,
    value: Float = 0.25
) -> AVAudioPCMBuffer {
    let format = AVAudioFormat(
        commonFormat: .pcmFormatFloat32,
        sampleRate: sampleRate,
        channels: channels,
        interleaved: false
    )!
    let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(frames))!
    buffer.frameLength = AVAudioFrameCount(frames)
    for channel in 0 ..< Int(channels) {
        for frame in 0 ..< frames { buffer.floatChannelData![channel][frame] = value }
    }
    return buffer
}

/// A mono Int16 input. Apple's `AnalyzerInput` initializer traps on Float32
/// buffers on macOS 27.0.1, and Apple's native best format is Int16.
func input(frames: Int, sampleRate: Double = 16_000, start: CMTime? = nil) -> AnalyzerInput {
    let format = AVAudioFormat(
        commonFormat: .pcmFormatInt16,
        sampleRate: sampleRate,
        channels: 1,
        interleaved: true
    )!
    let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(frames))!
    buffer.frameLength = AVAudioFrameCount(frames)
    for frame in 0 ..< frames { buffer.int16ChannelData![0][frame] = 8_192 }
    return AnalyzerInput(buffer: buffer, bufferStartTime: start)
}

/// A live input stream that the test feeds explicitly.
func liveInput() -> (AsyncStream<AnalyzerInput>, AsyncStream<AnalyzerInput>.Continuation) {
    AsyncStream<AnalyzerInput>.makeStream()
}

/// A sink that records what an executor sends to it, in order, and that a test can hold back.
///
/// The sink accepts a result that it held also when the result's task is cancelled.
final class HeldSink: Sendable {
    /// What the sink does with a result.
    enum Answer { case accept, hold, refuse }

    struct Output: Equatable, CustomStringConvertible {
        let text: String
        let range: CMTimeRange
        let isFinal: Bool

        var description: String {
            "\(isFinal ? "final" : "volatile") \(range.start.seconds) to \(range.end.seconds): \(text)"
        }
    }

    enum Event: Equatable {
        case result(Output)
        case volatileRange(CMTimeRange?)
    }

    private struct State {
        var answer: @Sendable (Output) -> Answer
        var attempts: [Output] = []
        var events: [Event] = []
    }
    private let state: Mutex<State>
    /// Releases the results that the sink holds.
    let gate = Gate()

    init(_ answer: Answer = .accept) { state = Mutex(State(answer: { _ in answer })) }

    func setAnswer(_ answer: Answer) { setAnswer { _ in answer } }
    func setAnswer(_ answer: @escaping @Sendable (Output) -> Answer) {
        state.withLock { $0.answer = answer }
    }

    /// The results that the sink received, also those that it holds or refused.
    var attempts: [Output] { state.withLock { $0.attempts } }
    /// The results that the sink accepted and the volatile ranges.
    var events: [Event] { state.withLock { $0.events } }
    /// The results that the sink accepted.
    var results: [Output] {
        events.compactMap { if case .result(let output) = $0 { output } else { nil } }
    }
    var volatileRanges: [CMTimeRange?] {
        events.compactMap { if case .volatileRange(let range) = $0 { .some(range) } else { nil } }
    }

    var speech: SpeechRecognitionResultSink {
        .init(
            emit: { result in
                try validateTiming(in: result.text, range: result.range)
                try await self.emit(result, text: String(result.text.characters))
            },
            setVolatileRange: { self.setVolatileRange($0) }
        )
    }
    var diarization: SpeakerDiarizationResultSink {
        .init(
            emit: { try await self.emit($0, text: $0.description) },
            setVolatileRange: { self.setVolatileRange($0) }
        )
    }

    private func emit(_ result: some SpeechModuleResult, text: String) async throws {
        let output = Output(text: text, range: result.range, isFinal: result.isFinal)
        let answer = state.withLock { state in
            state.attempts.append(output)
            return state.answer(output)
        }
        switch answer {
        case .accept: break
        case .hold: await gate.wait()
        case .refuse: throw CancellationError()
        }
        state.withLock { $0.events.append(.result(output)) }
    }

    private func setVolatileRange(_ range: CMTimeRange?) {
        state.withLock { $0.events.append(.volatileRange(range)) }
    }
}

/// An executor that publishes through ``ResultDelivery``.
protocol DeliveringExecutor: Actor {
    associatedtype Sink: ResultSink
    var delivery: ResultDelivery<Sink> { get }
}

extension DeliveringExecutor {
    /// The number of calls that wait for a result that another call publishes.
    var deliveryWaiterCount: Int { delivery.waiterCount }
}

extension TinyASRExecutor: DeliveringExecutor {}
extension CohereExecutor: DeliveringExecutor {}
extension QwenExecutor: DeliveringExecutor {}
extension ParakeetExecutor: DeliveringExecutor {}
extension SortformerExecutor: DeliveringExecutor {}

func collect<Module: SpeechModule>(_ module: Module) async throws -> [Module.Result] {
    var results: [Module.Result] = []
    for try await result in module.results { results.append(result) }
    return results
}

func texts(_ results: [SpeechTranscriber.Result]) -> [String] {
    results.map { String($0.text.characters) }
}

/// Polls an actor-isolated condition until it holds.
func eventually(
    _ condition: @Sendable () async -> Bool,
    sourceLocation: SourceLocation = #_sourceLocation
) async {
    for _ in 0 ..< 2000 {
        if await condition() { return }
        try? await Task.sleep(for: .milliseconds(1))
    }
    Issue.record("Condition was not met in time.", sourceLocation: sourceLocation)
}

/// Runs an operation in its own task and waits for it up to a limit.
///
/// - Returns: The operation's result, or `nil` when it did not finish in time.
///   The function does not wait for an operation that did not finish,
///   so that a loop that never suspends cannot hang the test.
///   A dispatch timer measures the limit, so the wait itself holds no cooperative thread.
func finishing<T: Sendable>(
    within limit: Duration,
    _ operation: @escaping @Sendable () async throws -> T
) async -> Result<T, any Error>? {
    let waiter = Mutex<CheckedContinuation<Result<T, any Error>?, Never>?>(nil)
    return await withCheckedContinuation { continuation in
        waiter.withLock { $0 = continuation }
        let settle: @Sendable (Result<T, any Error>?) -> Void = { result in
            waiter.withLock { waiter in
                defer { waiter = nil }
                return waiter
            }?.resume(returning: result)
        }
        Task.detached {
            do { settle(.success(try await operation())) } catch { settle(.failure(error)) }
        }
        let seconds = Double(limit.components.seconds) + Double(limit.components.attoseconds) / 1e18
        DispatchQueue.global().asyncAfter(deadline: .now() + seconds) { settle(nil) }
    }
}

/// A gate that a task waits at without holding a thread, and that any thread can open.
///
/// The wait ignores cancellation, so that only ``open()`` releases the waiting task.
final class Latch: Sendable {
    private struct State {
        var isOpen = false
        var waiter: CheckedContinuation<Void, Never>?
    }
    private let state = Mutex(State())

    var isOpen: Bool { state.withLock { $0.isOpen } }
    var hasWaiter: Bool { state.withLock { $0.waiter != nil } }

    func wait() async {
        await withCheckedContinuation { continuation in
            let isOpen = state.withLock { state in
                if !state.isOpen { state.waiter = continuation }
                return state.isOpen
            }
            if isOpen { continuation.resume() }
        }
    }

    func open() {
        state.withLock { state in
            state.isOpen = true
            defer { state.waiter = nil }
            return state.waiter
        }?.resume()
    }
}

/// An operation did not finish within its limit.
struct TimedOut: Error {}

/// Waits for an operation up to a limit.
///
/// - Throws: ``TimedOut`` when the operation did not finish in time, or the operation's error.
func completing<T: Sendable>(
    within limit: Duration = .seconds(10),
    _ operation: @escaping @Sendable () async throws -> T
) async throws -> T {
    guard let outcome = await finishing(within: limit, operation) else { throw TimedOut() }
    return try outcome.get()
}

/// Runs two calls at the same time on dispatch threads and returns when both have returned.
///
/// The calls do not run on the cooperative pool, so calls that deadlock do not block it.
func race(_ first: @escaping @Sendable () -> Void, _ second: @escaping @Sendable () -> Void) async {
    await withCheckedContinuation { (done: CheckedContinuation<Void, Never>) in
        let group = DispatchGroup()
        DispatchQueue.global().async(group: group, execute: first)
        DispatchQueue.global().async(group: group, execute: second)
        group.notify(queue: .global()) { done.resume() }
    }
}

/// Repeats a race, and records an issue if an iteration does not finish.
///
/// The race repeats until it has run its iterations or its budget of time,
/// so that a slow machine runs fewer iterations instead of failing.
/// An iteration that is still running after the budget has `stall` more to finish.
/// A plain time limit cannot end a test whose threads are blocked,
/// so the iterations run in a task that the test does not wait for.
func expectNoDeadlock(
    iterations: Int = 20_000,
    budget: Duration = .seconds(5),
    stall: Duration = .seconds(20),
    _ iteration: @escaping @Sendable () async -> Void,
    sourceLocation: SourceLocation = #_sourceLocation
) async {
    let completed = Mutex(0)
    let clock = ContinuousClock()
    let deadline = clock.now + budget
    let outcome = await finishing(within: budget + stall) {
        for _ in 0 ..< iterations {
            await iteration()
            completed.withLock { $0 += 1 }
            if clock.now >= deadline { break }
        }
    }
    if outcome == nil {
        Issue.record(
            "The race stopped after \(completed.withLock { $0 }) of \(iterations) iterations.",
            sourceLocation: sourceLocation
        )
    }
}
