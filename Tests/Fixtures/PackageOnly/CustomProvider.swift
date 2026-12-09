import AVFoundation
import AnySpeechRecognizer
import CoreMedia
import Foundation
import Synchronization

struct ExampleModel: SpeechRecognitionModel {
    let modelID = "example/placeholder"
    let capabilities = SpeechRecognitionCapabilities(
        transcription: .init(reportingOptions: [.volatileResults], attributeOptions: []),
        liveInput: true
    )
    let weights = URL.applicationSupportDirectory.appending(path: "Example/weights.bin")

    func makeExecutor() -> any SpeechRecognitionExecutor { ExampleExecutor() }

    var weightsInstalled: Bool { FileManager.default.fileExists(atPath: weights.path) }

    func availability() async -> SpeechRecognitionAvailability {
        weightsInstalled ? .ready : .missingAssets
    }

    func availability(for request: SpeechRecognitionRequest) async
        -> SpeechRecognitionAvailability
    {
        weightsInstalled ? .ready : .missingAssets
    }

    func assetStatus(for request: SpeechRecognitionRequest) async -> AssetInventory.Status {
        weightsInstalled ? .installed : .supported
    }

    func assetInstallationRequest(supporting requests: [SpeechRecognitionRequest])
        async throws -> AssetInstallationRequest?
    {
        guard !weightsInstalled else { return nil }
        let weights = weights
        let progress = Progress(totalUnitCount: 1)
        return AssetInstallationRequest(progress: progress) {
            try FileManager.default.createDirectory(
                at: weights.deletingLastPathComponent(),
                withIntermediateDirectories: true
            )
            try Data().write(to: weights)
            progress.completedUnitCount = 1
        }
    }
}

actor ExampleExecutor: SpeechRecognitionExecutor {
    private var results: SpeechRecognitionResultSink?
    private var finalized = CMTime.zero
    private var consumed = CMTime.zero
    private var emission: Task<Void, any Error>?

    func prepare(_ preparation: SpeechRecognitionPreparation) async throws {
        try preparation.request.validate(for: ExampleModel().capabilities)
    }

    func prepare(
        request: SpeechRecognitionRequest,
        format: AVAudioFormat,
        context: AnalysisContext
    ) async throws {
        try await prepare(.init(request: request, audioFormat: format, context: context))
    }

    func analyze(_ input: SpeechAnalysisInput, results: SpeechRecognitionResultSink) async throws {
        self.results = results
        for try await buffer in input {
            consumed = buffer.endTime
            let pending = CMTimeRange(start: finalized, end: consumed)
            results.setVolatileRange(pending)
            try await publish(
                .init(text: "Speech so far", range: pending, resultsFinalizationTime: finalized)
            )
        }
    }

    func finalize(through time: CMTime) async throws {
        guard let results, time > finalized else { return }
        let range = CMTimeRange(start: finalized, end: min(time, consumed))
        finalized = range.end
        // Audio that is consumed but not finalized stays volatile.
        let pending = CMTimeRange(start: finalized, end: consumed)
        results.setVolatileRange(pending.isEmpty ? nil : pending)
        try await publish(
            .init(text: "Final text. ", range: range, resultsFinalizationTime: range.end)
        )
    }

    /// Emits results in order, although analysis and finalization can overlap at each `await`.
    private func publish(_ result: SpeechRecognitionResult) async throws {
        guard let results else { return }
        let previous = emission
        let task = Task {
            _ = await previous?.result
            try await results.emit(result)
        }
        emission = task
        try await task.value
    }

    func cancel() async {}
}

let transcriber = SpeechTranscriber(model: ExampleModel(), reportingOptions: [.volatileResults])

// The README's example ends here.

/// What the example executor reported to its sink.
private final class Record: Sendable {
    private let state = Mutex<(finals: [CMTimeRange], volatile: CMTimeRange?)>(([], nil))
    func add(_ result: SpeechRecognitionResult) {
        if result.isFinal { state.withLock { $0.finals.append(result.range) } }
    }
    func setVolatile(_ range: CMTimeRange?) { state.withLock { $0.volatile = range } }
    var finals: [CMTimeRange] { state.withLock { $0.finals } }
    var volatile: CMTimeRange? { state.withLock { $0.volatile } }
}

private struct CheckFailure: Error, CustomStringConvertible {
    let description: String
}

private func check(_ condition: Bool, _ message: String) throws {
    if !condition { throw CheckFailure(description: message) }
}

/// Runs the example executor on two seconds of audio and finalizes one second at a time.
/// The second that is not finalized yet must stay in the volatile range.
@main enum CustomProviderExample {
    static func main() async throws {
        _ = transcriber
        let format = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: 16_000,
            channels: 1,
            interleaved: false
        )!
        func seconds(_ value: Int64) -> CMTime { CMTime(value: value * 16_000, timescale: 16_000) }
        let (stream, continuation) = AsyncStream<TimedAudioBuffer>.makeStream()
        let record = Record()
        let sink = SpeechRecognitionResultSink(
            emit: { record.add($0) },
            setVolatileRange: { record.setVolatile($0) }
        )
        let executor = ExampleExecutor()
        try await executor.prepare(
            .init(
                request: .transcription(.init(reportingOptions: [.volatileResults])),
                audioFormat: format
            )
        )
        async let analysis: Void = executor.analyze(SpeechAnalysisInput(stream), results: sink)
        for second in 0 ..< 2 {
            let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 16_000)!
            buffer.frameLength = 16_000
            continuation.yield(TimedAudioBuffer(buffer: buffer, startTime: seconds(Int64(second))))
        }
        let consumed = CMTimeRange(start: .zero, end: seconds(2))
        for _ in 0 ..< 5_000 where record.volatile != consumed {
            try await Task.sleep(for: .milliseconds(1))
        }
        try check(record.volatile == consumed, "The executor did not consume two seconds.")

        try await executor.finalize(through: seconds(1))
        try check(
            record.finals == [CMTimeRange(start: .zero, end: seconds(1))],
            "Finalizing one second reported \(record.finals)."
        )
        try check(
            record.volatile == CMTimeRange(start: seconds(1), end: seconds(2)),
            "Finalizing one of two consumed seconds left the volatile range "
                + "\(String(describing: record.volatile))."
        )

        try await executor.finalize(through: seconds(2))
        try check(record.finals.count == 2, "Finalizing two seconds reported \(record.finals).")
        try check(record.volatile == nil, "Finalizing all consumed audio left a volatile range.")
        continuation.finish()
        try await analysis
        print("The README's custom provider keeps unfinalized audio in the volatile range")
    }
}
