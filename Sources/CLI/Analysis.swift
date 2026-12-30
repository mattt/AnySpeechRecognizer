import AVFoundation
import AnySpeechRecognizer
import CoreMedia
import Darwin
import Foundation
import Speech

/// The transcript and speaker timeline from one local audio file.
struct Analysis {
    let transcript: AttributedString
    let speakers: SpeakerTimeline?
    let audio: AudioProperties
    /// When the analysis started, before the analyzer prepared its modules.
    let started: ContinuousClock.Instant

    /// Analyzes a local audio file.
    ///
    /// With `json`, this writes JSON lines with metadata, results, and speaker segments;
    /// otherwise it writes final text, unless a diarizer attributes it to speakers later.
    @concurrent static func run(
        _ path: String,
        model: ModelOptions,
        results: ResultOptions,
        diarizer: DiarizerOptions,
        json: Bool,
        cacheState: String
    ) async throws -> Analysis {
        let options = model
        let model = model.model()
        let diarizer = diarizer.diarizer(live: results.live)
        let file: AVAudioFile
        do { file = try AVAudioFile(forReading: URL(fileURLWithPath: path)) } catch {
            throw SpeechRecognitionError.invalidAudio(
                "Cannot open audio file: \(error.localizedDescription)"
            )
        }
        let properties = AudioProperties(
            sampleRate: file.processingFormat.sampleRate,
            channels: Int(file.processingFormat.channelCount),
            frames: file.length,
            durationSeconds: Double(file.length) / file.processingFormat.sampleRate
        )
        let transcriber = options.transcriber(for: model, results: results)
        let modules: [any SpeechModule] = [transcriber] + (diarizer.map { [$0] } ?? [])
        let analyzer = SpeechAnalyzer(modules: modules)
        let started = ContinuousClock.now
        let preparationStart = ContinuousClock.now
        do {
            try await analyzer.prepareToAnalyze(in: file.processingFormat)
            let preparationSeconds = elapsed(since: preparationStart)
            if json {
                try writeJSON(
                    MetadataRecord(
                        type: "metadata",
                        diagnostics: await model.diagnostics(),
                        audio: properties,
                        hardware: hardware(),
                        cacheState: cacheState,
                        preparationSeconds: preparationSeconds,
                        diarizer: await diarizer?.model.diagnostics()
                    )
                )
            }
            var transcript = AttributedString()
            var speakers: SpeakerTimeline?
            // The first error ends the whole group,
            // so a result that cannot be written also stops the analysis.
            try await withThrowingTaskGroup(of: Output?.self) { group in
                group.addTask {
                    .transcript(
                        try await consume(transcriber, json: json, printsText: diarizer == nil)
                    )
                }
                if let diarizer {
                    group.addTask { .speakers(try await consume(diarizer, json: json)) }
                }
                group.addTask {
                    if results.live {
                        _ = try await analyzer.analyzeSequence(try LiveBlocks(path))
                        try await analyzer.finalizeAndFinishThroughEndOfInput()
                    } else if let time = try await analyzer.analyzeSequence(from: file) {
                        try await analyzer.finalizeAndFinish(through: time)
                    } else {
                        try await analyzer.finalizeAndFinishThroughEndOfInput()
                    }
                    return nil
                }
                for try await output in group {
                    switch output {
                    case .transcript(let text): transcript = text
                    case .speakers(let timeline): speakers = timeline
                    case nil: break
                    }
                }
            }
            return Analysis(
                transcript: transcript,
                speakers: speakers,
                audio: properties,
                started: started
            )
        } catch {
            await analyzer.cancelAndFinishNow()
            throw error
        }
    }

    /// What one result consumer collects.
    private enum Output {
        case transcript(AttributedString)
        case speakers(SpeakerTimeline)
    }

    @concurrent private static func consume(
        _ transcriber: SpeechTranscriber,
        json: Bool,
        printsText: Bool
    ) async throws -> AttributedString {
        var text = AttributedString()
        for try await result in transcriber.results {
            try Task.checkCancellation()
            if json {
                try writeJSON(ResultRecord(result))
            } else if result.isFinal, printsText {
                try writeOutput(Data(String(result.text.characters).utf8))
            }
            if result.isFinal { text += result.text }
        }
        return text
    }

    @concurrent private static func consume(_ diarizer: SpeakerDiarizer, json: Bool)
        async throws -> SpeakerTimeline
    {
        var timeline = SpeakerTimeline()
        for try await result in diarizer.results {
            try Task.checkCancellation()
            if json {
                try writeJSON(DiarizationRecord(result))
            }
            timeline.apply(result)
        }
        return timeline
    }

    private static func hardware() -> String {
        var size = 0
        guard sysctlbyname("hw.model", nil, &size, nil, 0) == 0 else { return "unknown" }
        var bytes = [CChar](repeating: 0, count: size)
        guard sysctlbyname("hw.model", &bytes, &size, nil, 0) == 0 else { return "unknown" }
        return bytes.withUnsafeBufferPointer { String(cString: $0.baseAddress!) }
    }
}

func elapsed(since start: ContinuousClock.Instant) -> Double {
    let duration = start.duration(to: .now).components
    return Double(duration.seconds) + Double(duration.attoseconds) / 1e18
}

struct AudioProperties: Codable {
    let sampleRate: Double
    let channels: Int
    let frames: Int64
    let durationSeconds: Double
}

private struct MetadataRecord: Encodable {
    let type: String
    let diagnostics: SpeechRecognitionDiagnostics
    let audio: AudioProperties
    let hardware: String
    let cacheState: String
    let preparationSeconds: Double
    let diarizer: SpeechRecognitionDiagnostics?
}

private struct DiarizationRecord: Encodable {
    struct Segment: Encodable {
        let speaker: Int
        let startSeconds: Double
        let endSeconds: Double
    }
    let type = "diarization"
    let isFinal: Bool
    let startSeconds: Double
    let endSeconds: Double
    let finalizationSeconds: Double
    let segments: [Segment]
    init(_ result: SpeakerDiarizer.Result) {
        isFinal = result.isFinal
        startSeconds = result.range.start.seconds
        endSeconds = result.range.end.seconds
        finalizationSeconds = result.resultsFinalizationTime.seconds
        segments = result.segments.map {
            Segment(
                speaker: $0.speaker.id,
                startSeconds: $0.range.start.seconds,
                endSeconds: $0.range.end.seconds
            )
        }
    }
}

private struct ResultRecord: Encodable {
    struct Word: Encodable {
        let text: String
        let startSeconds: Double
        let endSeconds: Double
    }
    let type = "result"
    let text: String
    let isFinal: Bool
    let startSeconds: Double
    let endSeconds: Double
    let finalizationSeconds: Double
    let words: [Word]
    init(_ result: SpeechTranscriber.Result) {
        text = String(result.text.characters)
        isFinal = result.isFinal
        startSeconds = result.range.start.seconds
        endSeconds = result.range.end.seconds
        finalizationSeconds = result.resultsFinalizationTime.seconds
        words = result.text.runs.compactMap { run in
            guard let range = run[AttributeScopes.SpeechAttributes.TimeRangeAttribute.self] else {
                return nil
            }
            return Word(
                text: String(result.text[run.range].characters),
                startSeconds: range.start.seconds,
                endSeconds: range.end.seconds
            )
        }
    }
}

/// A file as mono Int16 blocks of 100 ms, as a live source would deliver them.
/// Apple's `AnalyzerInput` accepts such buffers;
/// on macOS 27.0.1, it traps on Float32 samples and on more than one channel.
///
/// Blocks are read only when the analyzer asks for more input.
/// The analyzer reads one input sequence at a time, so the file has one reader.
struct LiveBlocks: AsyncSequence, @unchecked Sendable {
    typealias Element = AnalyzerInput
    let file: AVAudioFile

    init(_ path: String) throws {
        file = try AVAudioFile(
            forReading: URL(fileURLWithPath: path),
            commonFormat: .pcmFormatInt16,
            interleaved: true
        )
    }

    func makeAsyncIterator() -> Iterator { Iterator(file: file) }

    struct Iterator: AsyncIteratorProtocol {
        let file: AVAudioFile
        mutating func next() async throws -> AnalyzerInput? {
            guard file.framePosition < file.length else { return nil }
            let frames = AVAudioFrameCount(file.processingFormat.sampleRate / 10)
            guard
                let buffer = AVAudioPCMBuffer(
                    pcmFormat: file.processingFormat,
                    frameCapacity: frames
                )
            else { throw CLIError("Cannot allocate an audio block.") }
            try file.read(into: buffer, frameCount: frames)
            return AnalyzerInput(buffer: try Self.mix(buffer))
        }

        /// Averages the channels of an interleaved Int16 buffer, as the library does for a file.
        private static func mix(_ buffer: AVAudioPCMBuffer) throws -> AVAudioPCMBuffer {
            let channels = Int(buffer.format.channelCount)
            guard channels > 1 else { return buffer }
            guard
                let format = AVAudioFormat(
                    commonFormat: .pcmFormatInt16,
                    sampleRate: buffer.format.sampleRate,
                    channels: 1,
                    interleaved: true
                ),
                let mono = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: buffer.frameCapacity),
                let source = buffer.int16ChannelData?[0],
                let destination = mono.int16ChannelData?[0]
            else { throw CLIError("Cannot allocate an audio block.") }
            mono.frameLength = buffer.frameLength
            for frame in 0 ..< Int(buffer.frameLength) {
                var sum = 0
                for channel in 0 ..< channels { sum += Int(source[frame * channels + channel]) }
                destination[frame] = Int16((Double(sum) / Double(channels)).rounded())
            }
            return mono
        }
    }
}
