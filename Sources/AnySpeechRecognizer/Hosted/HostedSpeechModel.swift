import Foundation

/// A model that sends audio to a server, one segment per request,
/// and runs on a ``HostedTranscriptionExecutor``.
protocol HostedSpeechModel: SpeechRecognitionModel {
    associatedtype Client: HostedTranscriptionClient

    /// The client that sends this model's requests.
    var client: Client { get }
    /// The longest segment, in samples at 16 kHz.
    /// It is a usable length also when ``validateOptions()`` throws.
    var maximumSegmentSamples: Int { get }
    /// Throws when the model's options cannot be used.
    func validateOptions() throws
    /// Throws when a request cannot send these contextual strings.
    /// The default implementation accepts any.
    func validate(contextualStrings: [String]) throws
}

extension HostedSpeechModel {
    func validate(contextualStrings: [String]) throws {}
}

/// Sends one segment of audio to a server and reads the answer.
protocol HostedTranscriptionClient: Sendable {
    /// Sends 16 kHz mono samples and returns their transcription.
    ///
    /// - Parameters:
    ///   - samples: The segment's samples.
    ///   - contextualStrings: Strings that guide the transcription, none of them empty.
    ///   - timesWords: Whether to ask for word times.
    /// - Throws: `URLError` for a request that fails on the way, `CancellationError`,
    ///   or the model's own error.
    func transcribe(_ samples: [Float], contextualStrings: [String], timesWords: Bool) async throws
        -> HostedTranscription
}

/// The text of a segment, and its words with times in seconds from the segment's start.
struct HostedTranscription: Sendable, Equatable {
    /// A word, and its time when the server sent one that can be read.
    struct Word: Sendable, Equatable {
        let word: String
        let start: Double?
        let end: Double?
        /// The word's place in the transcription's text, in UTF-8 bytes,
        /// or `nil` when the server sent none.
        var textRange: Range<Int>? = nil
    }

    let text: String
    /// The words that the server sent and that could be read, in order,
    /// or `nil` when it sent none or the request did not ask for them.
    let words: [Word]?
}

extension AudioSegmenter {
    /// A duration in samples.
    static func samples(in duration: Duration) -> Int {
        let components = duration.components
        return Int(components.seconds) * sampleRate
            + Int(Double(components.attoseconds) * 1e-18 * Double(sampleRate))
    }
}
