import AVFoundation
import CoreMedia
import Foundation
import Synchronization
import Testing

@testable import AnySpeechRecognizer

/// A TinyASR pack without a trained model, for audio in which each tone is a word.
///
/// The weights make the voice detector hear the tones, and make the search return the tokens that the
/// fake encoder names. The end-of-turn head gives the same answer everywhere.
enum TinyASRTestSupport {
    /// The words, and the frequency of the tone that says each one.
    static let words: [(text: String, frequency: Double)] = [
        ("one", 1_000), ("two", 1_500), ("three", 2_000), ("end.", 2_750),
    ]
    static let vocabulary: [String] =
        ["<blk>"] + (1 ..< 16).map { "<\($0)>" } + words.map { "▁" + $0.text }
    static let firstWord = 16

    static let configuration = TinyASRConfiguration(
        contractVersion: 1,
        pack: "test",
        windows: [256, 1088],
        languages: [.init(code: "en"), .init(code: "it")],
        tokens: vocabulary,
        sharedTokens: vocabulary.count,
        languageTokens: 0,
        sharesFirstBlock: true,
        context: 2,
        secondConvolution: 0,
        speechStart: 0.5,
        speechEnd: 0.35
    )

    /// A safetensors file of Float32 tensors.
    static func safetensors(_ tensors: [String: (shape: [Int], values: [Float])]) throws -> Data {
        var header: [String: Any] = [:]
        var body = Data()
        for (name, tensor) in tensors {
            let start = body.count
            tensor.values.withUnsafeBytes { body.append(contentsOf: $0) }
            header[name] = [
                "dtype": "F32", "shape": tensor.shape, "data_offsets": [start, body.count],
            ]
        }
        let json = try JSONSerialization.data(withJSONObject: header)
        return withUnsafeBytes(of: UInt64(json.count).littleEndian) { Data($0) } + json + body
    }

    typealias Tensors = [String: (shape: [Int], values: [Float])]

    /// - Parameters:
    ///   - endsTurns: What the end-of-turn head answers, or `nil` for a pack without a head.
    ///   - change: Changes the tensors, for a pack that is not valid.
    static func weights(
        endsTurns: Bool? = true,
        change: (inout Tensors) -> Void = { _ in }
    ) throws -> Data {
        var tensors: Tensors = [:]
        func add(_ name: String, _ shape: [Int], _ values: [Int: Float] = [:], bias: Float = 0) {
            var all = [Float](repeating: bias, count: shape.reduce(1, *))
            for (index, value) in values { all[index] = value }
            tensors[name] = (shape, all)
        }
        // The spectrum of the tones, whose magnitudes the first channel adds up and the others pass on.
        let bins = words.map { Int($0.frequency / 62.5) }
        var basis: [Int: Float] = [:]
        for bin in bins {
            for sample in 0 ..< 256 {
                let phase = 2 * Double.pi * Double(bin * sample) / 256
                basis[bin * 256 + sample] = Float(cos(phase) / 128)
                basis[(129 + bin) * 256 + sample] = Float(sin(phase) / 128)
            }
        }
        add("vad.stft.forward_basis_buffer", [258, 1, 256], basis)
        for (index, (inputs, outputs)) in [(129, 128), (128, 64), (64, 64), (64, 128)].enumerated() {
            let taps = index == 0 ? bins.map { $0 * 3 + 1 } : [1]
            add(
                "vad.encoder.\(index).reparam_conv.weight",
                [outputs, inputs, 3],
                Dictionary(uniqueKeysWithValues: taps.map { ($0, 1) })
            )
            add("vad.encoder.\(index).reparam_conv.bias", [outputs])
        }
        // The first cell follows the first channel: its forget gate is closed, and the others are open.
        add("vad.decoder.rnn.weight_ih", [512, 128], [256 * 128: 10])
        add("vad.decoder.rnn.weight_hh", [512, 128])
        add("vad.decoder.rnn.bias_ih", [512], [0: 10, 128: -10, 384: 10])
        add("vad.decoder.rnn.bias_hh", [512])
        add("vad.decoder.decoder.2.weight", [1, 128, 1], [0: 20])
        add("vad.decoder.decoder.2.bias", [1], bias: -6)
        // The encoder's values are the scores of the tokens.
        let count = vocabulary.count
        let identity = Dictionary(uniqueKeysWithValues: (0 ..< count).map { ($0 * count + $0, Float(20)) })
        add("lang_embed.weight", [2, 8])
        add("decoder.embedding.weight", [count, 4])
        add("decoder.conv.weight", [4, 4, 2])
        add("joiner.encoder_proj.weight", [count, count], identity)
        add("joiner.encoder_proj.bias", [count])
        add("joiner.decoder_proj.weight", [count, 4])
        add("joiner.decoder_proj.bias", [count])
        add("joiner.output_linear.weight", [count, count], identity)
        add("joiner.output_linear.bias", [count])
        if let endsTurns {
            add("eou_head.e.0.weight", [1, count])
            add("eou_head.e.0.bias", [1])
            add("eou_head.pos", [50, 1])
            add("eou_head.att.weight", [1, 1])
            add("eou_head.att.bias", [1])
            add("eou_head.d.0.weight", [1, 4])
            add("eou_head.d.0.bias", [1])
            add("eou_head.out.0.weight", [1, 3])
            add("eou_head.out.0.bias", [1])
            add("eou_head.out.2.weight", [1, 1])
            add("eou_head.out.2.bias", [1], bias: endsTurns ? 10 : -10)
        }
        change(&tensors)
        return try safetensors(tensors)
    }

    static func networks(
        _ encoder: any TinyASREncoder = FakeTinyASREncoder(),
        endsTurns: Bool? = true,
        configuration: TinyASRConfiguration = configuration
    ) throws -> TinyASRRecognizer.Networks {
        try .init(
            encoder: encoder,
            weights: TinyASRWeights(data: weights(endsTurns: endsTurns)),
            configuration: configuration,
            language: 0
        )
    }

    /// Audio with tones of 0.6 seconds, the number of seconds of silence before each one, and silence
    /// at the end.
    static func speech(_ script: [(silence: Double, word: Int)], tail: Double = 0) -> [Float] {
        var samples: [Float] = []
        func silence(_ seconds: Double) {
            samples += [Float](repeating: 0, count: Int(seconds * 16_000))
        }
        for item in script {
            silence(item.silence)
            samples += tone(words[item.word].frequency, count: 9_600)
        }
        silence(tail)
        return samples
    }

    static func tone(_ frequency: Double, count: Int) -> [Float] {
        (0 ..< count).map { Float(0.5 * sin(2 * .pi * frequency * Double($0) / 16_000)) }
    }
}

/// Writes the token of each tone in the features at the end of the tone.
/// A test changes it only while no executor uses it.
final class FakeTinyASREncoder: TinyASREncoder, @unchecked Sendable {
    /// The number of feature frames of each call.
    private(set) var calls: [Int] = []
    /// Runs before each call.
    var willEncode: (() throws -> Void)?

    /// The loudest mel bin of each word's tone.
    private static let bins: [Int] = TinyASRTestSupport.words.map {
        loudest(TinyASRFeatures().compute(TinyASRTestSupport.tone($0.frequency, count: 8_000)), 20)!
    }

    private static func loudest(_ features: [Float], _ frame: Int) -> Int? {
        let row = features[frame * 80 ..< (frame + 1) * 80]
        let bin = row.indices.max { row[$0] < row[$1] }!
        return row[bin] > 0 ? bin - row.startIndex : nil
    }

    func encode(_ features: [Float]) throws -> [Float] {
        try willEncode?()
        calls.append(features.count / 80)
        let count = (CoreMLTinyASREncoder.frameCount(featureFrames: features.count / 80) + 1) / 2
        let size = TinyASRTestSupport.vocabulary.count
        let heard = (0 ..< count).map { frame in
            Self.loudest(features, min(frame * 4 + 2, features.count / 80 - 1)).flatMap { bin in
                Self.bins.firstIndex { abs($0 - bin) <= 1 }
            }
        }
        var values = [Float](repeating: 0, count: count * size)
        for (frame, word) in heard.enumerated() {
            let ends = word != nil && (frame + 1 == count || heard[frame + 1] != word)
            values[frame * size + (ends ? TinyASRTestSupport.firstWord + word! : 0)] = 1
        }
        return values
    }
}

/// Writes words at chosen frames, for the times at which a trained model writes them.
/// A test changes it only while no executor uses it.
final class ScriptedTinyASREncoder: TinyASREncoder, @unchecked Sendable {
    /// The words of each call, by encoder frame. Later calls have no words.
    private var script: [[Int: Int]]
    private(set) var calls = 0

    init(_ script: [[Int: Int]]) { self.script = script }

    func encode(_ features: [Float]) throws -> [Float] {
        calls += 1
        let words = script.isEmpty ? [:] : script.removeFirst()
        let count = (CoreMLTinyASREncoder.frameCount(featureFrames: features.count / 80) + 1) / 2
        let size = TinyASRTestSupport.vocabulary.count
        var values = [Float](repeating: 0, count: count * size)
        for frame in 0 ..< count {
            values[frame * size + (words[frame].map { TinyASRTestSupport.firstWord + $0 } ?? 0)] = 1
        }
        return values
    }
}
