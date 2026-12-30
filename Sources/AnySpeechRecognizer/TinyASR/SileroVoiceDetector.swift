import Accelerate
import Foundation

/// Silero VAD (version 5 or 6, 16 kHz) in Swift: the speech probability of each 512 samples.
///
/// The network is a short-time Fourier transform, four convolutions, an LSTM cell, and a linear layer,
/// as TinyASR's `src/vad.rs` runs it. Each chunk is read after the last 64 samples of the chunk before.
struct SileroVoiceDetector: Sendable {
    static let chunkLength = 512
    private static let contextLength = 64
    private static let hidden = 128

    struct State: Sendable {
        fileprivate var context = [Float](repeating: 0, count: contextLength)
        fileprivate var memory: TinyASRLSTM.State
    }

    private let basis: TinyASRLinear
    private let convolutions: [(layer: TinyASRLinear, stride: Int)]
    private let memory: TinyASRLSTM
    private let output: TinyASRLinear

    /// - Parameter weights: Tensors under `vad.`, with the names in Silero's ONNX file.
    init(weights: TinyASRWeights) throws {
        basis = TinyASRLinear(
            weights: try weights.values("vad.stft.forward_basis_buffer", shape: [258, 1, 256]),
            inputs: 256,
            bias: nil
        )
        convolutions = try [(129, 128, 1), (128, 64, 2), (64, 64, 2), (64, 128, 1)].enumerated().map {
            let (inputs, outputs, stride) = $0.element
            let name = "vad.encoder.\($0.offset).reparam_conv"
            let layer = TinyASRLinear(
                weights: try weights.values(name + ".weight", shape: [outputs, inputs, 3]),
                inputs: inputs * 3,
                bias: try weights.values(name + ".bias", shape: [outputs])
            )
            return (layer, stride)
        }
        let size = Self.hidden
        let name = "vad.decoder.rnn."
        memory = TinyASRLSTM(
            input: TinyASRLinear(
                weights: try weights.values(name + "weight_ih", shape: [4 * size, size]),
                inputs: size,
                bias: vDSP.add(
                    try weights.values(name + "bias_ih", shape: [4 * size]),
                    try weights.values(name + "bias_hh", shape: [4 * size])
                )
            ),
            recurrent: TinyASRLinear(
                weights: try weights.values(name + "weight_hh", shape: [4 * size, size]),
                inputs: size,
                bias: nil
            )
        )
        output = TinyASRLinear(
            weights: try weights.values("vad.decoder.decoder.2.weight", shape: [1, size, 1]),
            inputs: size,
            bias: try weights.values("vad.decoder.decoder.2.bias", shape: [1])
        )
    }

    var initialState: State { State(memory: memory.initialState) }

    /// The probability that the next `chunkLength` samples are speech.
    func probability(of chunk: ArraySlice<Float>, state: inout State) -> Float {
        precondition(chunk.count == Self.chunkLength)
        var samples = state.context + chunk
        state.context = Array(chunk.suffix(Self.contextLength))
        samples += samples.dropLast().suffix(64).reversed()
        var frames = (samples.count - 256) / 128 + 1
        let spectrum = basis((0 ..< frames).flatMap { samples[$0 * 128 ..< $0 * 128 + 256] })
        var values = (0 ..< frames * 129).map { index in
            let position = index / 129 * 258 + index % 129
            return hypot(spectrum[position], spectrum[position + 129])
        }
        for (layer, stride) in convolutions {
            let channels = layer.inputs / 3
            let count = (frames - 1) / stride + 1
            var columns = [Float](repeating: 0, count: count * layer.inputs)
            for frame in 0 ..< count {
                for tap in 0 ..< 3 {
                    let source = frame * stride + tap - 1
                    guard source >= 0, source < frames else { continue }
                    for channel in 0 ..< channels {
                        columns[frame * layer.inputs + channel * 3 + tap] =
                            values[source * channels + channel]
                    }
                }
            }
            values = layer(columns).map { max(0, $0) }
            frames = count
        }
        memory.step(Array(values.prefix(Self.hidden)), state: &state.memory)
        return sigmoid(output(state.memory.hidden.map { max(0, $0) })[0])
    }
}
