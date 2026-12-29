import Accelerate
import Foundation

/// The decoder, joiner, and token search of a TinyASR pack for one language.
///
/// The networks and both searches follow TinyASR's `src/model.rs`. The decoder reads the last few tokens
/// through one or two convolutions, and in some packs an LSTM reads all of them. A pack with a duration
/// layer is a token-and-duration transducer, whose tokens move over several frames at once; the others
/// are RNN transducers.
struct TinyASRTransducer: Sendable {
    /// An emitted token and its encoder frame, which is 40 ms long.
    struct Token: Sendable, Equatable {
        var id: Int
        var frame: Int
    }

    /// The most tokens on one frame in the greedy search of an RNN transducer.
    static let maximumSymbols = 3
    /// The most tokens without a duration on one frame before the search moves on.
    static let maximumZeroDurations = 5
    /// The model's end-of-utterance token, which is not text.
    static let endOfUtterance = 12

    /// What the decoder has read.
    private struct DecoderState: Sendable {
        var history: [Int]
        var memory: TinyASRLSTM.State?
        /// The decoder's output in the joiner's space.
        var output: [Float] = []
    }

    private struct SecondConvolution: Sendable {
        let width: Int
        let weights: [Float]
        let bias: [Float]
        let input: TinyASRLinear
        let output: TinyASRLinear
        let gate: Float
    }

    private struct Memory: Sendable {
        let cell: TinyASRLSTM
        let projection: TinyASRLinear
        let gate: Float
    }

    let encoderSize: Int
    /// The width of the decoder's output before the joiner.
    let decoderSize: Int
    private let context: Int
    private let allowed: [Int]
    /// The embeddings of the vocabulary, `[tokens × decoderSize]`.
    private let embeddings: [Float]
    private let convolution: [Float]
    private let secondConvolution: SecondConvolution?
    private let memory: Memory?
    private let languageVector: [Float]?
    private let encoderProjection: TinyASRLinear
    private let decoderProjection: TinyASRLinear
    private let outputLayer: TinyASRLinear
    private let durationLayer: TinyASRLinear?

    init(weights: TinyASRWeights, configuration: TinyASRConfiguration, language: Int) throws {
        let vocabulary = configuration.tokens.count
        let embedding = try weights.tensor("decoder.embedding.weight", shape: [vocabulary, nil])
        let size = embedding.columns
        guard size.isMultiple(of: 4) else {
            throw SpeechRecognitionError.missingAssets("The TinyASR decoder has an odd width.")
        }
        decoderSize = size
        embeddings = try weights.values("decoder.embedding.weight", shape: [vocabulary, size])
        context = configuration.context
        allowed = configuration.allowedTokens(language: language)
        guard allowed.first == 0 else {
            throw SpeechRecognitionError.missingAssets("The TinyASR pack has no blank token.")
        }
        let second = configuration.secondConvolution
        convolution = try weights.values(
            "decoder.conv.weight",
            shape: [size, 4, second > 0 ? context - second + 1 : context]
        )
        secondConvolution =
            second == 0
            ? nil
            : SecondConvolution(
                width: second,
                weights: try weights.values("decoder.conv2_dw.weight", shape: [size, 1, second]),
                bias: try weights.values("decoder.conv2_dw.bias", shape: [size]),
                input: try weights.linear("decoder.conv2_in", inputs: size, outputs: size),
                output: try weights.linear(
                    "decoder.conv2_out",
                    inputs: size / 2,
                    outputs: size,
                    hasBias: false
                ),
                gate: try weights.values("decoder.conv2_gate.g", shape: [1])[0]
            )
        if weights.contains("decoder.lstm.weight_ih_l0") {
            // The rows are the four gates of each hidden value.
            let hidden = try weights.tensor("decoder.lstm.weight_hh_l0", shape: [nil, nil]).columns
            let gates = 4 * hidden
            memory = Memory(
                cell: TinyASRLSTM(
                    input: TinyASRLinear(
                        weights: try weights.values(
                            "decoder.lstm.weight_ih_l0",
                            shape: [gates, size]
                        ),
                        inputs: size,
                        bias: vDSP.add(
                            try weights.values("decoder.lstm.bias_ih_l0", shape: [gates]),
                            try weights.values("decoder.lstm.bias_hh_l0", shape: [gates])
                        )
                    ),
                    recurrent: TinyASRLinear(
                        weights: try weights.values(
                            "decoder.lstm.weight_hh_l0",
                            shape: [gates, hidden]
                        ),
                        inputs: hidden,
                        bias: nil
                    )
                ),
                projection: try weights.linear(
                    "decoder.lstm_proj",
                    inputs: hidden,
                    outputs: size,
                    hasBias: false
                ),
                gate: try weights.values("decoder.lstm_gate_m.g", shape: [1])[0]
            )
        } else {
            memory = nil
        }
        languageVector =
            weights.contains("lang_dec.weight")
            ? try weights.languageVector("lang_dec.weight", language: language, size: size) : nil
        let encoder = try weights.tensor("joiner.encoder_proj.weight", shape: [nil, nil])
        encoderSize = encoder.columns
        encoderProjection = try weights.linear("joiner.encoder_proj", inputs: encoder.columns)
        decoderProjection = try weights.linear(
            "joiner.decoder_proj",
            inputs: size,
            outputs: encoder.rows
        )
        let output = try weights.tensor("joiner.output_linear.weight", shape: [vocabulary, encoder.rows])
        let bias = try weights.values("joiner.output_linear.bias", shape: [vocabulary])
        outputLayer = TinyASRLinear(
            weights: allowed.flatMap { output.row($0) },
            inputs: encoder.rows,
            bias: allowed.map { bias[$0] }
        )
        durationLayer =
            weights.contains("joiner.duration_linear.weight")
            ? try weights.linear("joiner.duration_linear", inputs: encoder.rows) : nil
        if let durationLayer, durationLayer.outputs < 2 {
            throw SpeechRecognitionError.missingAssets("The TinyASR duration layer is too small.")
        }
    }

    // MARK: Search

    /// The most likely tokens of an encoder output.
    /// - Parameters:
    ///   - encoded: `[frames × encoderSize]` values.
    ///   - beamWidth: The number of hypotheses, or 1 for a greedy search.
    func search(_ encoded: [Float], beamWidth: Int) throws -> [Token] {
        guard !encoded.isEmpty else { return [] }
        let frames = encoderProjection(encoded)
        if let durationLayer {
            return beamWidth > 1
                ? try searchBeam(frames, durations: durationLayer, width: beamWidth)
                : try searchGreedily(frames, durations: durationLayer)
        }
        return beamWidth > 1
            ? try searchBeam(frames, width: beamWidth) : try searchGreedily(frames)
    }

    private func searchGreedily(_ frames: [Float]) throws -> [Token] {
        var state = initialState()
        var tokens: [Token] = []
        for frame in 0 ..< frames.count / encoderProjection.outputs {
            try Task.checkCancellation()
            for _ in 0 ..< Self.maximumSymbols {
                let id = allowed[Self.argmax(outputLayer(joined(frames, frame, state)))]
                guard id != 0 else { break }
                tokens.append(Token(id: id, frame: frame))
                advance(&state, by: id)
            }
        }
        return tokens
    }

    private func searchGreedily(_ frames: [Float], durations: TinyASRLinear) throws -> [Token] {
        var state = initialState()
        var tokens: [Token] = []
        var frame = 0
        var still = 0
        while frame < frames.count / encoderProjection.outputs {
            try Task.checkCancellation()
            let joined = joined(frames, frame, state)
            let id = allowed[Self.argmax(outputLayer(joined))]
            var duration: Int
            if id == 0 {
                // A blank always moves on.
                duration = 1 + Self.argmax(Array(durations(joined).dropFirst()))
                still = 0
            } else {
                duration = Self.argmax(durations(joined))
                tokens.append(Token(id: id, frame: frame))
                advance(&state, by: id)
                still = duration == 0 ? still + 1 : 0
                if still >= Self.maximumZeroDurations {
                    duration = 1
                    still = 0
                }
            }
            frame += duration
        }
        return tokens
    }

    private struct Hypothesis {
        var state: DecoderState
        var score: Float = 0
        var tokens: [Token] = []
        /// Whether the decoder has not read the last token yet.
        var isPending = false

        mutating func append(_ token: Token) {
            tokens.append(token)
            isPending = true
        }
    }

    /// The modified beam search of icefall: at most one token on each frame.
    private func searchBeam(_ frames: [Float], width: Int) throws -> [Token] {
        var beam = [Hypothesis(state: initialState())]
        for frame in 0 ..< frames.count / encoderProjection.outputs {
            try Task.checkCancellation()
            var best = Best<(hypothesis: Int, index: Int)>(count: width)
            let scores = logProbabilities(outputLayer, frames, frame, beam)
            for (hypothesis, scores) in scores.enumerated() {
                let base = beam[hypothesis].score
                for (index, score) in scores.enumerated() where best.accepts(base + score) {
                    best.insert((hypothesis, index), score: base + score)
                }
            }
            var next: [Hypothesis] = []
            for (score, choice) in best.elements {
                var hypothesis = beam[choice.hypothesis]
                hypothesis.score = score
                let id = allowed[choice.index]
                if id != 0 { hypothesis.append(Token(id: id, frame: frame)) }
                Self.merge(hypothesis, into: &next)
            }
            for index in next.indices { settle(&next[index]) }
            beam = next
        }
        return Self.best(beam)
    }

    /// A beam search over tokens and durations.
    private func searchBeam(
        _ frames: [Float],
        durations: TinyASRLinear,
        width: Int
    ) throws -> [Token] {
        let count = frames.count / encoderProjection.outputs
        // The hypotheses that continue at each frame; the last element holds the finished ones.
        var waiting = [[Hypothesis]](repeating: [], count: count + 1)
        waiting[0] = [Hypothesis(state: initialState())]
        for frame in 0 ..< count {
            try Task.checkCancellation()
            var current = waiting[frame]
            waiting[frame] = []
            for _ in 0 ... Self.maximumZeroDurations where !current.isEmpty {
                var kept = Best<Hypothesis>(count: width)
                for hypothesis in current where kept.accepts(hypothesis.score) {
                    kept.insert(hypothesis, score: hypothesis.score)
                }
                current = kept.elements.map(\.element)
                for index in current.indices { settle(&current[index]) }
                let tokenScores = logProbabilities(outputLayer, frames, frame, current)
                let durationScores = logProbabilities(durations, frames, frame, current)
                var staying: [Hypothesis] = []
                for (index, hypothesis) in current.enumerated() {
                    var tokens = Best<Int>(count: width)
                    for (token, score) in tokenScores[index].enumerated() where tokens.accepts(score) {
                        tokens.insert(token, score: score)
                    }
                    var best = Best<(id: Int, duration: Int)>(count: width)
                    for (tokenScore, token) in tokens.elements {
                        let id = allowed[token]
                        for (duration, durationScore) in durationScores[index].enumerated() {
                            if id == 0, duration == 0 { continue }
                            let score = hypothesis.score + tokenScore + durationScore
                            if best.accepts(score) { best.insert((id, duration), score: score) }
                        }
                    }
                    for (score, choice) in best.elements {
                        var next = hypothesis
                        next.score = score
                        if choice.id != 0 { next.append(Token(id: choice.id, frame: frame)) }
                        if choice.duration == 0 {
                            Self.merge(next, into: &staying)
                        } else {
                            Self.merge(next, into: &waiting[min(frame + choice.duration, count)])
                        }
                    }
                }
                current = staying
            }
            for var hypothesis in current {
                settle(&hypothesis)
                Self.merge(hypothesis, into: &waiting[frame + 1])
            }
        }
        return Self.best(waiting[count])
    }

    /// The highest scores and their elements, in descending order; the earlier of two equals is first.
    private struct Best<Element> {
        let count: Int
        private(set) var elements: [(score: Float, element: Element)] = []

        init(count: Int) { self.count = count }

        func accepts(_ score: Float) -> Bool {
            elements.count < count || score > elements[elements.count - 1].score
        }

        mutating func insert(_ element: Element, score: Float) {
            let index = elements.firstIndex { score > $0.score } ?? elements.count
            elements.insert((score, element), at: index)
            if elements.count > count { elements.removeLast() }
        }
    }

    /// Adds a hypothesis, or its probability to the hypothesis that has the same tokens.
    private static func merge(_ hypothesis: Hypothesis, into list: inout [Hypothesis]) {
        let same = list.firstIndex {
            $0.tokens.count == hypothesis.tokens.count
                && zip($0.tokens, hypothesis.tokens).allSatisfy { $0.id == $1.id }
        }
        guard let same else { return list.append(hypothesis) }
        let (high, low) = (
            max(list[same].score, hypothesis.score), min(list[same].score, hypothesis.score)
        )
        list[same].score = high + log(1 + exp(low - high))
    }

    private static func best(_ hypotheses: [Hypothesis]) -> [Token] {
        // The last of equal scores, as in the reference.
        hypotheses.reduce(nil as Hypothesis?) { best, next in
            best.map { next.score >= $0.score ? next : $0 } ?? next
        }?.tokens ?? []
    }

    private static func argmax(_ values: [Float]) -> Int {
        Int(vDSP.indexOfMaximum(values).0)
    }

    private func logProbabilities(
        _ layer: TinyASRLinear,
        _ frames: [Float],
        _ frame: Int,
        _ hypotheses: [Hypothesis]
    ) -> [[Float]] {
        let values = layer(hypotheses.flatMap { joined(frames, frame, $0.state) })
        return stride(from: 0, to: values.count, by: layer.outputs).map {
            var row = Array(values[$0 ..< $0 + layer.outputs])
            let maximum = vDSP.maximum(row)
            vDSP.add(-maximum, row, result: &row)
            return vDSP.add(-log(vDSP.sum(vForce.exp(row))), row)
        }
    }

    // MARK: Networks

    private func initialState() -> DecoderState { state(after: []) }

    private func state(after tokens: [Int]) -> DecoderState {
        var state = DecoderState(
            history: [Int](repeating: 0, count: context),
            memory: memory?.cell.initialState
        )
        // The LSTM has read one blank token before the text.
        if let memory, var cells = state.memory {
            memory.cell.step(embedding(0), state: &cells)
            state.memory = cells
        }
        for token in tokens { read(token, &state) }
        state.output = output(of: state)
        return state
    }

    private func read(_ token: Int, _ state: inout DecoderState) {
        state.history.removeFirst()
        state.history.append(token)
        if let memory, var cells = state.memory {
            memory.cell.step(embedding(token), state: &cells)
            state.memory = cells
        }
    }

    private func advance(_ state: inout DecoderState, by token: Int) {
        read(token, &state)
        state.output = output(of: state)
    }

    private func settle(_ hypothesis: inout Hypothesis) {
        guard hypothesis.isPending, let last = hypothesis.tokens.last else { return }
        advance(&hypothesis.state, by: last.id)
        hypothesis.isPending = false
    }

    private func output(of state: DecoderState) -> [Float] {
        var values = decoded(state)
        if let languageVector { vDSP.add(values, languageVector, result: &values) }
        return decoderProjection(values)
    }

    /// The decoder's output after a text, without the language vector, for the end-of-turn head.
    func decoderOutput(after tokens: [Int]) -> [Float] { decoded(state(after: tokens)) }

    private func decoded(_ state: DecoderState) -> [Float] {
        let size = decoderSize
        let positions = secondConvolution?.width ?? 1
        let width = context - positions + 1
        let rows = state.history.flatMap(embedding)
        // A convolution in groups of four channels, then ReLU.
        var first = [Float](repeating: 0, count: positions * size)
        for position in 0 ..< positions {
            for channel in 0 ..< size {
                var sum: Float = 0
                for input in 0 ..< 4 {
                    for tap in 0 ..< width {
                        sum +=
                            convolution[(channel * 4 + input) * width + tap]
                            * rows[(position + tap) * size + channel / 4 * 4 + input]
                    }
                }
                first[position * size + channel] = max(0, sum)
            }
        }
        var values = Array(first.suffix(size))
        if let second = secondConvolution {
            var mixed = second.bias
            for channel in 0 ..< size {
                for position in 0 ..< positions {
                    mixed[channel] +=
                        second.weights[channel * positions + position]
                        * first[position * size + channel]
                }
            }
            let gated = second.input(mixed)
            let half = size / 2
            let products = (0 ..< half).map {
                gated[$0] * gated[half + $0] * sigmoid(gated[half + $0])
            }
            values = vDSP.add(values, vDSP.multiply(second.gate, second.output(products)))
        }
        if let memory, let cells = state.memory {
            values = vDSP.add(values, vDSP.multiply(memory.gate, memory.projection(cells.hidden)))
        }
        return values
    }

    private func embedding(_ token: Int) -> [Float] {
        Array(embeddings[token * decoderSize ..< (token + 1) * decoderSize])
    }

    /// The joiner's hidden values for one frame.
    private func joined(_ frames: [Float], _ frame: Int, _ state: DecoderState) -> [Float] {
        let size = encoderProjection.outputs
        return vForce.tanh(vDSP.add(frames[frame * size ..< (frame + 1) * size], state.output))
    }
}

/// The head that decides whether a speaker has finished, from the end of an encoder output and its text.
///
/// Some packs have none. It follows `Head` in TinyASR's `src/model.rs`.
struct TinyASRTurnDetector: Sendable {
    /// The number of encoder frames that the head reads.
    static let frameCount = 50

    private let encoder: TinyASRLinear
    private let positions: [Float]
    private let attention: TinyASRLinear
    private let decoder: TinyASRLinear
    private let hidden: TinyASRLinear
    private let output: TinyASRLinear

    /// Returns `nil` if the pack has no head.
    init?(weights: TinyASRWeights, transducer: TinyASRTransducer) throws {
        guard weights.contains("eou_head.e.0.weight") else { return nil }
        encoder = try weights.linear("eou_head.e.0", inputs: transducer.encoderSize)
        let size = encoder.outputs
        positions = try weights.values("eou_head.pos", shape: [Self.frameCount, size])
        attention = try weights.linear("eou_head.att", inputs: size, outputs: 1)
        decoder = try weights.linear("eou_head.d.0", inputs: transducer.decoderSize)
        hidden = try weights.linear("eou_head.out.0", inputs: 2 * size + decoder.outputs)
        output = try weights.linear("eou_head.out.2", inputs: hidden.outputs, outputs: 1)
    }

    /// The probability that the speaker has finished.
    /// - Parameters:
    ///   - encoded: `[frames × encoderSize]` values, with at least one frame.
    ///   - transducer: The decoder of the same pack.
    func probability(_ encoded: [Float], transducer: TinyASRTransducer) throws -> Float {
        let text = try transducer.search(encoded, beamWidth: 1).map(\.id)
            .filter { $0 != TinyASRTransducer.endOfUtterance }
        let size = encoder.outputs
        let frames = min(Self.frameCount, encoded.count / transducer.encoderSize)
        let rows = vDSP.add(
            Self.gelu(encoder(Array(encoded.suffix(frames * transducer.encoderSize)))),
            positions.suffix(frames * size)
        )
        var weights = attention(rows)
        weights = vForce.exp(vDSP.add(-vDSP.maximum(weights), weights))
        vDSP.divide(weights, vDSP.sum(weights), result: &weights)
        var input = [Float](repeating: 0, count: size)
        for frame in 0 ..< frames {
            for column in 0 ..< size { input[column] += weights[frame] * rows[frame * size + column] }
        }
        input += rows.suffix(size)
        input += Self.gelu(decoder(transducer.decoderOutput(after: text)))
        return sigmoid(output(Self.gelu(hidden(input)))[0])
    }

    private static func gelu(_ values: [Float]) -> [Float] {
        values.map { 0.5 * $0 * (1 + erff($0 * Float(0.5).squareRoot())) }
    }
}
