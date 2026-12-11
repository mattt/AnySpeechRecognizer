import CoreML
import Foundation

/// Runs the audio encoder, text decoder, and word aligner of a Cohere Transcribe model.
///
/// The recognizer computes features, builds prompts, and decodes; the engine only runs models.
/// Tests use a fake engine.
protocol CohereInferenceEngine: AnyObject {
    var configuration: CohereModelConfiguration { get }

    /// Encodes the mel features of one segment, and starts an empty token sequence.
    /// - Parameters:
    ///   - features: `[melBins × frames]` features in mel-major order, zero after the valid frames.
    ///   - validFrameCount: The number of valid frames, from 1 to `frames`.
    func encode(_ features: UnsafeBufferPointer<Float>, validFrameCount: Int) throws

    /// Appends a token to the sequence.
    /// - Returns: The most likely next token.
    func predict(after token: Int) throws -> Int

    /// The word timestamp and word boundary heads' outputs for the encoded segment.
    func alignmentLogits() throws -> CohereAlignmentLogits
}

/// Runs `AudioEncoder.mlmodelc`, `TextDecoder.mlmodelc`, and `WordAligner.mlmodelc` with Core ML.
///
/// The encoder computes the keys and values of the decoder's cross-attention once for each
/// segment, and the engine copies them into the decoder's Core ML states, which also hold its
/// KV cache. A new sequence overwrites the cache, whose later positions the causal mask hides.
///
/// The engine owns its models and arrays, so one owner uses it at a time.
final class CoreMLCohereEngine: CohereInferenceEngine {
    static let encoderName = "AudioEncoder.mlmodelc"
    static let decoderName = "TextDecoder.mlmodelc"
    static let alignerName = "WordAligner.mlmodelc"
    static let tokenizersName = "tokenizers.json"
    static let configurationName = "cohere_transcribe_config.json"
    /// The additive mask value for positions that a token must not attend to.
    static let maskedValue: Float = -1e4

    let configuration: CohereModelConfiguration
    private let encoder: MLModel
    private let decoder: MLModel
    private let aligner: MLModel?
    private let state: MLState
    private var position = 0
    /// The encoder's output for the current segment.
    private var encoded: (any MLFeatureProvider)?
    private let mel: MLMultiArray
    private let melLength: MLMultiArray
    private let encoderInput: MLDictionaryFeatureProvider
    private let inputIds: MLMultiArray
    private let positionIds: MLMultiArray
    private let causalMask: MLMultiArray
    private let crossMask: MLMultiArray
    private let decoderInput: MLDictionaryFeatureProvider

    /// Loads the models from a directory without downloading.
    /// - Parameter loadsAligner: Whether to load the word aligner, which only word times need.
    init(
        directory: URL,
        configuration: CohereModelConfiguration,
        encoderComputeUnits: MLComputeUnits,
        decoderComputeUnits: MLComputeUnits,
        loadsAligner: Bool
    ) throws {
        func load(_ name: String, units: MLComputeUnits) throws -> MLModel {
            let url = directory.appending(path: name)
            guard FileManager.default.fileExists(atPath: url.path) else {
                throw SpeechRecognitionError.missingAssets(
                    "Missing Cohere Transcribe model \(url.path)."
                )
            }
            let options = MLModelConfiguration()
            options.computeUnits = units
            return try MLModel(contentsOf: url, configuration: options)
        }
        func array(_ shape: [Int], _ type: MLMultiArrayDataType) throws -> MLMultiArray {
            try MLMultiArray(shape: shape.map { NSNumber(value: $0) }, dataType: type)
        }
        self.configuration = configuration
        encoder = try load(Self.encoderName, units: encoderComputeUnits)
        decoder = try load(Self.decoderName, units: decoderComputeUnits)
        // On the GPU and the Neural Engine, the heads' outputs were wrong.
        aligner = loadsAligner ? try load(Self.alignerName, units: .cpuOnly) : nil
        let audio = configuration.audio
        mel = try array([1, audio.melBins, audio.frames], .float32)
        melLength = try array([1], .int32)
        encoderInput = try MLDictionaryFeatureProvider(dictionary: [
            "mel": mel, "mel_length": melLength,
        ])
        inputIds = try array([1, 1], .int32)
        positionIds = try array([1], .int32)
        causalMask = try array([1, 1, 1, configuration.contextLength], .float32)
        crossMask = try array([1, 1, 1, audio.tokens], .float32)
        decoderInput = try MLDictionaryFeatureProvider(dictionary: [
            "input_ids": inputIds, "position_ids": positionIds, "causal_mask": causalMask,
            "cross_mask": crossMask,
        ])
        func shape(_ model: MLModel, input name: String) -> [NSNumber]? {
            model.modelDescription.inputDescriptionsByName[name]?.multiArrayConstraint?.shape
        }
        guard shape(encoder, input: "mel") == mel.shape,
            shape(decoder, input: "causal_mask") == causalMask.shape,
            shape(decoder, input: "cross_mask") == crossMask.shape
        else {
            throw SpeechRecognitionError.missingAssets(
                "The Cohere Transcribe models do not match the shapes in \(Self.configurationName)."
            )
        }
        state = decoder.makeState()
    }

    func encode(_ features: UnsafeBufferPointer<Float>, validFrameCount: Int) throws {
        precondition(features.count == mel.count)
        mel.withUnsafeMutableBufferPointer(ofType: Float.self) { values, _ in
            values.baseAddress!.update(from: features.baseAddress!, count: features.count)
        }
        melLength[0] = NSNumber(value: Int32(validFrameCount))
        let result = try reportingBackendFailures { try encoder.prediction(from: encoderInput) }
        for (output, name) in [("cross_keys", "cross_key"), ("cross_values", "cross_value")] {
            let shape = [
                configuration.decoderLayers, configuration.attentionHeads,
                configuration.audio.tokens, configuration.headSize,
            ]
            guard let source = result.featureValue(for: output)?.multiArrayValue,
                source.dataType == .float16, source.shape.map(\.intValue) == shape
            else { throw Self.invalidOutput("encoder") }
            for layer in 0 ..< configuration.decoderLayers {
                try state.withMultiArray(for: "\(name)_\(layer)") { destination in
                    guard destination.dataType == .float16,
                        destination.shape.map(\.intValue) == [1] + shape.dropFirst()
                    else { throw Self.invalidOutput("decoder") }
                    Self.copy(source, at: layer, to: destination)
                }
            }
        }
        encoded = result
        position = 0
        let valid = configuration.tokenCount(frames: validFrameCount)
        crossMask.withUnsafeMutableBufferPointer(ofType: Float.self) { mask, _ in
            for index in mask.indices { mask[index] = index < valid ? 0 : Self.maskedValue }
        }
        causalMask.withUnsafeMutableBufferPointer(ofType: Float.self) { mask, _ in
            mask.update(repeating: Self.maskedValue)
        }
    }

    func predict(after token: Int) throws -> Int {
        guard position < configuration.contextLength else {
            throw SpeechRecognitionError.invalidResult(
                "A Cohere Transcribe sequence exceeds the \(configuration.contextLength)-token "
                    + "context."
            )
        }
        inputIds[0] = NSNumber(value: Int32(token))
        positionIds[0] = NSNumber(value: Int32(position))
        causalMask[position] = 0
        let result = try reportingBackendFailures { try decoder.prediction(from: decoderInput, using: state) }
        position += 1
        guard let ids = result.featureValue(for: "token_ids")?.multiArrayValue, ids.count == 1,
            (0 ..< configuration.vocabularySize).contains(ids[0].intValue)
        else { throw Self.invalidOutput("decoder") }
        return ids[0].intValue
    }

    func alignmentLogits() throws -> CohereAlignmentLogits {
        guard let aligner, let encoded, let states = encoded.featureValue(for: "timestamp_states"),
            let boundaryStates = encoded.featureValue(for: "boundary_states")
        else { throw Self.invalidOutput("encoder") }
        let result = try reportingBackendFailures {
            let input = try MLDictionaryFeatureProvider(dictionary: [
                "timestamp_states": states, "boundary_states": boundaryStates, "mel": mel,
                "mel_length": melLength,
            ])
            return try aligner.prediction(from: input)
        }
        let audio = configuration.audio
        guard let labels = result.featureValue(for: "ctc_logits")?.multiArrayValue,
            let boundaries = result.featureValue(for: "boundary_logits")?.multiArrayValue,
            labels.shape.map(\.intValue) == [audio.tokens, configuration.alignment.classes],
            boundaries.shape.map(\.intValue) == [audio.frames, 2]
        else { throw Self.invalidOutput("word aligner") }
        return CohereAlignmentLogits(
            labels: MLShapedArray<Float>(converting: labels).scalars,
            boundaries: MLShapedArray<Float>(converting: boundaries).scalars
        )
    }

    private static func invalidOutput(_ model: String) -> SpeechRecognitionError {
        .invalidResult("The Cohere Transcribe \(model) output is invalid.")
    }

    /// Copies one layer of float16 keys or values, `[layers, heads, tokens, size]`,
    /// into a state, `[1, heads, tokens, size]`.
    private static func copy(_ source: MLMultiArray, at layer: Int, to destination: MLMultiArray) {
        let (heads, tokens, size) = (
            source.shape[1].intValue, source.shape[2].intValue, source.shape[3].intValue
        )
        // Raw 16-bit values, because macOS has no Float16 on Intel.
        let sourceStrides = source.strides.map(\.intValue)
        source.withUnsafeBytes { bytes in
            let values = bytes.assumingMemoryBound(to: UInt16.self)
            destination.withUnsafeMutableBytes { bytes, strides in
                let output = bytes.assumingMemoryBound(to: UInt16.self)
                for head in 0 ..< heads {
                    for token in 0 ..< tokens {
                        let from =
                            layer * sourceStrides[0] + head * sourceStrides[1]
                            + token * sourceStrides[2]
                        let to = head * strides[1] + token * strides[2]
                        if sourceStrides[3] == 1, strides[3] == 1 {
                            (output.baseAddress! + to).update(
                                from: values.baseAddress! + from,
                                count: size
                            )
                        } else {
                            for index in 0 ..< size {
                                output[to + index * strides[3]] =
                                    values[from + index * sourceStrides[3]]
                            }
                        }
                    }
                }
            }
        }
    }
}
