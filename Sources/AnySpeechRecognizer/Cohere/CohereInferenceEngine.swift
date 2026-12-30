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
    /// - Parameter classes: The CTC classes to score, which must be distinct.
    func alignmentLogits(classes: [Int]) throws -> CohereAlignmentLogits
}

/// Runs `AudioEncoder.mlmodelc`, `TextDecoder.mlmodelc`, and `WordAligner.mlmodelc` with Core ML.
///
/// The encoder accepts one or more configured window lengths (and the word aligner accepts
/// their shapes), and each segment runs in the shortest window that holds its valid frames.
/// The padding is masked, so in exact arithmetic the window does not change the results; in
/// float16 on the GPU, rounding can still differ slightly between windows. The engine loads the
/// encoder once for each window, because on the GPU, Core ML prepares a model again for each
/// change of input shape, which took longer than the prediction; the instances share the file.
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

    /// The input and output shapes of a Core ML model, read from its description for load-time
    /// validation and tests.
    struct ModelInterface: Sendable, Equatable {
        enum ShapeConstraint: Sendable, Equatable {
            case fixed([Int])
            case enumerated([[Int]])
            case range([ClosedRange<Int>])

            func accepts(_ shape: [Int]) -> Bool {
                switch self {
                case .fixed(let expected):
                    expected == shape
                case .enumerated(let shapes):
                    shapes.contains(shape)
                case .range(let ranges):
                    ranges.count == shape.count
                        && zip(ranges, shape).allSatisfy { $0.contains($1) }
                }
            }
        }

        let inputs: [String: ShapeConstraint]
        let outputs: Set<String>

        init(inputs: [String: ShapeConstraint], outputs: Set<String> = []) {
            self.inputs = inputs
            self.outputs = outputs
        }

        init(_ description: MLModelDescription) {
            var inputs: [String: ShapeConstraint] = [:]
            for (name, feature) in description.inputDescriptionsByName {
                guard let constraint = feature.multiArrayConstraint else { continue }
                let flexibility = constraint.shapeConstraint
                switch flexibility.type {
                case .enumerated:
                    inputs[name] = .enumerated(
                        flexibility.enumeratedShapes.map { $0.map(\.intValue) }
                    )
                case .range:
                    let ranges: [ClosedRange<Int>] = flexibility.sizeRangeForDimension.compactMap {
                        let range = $0.rangeValue
                        guard range.location >= 0, range.length > 0 else { return nil }
                        let (upper, overflow) = range.location.addingReportingOverflow(
                            range.length - 1
                        )
                        return range.location ... (overflow ? Int.max : upper)
                    }
                    if ranges.count == flexibility.sizeRangeForDimension.count {
                        inputs[name] = .range(ranges)
                    }
                default:
                    inputs[name] = .fixed(constraint.shape.map(\.intValue))
                }
            }
            self.inputs = inputs
            self.outputs = Set(
                description.outputDescriptionsByName.compactMap { name, feature in
                    feature.multiArrayConstraint != nil ? name : nil
                }
            )
        }
    }

    /// The encoder and inputs of one window.
    private struct Window {
        let frames: Int
        let encoder: MLModel
        let mel: MLMultiArray
        let input: MLDictionaryFeatureProvider
    }

    let configuration: CohereModelConfiguration
    private let decoder: MLModel
    private let aligner: MLModel?
    private let state: MLState
    private var position = 0
    private let windows: [Window]
    /// The current segment's window, and the encoder's output for it.
    private var encoded: (window: Window, output: any MLFeatureProvider)?
    private let melLength: MLMultiArray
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
        let models = try Self.loadModels(
            configuration: configuration,
            loadsAligner: loadsAligner,
            load: { name in
                switch name {
                case Self.encoderName: try load(name, units: encoderComputeUnits)
                case Self.decoderName: try load(name, units: decoderComputeUnits)
                // On the GPU and the Neural Engine, the aligner's outputs were wrong.
                default: try load(name, units: .cpuOnly)
                }
            },
            interface: { ModelInterface($0.modelDescription) }
        )
        decoder = models.decoder
        aligner = models.aligner
        let audio = configuration.audio
        let length = try array([1], .int32)
        melLength = length
        windows = try zip(audio.windows, models.encoders).map { frames, encoder in
            let mel = try array([1, audio.melBins, frames], .float32)
            let input = try MLDictionaryFeatureProvider(dictionary: [
                "mel": mel, "mel_length": length,
            ])
            return Window(frames: frames, encoder: encoder, mel: mel, input: input)
        }
        inputIds = try array([1, 1], .int32)
        positionIds = try array([1], .int32)
        causalMask = try array([1, 1, 1, configuration.contextLength], .float32)
        crossMask = try array([1, 1, 1, audio.tokens], .float32)
        decoderInput = try MLDictionaryFeatureProvider(dictionary: [
            "input_ids": inputIds, "position_ids": positionIds, "causal_mask": causalMask,
            "cross_mask": crossMask,
        ])
        state = decoder.makeState()
    }

    /// Loads the decoder, the word aligner if the engine needs it, and one encoder per window,
    /// validating each model before the next one loads. A cancellation of the task stops the load
    /// before the next model.
    static func loadModels<Model>(
        configuration: CohereModelConfiguration,
        loadsAligner: Bool,
        load: (_ name: String) throws -> Model,
        interface: (Model) -> ModelInterface
    ) throws -> (decoder: Model, aligner: Model?, encoders: [Model]) {
        func loadNext(_ name: String) throws -> Model {
            try Task.checkCancellation()
            return try load(name)
        }
        let decoder = try loadNext(decoderName)
        try validateDecoder(interface(decoder), configuration: configuration)
        var aligner: Model?
        if loadsAligner {
            let model = try loadNext(alignerName)
            try validateAligner(interface(model), configuration: configuration)
            aligner = model
        }
        let encoders = try loadEncoders(
            configuration: configuration,
            load: { try loadNext(encoderName) },
            interface: interface
        )
        return (decoder, aligner, encoders)
    }

    /// Loads one encoder per window, validating `audio.windows` against the first encoder's
    /// accepted `mel` shapes before loading any additional instances.
    static func loadEncoders<Encoder>(
        configuration: CohereModelConfiguration,
        load: () throws -> Encoder,
        interface: (Encoder) -> ModelInterface
    ) throws -> [Encoder] {
        let first = try load()
        try validateEncoder(interface(first), configuration: configuration)
        var encoders = [first]
        encoders.reserveCapacity(configuration.audio.windows.count)
        for _ in 1 ..< configuration.audio.windows.count {
            encoders.append(try load())
        }
        return encoders
    }

    /// Checks that the encoder's fixed or enumerated `mel` shapes match `audio.windows`.
    static func validateEncoder(
        _ encoder: ModelInterface,
        configuration: CohereModelConfiguration
    ) throws {
        let audio = configuration.audio
        let configured =
            audio.windows.count <= 10
            ? "\(audio.windows)" : "with \(audio.windows.count) entries"
        let acceptedShapes: [[Int]]
        switch encoder.inputs["mel"] {
        case .fixed(let shape):
            acceptedShapes = [shape]
        case .enumerated(let shapes) where !shapes.isEmpty:
            acceptedShapes = shapes
        default:
            throw SpeechRecognitionError.missingAssets(
                "The Cohere Transcribe \(Self.encoderName) mel input does not declare fixed or "
                    + "enumerated shapes for audio.windows \(configured)."
            )
        }
        guard
            acceptedShapes.allSatisfy({ shape in
                shape.count == 3 && shape[0] == 1 && shape[1] == audio.melBins && shape[2] > 0
            })
        else {
            throw SpeechRecognitionError.missingAssets(
                "The Cohere Transcribe \(Self.encoderName) mel input does not match "
                    + "audio.windows \(configured) with \(audio.melBins) mel bins."
            )
        }
        let expectedWindows = Array(Set(acceptedShapes.map { $0[2] })).sorted()
        guard audio.windows == expectedWindows else {
            throw SpeechRecognitionError.missingAssets(
                "The Cohere Transcribe \(Self.configurationName) has audio.windows \(configured), "
                    + "and \(Self.encoderName) expects \(expectedWindows)."
            )
        }
    }

    /// Checks that the text decoder accepts the configured mask shapes.
    static func validateDecoder(
        _ decoder: ModelInterface,
        configuration: CohereModelConfiguration
    ) throws {
        let masks: [(name: String, shape: [Int])] = [
            ("causal_mask", [1, 1, 1, configuration.contextLength]),
            ("cross_mask", [1, 1, 1, configuration.audio.tokens]),
        ]
        for (name, shape) in masks {
            guard decoder.inputs[name]?.accepts(shape) == true else {
                throw SpeechRecognitionError.missingAssets(
                    "The Cohere Transcribe \(Self.decoderName) input \(name) does not match "
                        + "the shape in \(Self.configurationName)."
                )
            }
        }
    }

    /// Checks that the word aligner accepts the contract 2 inputs and outputs for every window.
    static func validateAligner(
        _ aligner: ModelInterface,
        configuration: CohereModelConfiguration
    ) throws {
        let audio = configuration.audio
        let classes = configuration.alignment.classes
        guard
            case .range(let classRanges) = aligner.inputs["classes"],
            classRanges.count == 1,
            classRanges[0].lowerBound <= 1
        else {
            throw SpeechRecognitionError.missingAssets(
                "The Cohere Transcribe \(Self.alignerName) input classes does not declare a "
                    + "1...\(classes) range as \(Self.configurationName) requires."
            )
        }
        let declaredClasses = classRanges[0].upperBound
        guard declaredClasses == classes else {
            throw SpeechRecognitionError.missingAssets(
                "The Cohere Transcribe \(Self.alignerName) input classes has upper bound "
                    + "\(declaredClasses), and \(Self.configurationName) requires \(classes)."
            )
        }
        for name in ["timestamp_states", "boundary_states"] {
            let valid =
                !audio.windows.isEmpty
                && (aligner.inputs[name].map { constraint in
                    audio.windows.allSatisfy { frames in
                        constraint.accepts([
                            1, configuration.tokenCount(frames: frames),
                            configuration.encoderHiddenSize,
                        ])
                    }
                } ?? false)
            guard valid else {
                throw SpeechRecognitionError.missingAssets(
                    "The Cohere Transcribe \(Self.alignerName) input \(name) does not accept "
                        + "the configured state shapes."
                )
            }
        }
        let acceptsMel =
            !audio.windows.isEmpty
            && (aligner.inputs["mel"].map { constraint in
                audio.windows.allSatisfy { frames in
                    constraint.accepts([1, audio.melBins, frames])
                }
            } ?? false)
        guard acceptsMel else {
            throw SpeechRecognitionError.missingAssets(
                "The Cohere Transcribe \(Self.alignerName) input mel does not accept "
                    + "audio.windows \(audio.windows)."
            )
        }
        guard aligner.inputs["mel_length"]?.accepts([1]) == true else {
            throw SpeechRecognitionError.missingAssets(
                "The Cohere Transcribe \(Self.alignerName) input mel_length does not accept [1]."
            )
        }
        for name in ["class_logits", "boundary_logits"] {
            guard aligner.outputs.contains(name) else {
                throw SpeechRecognitionError.missingAssets(
                    "The Cohere Transcribe \(Self.alignerName) does not have a \(name) output."
                )
            }
        }
    }

    /// The index of the shortest window in `windows` that holds `validFrameCount` frames,
    /// or `nil` when `validFrameCount` is not positive or exceeds every window.
    static func windowIndex(for validFrameCount: Int, in windows: [Int]) -> Int? {
        guard validFrameCount > 0 else { return nil }
        return windows.firstIndex { $0 >= validFrameCount }
    }

    /// Sets the cross-attention mask for `validTokenCount` valid encoder tokens and masks every
    /// position of the causal mask for a new sequence.
    static func resetMasks(
        crossMask: MLMultiArray,
        causalMask: MLMultiArray,
        validTokenCount: Int
    ) {
        crossMask.withUnsafeMutableBufferPointer(ofType: Float.self) { mask, _ in
            for index in mask.indices {
                mask[index] = index < validTokenCount ? 0 : Self.maskedValue
            }
        }
        causalMask.withUnsafeMutableBufferPointer(ofType: Float.self) { mask, _ in
            mask.update(repeating: Self.maskedValue)
        }
    }

    func encode(_ features: UnsafeBufferPointer<Float>, validFrameCount: Int) throws {
        let audio = configuration.audio
        precondition(features.count == audio.melBins * audio.frames)
        guard
            let index = Self.windowIndex(
                for: validFrameCount,
                in: audio.windows
            )
        else {
            throw Self.invalidOutput("encoder")
        }
        let window = windows[index]
        // The features of the window's frames, which hold the valid ones.
        window.mel.withUnsafeMutableBufferPointer(ofType: Float.self) { values, strides in
            for bin in 0 ..< audio.melBins {
                (values.baseAddress! + bin * strides[1]).update(
                    from: features.baseAddress! + bin * audio.frames,
                    count: window.frames
                )
            }
        }
        melLength[0] = NSNumber(value: Int32(validFrameCount))
        let result = try reportingBackendFailures {
            try window.encoder.prediction(from: window.input)
        }
        let tokens = configuration.tokenCount(frames: window.frames)
        for (output, name) in [("cross_keys", "cross_key"), ("cross_values", "cross_value")] {
            let shape = [
                configuration.decoderLayers, configuration.attentionHeads, tokens,
                configuration.headSize,
            ]
            guard let source = result.featureValue(for: output)?.multiArrayValue,
                source.dataType == .float16, source.shape.map(\.intValue) == shape
            else { throw Self.invalidOutput("encoder") }
            for layer in 0 ..< configuration.decoderLayers {
                try state.withMultiArray(for: "\(name)_\(layer)") { destination in
                    guard destination.dataType == .float16,
                        destination.shape.map(\.intValue)
                            == [1, configuration.attentionHeads, audio.tokens, configuration.headSize]
                    else { throw Self.invalidOutput("decoder") }
                    Self.copy(source, at: layer, to: destination)
                }
            }
        }
        encoded = (window, result)
        position = 0
        Self.resetMasks(
            crossMask: crossMask,
            causalMask: causalMask,
            validTokenCount: configuration.tokenCount(frames: validFrameCount)
        )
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

    func alignmentLogits(classes: [Int]) throws -> CohereAlignmentLogits {
        guard let aligner, let (window, output) = encoded,
            let states = output.featureValue(for: "timestamp_states"),
            let boundaryStates = output.featureValue(for: "boundary_states"),
            !classes.isEmpty
        else { throw Self.invalidOutput("encoder") }
        let result = try reportingBackendFailures {
            let indices = try MLMultiArray(shape: [NSNumber(value: classes.count)], dataType: .int32)
            for (index, value) in classes.enumerated() { indices[index] = NSNumber(value: Int32(value)) }
            let input = try MLDictionaryFeatureProvider(dictionary: [
                "timestamp_states": states, "boundary_states": boundaryStates, "mel": window.mel,
                "mel_length": melLength, "classes": indices,
            ])
            return try aligner.prediction(from: input)
        }
        let tokens = configuration.tokenCount(frames: window.frames)
        guard let labels = result.featureValue(for: "class_logits")?.multiArrayValue,
            let boundaries = result.featureValue(for: "boundary_logits")?.multiArrayValue,
            labels.shape.map(\.intValue) == [tokens, classes.count],
            boundaries.shape.map(\.intValue) == [window.frames, 2]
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
    /// into a state, `[1, heads, stateTokens, size]`, and zeroes the state's later tokens.
    static func copy(_ source: MLMultiArray, at layer: Int, to destination: MLMultiArray) {
        let (heads, tokens, size) = (
            source.shape[1].intValue, source.shape[2].intValue, source.shape[3].intValue
        )
        let stateTokens = destination.shape[2].intValue
        // Raw 16-bit values, because macOS has no Float16 on Intel.
        let sourceStrides = source.strides.map(\.intValue)
        source.withUnsafeBytes { bytes in
            let values = bytes.assumingMemoryBound(to: UInt16.self)
            destination.withUnsafeMutableBytes { bytes, strides in
                let output = bytes.assumingMemoryBound(to: UInt16.self)
                for head in 0 ..< heads {
                    for token in 0 ..< stateTokens {
                        let to = head * strides[1] + token * strides[2]
                        guard token < tokens else {
                            for index in 0 ..< size { output[to + index * strides[3]] = 0 }
                            continue
                        }
                        let from =
                            layer * sourceStrides[0] + head * sourceStrides[1]
                            + token * sourceStrides[2]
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
