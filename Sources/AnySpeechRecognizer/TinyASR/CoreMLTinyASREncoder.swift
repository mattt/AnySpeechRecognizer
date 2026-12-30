import Accelerate
import CoreML
import Foundation
import os

/// Runs `AudioEncoder.mlmodelc` of a TinyASR pack with Core ML.
///
/// The model has one function for each window length, and the functions share the weights.
/// Each piece of audio runs in the shortest window that holds its frames. A mask hides the padding,
/// so that in exact arithmetic the window does not change the result.
///
/// The encoder loads a window when a piece first needs it, unless ``loadWindows()`` has loaded all of
/// them. When Core ML cannot load or run a window on the selected compute units, the encoder uses the
/// CPU for it, and also for the next pieces: 2 after the first failure, and twice as many after each
/// further one, up to 32. Then it tries the selected compute units again. An iOS app loses the GPU in
/// the background, for example, and gets it back later. A cancellation and a model that does not
/// match its pack are not failures of the compute units, so the encoder throws them.
///
/// One owner uses an instance at a time.
final class CoreMLTinyASREncoder: TinyASREncoder {
    /// One loaded window.
    protocol Window {
        /// Encodes features whose padding fills the window.
        /// - Parameters:
        ///   - features: `[feature frames × 80]` values, without padding.
        ///   - frames: The number of encoder input frames, of 20 ms, that the features make.
        /// - Returns: The encoded values of the valid frames.
        func encode(_ features: [Float], frames: Int) throws -> [Float]
    }

    static let modelName = "AudioEncoder.mlmodelc"

    private let windows: [Int]
    private let computeUnits: MLComputeUnits
    private let load: (_ frames: Int, _ computeUnits: MLComputeUnits) throws -> any Window
    private var loaded: [Int: any Window] = [:]
    /// The windows on the CPU that replace the selected compute units while those fail.
    private var fallback: [Int: any Window] = [:]
    /// The failures of the selected compute units since they last worked.
    private var failures = 0
    /// The uses of the CPU that remain before the selected compute units are tried again.
    private var usesOfCPU = 0
    private static let maximumUsesOfCPU = 32
    private static let logger = Logger(subsystem: "AnySpeechRecognizer", category: "TinyASR")

    /// Creates an encoder that loads its windows with a function, which tests replace.
    /// - Parameter windows: The lengths of the windows in frames of 20 ms, in ascending order.
    init(
        windows: [Int],
        computeUnits: MLComputeUnits,
        load: @escaping (_ frames: Int, _ computeUnits: MLComputeUnits) throws -> any Window
    ) {
        self.windows = windows
        self.computeUnits = computeUnits
        self.load = load
    }

    /// Creates an encoder for one language of a pack, and loads the shortest window.
    convenience init(
        directory: URL,
        configuration: TinyASRConfiguration,
        weights: TinyASRWeights,
        language: Int,
        computeUnits: MLComputeUnits
    ) throws {
        let url = directory.appending(path: Self.modelName)
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw SpeechRecognitionError.missingAssets("Missing TinyASR model \(url.path).")
        }
        let vector = try weights.languageVector("lang_embed.weight", language: language)
        // The token search reads the encoder's output.
        let width = try weights.tensor("joiner.encoder_proj.weight", shape: [nil, nil]).columns
        self.init(windows: configuration.windows, computeUnits: computeUnits) { frames, units in
            try CoreMLWindow(
                url: url,
                frames: frames,
                width: width,
                language: vector,
                computeUnits: units
            )
        }
        try withWindow(configuration.windows[0]) { _ in }
    }

    /// The number of encoder input frames, of 20 ms, that feature frames of 10 ms make.
    static func frameCount(featureFrames: Int) -> Int { max((featureFrames - 7) / 2, 0) }

    func encode(_ features: [Float]) throws -> [Float] {
        let frames = Self.frameCount(featureFrames: features.count / TinyASRFeatures.binCount)
        guard let length = windows.first(where: { $0 >= frames }) else {
            throw SpeechRecognitionError.unsupportedConfiguration(
                "A TinyASR pack with windows of up to \(windows.last ?? 0) frames cannot encode "
                    + "\(frames) frames."
            )
        }
        return try withWindow(length) { try $0.encode(features, frames: frames) }
    }

    /// Loads every window, so that no piece waits for its window.
    func loadWindows() throws {
        for frames in windows { try withWindow(frames) { _ in } }
    }

    /// Loads a window if necessary, and uses it, on the CPU while the selected compute units fail.
    private func withWindow<Value>(
        _ frames: Int,
        _ body: (any Window) throws -> Value
    ) throws -> Value {
        guard computeUnits != .cpuOnly else {
            return try body(window(frames, in: &loaded, .cpuOnly))
        }
        if usesOfCPU > 0 {
            usesOfCPU -= 1
            return try body(window(frames, in: &fallback, .cpuOnly))
        }
        do {
            let value = try body(window(frames, in: &loaded, computeUnits))
            if failures > 0 {
                failures = 0
                fallback.removeAll()
                Self.logger.notice("The TinyASR encoder uses \(self.computeUnits.name) again.")
            }
            return value
        } catch let error where !(error is CancellationError || error is SpeechRecognitionError) {
            let value: Value
            do {
                value = try body(window(frames, in: &fallback, .cpuOnly))
            } catch let error where error is CancellationError || error is SpeechRecognitionError {
                throw error
            } catch _ {
                // The first error says more about the selected compute units.
                throw error
            }
            failures += 1
            usesOfCPU = failures < 5 ? 1 << failures : Self.maximumUsesOfCPU
            Self.logger.error(
                "The TinyASR encoder failed on \(self.computeUnits.name) and uses the CPU for now: \(error)"
            )
            return value
        }
    }

    private func window(
        _ frames: Int,
        in cache: inout [Int: any Window],
        _ computeUnits: MLComputeUnits
    ) throws -> any Window {
        if let window = cache[frames] { return window }
        // A cancellation also stops a load on the CPU after a failure of the selected compute units.
        try Task.checkCancellation()
        let window = try load(frames, computeUnits)
        cache[frames] = window
        return window
    }

    /// The first rows of an encoder output, whose rows can have padding in memory.
    /// - Parameters:
    ///   - count: The number of rows to read.
    ///   - array: `[1, rows, width]` Float16 values.
    static func rows(_ count: Int, of array: MLMultiArray, rows: Int, width: Int) throws -> [Float] {
        guard count > 0, count <= rows, array.dataType == .float16,
            array.shape.map(\.intValue) == [1, rows, width],
            case let stride = array.strides[1].intValue, stride >= width,
            array.strides[2].intValue == 1
        else {
            throw SpeechRecognitionError.missingAssets(
                "The TinyASR encoder has an output that does not match the pack's configuration."
            )
        }
        var values = [Float](repeating: 0, count: count * width)
        try array.withUnsafeBytes { bytes in
            guard bytes.count >= ((count - 1) * stride + width) * 2 else {
                throw SpeechRecognitionError.missingAssets("The TinyASR encoder's output is too short.")
            }
            try values.withUnsafeMutableBytes { values in
                var source = vImage_Buffer(
                    data: UnsafeMutableRawPointer(mutating: bytes.baseAddress!),
                    height: vImagePixelCount(count),
                    width: vImagePixelCount(width),
                    rowBytes: stride * 2
                )
                var destination = vImage_Buffer(
                    data: values.baseAddress!,
                    height: vImagePixelCount(count),
                    width: vImagePixelCount(width),
                    rowBytes: width * 4
                )
                try check(vImageConvert_Planar16FtoPlanarF(&source, &destination, 0))
            }
        }
        return values
    }

    fileprivate static func check(_ error: vImage_Error) throws {
        guard error == kvImageNoError else {
            throw SpeechRecognitionError.unsupportedConfiguration(
                "Accelerate could not convert TinyASR's values (error \(error))."
            )
        }
    }
}

/// One function of the encoder model, with its input arrays.
private final class CoreMLWindow: CoreMLTinyASREncoder.Window {
    private let frames: Int
    /// The number of values in a row of the output.
    private let width: Int
    private let model: MLModel
    private let features: MLMultiArray
    private let valid: MLMultiArray
    private let input: MLDictionaryFeatureProvider

    init(
        url: URL,
        frames: Int,
        width: Int,
        language: [Float],
        computeUnits: MLComputeUnits
    ) throws {
        let options = MLModelConfiguration()
        options.computeUnits = computeUnits
        options.functionName = "window_\(frames)"
        self.frames = frames
        self.width = width
        model = try MLModel(contentsOf: url, configuration: options)
        func array(_ shape: [Int]) throws -> MLMultiArray {
            try MLMultiArray(shape: shape.map { NSNumber(value: $0) }, dataType: .float16)
        }
        features = try array([1, 2 * frames + 7, TinyASRFeatures.binCount])
        valid = try array([1, frames])
        let vector = try array([1, 1, language.count])
        try Self.fill(vector, with: language)
        input = try MLDictionaryFeatureProvider(dictionary: [
            "features": features, "language": vector, "valid": valid,
        ])
        func check(_ name: String, _ shape: [Int], _ descriptions: [String: MLFeatureDescription]) throws {
            let constraint = descriptions[name]?.multiArrayConstraint
            guard constraint?.shape.map(\.intValue) == shape, constraint?.dataType == .float16 else {
                throw SpeechRecognitionError.missingAssets(
                    "The TinyASR encoder's \(name) values do not match the pack's configuration."
                )
            }
        }
        for (name, array) in ["features": features, "language": vector, "valid": valid] {
            try check(name, array.shape.map(\.intValue), model.modelDescription.inputDescriptionsByName)
        }
        try check("encoded", [1, frames / 2, width], model.modelDescription.outputDescriptionsByName)
    }

    func encode(_ values: [Float], frames count: Int) throws -> [Float] {
        // An odd feature frame at the end makes no input frame.
        try Self.fill(features, with: values.prefix((2 * count + 7) * TinyASRFeatures.binCount))
        try Self.fill(valid, with: [Float](repeating: 1, count: count))
        let output = try model.prediction(from: input)
        guard let encoded = output.featureValue(for: "encoded")?.multiArrayValue else {
            throw SpeechRecognitionError.missingAssets("The TinyASR encoder has no output.")
        }
        return try CoreMLTinyASREncoder.rows(
            (count + 1) / 2,
            of: encoded,
            rows: frames / 2,
            width: width
        )
    }

    /// Writes values at the start of a contiguous Float16 array, and zeros after them.
    ///
    /// Swift has no `Float16` on Intel Macs, so Accelerate converts the values.
    private static func fill(_ array: MLMultiArray, with values: some Collection<Float>) throws {
        let values = ContiguousArray(values)
        precondition(values.count <= array.count)
        try array.withUnsafeMutableBytes { bytes, _ in
            _ = bytes.initializeMemory(as: UInt8.self, repeating: 0)
            try values.withUnsafeBufferPointer { values in
                guard !values.isEmpty else { return }
                var source = vImage_Buffer(
                    data: UnsafeMutableRawPointer(mutating: values.baseAddress!),
                    height: 1,
                    width: vImagePixelCount(values.count),
                    rowBytes: values.count * 4
                )
                var destination = vImage_Buffer(
                    data: bytes.baseAddress!,
                    height: 1,
                    width: vImagePixelCount(values.count),
                    rowBytes: values.count * 2
                )
                try CoreMLTinyASREncoder.check(vImageConvert_PlanarFtoPlanar16F(&source, &destination, 0))
            }
        }
    }
}
