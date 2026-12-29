import Accelerate
import Foundation

/// The weights of the parts of a TinyASR pack that run in Swift, from a safetensors file.
///
/// A quantized tensor is stored as the pack ships it: INT8 codes under its name, and Float32 scales
/// under its name with the suffix `.scales`, `[rows × groups]`. Each group covers the same number of
/// columns.
struct TinyASRWeights {
    struct Tensor {
        fileprivate enum Storage {
            case float(Data)
            case quantized(codes: Data, scales: [Float])
        }
        let shape: [Int]
        fileprivate let storage: Storage

        var rows: Int { shape[0] }
        /// The number of values in one index of the first dimension.
        var columns: Int { shape.dropFirst().reduce(1, *) }

        /// The Float32 values of one row, which must exist.
        func row(_ index: Int) -> [Float] {
            precondition(index >= 0 && index < rows)
            let columns = columns
            switch storage {
            case .float(let data):
                return data.withUnsafeBytes { bytes in
                    (0 ..< columns).map {
                        bytes.loadUnaligned(fromByteOffset: (index * columns + $0) * 4, as: Float.self)
                    }
                }
            case .quantized(let codes, let scales):
                let groups = scales.count / rows
                let width = columns / groups
                return codes.withUnsafeBytes { bytes in
                    let row = bytes.bindMemory(to: Int8.self)[index * columns ..< (index + 1) * columns]
                    return row.enumerated().map {
                        Float($0.element) * scales[index * groups + $0.offset / width]
                    }
                }
            }
        }

        fileprivate var values: [Float] { (0 ..< rows).flatMap { row($0) } }
    }

    private struct Entry: Decodable {
        let dtype: String
        let shape: [Int]
        let data_offsets: [Int]
    }

    /// A limit far above every published pack, so that a damaged file cannot use up the memory.
    private static let maximumHeaderSize = 1 << 20

    private let tensors: [String: Tensor]

    init(contentsOf url: URL) throws {
        try self.init(data: Data(contentsOf: url, options: .mappedIfSafe))
    }

    init(data: Data) throws {
        func invalid(_ reason: String) -> SpeechRecognitionError {
            .missingAssets("The TinyASR weights file is not valid: \(reason)")
        }
        guard data.count >= 8 else { throw invalid("it has no header.") }
        let size = data.withUnsafeBytes { UInt64(littleEndian: $0.loadUnaligned(as: UInt64.self)) }
        guard size <= UInt64(min(data.count - 8, Self.maximumHeaderSize)) else {
            throw invalid("its header is too long.")
        }
        let body = data.startIndex + 8 + Int(size)
        guard
            var header = try JSONSerialization.jsonObject(with: data[data.startIndex + 8 ..< body])
                as? [String: Any]
        else { throw invalid("its header is not an object.") }
        header["__metadata__"] = nil
        let entries = try JSONDecoder().decode(
            [String: Entry].self,
            from: JSONSerialization.data(withJSONObject: header)
        )
        // Tensors that share bytes could together need far more memory than the file has.
        let ranges = entries.values.compactMap { entry -> (start: Int, end: Int)? in
            guard entry.data_offsets.count == 2 else { return nil }
            return (entry.data_offsets[0], entry.data_offsets[1])
        }.sorted { $0 < $1 }
        guard zip(ranges, ranges.dropFirst()).allSatisfy({ $0.end <= $1.start }) else {
            throw invalid("its tensors overlap.")
        }
        func bytes(_ name: String, _ entry: Entry, width: Int) throws -> Data {
            var count = width
            for dimension in entry.shape {
                let (product, overflow) = count.multipliedReportingOverflow(by: dimension)
                guard dimension > 0, !overflow else { throw invalid("\(name) has a bad shape.") }
                count = product
            }
            guard !entry.shape.isEmpty, entry.data_offsets.count == 2,
                case let (start, end) = (entry.data_offsets[0], entry.data_offsets[1]),
                start >= 0, end >= start, end <= data.endIndex - body, end - start == count
            else { throw invalid("\(name) has a bad size.") }
            return data[body + start ..< body + end]
        }
        var tensors: [String: Tensor] = [:]
        for (name, entry) in entries where !name.hasSuffix(".scales") {
            switch entry.dtype {
            case "F32":
                tensors[name] = Tensor(
                    shape: entry.shape,
                    storage: .float(try bytes(name, entry, width: 4))
                )
            case "I8":
                let key = name + ".scales"
                guard let scale = entries[key], scale.dtype == "F32", scale.shape.count == 2 else {
                    throw invalid("\(name) has no scales.")
                }
                let codes = try bytes(name, entry, width: 1)
                let scales = Tensor(shape: scale.shape, storage: .float(try bytes(key, scale, width: 4)))
                guard scales.rows == entry.shape[0],
                    (codes.count / scales.rows).isMultiple(of: scales.columns)
                else { throw invalid("\(name) has scales that do not match it.") }
                tensors[name] = Tensor(
                    shape: entry.shape,
                    storage: .quantized(codes: codes, scales: scales.values)
                )
            default: throw invalid("\(name) has the unknown type \(entry.dtype).")
            }
        }
        self.tensors = tensors
    }

    func contains(_ name: String) -> Bool { tensors[name] != nil }

    /// A tensor with an expected shape, in which `nil` accepts any size.
    func tensor(_ name: String, shape: [Int?]) throws -> Tensor {
        guard let tensor = tensors[name] else {
            throw SpeechRecognitionError.missingAssets("The TinyASR weights have no tensor \(name).")
        }
        guard tensor.shape.count == shape.count,
            zip(tensor.shape, shape).allSatisfy({ $1 == nil || $0 == $1 })
        else {
            throw SpeechRecognitionError.missingAssets(
                "The TinyASR tensor \(name) has the unexpected shape \(tensor.shape)."
            )
        }
        return tensor
    }

    func values(_ name: String, shape: [Int?]) throws -> [Float] {
        try tensor(name, shape: shape).values
    }

    /// The vector of a language in a table, which can have more rows than the pack has languages.
    /// - Parameter size: The length of the vector, or `nil` to accept any length.
    func languageVector(_ name: String, language: Int, size: Int? = nil) throws -> [Float] {
        let table = try tensor(name, shape: [nil, size])
        guard language < table.rows else {
            throw SpeechRecognitionError.missingAssets(
                "The TinyASR tensor \(name) has too few language vectors."
            )
        }
        return table.row(language)
    }

    /// The linear layer whose tensors are `name.weight` and `name.bias`.
    func linear(
        _ name: String,
        inputs: Int,
        outputs: Int? = nil,
        hasBias: Bool = true
    ) throws -> TinyASRLinear {
        let weight = try tensor(name + ".weight", shape: [outputs, inputs])
        return TinyASRLinear(
            weights: weight.values,
            inputs: inputs,
            bias: hasBias ? try values(name + ".bias", shape: [weight.rows]) : nil
        )
    }
}

/// A linear layer that Accelerate multiplies.
struct TinyASRLinear: Sendable {
    let inputs: Int
    let outputs: Int
    /// The weights as `[inputs × outputs]`.
    private let transposed: [Float]
    private let bias: [Float]?

    /// - Parameter weights: `[outputs × inputs]` values.
    init(weights: [Float], inputs: Int, bias: [Float]?) {
        precondition(inputs > 0 && !weights.isEmpty && weights.count.isMultiple(of: inputs))
        self.inputs = inputs
        outputs = weights.count / inputs
        precondition(bias == nil || bias?.count == outputs)
        self.bias = bias
        var transposed = [Float](repeating: 0, count: weights.count)
        vDSP_mtrans(weights, 1, &transposed, 1, vDSP_Length(inputs), vDSP_Length(outputs))
        self.transposed = transposed
    }

    /// Applies the layer to each of the rows in `input`.
    func callAsFunction(_ input: [Float]) -> [Float] {
        precondition(input.count.isMultiple(of: inputs))
        let rows = input.count / inputs
        guard rows > 0 else { return [] }
        var output = [Float](repeating: 0, count: rows * outputs)
        vDSP_mmul(
            input,
            1,
            transposed,
            1,
            &output,
            1,
            vDSP_Length(rows),
            vDSP_Length(outputs),
            vDSP_Length(inputs)
        )
        if let bias {
            output.withUnsafeMutableBufferPointer { output in
                for row in 0 ..< rows {
                    let start = output.baseAddress! + row * outputs
                    vDSP_vadd(start, 1, bias, 1, start, 1, vDSP_Length(outputs))
                }
            }
        }
        return output
    }
}

/// An LSTM cell with the gate order and equations of `torch.nn.LSTM`.
struct TinyASRLSTM: Sendable {
    struct State: Sendable {
        var hidden: [Float]
        var cell: [Float]
    }

    let size: Int
    private let input: TinyASRLinear
    private let recurrent: TinyASRLinear

    /// - Parameter input: The input weights, with the sum of both biases as their bias.
    init(input: TinyASRLinear, recurrent: TinyASRLinear) {
        size = recurrent.inputs
        precondition(input.outputs == 4 * size && recurrent.outputs == 4 * size)
        self.input = input
        self.recurrent = recurrent
    }

    var initialState: State {
        State(
            hidden: [Float](repeating: 0, count: size),
            cell: [Float](repeating: 0, count: size)
        )
    }

    func step(_ values: [Float], state: inout State) {
        let gates = vDSP.add(input(values), recurrent(state.hidden))
        for index in 0 ..< size {
            let new = tanh(gates[2 * size + index])
            state.cell[index] =
                sigmoid(gates[size + index]) * state.cell[index] + sigmoid(gates[index]) * new
            state.hidden[index] = sigmoid(gates[3 * size + index]) * tanh(state.cell[index])
        }
    }
}

func sigmoid(_ value: Float) -> Float { 1 / (1 + exp(-value)) }
