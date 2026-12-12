import CoreML

extension MLComputeUnits {
    /// The case name, such as `cpuAndGPU`, for diagnostics.
    var name: String {
        switch self {
        case .cpuOnly: "cpuOnly"
        case .cpuAndGPU: "cpuAndGPU"
        case .cpuAndNeuralEngine: "cpuAndNeuralEngine"
        case .all: "all"
        @unknown default: "MLComputeUnits(rawValue: \(rawValue))"
        }
    }
}
