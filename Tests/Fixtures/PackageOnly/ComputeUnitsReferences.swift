import AnySpeechRecognizer
import Foundation

// Models take Core ML's `MLComputeUnits`, which the package re-exports,
// so this file needs no `import CoreML`.

/// Forms an untyped and a typed reference to each model initializer.
func referenceInitializers() -> [Any] {
    let parakeet:
        (ParakeetSpeechModel.Variant, ParakeetSpeechModel.Assets, MLComputeUnits) ->
            ParakeetSpeechModel = ParakeetSpeechModel.init
    let qwen:
        (
            QwenSpeechModel.Variant, QwenSpeechModel.Assets, Locale.Language?, MLComputeUnits,
            MLComputeUnits
        ) -> QwenSpeechModel = QwenSpeechModel.init
    let cohere:
        (
            CohereSpeechModel.Variant, CohereSpeechModel.Assets, Locale.Language?,
            CohereSpeechModel.TranscriptMode, MLComputeUnits, MLComputeUnits
        ) -> CohereSpeechModel = CohereSpeechModel.init
    let tinyASR: (Locale.Language, TinyASRSpeechModel.Assets, MLComputeUnits) -> TinyASRSpeechModel =
        TinyASRSpeechModel.init
    let sortformer:
        (
            SortformerDiarizationModel.Version, SortformerDiarizationModel.Assets, MLComputeUnits,
            SortformerDiarizationModel.PostProcessing
        ) -> SortformerDiarizationModel = SortformerDiarizationModel.init
    return [
        ParakeetSpeechModel.init, QwenSpeechModel.init, CohereSpeechModel.init,
        TinyASRSpeechModel.init, SortformerDiarizationModel.init, parakeet, qwen, cohere, tinyASR,
        sortformer,
    ]
}

@main enum ComputeUnitsReferencesExample {
    static func main() {
        let parakeet = ParakeetSpeechModel(computeUnits: .cpuAndGPU)
        // The former name still compiles, with a deprecation warning.
        let deprecated: ParakeetSpeechModel.ComputeUnits = ParakeetSpeechModel.ComputeUnits.all
        let qwen = QwenSpeechModel(variant: .small, encoderComputeUnits: .cpuAndNeuralEngine)
        let cohere = CohereSpeechModel(decoderComputeUnits: .cpuOnly)
        let sortformer = SortformerDiarizationModel(computeUnits: .all)
        print(parakeet.computeUnits == .cpuAndGPU, deprecated == .all)
        print(qwen.encoderComputeUnits.rawValue, cohere.decoderComputeUnits.rawValue)
        print(sortformer.computeUnits.rawValue, referenceInitializers().count)
    }
}
