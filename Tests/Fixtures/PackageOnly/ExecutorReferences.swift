import AVFoundation
import AnySpeechRecognizer

/// Forms each kind of reference to the executor protocols' preparation methods.
/// Version 0.1.0 compiles the untyped, typed old, and labeled old references unchanged.
func referencePreparation(of executor: any SpeechRecognitionExecutor) -> [Any] {
    let untyped = executor.prepare
    let typedOld: (SpeechRecognitionRequest, AVAudioFormat, AnalysisContext) async throws -> Void =
        executor.prepare
    let labeledOld = executor.prepare(request:format:context:)
    let typedNew: (SpeechRecognitionPreparation) async throws -> Void = executor.prepare
    let labeledNew = executor.prepare(_:)
    return [untyped, typedOld, labeledOld, typedNew, labeledNew]
}

/// Forms each kind of reference to a diarization executor's preparation methods.
func referencePreparation(of executor: any SpeakerDiarizationExecutor) -> [Any] {
    let untyped = executor.prepare
    let typedOld: (SpeakerDiarizationRequest, AVAudioFormat) async throws -> Void = executor.prepare
    let labeledOld = executor.prepare(request:format:)
    let typedNew: (SpeakerDiarizationPreparation) async throws -> Void = executor.prepare
    let labeledNew = executor.prepare(_:)
    return [untyped, typedOld, labeledOld, typedNew, labeledNew]
}

@main enum ExecutorReferencesExample {
    static func main() {
        print(referencePreparation(of:) as (any SpeechRecognitionExecutor) -> [Any])
        print(referencePreparation(of:) as (any SpeakerDiarizationExecutor) -> [Any])
    }
}
