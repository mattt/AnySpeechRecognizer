import AnySpeechRecognizer

/// Forms each kind of reference to a recognition executor's preparation method.
func referencePreparation(of executor: any SpeechRecognitionExecutor) -> [Any] {
    let untyped = executor.prepare
    let typed: (SpeechRecognitionPreparation) async throws -> Void = executor.prepare
    let labeled = executor.prepare(_:)
    return [untyped, typed, labeled]
}

/// Forms each kind of reference to a diarization executor's preparation method.
func referencePreparation(of executor: any SpeakerDiarizationExecutor) -> [Any] {
    let untyped = executor.prepare
    let typed: (SpeakerDiarizationPreparation) async throws -> Void = executor.prepare
    let labeled = executor.prepare(_:)
    return [untyped, typed, labeled]
}

@main enum ExecutorReferencesExample {
    static func main() {
        print(referencePreparation(of:) as (any SpeechRecognitionExecutor) -> [Any])
        print(referencePreparation(of:) as (any SpeakerDiarizationExecutor) -> [Any])
    }
}
