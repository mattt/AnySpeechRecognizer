/// Runs work that calls Core ML, and throws a Core ML error as a backend failure.
///
/// A caller cannot act on a Core ML error code, so the built-in models report one error type.
/// The package's own errors and `CancellationError` are unchanged.
/// The work must not read input or publish results,
/// because the errors of the caller's input and of the result sink must also be unchanged.
func reportingBackendFailures<Value>(_ work: () throws -> Value) throws -> Value {
    do {
        return try work()
    } catch let error where error is SpeechRecognitionError || error is CancellationError {
        throw error
    } catch {
        throw SpeechRecognitionError.backendFailure(underlying: error)
    }
}
