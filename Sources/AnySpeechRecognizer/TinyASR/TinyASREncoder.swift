/// Runs the full-context audio encoder of a TinyASR pack for one language.
///
/// The recognizer computes features, searches for tokens, and builds words; the encoder only runs a model.
/// Tests use a fake encoder.
protocol TinyASREncoder: AnyObject {
    /// Encodes the features of one piece of audio.
    /// - Parameter features: `[frames × 80]` log-mel values, with at least 16 frames.
    /// - Returns: `[encoded frames × width]` values, one frame for each 40 ms.
    func encode(_ features: [Float]) throws -> [Float]
}
