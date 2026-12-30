/// What the name of a server model decides about its requests.
///
/// The name is the last path component of the model identifier,
/// and its start selects the family, so that dated and other variants have the same one.
enum OpenAIModelFamily {
    /// OpenAI's `gpt-4o-transcribe` and `gpt-4o-mini-transcribe` models,
    /// with their dated and diarizing variants, which answer `json` only.
    case jsonOnly
    /// Any other model, which takes the fields of OpenAI's `whisper-1` as far as this type knows.
    case other

    init(model: String) {
        let name = model.split(separator: "/").last ?? Substring(model)
        if name.hasPrefix("gpt-4o-transcribe") || name.hasPrefix("gpt-4o-mini-transcribe") {
            self = .jsonOnly
        } else {
            self = .other
        }
    }

    /// Whether the model can answer `verbose_json` with word times.
    var canTimeWords: Bool { self == .other }

    /// The names of the fields that the client sends, which extra fields cannot replace.
    var reservedFieldNames: Set<String> {
        [
            "file", "model", "language", "prompt", "response_format", "timestamp_granularities[]",
            "temperature",
        ]
    }
}
