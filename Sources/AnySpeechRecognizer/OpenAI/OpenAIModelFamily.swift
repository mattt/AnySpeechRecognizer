import Foundation

/// What the name of a server model decides about its requests.
///
/// The start of the name selects the family, so that dated and other variants have the same one.
/// An identifier with a path, such as `openai/gpt-transcribe`, is a router's.
/// Its last component tells what the model can answer,
/// but the router's own API, such as OpenRouter's, decides which fields a request has.
enum OpenAIModelFamily {
    /// OpenAI's `gpt-transcribe` under OpenAI's own name, which answers `json` only
    /// and takes `languages[]` and `keywords[]`.
    case gptTranscribe
    /// A model that answers `json` only and takes the fields of ``other``:
    /// OpenAI's `gpt-4o-transcribe` and `gpt-4o-mini-transcribe` models,
    /// with their dated and diarizing variants, and a router's `gpt-transcribe`.
    case jsonOnly
    /// Any other model, which takes the fields of OpenAI's `whisper-1` as far as this type knows.
    case other

    init(model: String) {
        let name = model.split(separator: "/").last ?? Substring(model)
        if name.hasPrefix("gpt-transcribe") {
            self = model.contains("/") ? .jsonOnly : .gptTranscribe
        } else if name.hasPrefix("gpt-4o-transcribe") || name.hasPrefix("gpt-4o-mini-transcribe") {
            self = .jsonOnly
        } else {
            self = .other
        }
    }

    /// Whether the model can answer `verbose_json` with word times.
    var canTimeWords: Bool { self == .other }

    /// The names of the fields that extra fields cannot replace.
    ///
    /// The client sends no `prompt` to `gpt-transcribe`, so a caller can.
    /// It sends no `language` either, but OpenAI says not to send it with `languages[]`.
    /// `languages[]` and `keywords[]` are lists, so an extra field adds a value to them.
    var reservedFieldNames: Set<String> {
        let names: Set = [
            "file", "model", "language", "response_format", "timestamp_granularities[]", "temperature",
        ]
        return self == .gptTranscribe ? names : names.union(["prompt"])
    }

    /// The name of the field for the language of the audio.
    var languageFieldName: String {
        switch self {
        case .gptTranscribe: "languages[]"
        case .jsonOnly, .other: "language"
        }
    }

    /// The code to send for a language: the ISO 639-1 code,
    /// or the language's own code, such as `yue`, when it has none.
    /// For `gpt-transcribe`, Chinese with a region or a script has a regional code.
    func code(for language: Locale.Language) -> String? {
        if self == .gptTranscribe, let code = Self.regionalChineseCode(for: language) { return code }
        guard let code = language.languageCode else { return nil }
        return code.identifier(.alpha2) ?? code.identifier
    }

    /// The code of `gpt-transcribe` for Chinese (`zh` or `cmn`) with a region or a script,
    /// or `nil` for another language and for Chinese alone.
    /// A tag such as `zh-yue` gives that language's own code, `yue`.
    ///
    /// OpenAI lists `zh-cn`, `zh-tw`, and `zh-hk`, and no code with a script.
    /// The script, given or usual for the region, selects between them,
    /// because it is what differs in the text.
    private static func regionalChineseCode(for language: Locale.Language) -> String? {
        let isMandarin = language.languageCode?.identifier == "cmn"
        guard isMandarin || language.languageCode == .chinese else { return nil }
        // Foundation knows the usual scripts and regions of `zh`, and not of `cmn`.
        let chinese =
            isMandarin
            ? Locale.Language(languageCode: .chinese, script: language.script, region: language.region)
            : language
        guard chinese != Locale.Language(identifier: "zh") else { return nil }
        // The maximal identifier has the script and the region, and turns `zh-yue` into `yue`.
        let full = Locale.Language(identifier: chinese.maximalIdentifier)
        guard full.languageCode == .chinese else { return full.languageCode?.identifier }
        // Foundation reads the second part of an old tag, such as `zh-min-nan`, as a region.
        guard language.region?.isISORegion ?? true else { return nil }
        switch full.script {
        case .hanSimplified: return "zh-cn"
        case .hanTraditional: return full.region == .hongKong || full.region == .macao ? "zh-hk" : "zh-tw"
        default: return nil
        }
    }

    /// The fields that send contextual strings, in order:
    /// one `keywords[]` field for each string, or one `prompt` with all of them.
    func contextFields(for contextualStrings: [String]) -> [(name: String, value: String)] {
        switch self {
        case .gptTranscribe:
            return contextualStrings.map(Self.keyword)
                .filter { !$0.allSatisfy(\.isWhitespace) }
                .map { ("keywords[]", $0) }
        case .jsonOnly, .other:
            let prompt = contextualStrings.joined(separator: ", ")
            return prompt.isEmpty ? [] : [("prompt", prompt)]
        }
    }

    /// A contextual string as a keyword, which is on one line and has no `<` or `>`.
    ///
    /// OpenAI rejects the whole request for one such character.
    /// A space takes the place of each run of them, because removing them would join two words,
    /// and leaving out the string would lose a hint; at the ends, they are removed.
    private static func keyword(_ string: String) -> String {
        string.unicodeScalars
            .split { $0 == "<" || $0 == ">" || CharacterSet.newlines.contains($0) }
            .map(String.init)
            .joined(separator: " ")
    }
}
