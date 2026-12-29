import Foundation

/// The settings, languages, and tokens of a converted TinyASR pack, from `tinyasr_config.json`.
struct TinyASRConfiguration: Sendable, Equatable, Codable {
    /// How a language's words are divided into timed units.
    enum Units: String, Sendable, Codable { case word, char, khmer }

    /// A language of the pack, and how its text is written.
    struct Language: Sendable, Equatable, Codable {
        /// The code in the pack, such as `en` or `uz-Cyrl`.
        var code: String
        var fullStop = "."
        /// The opening and the closing quotation mark, or `nil` for `«` and `»`.
        var quotes: [String]?
        /// Characters that only this language writes.
        var own = ""
        var units = Units.word
        /// Marks that end a sentence, besides those that every language has.
        var ends = ""
        /// Marks that are removed before a full stop is added, besides those that every language has.
        var trim = ""
    }

    static let supportedContractVersion = 1

    var contractVersion: Int
    /// The name of the pack, such as `en-es-it-pt`.
    var pack: String
    /// The lengths of the encoder's windows, in frames of 20 ms, in ascending order.
    var windows: [Int]
    var languages: [Language]
    var tokens: [String]
    /// The number of tokens that every language can emit, at the start of the vocabulary.
    var sharedTokens: Int
    /// The number of tokens in each language's own block after the shared ones.
    var languageTokens: Int
    /// Whether every language can also emit the first block.
    var sharesFirstBlock: Bool
    /// The number of earlier tokens that the decoder reads.
    var context: Int
    /// The width of the decoder's second convolution, or 0 if it has none.
    var secondConvolution: Int
    /// The speech probability above which speech starts, and the one at which it ends.
    var speechStart: Float
    var speechEnd: Float

    func validate() throws {
        func require(_ condition: Bool, _ reason: String) throws {
            guard condition else {
                throw SpeechRecognitionError.missingAssets(
                    "The TinyASR configuration is not valid: \(reason)"
                )
            }
        }
        try require(
            contractVersion == Self.supportedContractVersion,
            "contract version \(contractVersion) is not supported."
        )
        try require(
            !windows.isEmpty && windows.allSatisfy { $0 > 0 && $0 <= 1 << 16 && $0.isMultiple(of: 16) }
                && zip(windows, windows.dropFirst()).allSatisfy(<),
            "the encoder's windows are not ascending multiples of 16."
        )
        try require(!languages.isEmpty, "it has no languages.")
        try require(sharedTokens >= 0 && languageTokens >= 0, "a token count is negative.")
        try require(sharedTokens > 0 || languageTokens > 0, "no token is allowed.")
        let (blocks, overflow) = languageTokens.multipliedReportingOverflow(by: languages.count)
        try require(
            !overflow && blocks <= tokens.count && sharedTokens <= tokens.count - blocks,
            "it has too few tokens."
        )
        try require((1 ... 16).contains(context), "the context is out of range.")
        try require(
            secondConvolution == 0 || (2 ... context).contains(secondConvolution),
            "the second convolution is out of range."
        )
        try require(
            0 <= speechEnd && speechEnd <= speechStart && speechStart <= 1,
            "the speech thresholds are out of range."
        )
        try require(
            languages.allSatisfy {
                $0.fullStop.unicodeScalars.count == 1
                    && ($0.quotes.map { $0.count == 2 } ?? true)
            },
            "a language has bad marks."
        )
    }

    /// The tokens that a language can emit, in order; the first one is the blank token, 0.
    ///
    /// They are the shared tokens, the first block, and the language's own block, without the tokens
    /// that have a character that only another language writes.
    func allowedTokens(language index: Int) -> [Int] {
        let own = Set(languages[index].own.unicodeScalars)
        let foreign = Set(languages.flatMap(\.own.unicodeScalars)).subtracting(own)
        let first = sharesFirstBlock || index == 0 ? sharedTokens + languageTokens : sharedTokens
        var allowed = Array(0 ..< first)
        if index > 0 {
            let start = sharedTokens + index * languageTokens
            allowed += start ..< start + languageTokens
        }
        guard !foreign.isEmpty else { return allowed }
        return allowed.filter { !tokens[$0].unicodeScalars.contains(where: foreign.contains) }
    }
}
