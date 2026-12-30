import Foundation

/// The prompt, special tokens, and model settings of a converted Cohere Transcribe model,
/// as `Tools/CohereConversion/convert.py` writes them to `cohere_transcribe_config.json`.
struct CohereModelConfiguration: Decodable, Sendable, Equatable {
    struct Prompt: Decodable, Sendable, Equatable {
        /// The tokens before the transcript mode and the language.
        let prefix: [Int]
        /// The tokens of the transcript modes, by name.
        let modes: [String: Int]
        /// The tokens of the languages, by language code.
        let languages: [String: Int]
        /// The token that takes a language's place when the model identifies the language.
        let automaticLanguage: Int
    }

    struct Audio: Decodable, Sendable, Equatable {
        let sampleRate: Int
        let melBins: Int
        /// The mel frames of one encoder window.
        let frames: Int
        /// The encoder tokens of one encoder window.
        let tokens: Int
        /// The mel frames of each window that the encoder and word aligner accept, from the
        /// shortest to `frames`. Each segment runs in the shortest window that holds it.
        let windows: [Int]
        /// The mel frames of one encoder token.
        let subsamplingFactor: Int
        /// The scale of the noise that is added to the samples.
        let dither: Float

        private enum CodingKeys: CodingKey {
            case sampleRate, melBins, frames, tokens, windows, subsamplingFactor, dither
        }

        init(from decoder: any Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            sampleRate = try container.decode(Int.self, forKey: .sampleRate)
            melBins = try container.decode(Int.self, forKey: .melBins)
            frames = try container.decode(Int.self, forKey: .frames)
            tokens = try container.decode(Int.self, forKey: .tokens)
            guard let windows = try container.decodeIfPresent([Int].self, forKey: .windows) else {
                throw SpeechRecognitionError.missingAssets(
                    "The Cohere Transcribe configuration is missing audio.windows; expected "
                        + "increasing positive frame counts ending at \(frames)."
                )
            }
            self.windows = windows
            subsamplingFactor = try container.decode(Int.self, forKey: .subsamplingFactor)
            dither = try container.decode(Float.self, forKey: .dither)
        }
    }

    struct Alignment: Decodable, Sendable, Equatable {
        /// The number of CTC classes, including the blank.
        let classes: Int
        let blank: Int
        /// How far, in mel frames, a word boundary can be from its CTC time.
        let windowFrames: Int
        /// The penalty for each mel frame between a word boundary and its CTC time.
        let penalty: Double
        /// The shortest word, in mel frames.
        let minimumFrames: Int
    }

    /// The version of the models' tensor interface that this runtime reads.
    static let contractVersion = 2

    let contractVersion: Int
    let contextLength: Int
    let decoderLayers: Int
    let attentionHeads: Int
    let headSize: Int
    let encoderHiddenSize: Int
    let vocabularySize: Int
    let endToken: Int
    let prompt: Prompt
    let audio: Audio
    let alignment: Alignment

    init(contentsOf url: URL) throws {
        do {
            try self.init(data: Data(contentsOf: url))
        } catch let error as SpeechRecognitionError {
            throw error
        } catch {
            throw SpeechRecognitionError.missingAssets(
                "The Cohere Transcribe configuration \(url.path) is invalid: "
                    + error.localizedDescription
            )
        }
    }

    /// Reads a configuration, and rejects one of another tensor contract before its other
    /// fields, which can differ between contracts.
    init(data: Data) throws {
        struct Contract: Decodable { let contractVersion: Int? }
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        // Conversions before the version field have contract 1.
        let version = try decoder.decode(Contract.self, from: data).contractVersion ?? 1
        guard version == Self.contractVersion else {
            throw SpeechRecognitionError.missingAssets(
                "The Cohere Transcribe conversion has tensor contract \(version), and this "
                    + "version of AnySpeechRecognizer reads contract \(Self.contractVersion). "
                    + "Convert the model again with Tools/CohereConversion, or use the built-in "
                    + "assets."
            )
        }
        self = try decoder.decode(Self.self, from: data)
    }

    /// The number of encoder tokens for a number of mel frames.
    func tokenCount(frames: Int) -> Int {
        (frames + audio.subsamplingFactor - 1) / audio.subsamplingFactor
    }

    /// The decoder's prompt for a transcript mode and a language code, or for automatic
    /// language identification.
    func prompt(mode: CohereSpeechModel.TranscriptMode, language: String?) throws -> [Int] {
        guard let modeToken = prompt.modes[mode.rawValue] else {
            throw SpeechRecognitionError.unsupportedConfiguration(
                "The Cohere Transcribe model has no \(mode.rawValue) transcript mode."
            )
        }
        var languageToken = prompt.automaticLanguage
        if let language {
            guard let token = prompt.languages[language] else {
                throw SpeechRecognitionError.unsupportedLanguage(
                    "Cohere Transcribe does not support the language \(language)."
                )
            }
            languageToken = token
        }
        return prompt.prefix + [modeToken, languageToken]
    }
}

/// The JSON files of a converted Cohere Transcribe model, which are valid once loaded,
/// so that the code that uses them needs no checks of its own.
struct CohereModelFiles: Sendable {
    let configuration: CohereModelConfiguration
    let tokenizers: CohereTokenizers

    /// The largest size that a configuration can have, far above any model's,
    /// which keeps allocations small and token IDs in the range of `Int32`.
    static let maximumSize = 1 << 20

    init(directory: URL) throws {
        configuration = try CohereModelConfiguration(
            contentsOf: directory.appending(path: CoreMLCohereEngine.configurationName)
        )
        try Task.checkCancellation()
        tokenizers = try CohereTokenizers(
            contentsOf: directory.appending(path: CoreMLCohereEngine.tokenizersName)
        )
        if let problem = problem() {
            throw SpeechRecognitionError.missingAssets(
                "The Cohere Transcribe files in \(directory.path) are invalid: \(problem)."
            )
        }
    }

    private func problem() -> String? {
        let (audio, alignment, prompt) = (
            configuration.audio, configuration.alignment, configuration.prompt
        )
        let sizes = [
            configuration.contextLength, configuration.decoderLayers,
            configuration.attentionHeads, configuration.headSize,
            configuration.encoderHiddenSize, configuration.vocabularySize,
            audio.frames, audio.tokens, audio.subsamplingFactor, alignment.classes,
        ]
        guard sizes.allSatisfy((1 ... Self.maximumSize).contains) else {
            return "a size is out of range"
        }
        guard audio.sampleRate == ParakeetMelFrontend.sampleRate,
            audio.melBins == ParakeetMelFrontend.melBinCount,
            audio.frames
                == ParakeetMelFrontend(windowSamples: CohereSegmenter.maximumSamples).frameCount,
            audio.tokens == configuration.tokenCount(frames: audio.frames)
        else { return "the audio settings are not supported" }
        guard audio.windows.last == audio.frames, audio.windows.first.map({ $0 > 0 }) == true,
            zip(audio.windows, audio.windows.dropFirst()).allSatisfy({ $0 < $1 })
        else {
            return
                "audio.windows must be increasing positive frame counts ending at \(audio.frames)"
        }
        let tokens =
            prompt.prefix + prompt.modes.values + prompt.languages.values
            + [prompt.automaticLanguage, configuration.endToken]
        guard tokens.allSatisfy((0 ..< configuration.vocabularySize).contains) else {
            return "a token is not in the vocabulary"
        }
        // The mode and the language follow the prefix.
        guard prompt.prefix.count + 2 < configuration.contextLength else {
            return "the prompt does not fit the context"
        }
        guard (0 ..< alignment.classes).contains(alignment.blank),
            tokenizers.alignment.encodes(within: 0 ..< alignment.classes)
        else { return "an alignment label is not a class" }
        guard (0 ... audio.frames).contains(alignment.windowFrames),
            (0 ... audio.frames).contains(alignment.minimumFrames)
        else { return "the alignment settings are out of range" }
        return nil
    }
}

/// The text and alignment tokenizers of a converted Cohere Transcribe model,
/// as `Tools/CohereConversion/convert.py` writes them to `tokenizers.json`.
struct CohereTokenizers: Decodable, Sendable {
    /// Splits text into the tokens that the decoder writes.
    let text: CohereBPE
    /// Splits words into the labels of the word timestamp head.
    let alignment: CohereBPE
    let characters: CohereCharacterMap

    init(contentsOf url: URL) throws {
        do {
            self = try JSONDecoder().decode(Self.self, from: Data(contentsOf: url))
        } catch {
            throw SpeechRecognitionError.missingAssets(
                "The Cohere Transcribe tokenizers \(url.path) are invalid: "
                    + error.localizedDescription
            )
        }
    }

    /// The CTC labels of a word, without blanks; empty for a word of punctuation only.
    func labels(for word: String, blank: Int) -> [Int] {
        // NFKC and case folding, as in the head's training.
        let folded = word.precomposedStringWithCompatibilityMapping.folding(
            options: .caseInsensitive,
            locale: nil
        )
        let normalized = characters.normalize(Self.removingPunctuation(folded)).map(\.scalar)
        guard !normalized.isEmpty else { return [] }
        let marked = [CohereBPE.wordStart] + normalized.map { $0 == " " ? CohereBPE.wordStart : $0 }
        return alignment.encode(marked).map(\.id).filter { $0 != blank }
    }

    /// Text without control characters, punctuation, and symbols, except for decimal points,
    /// and with single spaces between words, as the alignment tokenizer normalizes it.
    static func removingPunctuation(_ text: String) -> String {
        func isDigit(_ scalar: Unicode.Scalar) -> Bool {
            switch scalar.properties.generalCategory {
            case .decimalNumber, .otherNumber: true
            default: false
            }
        }
        var scalars: [Unicode.Scalar] = []
        var inSpace = false
        for scalar in text.unicodeScalars {
            let isSpace =
                scalar.properties.isWhitespace || (0x1C ... 0x1F).contains(scalar.value)
            if !isSpace { scalars.append(scalar) } else if !inSpace { scalars.append(" ") }
            inSpace = isSpace
        }
        // An Arabic decimal separator becomes a point.
        func isBetweenDigits(_ index: Int) -> Bool {
            index > 0 && index + 1 < scalars.count && isDigit(scalars[index - 1])
                && isDigit(scalars[index + 1])
        }
        for index in scalars.indices where scalars[index] == "\u{066B}" && isBetweenDigits(index) {
            scalars[index] = "."
        }
        var kept = String.UnicodeScalarView()
        for (index, scalar) in scalars.enumerated() {
            switch scalar.properties.generalCategory {
            case _ where scalar == ".":
                if isBetweenDigits(index) { kept.append(scalar) }
            case .control, .format, .surrogate, .privateUse, .unassigned,
                .connectorPunctuation, .dashPunctuation, .openPunctuation, .closePunctuation,
                .initialPunctuation, .finalPunctuation, .otherPunctuation,
                .mathSymbol, .currencySymbol, .modifierSymbol, .otherSymbol:
                break
            default: kept.append(scalar)
            }
        }
        return String(kept).trimmingCharacters(in: .whitespacesAndNewlines)
    }
}

/// A BPE tokenizer with byte fallback, as Hugging Face's `tokenizers` library implements it.
///
/// Pieces are looked up by Unicode scalar rather than by `String`, whose equality would
/// confuse canonically equivalent pieces.
struct CohereBPE: Decodable, Sendable {
    /// One token and the input scalars that it covers.
    struct Token: Sendable, Equatable {
        let id: Int
        var scalars: Range<Int>
    }

    /// The character that stands for a space, and that starts each word.
    static let wordStart: Unicode.Scalar = "\u{2581}"

    private struct Pair: Hashable {
        let left: Int
        let right: Int
    }
    private struct Merge {
        let rank: Int
        let id: Int
    }

    let pieces: [String]
    private let special: Set<Int>
    private let unknown: Int
    private let scalarIDs: [Unicode.Scalar: Int]
    /// The IDs of byte tokens, by byte, and their bytes, by ID.
    private let byteIDs: [UInt8: Int]
    private let bytes: [Int: UInt8]
    private let merges: [Pair: Merge]

    private enum CodingKeys: CodingKey { case pieces, merges, special, unknown }

    init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let flat = try container.decode([Int].self, forKey: .merges)
        guard flat.count.isMultiple(of: 3) else {
            throw DecodingError.dataCorruptedError(
                forKey: .merges,
                in: container,
                debugDescription: "The merges are not triples."
            )
        }
        pieces = try container.decode([String].self, forKey: .pieces)
        special = try Set(container.decode([Int].self, forKey: .special))
        unknown = try container.decode(Int.self, forKey: .unknown)
        var scalarIDs: [Unicode.Scalar: Int] = [:]
        var byteIDs: [UInt8: Int] = [:]
        var bytes: [Int: UInt8] = [:]
        for (id, piece) in pieces.enumerated() {
            let scalars = piece.unicodeScalars
            if scalars.count == 1 { scalarIDs[scalars.first!] = id }
            if scalars.count == 6, piece.hasPrefix("<0x"), piece.hasSuffix(">"),
                let byte = UInt8(piece.dropFirst(3).dropLast(), radix: 16)
            {
                byteIDs[byte] = id
                bytes[id] = byte
            }
        }
        self.scalarIDs = scalarIDs
        self.byteIDs = byteIDs
        self.bytes = bytes
        var merges: [Pair: Merge] = [:]
        merges.reserveCapacity(flat.count / 3)
        for rank in 0 ..< flat.count / 3 {
            let pair = Pair(left: flat[3 * rank], right: flat[3 * rank + 1])
            merges[pair] = Merge(rank: rank, id: flat[3 * rank + 2])
        }
        self.merges = merges
    }

    /// Whether every ID that `encode(_:)` can return is in a range.
    func encodes(within range: Range<Int>) -> Bool {
        range.contains(unknown) && scalarIDs.values.allSatisfy(range.contains)
            && byteIDs.values.allSatisfy(range.contains)
            && merges.values.allSatisfy { range.contains($0.id) }
    }

    /// Whether a token is one byte of a character that has no piece.
    func isByte(_ id: Int) -> Bool { bytes[id] != nil }

    /// The text of tokens, without special tokens and surrounding whitespace.
    func decode(_ ids: [Int]) -> String {
        var text = String.UnicodeScalarView()
        var run: [UInt8] = []
        func endRun() {
            guard !run.isEmpty else { return }
            if let decoded = String(validating: run, as: UTF8.self) {
                text.append(contentsOf: decoded.unicodeScalars)
            } else {
                text.append(contentsOf: repeatElement("\u{FFFD}", count: run.count))
            }
            run = []
        }
        for id in ids where pieces.indices.contains(id) && !special.contains(id) {
            if let byte = bytes[id] {
                run.append(byte)
                continue
            }
            endRun()
            for scalar in pieces[id].unicodeScalars {
                text.append(scalar == Self.wordStart ? " " : scalar)
            }
        }
        endRun()
        return String(text).trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// The tokens of normalized text.
    func encode(_ scalars: [Unicode.Scalar]) -> [Token] {
        var tokens: [Token] = []
        for (index, scalar) in scalars.enumerated() {
            let range = index ..< index + 1
            if let id = scalarIDs[scalar] {
                tokens.append(Token(id: id, scalars: range))
                continue
            }
            let ids = String(scalar).utf8.compactMap { byteIDs[$0] }
            if ids.count == String(scalar).utf8.count {
                tokens += ids.map { Token(id: $0, scalars: range) }
            } else if let last = tokens.last, last.id == unknown {
                tokens[tokens.count - 1].scalars = last.scalars.lowerBound ..< range.upperBound
            } else {
                tokens.append(Token(id: unknown, scalars: range))
            }
        }
        return merge(tokens)
    }

    /// Merges the pair of lowest rank, and the first of equal ones, until no pair merges.
    private func merge(_ tokens: [Token]) -> [Token] {
        struct Candidate {
            let rank: Int
            let position: Int
            let id: Int
        }
        guard tokens.count > 1 else { return tokens }
        var symbols: [Token?] = tokens
        var previous = Array(-1 ..< tokens.count - 1)
        var next = Array(1 ... tokens.count)
        var queue: [Candidate] = []
        func pair(at position: Int) -> Merge? {
            guard next[position] < symbols.count, let left = symbols[position],
                let right = symbols[next[position]]
            else { return nil }
            return merges[Pair(left: left.id, right: right.id)]
        }
        func push(_ position: Int) {
            guard let merge = pair(at: position) else { return }
            queue.append(Candidate(rank: merge.rank, position: position, id: merge.id))
        }
        for position in 0 ..< tokens.count - 1 { push(position) }
        while let first = queue.indices.min(by: {
            (queue[$0].rank, queue[$0].position) < (queue[$1].rank, queue[$1].position)
        }) {
            let candidate = queue[first]
            queue.swapAt(first, queue.count - 1)
            queue.removeLast()
            let position = candidate.position
            // An earlier merge can have changed the pair.
            guard let left = symbols[position], pair(at: position)?.id == candidate.id else {
                continue
            }
            let right = next[position]
            symbols[position] = Token(
                id: candidate.id,
                scalars: left.scalars.lowerBound ..< symbols[right]!.scalars.upperBound
            )
            symbols[right] = nil
            next[position] = next[right]
            if next[right] < symbols.count { previous[next[right]] = position }
            if previous[position] >= 0 { push(previous[position]) }
            push(position)
        }
        return symbols.compactMap { $0 }
    }
}

/// SentencePiece's precompiled map of normalized characters: a double-array trie of UTF-8 keys
/// whose values are offsets into null-terminated replacements.
struct CohereCharacterMap: Decodable, Sendable {
    /// A scalar of normalized text and the index of the source character that it came from.
    struct Scalar: Sendable, Equatable {
        let scalar: Unicode.Scalar
        let character: Int
    }

    private let units: [UInt32]
    private let replacements: [UInt8]

    init(from decoder: any Decoder) throws {
        let container = try decoder.singleValueContainer()
        let data = try [UInt8](container.decode(Data.self))
        func unit(_ offset: Int) -> UInt32 {
            (0 ..< 4).reduce(0) { $0 | UInt32(data[offset + $1]) << (8 * UInt32($1)) }
        }
        guard data.count > 8, case let size = Int(unit(0)), size > 0, size.isMultiple(of: 4),
            4 + size <= data.count
        else {
            throw DecodingError.dataCorruptedError(
                in: container,
                debugDescription: "The character map is invalid."
            )
        }
        units = stride(from: 4, to: 4 + size, by: 4).map(unit)
        replacements = Array(data[(4 + size)...])
    }

    /// Normalizes text, one character at a time.
    func normalize(_ text: String) -> [Scalar] {
        var result: [Scalar] = []
        for (index, character) in text.enumerated() {
            func append(_ scalars: some Sequence<Unicode.Scalar>) {
                result += scalars.map { Scalar(scalar: $0, character: index) }
            }
            if character.utf8.count < 6, let replacement = replacement(for: character.utf8) {
                append(replacement.unicodeScalars)
                continue
            }
            for scalar in character.unicodeScalars {
                if let replacement = replacement(for: String(scalar).utf8) {
                    append(replacement.unicodeScalars)
                } else {
                    append(CollectionOfOne(scalar))
                }
            }
        }
        return result
    }

    /// The replacement of the shortest key that starts a sequence of UTF-8 bytes.
    private func replacement(for key: some Sequence<UInt8>) -> String? {
        func offset(_ unit: UInt32) -> Int { Int((unit >> 10) << ((unit & (1 << 9)) >> 6)) }
        var node = offset(units[0])
        for byte in key where byte != 0 {
            node ^= Int(byte)
            guard units.indices.contains(node) else { return nil }
            let unit = units[node]
            guard unit & (0x8000_0000 | 0xFF) == UInt32(byte) else { return nil }
            node ^= offset(unit)
            guard units.indices.contains(node) else { return nil }
            if (unit >> 8) & 1 == 1 {
                let start = Int(units[node] & 0x7FFF_FFFF)
                guard start <= replacements.count else { return nil }
                return String(decoding: replacements[start...].prefix { $0 != 0 }, as: UTF8.self)
            }
        }
        return nil
    }
}
