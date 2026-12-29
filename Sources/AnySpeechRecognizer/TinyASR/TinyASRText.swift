import Foundation

/// Builds the words of a transcript from tokens, with their times, marks, capitals, and quotation marks.
///
/// The rules follow TinyASR's `src/text.rs` and the helpers in its `src/session.rs`.
/// They work on Unicode scalars, as the reference does, so that a combining mark cannot hide a full stop.
enum TinyASRText {
    /// The length of an encoder frame, in seconds.
    static let frameDuration = 0.04
    /// How long after its sound the model writes a word, in seconds, as TinyASR's authors measured it.
    static let delay = 0.32

    typealias Language = TinyASRConfiguration.Language

    struct Word: Sendable, Equatable {
        var text: [Unicode.Scalar]
        /// The time of the first token.
        var start: Double
        /// The time of the last token.
        var end: Double
        /// The time of the last token with a letter or a digit. The model often writes punctuation
        /// only after it has heard the pause that follows.
        var soundEnd: Double
        /// The offset in `text` and the time of each token.
        var tokens: [(offset: Int, time: Double)]
        /// Whether the word follows the one before without a space.
        var joinsPrevious = false

        var string: String {
            var view = String.UnicodeScalarView()
            view.append(contentsOf: text)
            return String(view)
        }

        static func == (a: Self, b: Self) -> Bool {
            a.text == b.text && a.start == b.start && a.end == b.end && a.soundEnd == b.soundEnd
                && a.joinsPrevious == b.joinsPrevious
                && a.tokens.elementsEqual(b.tokens) { $0.offset == $1.offset && $0.time == $1.time }
        }
    }

    // MARK: Words

    /// Joins tokens into words; the character `▁` starts a word.
    /// - Parameter frames: The source frame of each encoder frame.
    static func words(
        _ tokens: [TinyASRTransducer.Token],
        vocabulary: [String],
        frames: [Int]
    ) -> [Word] {
        guard let last = frames.last else { return [] }
        var words: [Word] = []
        for token in tokens where token.id != TinyASRTransducer.endOfUtterance {
            let piece = Array(vocabulary[token.id].unicodeScalars)
            let frame = token.frame < frames.count ? frames[token.frame] : last
            let time = Double(frame) * frameDuration
            if piece.first != "▁", let index = words.indices.last {
                words[index].tokens.append((words[index].text.count, time))
                words[index].text += piece
                words[index].end = time
                if piece.contains(where: isAlphanumeric) { words[index].soundEnd = time }
            } else {
                words.append(
                    Word(
                        text: piece.filter { $0 != "▁" },
                        start: time,
                        end: time,
                        soundEnd: time,
                        tokens: [(0, time)]
                    )
                )
            }
        }
        return words.filter { !$0.text.isEmpty }
    }

    /// The time ranges of words, in seconds.
    ///
    /// The model writes a word as its sound ends. So a word ends at its last token, less the model's
    /// delay, and starts where the word before ended, without the silent frames at both ends.
    /// - Parameters:
    ///   - start: The end of the word before the first one.
    ///   - isSpeech: Whether a frame has speech, or `nil` if that is not known.
    static func times(
        of words: [Word],
        after start: Double,
        isSpeech: (Int) -> Bool?
    ) -> [Range<Double>] {
        func frame(_ time: Double) -> Int { Int((time / frameDuration).rounded()) }
        var previous = frame(start)
        var ranges: [(start: Int, end: Int)] = []
        for word in words {
            var first = max(frame(word.start - delay), previous)
            var end = max(
                frame(max(word.soundEnd, word.start) + frameDuration - delay),
                first + 1
            )
            while end - first > 1, isSpeech(first) == false { first += 1 }
            while end - first > 1, isSpeech(end - 1) == false { end -= 1 }
            ranges.append((first, end))
            previous = end
        }
        // Words that are a short gap apart touch.
        for index in ranges.indices.dropFirst() where ranges[index].start - ranges[index - 1].end <= 3 {
            ranges[index - 1].end = ranges[index].start
        }
        return ranges.map { Double($0.start) * frameDuration ..< Double($0.end) * frameDuration }
    }

    // MARK: Marks

    static func endsSentence(_ text: [Unicode.Scalar], _ language: Language) -> Bool {
        var text = text[...]
        if text.last == "\"" || text.last == "»" { text.removeLast() }
        guard let last = text.last else { return false }
        return ".?!…។؟".unicodeScalars.contains(last) || language.ends.unicodeScalars.contains(last)
    }

    private static func trimmed(_ text: [Unicode.Scalar], _ language: Language) -> [Unicode.Scalar] {
        var text = text
        while let last = text.last,
            ",;:—–-،؛".unicodeScalars.contains(last) || language.trim.unicodeScalars.contains(last)
        { text.removeLast() }
        return text
    }

    /// The text of a sentence's last word, with a full stop if it has no mark.
    static func closed(_ text: [Unicode.Scalar], _ language: Language) -> [Unicode.Scalar] {
        endsSentence(text, language)
            ? text : trimmed(text, language) + language.fullStop.unicodeScalars
    }

    /// Whether the end of the audio leaves open how a last word ends: it has no mark, or a full stop.
    /// Khmer writes no mark at the end of a message.
    static func isOpen(_ text: [Unicode.Scalar], _ language: Language) -> Bool {
        guard language.code != "km" else { return false }
        return !endsSentence(text, language)
            || text.last == language.fullStop.unicodeScalars.first
                && !text.ends(with: "...".unicodeScalars)
    }

    /// The last word of the audio: with a full stop if the speaker had finished, or with an ellipsis.
    static func closed(
        _ text: [Unicode.Scalar],
        finished: Bool,
        _ language: Language
    ) -> [Unicode.Scalar] {
        var text = text
        while let last = text.last, last == language.fullStop.unicodeScalars.first { text.removeLast() }
        return trimmed(text, language) + (finished ? language.fullStop : "...").unicodeScalars
    }

    /// The text with its first letter in upper case, unless a digit comes before it.
    static func capitalized(_ text: [Unicode.Scalar]) -> [Unicode.Scalar] {
        guard let index = text.firstIndex(where: isAlphanumeric), text[index].properties.isAlphabetic
        else { return text }
        var result = text
        result.replaceSubrange(
            index ... index,
            with: text[index].properties.uppercaseMapping.unicodeScalars
        )
        return result
    }

    /// Replaces `«` and `»` with the language's quotation marks.
    static func showingQuotes(_ text: [Unicode.Scalar], _ language: Language) -> [Unicode.Scalar] {
        guard let quotes = language.quotes else { return text }
        return text.flatMap { scalar -> [Unicode.Scalar] in
            switch scalar {
            case "«": Array(quotes[0].unicodeScalars)
            case "»": Array(quotes[1].unicodeScalars)
            default: [scalar]
            }
        }
    }

    /// Turns each quotation mark in the direction of its place in the word, and removes unpaired marks.
    static func balancingQuotes(_ words: [Word]) -> [Word] {
        var words = words
        var open: [Int] = []
        for index in words.indices {
            var text = words[index].text
            let first = text.firstIndex(where: isAlphanumeric) ?? text.count
            for position in 0 ..< first where text[position] == "»" { text[position] = "«" }
            let last = text.lastIndex(where: isAlphanumeric).map { $0 + 1 } ?? 0
            for position in last ..< text.count where text[position] == "«" { text[position] = "»" }
            words[index].text = text.filter { scalar in
                switch scalar {
                case "«":
                    open.append(index)
                    return true
                case "»": return open.popLast() != nil
                default: return true
                }
            }
        }
        for index in open {
            if let position = words[index].text.lastIndex(of: "«") {
                words[index].text.remove(at: position)
            }
        }
        return words.filter { !$0.text.isEmpty }
    }

    // MARK: Units

    /// Divides words into the units that the language times: words, Chinese characters, or
    /// Khmer syllables.
    static func units(of words: [Word], _ language: Language) -> [Word] {
        switch language.units {
        case .word: words
        case .char:
            words.flatMap { $0.text.contains(where: isWide) ? divided($0, characters($0.text)) : [$0] }
        case .khmer:
            words.flatMap { $0.text.contains(where: isKhmer) ? divided($0, syllables($0.text)) : [$0] }
        }
    }

    private static func divided(_ word: Word, _ ranges: [Range<Int>]) -> [Word] {
        func time(_ offset: Int) -> Double {
            word.tokens.last { $0.offset <= offset }?.time ?? word.start
        }
        return ranges.enumerated().map { index, range in
            let (start, end) = (time(range.lowerBound), time(range.upperBound - 1))
            return Word(
                text: Array(word.text[range]),
                start: start,
                end: end,
                soundEnd: end,
                tokens: [(0, start)],
                joinsPrevious: index > 0 || word.joinsPrevious
            )
        }
    }

    private static func split(
        _ text: [Unicode.Scalar],
        where startsUnit: (_ previous: Unicode.Scalar, _ next: Unicode.Scalar) -> Bool
    ) -> [Range<Int>] {
        var ranges: [Range<Int>] = []
        var start = 0
        for index in 1 ..< text.count + 1
        where index == text.count || startsUnit(text[index - 1], text[index]) {
            ranges.append(start ..< index)
            start = index
        }
        return ranges
    }

    /// One unit for each character; a run of other letters and digits is one unit.
    private static func characters(_ text: [Unicode.Scalar]) -> [Range<Int>] {
        func isOpening(_ scalar: Unicode.Scalar) -> Bool { "«“「『《(（\"".unicodeScalars.contains(scalar) }
        func isRun(_ scalar: Unicode.Scalar) -> Bool { isAlphanumeric(scalar) && !isWide(scalar) }
        return split(text) { previous, next in
            guard !isOpening(previous) else { return false }
            return isWide(next) || isOpening(next)
                || isRun(next) && !(isRun(previous) || ".,:'-%".unicodeScalars.contains(previous))
        }
    }

    /// Khmer syllables: a consonant with its subscripts and signs, and a final consonant if it has one.
    private static func syllables(_ text: [Unicode.Scalar]) -> [Range<Int>] {
        func isLatin(_ scalar: Unicode.Scalar) -> Bool {
            scalar.properties.isAlphabetic && !isKhmer(scalar) || ("0" ... "9").contains(scalar)
        }
        var clusters = split(text) { previous, next in
            guard previous != "\u{17D2}" else { return false }
            if ("\u{1780}" ... "\u{17B3}").contains(next) { return true }
            if isLatin(next) {
                return !(isLatin(previous) || ".,:'-".unicodeScalars.contains(previous))
            }
            return "«(\"“".unicodeScalars.contains(next)
        }
        /// Whether a cluster is one consonant without a vowel sign or a subscript.
        func isBare(_ range: Range<Int>) -> Bool {
            ("\u{1780}" ... "\u{17A2}").contains(text[range.lowerBound])
                && text[range.dropFirst()].allSatisfy {
                    ("\u{17C9}" ... "\u{17D1}").contains($0) || $0 == "\u{17D3}" || $0 == "\u{17DD}"
                }
        }
        func contains(_ range: Range<Int>, _ scalar: Unicode.Scalar) -> Bool {
            text[range].contains(scalar)
        }
        // A cluster with the sign bantoc is itself a final consonant, so it takes none.
        var isComplete = clusters.map { contains($0, "\u{17CB}") }
        var isKept = clusters.map { _ in true }
        for index in clusters.indices.dropFirst().reversed() {
            let precedesSubscript =
                index + 1 < clusters.count && isKept[index + 1]
                && contains(clusters[index + 1], "\u{17D2}")
            let startsSyllable =
                precedesSubscript && isBare(clusters[index - 1])
                && !contains(clusters[index], "\u{17CB}")
            let before = text[clusters[index - 1].upperBound - 1]
            guard isBare(clusters[index]), !startsSyllable, !isComplete[index - 1], isKhmer(before),
                !("\u{17D4}" ... "\u{17DC}").contains(before)
            else { continue }
            clusters[index - 1] = clusters[index - 1].lowerBound ..< clusters[index].upperBound
            isComplete[index - 1] = true
            isKept[index] = false
        }
        return zip(clusters, isKept).filter(\.1).map(\.0)
    }

    // MARK: Characters

    static func isAlphanumeric(_ scalar: Unicode.Scalar) -> Bool {
        if scalar.properties.isAlphabetic { return true }
        switch scalar.properties.generalCategory {
        case .decimalNumber, .letterNumber, .otherNumber: return true
        default: return false
        }
    }

    /// Whether a letter is of a script that writes no spaces, one unit for each character.
    private static func isWide(_ scalar: Unicode.Scalar) -> Bool {
        scalar.value >= 0x2E80 && scalar.properties.isAlphabetic
    }

    private static func isKhmer(_ scalar: Unicode.Scalar) -> Bool {
        (0x1780 ... 0x17FF).contains(scalar.value)
    }
}

extension BidirectionalCollection where Element: Equatable {
    /// Whether the collection ends with the elements of another one.
    fileprivate func ends(with suffix: some BidirectionalCollection<Element>) -> Bool {
        reversed().starts(with: suffix.reversed())
    }
}
