import CoreMedia
import Foundation

/// Puts the times of a server's words on the matching runs of its text.
///
/// Servers return words without the punctuation of the text,
/// so each word is found in the text after the previous match,
/// unless the server also sent the word's place in the text.
enum HostedWordTiming {
    /// How many words of the text a match can skip, such as words that the server
    /// wrote differently in `text` and in `words`.
    /// Each word that did not match since the last match allows two more,
    /// so that matching catches up after a run of words that differ.
    static let maximumSkippedWords = 3

    /// The text with the time of each word that matches it, on the source timeline.
    /// A word that does not match keeps its text without a time, and so does a word
    /// whose time is invalid or starts before the time of the word before it.
    static func attributedText(
        _ text: String,
        words: [HostedTranscription.Word],
        range: CMTimeRange
    ) -> AttributedString {
        var timed: [(range: Range<String.Index>, time: CMTimeRange)] = []
        var lastStart = CMTime.zero
        let matches = matches(of: words.map(\.word), places: words.map(\.textRange), in: text)
        for (word, match) in zip(words, matches) {
            guard let match, let time = time(of: word, in: range.duration),
                time.start >= lastStart
            else { continue }
            lastStart = time.start
            timed.append(
                (match, CMTimeRange(start: range.start + time.start, end: range.start + time.end))
            )
        }
        return TimedText.attributed(text, words: timed)
    }

    /// The range of each word in the text, in order, or `nil` for a word that does not match.
    ///
    /// A match ignores case, diacritics, and width,
    /// does not start or end inside a word of a script that separates words with spaces,
    /// and skips at most ``maximumSkippedWords`` words of the text,
    /// and two more for each word that did not match since the last match.
    ///
    /// A word with a place, in UTF-8 bytes, matches the text there, whatever its spelling.
    /// A place that is outside the text, divides a character,
    /// or starts before the end of the last match is not used.
    /// A word without a usable place is found before the next later word that has one.
    static func matches(
        of words: [String],
        places: [Range<Int>?] = [],
        in text: String
    ) -> [Range<String.Index>?] {
        var cursor = text.startIndex
        var misses = 0
        let placed = places.map { $0.flatMap { range(at: $0, in: text) } }
        return words.enumerated().map { index, word in
            if index < placed.count, let match = placed[index], match.lowerBound >= cursor {
                cursor = match.upperBound
                misses = 0
                return match
            }
            let word = word.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !word.isEmpty else { return nil }
            let skippable = maximumSkippedWords + 2 * misses
            var start = cursor
            let next = placed.dropFirst(index + 1).lazy.compactMap { $0?.lowerBound }
                .first { $0 >= cursor }
            let end = next ?? text.endIndex
            while let match = text.range(
                of: word,
                options: [.caseInsensitive, .diacriticInsensitive, .widthInsensitive],
                range: start ..< end
            ) {
                guard wordCount(text[cursor ..< match.lowerBound]) <= skippable else { break }
                if isBoundary(in: text, at: match.lowerBound),
                    isBoundary(in: text, at: match.upperBound)
                {
                    cursor = match.upperBound
                    misses = 0
                    return match
                }
                start = text.index(after: match.lowerBound)
            }
            misses += 1
            return nil
        }
    }

    /// The text at a range of UTF-8 bytes,
    /// or `nil` when the range is empty, is outside the text, or divides a character.
    private static func range(at bytes: Range<Int>, in text: String) -> Range<String.Index>? {
        let utf8 = text.utf8
        guard !bytes.isEmpty, bytes.lowerBound >= 0, bytes.upperBound <= utf8.count,
            let start = String.Index(
                utf8.index(utf8.startIndex, offsetBy: bytes.lowerBound),
                within: text
            ),
            let end = String.Index(
                utf8.index(utf8.startIndex, offsetBy: bytes.upperBound),
                within: text
            )
        else { return nil }
        return start ..< end
    }

    /// Whether a match can start or end at an index: not between two letters or digits
    /// unless one of them is in a script that does not separate words with spaces.
    private static func isBoundary(in text: String, at index: String.Index) -> Bool {
        guard index > text.startIndex, index < text.endIndex else { return true }
        let before = text[text.index(before: index)]
        let after = text[index]
        guard isWordCharacter(before), isWordCharacter(after) else { return true }
        return TextSpacing.isUnspaced(before) || TextSpacing.isUnspaced(after)
    }

    private static func isWordCharacter(_ character: Character) -> Bool {
        character.isLetter || character.isNumber
    }

    /// The number of runs of letters and digits.
    private static func wordCount(_ text: Substring) -> Int {
        var count = 0
        var inWord = false
        for character in text {
            let isWord = isWordCharacter(character)
            if isWord, !inWord { count += 1 }
            inWord = isWord
        }
        return count
    }

    /// A word's time from the segment's start, clamped to the segment,
    /// or `nil` when its times are missing, are not finite, or end before they start.
    private static func time(
        of word: HostedTranscription.Word,
        in duration: CMTime
    ) -> (start: CMTime, end: CMTime)? {
        guard let start = word.start, let end = word.end, start.isFinite, end.isFinite,
            end >= start
        else { return nil }
        func clamped(_ seconds: Double) -> CMTime {
            let time = CMTime(
                seconds: seconds,
                preferredTimescale: CMTimeScale(AudioSegmenter.sampleRate)
            )
            return min(max(time, .zero), duration)
        }
        return (clamped(start), clamped(end))
    }
}
