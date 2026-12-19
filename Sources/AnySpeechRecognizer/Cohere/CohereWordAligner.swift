import Accelerate
import Foundation

/// The outputs of a Cohere Transcribe model's word timestamp head and word boundary head.
struct CohereAlignmentLogits: Sendable {
    /// `[tokens × classes]` CTC logits of the requested classes, in token-major order,
    /// without normalization.
    let labels: [Float]
    /// `[frames × 2]` logits of a word that starts, and of one that ends, at each mel frame.
    let boundaries: [Float]
}

/// Times the words of a transcript, as `CohereAsrV2Processor.align_word_timestamps` in
/// transformers does.
///
/// The words' CTC labels are aligned with the word timestamp head's 80 ms frames, and the
/// word boundary head then moves each word's start and end to a 10 ms mel frame nearby.
/// Chinese and Japanese, which have no spaces, are timed token by token.
///
/// The alignment reads the logits of the transcript's own labels and the blank only, without
/// the log-softmax over every class that transformers applies. Every alignment path takes one
/// class in each token, so the normalization adds the same amount to every path and does not
/// change the best one. This follows the word timing of Whisper Notes' Core ML conversion
/// (https://github.com/WhisperNotesHQ/cohere-transcribe-2-nano-coreml).
struct CohereWordAligner: Sendable {
    /// A word in a transcript.
    struct Word: Sendable, Equatable {
        let range: Range<String.Index>
        /// The word's CTC labels; empty for a word of punctuation only.
        let labels: [Int]
    }

    /// A word and the mel frames that it spans.
    struct TimedWord: Sendable, Equatable {
        let range: Range<String.Index>
        let frames: Range<Int>
    }

    let tokenizers: CohereTokenizers
    let configuration: CohereModelConfiguration

    /// The words of a transcript that have a time. Words of punctuation only have none, and
    /// when speech is too fast to align, no word has one.
    /// - Parameters:
    ///   - text: The transcript.
    ///   - language: The language code of the transcript, or `nil` if it is not known.
    ///   - frameCount: The number of valid mel frames.
    ///   - logits: The model's output for the audio, with the logits of the classes that the
    ///     closure receives: the transcript's distinct labels and the blank, in ascending order.
    ///     The aligner does not call it for a transcript without labels.
    func align(
        _ text: String,
        language: String?,
        frameCount: Int,
        logits: (_ classes: [Int]) throws -> CohereAlignmentLogits
    ) rethrows -> [TimedWord] {
        let words = words(in: text, language: language).filter { !$0.labels.isEmpty }
        guard !words.isEmpty, frameCount > 0 else { return [] }
        let labels = words.flatMap(\.labels)
        let alignment = configuration.alignment
        let classes = Set(labels + [alignment.blank]).sorted()
        let logits = try logits(classes)
        let labelScores = Self.scores(
            of: labels + [alignment.blank],
            classes: classes,
            logits: logits.labels,
            count: configuration.tokenCount(frames: frameCount)
        )
        guard
            let spans = Self.spans(
                of: labels,
                scores: labelScores,
                subsampling: configuration.audio.subsamplingFactor
            )
        else { return [] }
        var anchors: [Range<Int>] = []
        var next = 0
        for word in words {
            let last = next + word.labels.count - 1
            anchors.append(spans[next].lowerBound ..< spans[last].upperBound)
            next = last + 1
        }
        // The last position, where the last word can end, repeats the last frame.
        func scores(_ column: Int) -> [Double] {
            let values = (0 ..< frameCount).map {
                Double(Self.logSigmoid(logits.boundaries[2 * $0 + column]))
            }
            return values + [values[frameCount - 1]]
        }
        let frames =
            Self.placeBoundaries(
                starts: scores(0),
                ends: scores(1),
                anchors: anchors,
                window: alignment.windowFrames,
                penalty: alignment.penalty,
                minimum: alignment.minimumFrames
            )
            // The last token can pass the end of the audio.
            ?? anchors.map {
                min($0.lowerBound, frameCount) ..< min($0.upperBound, frameCount)
            }
        return zip(words, frames).map { TimedWord(range: $0.range, frames: $1) }
    }

    /// The words to time, with their labels.
    func words(in text: String, language: String?) -> [Word] {
        let normalized = tokenizers.characters.normalize(text)
        let indices = Array(text.indices) + [text.endIndex]
        var words: [Word] = []
        var end = 0
        /// Adds a word of normalized scalars, at the characters that no earlier word has.
        func append(_ scalars: Range<Int>) {
            guard let first = scalars.first, let last = scalars.last else { return }
            let start = max(end, normalized[first].character)
            let stop = normalized[last].character + 1
            guard start < stop else { return }
            end = stop
            var string = String.UnicodeScalarView()
            string.append(contentsOf: normalized[scalars].map(\.scalar))
            words.append(
                Word(
                    range: indices[start] ..< indices[stop],
                    labels: tokenizers.labels(
                        for: String(string),
                        blank: configuration.alignment.blank
                    )
                )
            )
        }
        func isSpace(_ index: Int) -> Bool {
            normalized[index].scalar == " " || normalized[index].scalar == CohereBPE.wordStart
        }
        if language.map({ ["ja", "zh"].contains($0) }) ?? Self.isChineseOrJapanese(text) {
            // The tokenizer reads a word start before the text.
            let marked =
                [CohereBPE.wordStart]
                + normalized.indices.map {
                    isSpace($0) ? CohereBPE.wordStart : normalized[$0].scalar
                }
            for token in tokenizers.text.encode(marked) where !tokenizers.text.isByte(token.id) {
                var scalars =
                    max(0, token.scalars.lowerBound - 1) ..< max(0, token.scalars.upperBound - 1)
                if let first = scalars.first, isSpace(first) { scalars.removeFirst() }
                append(scalars)
            }
        } else {
            var start = 0
            for index in normalized.indices where isSpace(index) {
                append(start ..< index)
                start = index + 1
            }
            append(start ..< normalized.count)
        }
        return words
    }

    /// Whether most letters of a text are Chinese characters or kana.
    static func isChineseOrJapanese(_ text: String) -> Bool {
        var letters = 0
        var matches = 0
        for scalar in text.unicodeScalars {
            switch scalar.properties.generalCategory {
            case .uppercaseLetter, .lowercaseLetter, .titlecaseLetter, .modifierLetter,
                .otherLetter:
                letters += 1
            default: continue
            }
            switch scalar.value {
            case 0x4E00 ... 0x9FFF, 0x3400 ... 0x4DBF, 0x20000 ... 0x2A6DF, 0x2A700 ... 0x2B73F,
                0x2B740 ... 0x2B81F, 0x2B820 ... 0x2CEAF, 0xF900 ... 0xFAFF, 0x2F800 ... 0x2FA1F,
                0x3040 ... 0x30FF, 0x31F0 ... 0x31FF, 0xFF66 ... 0xFF9F:
                matches += 1
            default: break
            }
        }
        return 2 * matches > letters
    }

    static func logSigmoid(_ value: Float) -> Float {
        min(value, 0) - log1p(exp(-abs(value)))
    }

    /// The logits of some classes in each of `count` rows: `[count][selected.count]`.
    /// - Parameters:
    ///   - selected: The classes to read, each one of `classes`.
    ///   - classes: The classes of the logits' columns.
    ///   - logits: `[rows × classes.count]` logits, in row-major order, with at least `count` rows.
    static func scores(of selected: [Int], classes: [Int], logits: [Float], count: Int)
        -> [[Float]]
    {
        let column = Dictionary(uniqueKeysWithValues: classes.enumerated().map { ($1, $0) })
        let columns = selected.map { column[$0]! }
        return (0 ..< count).map { row in
            columns.map { logits[row * classes.count + $0] }
        }
    }

    /// The mel frames of each label in the best alignment of all labels with encoder tokens,
    /// or `nil` if the labels do not fit. Speech with more labels than tokens is aligned with
    /// each token split in two.
    /// - Parameters:
    ///   - labels: The labels.
    ///   - scores: For each token, the score of each label in `labels`, by position, and then of
    ///     the blank: log probabilities, or logits, which give the same alignment.
    ///   - subsampling: The mel frames of one token.
    static func spans(of labels: [Int], scores: [[Float]], subsampling: Int)
        -> [Range<Int>]?
    {
        let repeats = zip(labels, labels.dropFirst()).count { $0 == $1 }
        let required = labels.count + repeats
        guard let split = [1, 2].first(where: { scores.count * $0 >= required }) else {
            return nil
        }
        let step = subsampling / split
        return forcedAlignment(
            of: labels,
            scores: split == 1 ? scores : scores.flatMap { [$0, $0] }
        ).map { $0.lowerBound * step ..< $0.upperBound * step }
    }

    /// The rows of each label in the best CTC path, as torchaudio's `forced_align` and
    /// `merge_tokens` find them. There must be a row for each label and between repeated ones.
    private static func forcedAlignment(of labels: [Int], scores: [[Float]])
        -> [Range<Int>]
    {
        let rows = scores.count
        let count = labels.count
        // Even states are blanks, and state 2n + 1 is label n.
        let states = 2 * count + 1
        let repeats = zip(labels, labels.dropFirst()).count { $0 == $1 }
        var previous = [Float](repeating: -.infinity, count: states)
        var current = previous
        var steps = [UInt8](repeating: 0, count: rows * states)
        var start = rows - (count + repeats) > 0 ? 0 : 1
        var end = 2
        func probability(_ row: Int, _ state: Int) -> Float {
            scores[row][state.isMultiple(of: 2) ? count : state / 2]
        }
        for state in start ..< end { previous[state] = probability(0, state) }
        for row in 1 ..< max(1, rows) {
            // The states from which the path can still end, and those that it can have reached.
            if rows - row <= count + repeats {
                if !start.isMultiple(of: 2), start / 2 + 1 < count,
                    labels[start / 2] != labels[start / 2 + 1]
                {
                    start += 1
                }
                start += 1
            }
            if row <= count + repeats {
                if end.isMultiple(of: 2), end < 2 * count, labels[end / 2 - 1] != labels[end / 2] {
                    end += 1
                }
                end += 1
            }
            for state in 0 ..< states { current[state] = -.infinity }
            for state in start ..< max(start, min(end, states)) {
                let stay = previous[state]
                let advance = state > 0 ? previous[state - 1] : -.infinity
                var skip = -Float.infinity
                if !state.isMultiple(of: 2), state != 1, labels[state / 2] != labels[state / 2 - 1] {
                    skip = previous[state - 2]
                }
                var best = stay
                if skip > advance && skip > stay {
                    best = skip
                    steps[row * states + state] = 2
                } else if advance > stay && advance > skip {
                    best = advance
                    steps[row * states + state] = 1
                }
                current[state] = best + probability(row, state)
            }
            swap(&previous, &current)
        }
        var state = previous[states - 1] > previous[states - 2] ? states - 1 : states - 2
        var spans = [Range<Int>?](repeating: nil, count: count)
        for row in (0 ..< rows).reversed() {
            if !state.isMultiple(of: 2) {
                spans[state / 2] = row ..< (spans[state / 2]?.upperBound ?? row + 1)
            }
            state -= Int(steps[row * states + state])
        }
        // Every label has a row, unless probabilities are not numbers.
        return spans.map { $0 ?? 0 ..< 0 }
    }

    /// Places the start and end of every word near its CTC time, in order, where the sum of
    /// the boundary scores, less a penalty for the distance, is highest.
    /// - Returns: The words' frames, or `nil` if no placement satisfies the limits.
    static func placeBoundaries(
        starts: [Double],
        ends: [Double],
        anchors: [Range<Int>],
        window: Int,
        penalty: Double,
        minimum: Int
    ) -> [Range<Int>]? {
        let unreachable = -1e18
        /// The candidate positions of one boundary, from `low` on.
        struct Column {
            var low: Int
            var values: [Double]
            /// For each candidate, the best candidate of the previous boundary.
            var choices: [Int]
        }
        var columns: [Column] = []
        for boundary in 0 ..< 2 * anchors.count {
            let isEnd = !boundary.isMultiple(of: 2)
            let word = anchors[boundary / 2]
            let anchor = isEnd ? word.upperBound : word.lowerBound
            let low = max(0, anchor - window)
            let high = min(starts.count - 1, anchor + window)
            guard low <= high else { return nil }
            var column = Column(low: low, values: [], choices: [])
            // The best value, and the last position that has it, among the previous boundary's
            // candidates that each position allows.
            let before = columns.last
            var best = unreachable
            var choice = 0
            var next = 0
            for position in low ... high {
                let score =
                    (isEnd ? ends : starts)[position] - penalty * Double(abs(position - anchor))
                guard let before else {
                    column.values.append(score)
                    column.choices.append(0)
                    continue
                }
                let latest = position - (isEnd ? minimum : 0) - before.low
                while next < before.values.count, next <= latest {
                    if before.values[next] >= best || next == 0 {
                        best = before.values[next]
                        choice = next
                    }
                    next += 1
                }
                column.values.append(next > 0 && best > unreachable / 2 ? score + best : unreachable)
                column.choices.append(choice)
            }
            guard column.values.contains(where: { $0 >= unreachable / 2 }) else { return nil }
            columns.append(column)
        }
        guard let last = columns.last else { return [] }
        var index = last.values.firstIndex(of: last.values.max()!)!
        var positions: [Int] = []
        for column in columns.reversed() {
            positions.append(column.low + index)
            index = column.choices[index]
        }
        positions.reverse()
        return anchors.indices.map { positions[2 * $0] ..< positions[2 * $0 + 1] }
    }
}
