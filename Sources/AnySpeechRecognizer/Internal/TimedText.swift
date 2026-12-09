import CoreMedia
import Foundation
import Speech

/// Builds result text whose words carry their audio time ranges.
enum TimedText {
    /// Returns the text with a time range on each word's run.
    ///
    /// - Parameters:
    ///   - text: The text of one result.
    ///   - words: The range of each timed word in the text and its time range,
    ///     in the order of the text and without overlap.
    static func attributed(
        _ text: String,
        words: some Sequence<(range: Range<String.Index>, time: CMTimeRange)>
    ) -> AttributedString {
        var attributed = AttributedString()
        var end = text.startIndex
        for word in words {
            attributed += AttributedString(text[end ..< word.range.lowerBound])
            var run = AttributedString(text[word.range])
            run[AttributeScopes.SpeechAttributes.TimeRangeAttribute.self] = word.time
            attributed += run
            end = word.range.upperBound
        }
        attributed += AttributedString(text[end...])
        return attributed
    }
}
