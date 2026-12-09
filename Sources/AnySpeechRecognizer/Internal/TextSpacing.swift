/// How the texts of adjacent audio segments are joined.
enum TextSpacing {
    /// Whether text that ends with one character and continues with another needs a space.
    ///
    /// Text needs no space around a character of an unspaced script or around existing whitespace.
    static func needsSpace(between last: Character, and next: Character) -> Bool {
        !last.isWhitespace && !next.isWhitespace && !isUnspaced(last) && !isUnspaced(next)
    }

    /// Whether a character is in a script that writes words without spaces between them:
    /// Chinese, Japanese, Thai, Lao, Khmer, Myanmar, or Tibetan,
    /// with the punctuation of Chinese and Japanese:
    /// the CJK punctuation block, and full-width sentence punctuation, quotation marks,
    /// and brackets.
    ///
    /// Full-width Latin letters, digits, and symbols, such as `＋`, `＝`, and `＄`,
    /// are not in such a script; they are spaced as Latin text is.
    static func isUnspaced(_ character: Character) -> Bool {
        character.unicodeScalars.contains { scalar in
            switch scalar.value {
            case 0x0E00 ... 0x0EFF,  // Thai and Lao
                0x0F00 ... 0x0FFF,  // Tibetan
                0x1000 ... 0x109F, 0xAA60 ... 0xAA7F, 0xA9E0 ... 0xA9FF,  // Myanmar
                0x1780 ... 0x17FF, 0x19E0 ... 0x19FF,  // Khmer
                0x3000 ... 0x303F,  // CJK symbols and punctuation
                0x3040 ... 0x30FF, 0x31F0 ... 0x31FF,  // Hiragana and katakana
                0x3400 ... 0x4DBF, 0x4E00 ... 0x9FFF, 0xF900 ... 0xFAFF,  // CJK ideographs
                0x20000 ... 0x323AF,
                0xFF01, 0xFF02, 0xFF07, 0xFF0C, 0xFF0E, 0xFF1A, 0xFF1B, 0xFF1F,  // ！＂＇，．：；？
                0xFF08, 0xFF09, 0xFF3B, 0xFF3D, 0xFF5B, 0xFF5D, 0xFF5F, 0xFF60,  // （）［］｛｝｟｠
                0xFF61 ... 0xFF65,  // Half-width CJK punctuation
                0xFF66 ... 0xFF9F:  // Half-width katakana
                true
            default: false
            }
        }
    }
}
