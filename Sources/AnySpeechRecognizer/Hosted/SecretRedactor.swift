import Foundation

/// Removes a secret, such as an API key, from what a server sends back,
/// so that an error never contains a secret that the server repeats.
///
/// Text is checked as it is, percent-decoded, and with JSON string escapes decoded,
/// and a body is also checked in every string that JSON decoding gives.
/// A value that still contains the secret in a form that cannot be replaced,
/// such as a JSON escape or percent-encoding, is left out.
/// So is a body that is not UTF-8, or that starts as JSON but does not parse,
/// because a truncated document can hide the secret from the JSON check.
struct SecretRedactor {
    static let replacement = "[redacted]"
    let secret: String?

    /// The text with the secret replaced, or `nil` when the secret remains in an encoded form.
    func text(_ text: String) -> String? {
        guard let secret, !secret.isEmpty else { return text }
        let redacted = text.replacingOccurrences(of: secret, with: Self.replacement)
        return contains(secret, decoding: redacted) ? nil : redacted
    }

    /// The header fields, each with the secret replaced; a field that keeps it is left out.
    func headers(_ fields: [AnyHashable: Any]) -> [String: String] {
        fields.reduce(into: [:]) { headers, field in
            guard let name = text(String(describing: field.key)),
                let value = text(String(describing: field.value))
            else { return }
            headers[name] = value
        }
    }

    /// The body with the secret replaced, or `nil` when it is not UTF-8,
    /// starts as JSON but does not parse, or keeps the secret in an encoded form.
    func body(_ data: Data) -> Data? {
        guard let secret, !secret.isEmpty else { return data }
        guard let text = String(data: data, encoding: .utf8) else { return nil }
        let redacted = text.replacingOccurrences(of: secret, with: Self.replacement)
        guard !contains(secret, decoding: redacted) else { return nil }
        let isJSON = redacted.drop { $0.isWhitespace }.first.map { "{[\"".contains($0) } ?? false
        if isJSON {
            guard let strings = Self.strings(inJSON: Data(redacted.utf8)),
                !strings.contains(where: { $0.contains(secret) })
            else { return nil }
        }
        return Data(redacted.utf8)
    }

    /// Whether text contains the secret: as it is, percent-decoded,
    /// or with JSON string escapes decoded.
    private func contains(_ secret: String, decoding text: String) -> Bool {
        text.contains(secret) || Self.decodingPercents(text).contains(secret)
            || Self.decodingEscapes(text).contains(secret)
    }

    /// Text with each percent-encoded byte, such as `%2D`, replaced by the byte.
    /// A percent sign that two hexadecimal digits do not follow stays as it is,
    /// so that it does not hide an encoded secret elsewhere in the text.
    private static func decodingPercents(_ text: String) -> String {
        guard text.contains("%") else { return text }
        var bytes = Array(text.utf8)[...]
        var decoded: [UInt8] = []
        while let byte = bytes.popFirst() {
            let digits = bytes.prefix(2).compactMap { Character(Unicode.Scalar($0)).hexDigitValue }
            if byte == UInt8(ascii: "%"), digits.count == 2 {
                decoded.append(UInt8(digits[0] * 16 + digits[1]))
                bytes.removeFirst(2)
            } else {
                decoded.append(byte)
            }
        }
        return String(decoding: decoded, as: UTF8.self)
    }

    /// Text with each JSON string escape, such as `\u002d` or `\/`, replaced by its character.
    /// An escape that does not form a character is removed.
    static func decodingEscapes(_ text: String) -> String {
        guard text.contains("\\") else { return text }
        var scalars = Substring(text).unicodeScalars
        var decoded = String.UnicodeScalarView()
        while let scalar = scalars.popFirst() {
            guard scalar == "\\", let escape = scalars.popFirst() else {
                decoded.append(scalar)
                continue
            }
            switch escape {
            case "u":
                let digits = String(String.UnicodeScalarView(scalars.prefix(4)))
                guard digits.count == 4, let value = UInt32(digits, radix: 16) else {
                    decoded.append(escape)
                    continue
                }
                scalars.removeFirst(4)
                if let character = Unicode.Scalar(value) { decoded.append(character) }
            case "b": decoded.append("\u{8}")
            case "f": decoded.append("\u{C}")
            case "n": decoded.append("\n")
            case "r": decoded.append("\r")
            case "t": decoded.append("\t")
            default: decoded.append(escape)
            }
        }
        return String(decoded)
    }

    /// Every key and string value in JSON data, or `nil` when it is not JSON.
    private static func strings(inJSON data: Data) -> [String]? {
        guard let object = try? JSONSerialization.jsonObject(with: data, options: .fragmentsAllowed)
        else { return nil }
        var strings: [String] = []
        func visit(_ value: Any) {
            switch value {
            case let value as String: strings.append(value)
            case let value as [String: Any]:
                for (key, item) in value {
                    strings.append(key)
                    visit(item)
                }
            case let value as [Any]: value.forEach(visit)
            default: break
            }
        }
        visit(object)
        return strings
    }
}
