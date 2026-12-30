import Foundation

/// A language of a TinyASR pack.
struct TinyASRLanguage: Sendable, Hashable {
    /// The pack that `AssetInventory` installs for the language, such as `en-es-it-pt`.
    let pack: String
    /// The language's code in the pack, such as `en`, `uz-Cyrl`, or `no-Bokmål`.
    let code: String

    init(pack: String, code: String) {
        self.pack = pack
        self.code = code
    }

    /// The packs, and the language codes that each one is used for.
    ///
    /// Some packs have more languages than this table lists: English is also in `en-fa`, `en-km`,
    /// `en-ru-uk`, and `uz`; Persian is also in `en-fa`; and Bengali is also in `gu-bn-pa-si-or-as`.
    /// The table names each language once, in the pack that has the fewest other languages, or for
    /// English, in the pack of European languages.
    static let packs: [(pack: String, codes: [String])] = [
        ("am", ["am"]),
        (
            "ar",
            [
                "ar", "ar-EG", "ar-Levantine", "ar-Gulf", "ar-IQ", "ar-MA", "ar-DZ", "ar-TN", "ar-LY",
                "ar-SD", "ar-YE", "ar-MR",
            ]
        ),
        ("be", ["be"]),
        ("bg-sr-hr-bs-sl-mk", ["bg", "sr", "sr_latn", "hr", "bs", "sl", "mk"]),
        ("bn", ["bn"]),
        ("el", ["el"]),
        ("en-es-it-pt", ["en", "es", "it", "pt"]),
        ("en-km", ["km"]),
        ("en-ru-uk", ["ru", "uk"]),
        ("fa", ["fa"]),
        ("fr-de", ["fr", "de"]),
        ("gu-bn-pa-si-or-as", ["gu", "pa", "si", "or", "as"]),
        ("he", ["he"]),
        ("hi-mr-ur", ["hi", "mr", "ur"]),
        ("hu-fi-et", ["hu", "fi", "et"]),
        ("id-ms", ["id", "ms"]),
        ("ja", ["ja", "ja-Hira", "ja-Kana"]),
        ("ka-hy", ["ka", "hy"]),
        ("kk-ky", ["kk", "ky"]),
        ("ko", ["ko"]),
        ("ku", ["ku-Kurmanji", "ku-Sorani"]),
        ("lt-lv", ["lt", "lv"]),
        ("mn", ["mn"]),
        ("my", ["my"]),
        ("nl-sv-no-da-is-af", ["nl", "sv", "no-Bokmål", "no-Nynorsk", "da", "is", "af"]),
        ("pl-cs-sk", ["pl", "cs", "sk"]),
        ("ro-sq", ["ro", "sq"]),
        ("ta-te-kn-ml", ["ta", "te", "kn", "ml"]),
        ("tg", ["tg"]),
        ("th-lo", ["th", "lo"]),
        ("tk", ["tk"]),
        ("tr-az", ["tr", "az"]),
        ("tt-ba", ["tt", "ba"]),
        ("uz", ["uz-Latn", "uz-Cyrl"]),
        ("vi", ["vi"]),
        ("yue", ["yue"]),
        ("zh", ["zh-Hans", "zh-Hant"]),
    ]

    private static let packOfCode = Dictionary(
        uniqueKeysWithValues: packs.flatMap { entry in entry.codes.map { ($0, entry.pack) } }
    )

    /// Codes of the variants of a language, by its script.
    private static let codesByScript: [String: [String: String]] = [
        "ja": ["Jpan": "ja", "Hira": "ja-Hira", "Kana": "ja-Kana"],
        "ku": ["Latn": "ku-Kurmanji", "Arab": "ku-Sorani"],
        "sr": ["Cyrl": "sr", "Latn": "sr_latn"],
        "uz": ["Latn": "uz-Latn", "Cyrl": "uz-Cyrl"],
        "zh": ["Hans": "zh-Hans", "Hant": "zh-Hant"],
    ]

    /// Codes of the varieties of Arabic, by region. Other regions use `ar`.
    private static let arabicCodesByRegion: [String: String] = {
        var codes = ["EG": "ar-EG"]
        for region in ["IQ", "MA", "DZ", "TN", "LY", "SD", "YE", "MR"] { codes[region] = "ar-\(region)" }
        for region in ["JO", "LB", "PS", "SY"] { codes[region] = "ar-Levantine" }
        for region in ["AE", "BH", "KW", "OM", "QA", "SA"] { codes[region] = "ar-Gulf" }
        return codes
    }()

    /// Codes of languages that Foundation keeps under another code than the packs do.
    private static let aliases = [
        "nb": "no-Bokmål", "no": "no-Bokmål", "nn": "no-Nynorsk",
        "kmr": "ku-Kurmanji", "ckb": "ku-Sorani",
        "arz": "ar-EG", "apc": "ar-Levantine", "ajp": "ar-Levantine", "afb": "ar-Gulf",
        "acm": "ar-IQ", "ary": "ar-MA", "arq": "ar-DZ", "aeb": "ar-TN", "ayl": "ar-LY",
        "apd": "ar-SD", "mey": "ar-MR", "arb": "ar",
        "iw": "he", "in": "id", "mo": "ro", "ory": "or", "pes": "fa",
    ]

    /// The pack and code for a language, or `nil` if no pack writes the language in its script.
    ///
    /// Foundation gives a language its usual script, so that `zh-TW` has the script `Hant`,
    /// and `uz` the script `Latn`.
    init?(_ language: Locale.Language) {
        guard let base = Self.base(of: language) else { return nil }
        let script = Self.script(of: language)
        let code: String
        if let scripts = Self.codesByScript[base] {
            guard let variant = scripts[script ?? ""] else { return nil }
            code = variant
        } else {
            guard script == Self.script(of: .init(identifier: base)) else { return nil }
            let region = language.region?.identifier
            code =
                base == "ar"
                ? region.flatMap { Self.arabicCodesByRegion[$0] } ?? base : Self.aliases[base] ?? base
        }
        guard let pack = Self.packOfCode[code] else { return nil }
        self.init(pack: pack, code: code)
    }

    /// The language's code, in which `zh-yue` is `yue`.
    ///
    /// Foundation reads the second part of such an identifier as a region, and resolves the language
    /// only in the minimal identifier. That identifier can omit the script and the region, so it gives
    /// the code only.
    private static func base(of language: Locale.Language) -> String? {
        Locale.Language(identifier: language.minimalIdentifier).languageCode?.identifier
            ?? language.languageCode?.identifier
    }

    /// The script of a language, in which Nastaliq, which Foundation gives Urdu, is Arabic.
    private static func script(of language: Locale.Language) -> String? {
        let script = language.script?.identifier
        return script == "Aran" ? "Arab" : script
    }

    /// The identifiers of the languages and variants that `init(_:)` finds, in order.
    static let identifiers: [String] = packs.flatMap(\.codes).map(identifier(ofCode:)).sorted()

    /// The identifier that selects the language, which can differ from the code in the pack.
    var identifier: String { Self.identifier(ofCode: code) }

    private static func identifier(ofCode code: String) -> String {
        switch code {
        case "ar-Levantine": "ar-SY"
        case "ar-Gulf": "ar-SA"
        case "ku-Kurmanji": "ku-Latn"
        case "ku-Sorani": "ku-Arab"
        case "no-Bokmål": "nb"
        case "no-Nynorsk": "nn"
        case "sr": "sr-Cyrl"
        case "sr_latn": "sr-Latn"
        default: code
        }
    }
}
