# SPDX-License-Identifier: Apache-2.0
"""The names and identifiers of the languages in the packs, for the model card."""

from __future__ import annotations

from typing import NamedTuple


class Language(NamedTuple):
    # The English name, with the script or the variety if a pack has several.
    name: str
    # The code for the model card's metadata: ISO 639-1, or ISO 639-3 for a language without one.
    metadata: str
    # The identifier that selects the language in AnySpeechRecognizer, or None if none does.
    # It follows TinyASRLanguage.swift.
    identifier: str | None


# By the code in the packs. A code that needs only a name has itself as its metadata and identifier.
LANGUAGES = {
    code: Language(name, code, code)
    for code, name in {
        "af": "Afrikaans",
        "am": "Amharic",
        "as": "Assamese",
        "az": "Azerbaijani",
        "ba": "Bashkir",
        "be": "Belarusian",
        "bg": "Bulgarian",
        "bn": "Bengali",
        "bs": "Bosnian",
        "cs": "Czech",
        "da": "Danish",
        "de": "German",
        "el": "Greek",
        "en": "English",
        "es": "Spanish",
        "et": "Estonian",
        "fa": "Persian",
        "fi": "Finnish",
        "fr": "French",
        "gu": "Gujarati",
        "he": "Hebrew",
        "hi": "Hindi",
        "hr": "Croatian",
        "hu": "Hungarian",
        "hy": "Armenian",
        "id": "Indonesian",
        "is": "Icelandic",
        "it": "Italian",
        "ja": "Japanese",
        "ka": "Georgian",
        "kk": "Kazakh",
        "km": "Khmer",
        "kn": "Kannada",
        "ko": "Korean",
        "ky": "Kyrgyz",
        "lo": "Lao",
        "lt": "Lithuanian",
        "lv": "Latvian",
        "mk": "Macedonian",
        "ml": "Malayalam",
        "mn": "Mongolian",
        "mr": "Marathi",
        "ms": "Malay",
        "my": "Burmese",
        "nl": "Dutch",
        "or": "Odia",
        "pa": "Punjabi",
        "pl": "Polish",
        "pt": "Portuguese",
        "ro": "Romanian",
        "ru": "Russian",
        "si": "Sinhala",
        "sk": "Slovak",
        "sl": "Slovenian",
        "sq": "Albanian",
        "sv": "Swedish",
        "ta": "Tamil",
        "te": "Telugu",
        "tg": "Tajik",
        "th": "Thai",
        "tk": "Turkmen",
        "tr": "Turkish",
        "tt": "Tatar",
        "uk": "Ukrainian",
        "ur": "Urdu",
        "vi": "Vietnamese",
        "yue": "Cantonese",
    }.items()
} | {
    "ar": Language("Arabic", "ar", "ar"),
    "ar-DZ": Language("Algerian Arabic", "ar", "ar-DZ"),
    "ar-EG": Language("Egyptian Arabic", "ar", "ar-EG"),
    "ar-Gulf": Language("Gulf Arabic", "ar", "ar-SA"),
    "ar-IQ": Language("Iraqi Arabic", "ar", "ar-IQ"),
    "ar-LY": Language("Libyan Arabic", "ar", "ar-LY"),
    "ar-Levantine": Language("Levantine Arabic", "ar", "ar-SY"),
    "ar-MA": Language("Moroccan Arabic", "ar", "ar-MA"),
    "ar-MR": Language("Mauritanian Arabic", "ar", "ar-MR"),
    "ar-SD": Language("Sudanese Arabic", "ar", "ar-SD"),
    "ar-TN": Language("Tunisian Arabic", "ar", "ar-TN"),
    "ar-YE": Language("Yemeni Arabic", "ar", "ar-YE"),
    "hi-Deva": Language("Hindi with the danda as its full stop", "hi", None),
    "ja-Hira": Language("Japanese in hiragana", "ja", "ja-Hira"),
    "ja-Kana": Language("Japanese in katakana", "ja", "ja-Kana"),
    "ku-Kurmanji": Language("Kurmanji Kurdish", "kmr", "ku-Latn"),
    "ku-Sorani": Language("Sorani Kurdish", "ckb", "ku-Arab"),
    "mr-Deva": Language("Marathi with the danda as its full stop", "mr", None),
    "no-Bokmål": Language("Norwegian Bokmål", "nb", "nb"),
    "no-Nynorsk": Language("Norwegian Nynorsk", "nn", "nn"),
    "sr": Language("Serbian in Cyrillic script", "sr", "sr-Cyrl"),
    "sr_latn": Language("Serbian in Latin script", "sr", "sr-Latn"),
    "uz-Cyrl": Language("Uzbek in Cyrillic script", "uz", "uz-Cyrl"),
    "uz-Latin-Russian": Language("Uzbek, Latin-Russian variant", "uz", None),
    "uz-Latn": Language("Uzbek in Latin script", "uz", "uz-Latn"),
    "zh-Hans": Language("Mandarin Chinese in simplified characters", "zh", "zh-Hans"),
    "zh-Hant": Language("Mandarin Chinese in traditional characters", "zh", "zh-Hant"),
}

# The pack that AnySpeechRecognizer uses for a language that several packs have.
DEFAULT_PACKS = {"bn": "bn", "en": "en-es-it-pt", "fa": "fa"}

# The language of the FLEURS clips that verified a language that FLEURS does not have.
SUBSTITUTES = {
    "ba": "Kazakh",
    "ku-Kurmanji": "Sorani Kurdish",
    "no-Nynorsk": "Norwegian Bokmål",
    "si": "Tamil",
    "sq": "Romanian",
    "tk": "Turkish",
    "tt": "Kazakh",
}
