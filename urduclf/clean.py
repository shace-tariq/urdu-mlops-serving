"""Urdu text normalisation.

Urdu is written in a Perso-Arabic script, and scraped text mixes Arabic code points
that look the same as the Urdu ones (Arabic yeh/kaf/heh), optional diacritics,
tatweel, zero-width characters, and Latin text. Two strings that look identical can
then tokenize differently, so we map everything to one canonical form.
"""

from __future__ import annotations

import re
import unicodedata

# Arabic look-alikes -> Urdu code points.
_CHAR_MAP = {
    "\u064a": "\u06cc",  # ARABIC YEH -> FARSI/URDU YEH
    "\u0649": "\u06cc",  # ALEF MAKSURA -> URDU YEH
    "\u0643": "\u06a9",  # ARABIC KAF -> KEHEH
    "\u0647": "\u06c1",  # ARABIC HEH -> HEH GOAL
    "\u06c0": "\u06c1\u0654",  # HEH WITH YEH ABOVE -> HEH GOAL + HAMZA ABOVE
    "\u0640": "",  # TATWEEL (kashida), purely decorative
    "\u200b": "",  # ZERO WIDTH SPACE
    "\u200d": "",  # ZERO WIDTH JOINER
    "\ufeff": "",  # BOM
    "\u00a0": " ",  # NO-BREAK SPACE
}
# Arabic-Indic and Extended Arabic-Indic digits -> ASCII.
_CHAR_MAP.update({chr(0x0660 + i): str(i) for i in range(10)})
_CHAR_MAP.update({chr(0x06F0 + i): str(i) for i in range(10)})
_TRANSLATE = str.maketrans(_CHAR_MAP)

# Harakat (zabar, zer, pesh, tashdeed, sukun, ...) and superscript alef.
# U+0654 HAMZA ABOVE is NOT stripped: in Urdu it changes the letter (e.g. ۂ, ئ).
_DIACRITICS = re.compile("[\u064b-\u0653\u0655-\u065f\u0670\u06d6-\u06ed]")
_URL = re.compile(r"https?://\S+|www\.\S+")
_EMAIL = re.compile(r"\S+@\S+\.\S+")
_HTML = re.compile(r"<[^>]+>")
_WS = re.compile(r"\s+")

# Letters of the Arabic script blocks (Arabic, Arabic Supplement, presentation forms).
_URDU_LETTER = re.compile("[\u0600-\u06ff\u0750-\u077f\ufb50-\ufdff\ufe70-\ufeff]")


def normalize(text: str, strip_diacritics: bool = True) -> str:
    """Return the canonical form of one Urdu string."""
    if not text:
        return ""
    # NFKC folds Arabic presentation forms (FB50-FEFF) to base letters.
    text = unicodedata.normalize("NFKC", text)
    text = _HTML.sub(" ", text)
    text = _URL.sub(" ", text)
    text = _EMAIL.sub(" ", text)
    text = text.translate(_TRANSLATE)
    if strip_diacritics:
        text = _DIACRITICS.sub("", text)
    # Recompose after the mapping (e.g. heh goal + hamza above -> U+06C2).
    text = unicodedata.normalize("NFC", text)
    return _WS.sub(" ", text).strip()


def urdu_ratio(text: str) -> float:
    """Share of letters in `text` that are Urdu/Arabic script (0.0 if no letters)."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    urdu = sum(1 for c in letters if _URDU_LETTER.match(c))
    return urdu / len(letters)
