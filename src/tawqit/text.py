"""The Quran as a searchable sequence of bare letters.

The acoustic model writes Uthmani rasm without harakat, so the reference text is reduced
the same way: marks dropped and letter variants folded. The folding rules follow the label
recipe of quran-asr-tiny (MIT, Abdou).
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

LETTERS = "ءابتثجحخدذرزسشصضطظعغفقكلمنهوي"
_LETTER_SET = set(LETTERS)
_FOLD = {
    "أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ٲ": "ا", "ٳ": "ا",
    "ى": "ي", "ئ": "ي", "ے": "ي", "ی": "ي",
    "ؤ": "و",
    "ة": "ه",
    "ک": "ك",
}  # fmt: skip

BASMALA = "بسماللهالرحمنالرحيم"
FILLER = -1

TEXT_URL = "https://cdn.jsdelivr.net/gh/fawazahmed0/quran-api@1/editions/ara-quranuthmanihaf.json"


def bare(word: str) -> str:
    return "".join(c for c in (_FOLD.get(ch, ch) for ch in word) if c in _LETTER_SET)


@dataclass(frozen=True, slots=True)
class Word:
    surah: int
    ayah: int
    index: int  # 1-based position in the ayah
    text: str
    letters: str


class Corpus:
    """Every word of the Quran, plus one letter string spanning all of it."""

    def __init__(self, path: str | Path):
        verses = json.loads(Path(path).read_text(encoding="utf-8"))["quran"]
        words: list[Word] = []
        for v in verses:
            surah, ayah = int(v["chapter"]), int(v["verse"])
            in_ayah: list[list[str]] = []
            for raw in v["text"].split():
                letters = bare(raw)
                if not letters:
                    continue  # a pause mark standing alone
                if letters in ("ا", "ي") and in_ayah:
                    # The source text puts a space after an open tanween; no word is a lone alif or ya.
                    in_ayah[-1][0] += raw
                    in_ayah[-1][1] += letters
                    continue
                in_ayah.append([raw, letters])
            for i, (raw, letters) in enumerate(in_ayah, start=1):
                words.append(Word(surah, ayah, i, raw, letters))
        self.words = words
        self.ayah_words: dict[tuple[int, int], tuple[int, int]] = {}
        for i, w in enumerate(words):
            first, _ = self.ayah_words.get((w.surah, w.ayah), (i, i))
            self.ayah_words[(w.surah, w.ayah)] = (first, i)
        # How many words each ayah has.
        self.ayah_lengths = {key: last - first + 1 for key, (first, last) in self.ayah_words.items()}

        # The search string is the text as it is recited: a basmala opens every surah but
        # at-Tawbah, and only in al-Fatiha is it a numbered ayah. Those extra letters map to
        # FILLER so a clip that opens a surah still lands on the surah's own words.
        parts: list[str] = []
        owners: list[np.ndarray] = []
        for i, w in enumerate(words):
            if w.ayah == 1 and w.index == 1 and w.surah not in (1, 9):
                parts.append(BASMALA)
                owners.append(np.full(len(BASMALA), FILLER))
            parts.append(w.letters)
            owners.append(np.full(len(w.letters), i))
        self.letters = "".join(parts)
        self.letter_word = np.concatenate(owners)

    def word_range(self, letter_start: int, letter_end: int) -> tuple[int, int] | None:
        """Words touched by the inclusive letter span, or None if it is all filler."""
        owned = self.letter_word[letter_start : letter_end + 1]
        owned = owned[owned != FILLER]
        if owned.size == 0:
            return None
        return int(owned[0]), int(owned[-1])

    def span(self, surah: int, first_ayah: int | None = None, last_ayah: int | None = None) -> tuple[int, int]:
        """The inclusive span of `letters` holding a surah, or the ayahs given of it, with the
        basmala that opens the surah when the span starts at its first ayah."""
        ayahs = sorted(a for s, a in self.ayah_words if s == surah)
        if not ayahs:
            raise ValueError(f"there is no surah {surah}")
        first_ayah, last_ayah = first_ayah or ayahs[0], last_ayah or first_ayah or ayahs[-1]
        if (surah, first_ayah) not in self.ayah_words or (surah, last_ayah) not in self.ayah_words or last_ayah < first_ayah:
            raise ValueError(f"surah {surah} has no ayahs {first_ayah} to {last_ayah}")
        start = int(np.flatnonzero(self.letter_word == self.ayah_words[(surah, first_ayah)][0])[0])
        end = int(np.flatnonzero(self.letter_word == self.ayah_words[(surah, last_ayah)][1])[-1])
        while start > 0 and self.letter_word[start - 1] == FILLER:
            start -= 1
        return start, end

    def ref(self, word_index: int) -> str:
        w = self.words[word_index]
        return f"{w.surah}:{w.ayah}:{w.index}"
