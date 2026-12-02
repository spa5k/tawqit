"""Letters inside a word: what each one is, which tajweed rule governs it, and when it sounds.

A "letter" here is what a reader sees as one: a base letter with every mark written on it
(vowels, shadda, a small alif), so a long vowel written as a mark belongs to its consonant.

Tajweed rules come from cpfair/quran-tajweed (CC BY 4.0), which gives them as character ranges
in a 2017 copy of the Tanzil text. That text spells some words differently from ours, so the
rules are carried over letter by letter, matched by the bare letter each one stands on.
"""

import json
import re
from difflib import SequenceMatcher
from pathlib import Path

from .text import _FOLD, LETTERS

_BASE = set(LETTERS)

# When several rules cover one letter, the one a reader most needs to see.
_PRIORITY = [
    "madd_6", "madd_muttasil", "madd_munfasil", "madd_246", "madd_2", "qalqalah", "iqlab", "ikhfa",
    "ikhfa_shafawi", "idghaam_ghunnah", "idghaam_shafawi", "idghaam_no_ghunnah", "idghaam_mutajanisayn",
    "idghaam_mutaqaribayn", "ghunnah", "lam_shamsiyyah", "silent", "hamzat_wasl",
]  # fmt: skip


def _letter(ch: str) -> str | None:
    folded = _FOLD.get(ch, ch)
    return folded if folded in _BASE else None


def spans(word: str) -> list[tuple[int, int]]:
    """Character range of each letter of the word: a base letter and the marks that follow it."""
    starts = [i for i, ch in enumerate(word) if _letter(ch)]
    if not starts:
        return []
    starts[0] = 0  # anything written before the first letter goes with it
    return list(zip(starts, [*starts[1:], len(word)]))


def letters(word: str) -> list[str]:
    return [word[a:b] for a, b in spans(word)]


def _key(letter: str) -> str:
    return next(k for k in map(_letter, letter) if k)


class Tajweed:
    """Tajweed rule of every letter, looked up by surah, ayah and word."""

    def __init__(self, folder: str | Path):
        folder = Path(folder)
        text: dict[tuple[int, int], str] = {}
        for line in (folder / "quran-uthmani.txt").read_text(encoding="utf-8").splitlines():
            if line and not line.startswith("#"):
                surah, ayah, body = line.split("|", 2)
                text[(int(surah), int(ayah))] = body
        self._words: dict[tuple[int, int], list[tuple[list[str], list[str | None]]]] = {}
        for row in json.loads((folder / "tajweed.json").read_text(encoding="utf-8")):
            key = (row["surah"], row["ayah"])
            body = text[key]
            words = []
            for token in re.finditer(r"\S+", body):
                units = spans(token.group())
                if not units:
                    continue  # a pause mark standing alone
                rules: list[str | None] = []
                for a, b in units:
                    lo, hi = token.start() + a, token.start() + b
                    found = [x["rule"] for x in row["annotations"] if x["start"] < hi and x["end"] > lo]
                    rules.append(min(found, key=_PRIORITY.index) if found else None)
                words.append(([_key(token.group()[a:b]) for a, b in units], rules))
            if key[1] == 1 and key[0] not in (1, 9):
                words = words[4:]  # this text opens each surah with a basmala; ours counts it apart
            self._words[key] = words

    def rules(self, surah: int, ayah: int, word: int, text: str) -> list[str | None]:
        """One rule (or None) per letter of `text`, our spelling of that word (1-based index)."""
        ours = [_key(u) for u in letters(text)]
        words = self._words.get((surah, ayah), [])
        if not 1 <= word <= len(words):
            return [None] * len(ours)
        theirs, rules = words[word - 1]
        if theirs == ours:
            return list(rules)
        out: list[str | None] = [None] * len(ours)
        for block in SequenceMatcher(None, theirs, ours, autojunk=False).get_matching_blocks():
            for k in range(block.size):
                out[block.b + k] = rules[block.a + k]
        return out
