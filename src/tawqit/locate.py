"""Find where in the Quran a stretch of recognised letters comes from, with no hints.

The whole Quran is about 325,000 bare letters, small enough to search exhaustively: the
recognised letters are fitted anywhere in it by edit distance (the query must be used whole,
the text may start and stop anywhere). Passages that occur more than once tie, and the ties
are reported instead of one being picked.

Breaking ties by checking each candidate against the acoustic scores was tried and dropped:
on clips of 3 to 5 seconds it turned as many honest ties into wrong answers as into right
ones, and on longer clips it changed nothing.
"""

from dataclasses import dataclass

import edlib

from .text import LETTERS, Corpus

_CODE = {c: bytes([65 + i]) for i, c in enumerate(LETTERS)}
_MASK = ord("#")
MIN_LETTERS = 8


def _encode(letters: str) -> bytes:
    return b"".join(_CODE[c] for c in letters)


@dataclass(frozen=True, slots=True)
class Location:
    first_word: int
    last_word: int
    letter_start: int
    letter_end: int


@dataclass(frozen=True, slots=True)
class Located:
    locations: list[Location]  # every best fit; more than one means the passage repeats
    score: float  # 1 = every letter matched
    runner_up: float | None  # best score anywhere outside the locations above


class Locator:
    def __init__(self, corpus: Corpus):
        self.corpus = corpus
        self.target = _encode(corpus.letters)

    def locate(self, letters: str, within: tuple[int, int] | None = None) -> Located | None:
        """Best place for the letters, in the whole Quran or `within` a span of its letters."""
        if len(letters) < MIN_LETTERS:
            return None
        query = _encode(letters)
        lo, hi = within if within is not None else (0, len(self.target))
        lo, hi = max(lo, 0), min(hi, len(self.target))
        if hi - lo < 1:
            return None
        masked = bytearray(self.target[lo:hi])
        found = edlib.align(query, bytes(masked), mode="HW", task="locations")
        locations: list[Location] = []
        for start, end in found["locations"]:
            masked[start : end + 1] = bytes([_MASK]) * (end + 1 - start)
            words = self.corpus.word_range(lo + start, lo + end)
            if words is None:
                continue
            if locations and words[0] <= locations[-1].last_word:
                continue  # the same fit with a slightly different edge
            locations.append(Location(words[0], words[1], lo + start, lo + end))
        if not locations:
            return None
        rest = edlib.align(query, bytes(masked), mode="HW", task="distance")
        return Located(
            locations=locations,
            score=1 - found["editDistance"] / len(query),
            runner_up=1 - rest["editDistance"] / len(query),
        )
