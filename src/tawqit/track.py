"""A whole recording, of any length and with no hints, to timed words.

The recording is cut at silences into pieces of up to half a minute. Each piece is located
in the Quran on its own; neighbouring pieces then settle which of several identical
passages was meant; and each piece is aligned to the text around its place, free to start
and stop at any word there, so repeats, skips and stretches that are not Quran come out as
what they are.

The model can mark a word's last letter well after the word has ended, so a cut in a silence
may still separate a word from one of its letters. Each piece is therefore aligned together
with a few seconds of its neighbours, and keeps only the words whose middle lies inside it.
"""

from dataclasses import dataclass

import numpy as np

from .acoustic import FRAME_S, Acoustic
from .align import Aligned, align, ragged
from .audio import SAMPLE_RATE
from .locate import Located, Location, Locator
from .signal import sounding
from .text import FILLER, Corpus
from .timing import LEAD_S, snapped

PIECE_S = 30.0
MIN_PIECE_S = 8.0
MIN_SCORE = 0.55  # below this share of matching letters a piece is not placed by its letters
SURE_SCORE = 0.7  # a piece matching this well in one place only can start a new passage
AHEAD_LETTERS = 1500  # how far past the last piece the next one is looked for first
BEHIND_LETTERS = 300  # and how far before its end, for a reciter who went back
MARGIN_LETTERS = 100  # text offered to the alignment on each side of where a piece was located
OVERLAP_S = 4.0  # each piece is aligned together with this much of its neighbours
OTHER_COST = 3.0


@dataclass(frozen=True, slots=True)
class TimedWord:
    surah: int
    ayah: int
    word: int  # 1-based position in the ayah; 0 for a basmala that opens a surah
    start: float
    end: float
    repeat: bool  # the reciter went back and this word begins the re-reading
    confidence: float  # typical probability the model gave the word's letters
    letters: tuple[float, ...]  # when each letter of the word begins, in seconds; rough


@dataclass(frozen=True, slots=True)
class Piece:
    start: float
    end: float
    located: Located | None
    place: Location | None  # where the piece was placed by its letters, if it was
    words: int  # words found in it


@dataclass(frozen=True, slots=True)
class Transcript:
    words: list[TimedWord]
    pieces: list[Piece]


def _cuts(wave: np.ndarray, letter_frames: np.ndarray) -> list[tuple[float, float]]:
    """Cut the recording at silences into pieces no longer than about PIECE_S."""
    total = wave.shape[0] / SAMPLE_RATE
    runs = sounding(wave, min_gap_s=0.2, min_run_s=0.06)
    quiet = [(a[1] + b[0]) / 2 for a, b in zip(runs, runs[1:])]  # the middle of each silence
    letter_s = letter_frames * FRAME_S
    cuts = [0.0]
    while total - cuts[-1] > PIECE_S + MIN_PIECE_S:
        lo, hi = cuts[-1] + MIN_PIECE_S, cuts[-1] + PIECE_S
        inside = [q for q in quiet if lo <= q <= hi]
        if inside:
            cuts.append(inside[-1])
            continue
        # No silence found (noise, or one long breath): cut in the widest gap between letters.
        near = letter_s[(letter_s >= lo) & (letter_s <= hi)]
        if near.size >= 2:
            k = int(np.diff(near).argmax())
            cuts.append(float((near[k] + near[k + 1]) / 2))
        else:
            cuts.append(hi)
    cuts.append(total)
    return list(zip(cuts, cuts[1:]))


def _settle(letters: list[str], located: list[Located | None], locator: Locator) -> list[Location | None]:
    """Choose one location per piece.

    Recitation mostly carries on from where it was, so each piece is looked for first just
    after the piece before it, and only taken to be somewhere else in the Quran if it fits
    there, and nowhere else, clearly better. A lone match elsewhere is usually a stretch of
    something that is not Quran which happens to resemble a verse.
    """
    n = len(located)
    places: list[Location | None] = [None] * n

    def sure(i: int) -> Location | None:
        loc = located[i]
        return loc.locations[0] if loc is not None and len(loc.locations) == 1 and loc.score >= SURE_SCORE else None

    def follows(a: Location, b: Location) -> bool:
        return a.letter_end - BEHIND_LETTERS <= b.letter_start <= a.letter_end + AHEAD_LETTERS

    def near(i: int, lo: int, hi: int) -> Location | None:
        local = locator.locate(letters[i], (lo, hi))
        if local is None or local.score < MIN_SCORE:
            return None
        if located[i] is not None and len(located[i].locations) == 1 and located[i].score > local.score + 0.1:
            return None  # it fits somewhere else much better
        return local.locations[0]

    # Start from the first two neighbouring pieces that agree with each other.
    start = next((i for i in range(n - 1) if sure(i) and sure(i + 1) and follows(sure(i), sure(i + 1))), None)
    if start is None:
        start = next((i for i in range(n) if sure(i)), None)
    if start is None:
        return places
    places[start] = sure(start)
    anchor = places[start]
    for i in range(start + 1, n):
        found = near(i, anchor.letter_end - BEHIND_LETTERS, anchor.letter_end + AHEAD_LETTERS)
        if found is None and sure(i) and i + 1 < n and sure(i + 1) and follows(sure(i), sure(i + 1)):
            found = sure(i)  # the recitation moved to another passage
        if found is not None:
            places[i] = anchor = found
    anchor = places[start]
    for i in range(start - 1, -1, -1):
        found = near(i, anchor.letter_start - AHEAD_LETTERS, anchor.letter_start + BEHIND_LETTERS)
        if found is None and sure(i) and i > 0 and sure(i - 1) and follows(sure(i - 1), sure(i)):
            found = sure(i)
        if found is not None:
            places[i] = anchor = found
    return places


def letter_times(letters: str, frames: np.ndarray, start: float, end: float) -> tuple[float, ...]:
    """When each letter of a word begins, from the frames at which the model marked them.

    The model marks a letter a little after its sound begins, by an amount that depends on
    the sound; that usual delay is taken off. The first letter begins with the word and no
    letter begins before the one ahead of it or after the word ends.
    """
    if len(frames) != len(letters):
        return ()
    times = [start]
    for letter, frame in zip(letters[1:], frames[1:]):
        times.append(min(max(frame * FRAME_S - LEAD_S.get(letter, 0.0), times[-1]), end))
    return tuple(times)


def _drop_strays(al: Aligned, corpus: Corpus) -> Aligned:
    """Drop words that stand alone, out of sequence with the word before and the word after.

    Speech that is not Quran (an isti'adha, a translator, a closing formula) sometimes
    resembles one nearby word. Real recitation comes in runs: a word follows the one before
    it, or repeats it, or is followed by the next.
    """
    w = al.words
    n = w.shape[0]
    if n < 3:
        return al
    opens = np.array([x != FILLER and corpus.words[int(x)].index == 1 and corpus.words[int(x)].ayah == 1 for x in w])
    step = (w[1:] != FILLER) & (w[:-1] != FILLER) & ((w[1:] - w[:-1] == 1) | (w[1:] == w[:-1]))
    step |= (w[:-1] == FILLER) & opens[1:]  # a basmala leads into its surah
    joined = np.zeros(n, dtype=bool)
    joined[1:] |= step
    joined[:-1] |= step
    if joined.all():
        return al
    keep = joined
    return Aligned(
        al.words[keep], al.first[keep], al.last[keep], al.second[keep], al.penult[keep], al.whole[keep],
        al.restart[keep], al.confidence[keep], al.letters[keep], al.score,
    )  # fmt: skip


def transcribe(wave: np.ndarray, acoustic: Acoustic, corpus: Corpus, locator: Locator) -> Transcript:
    log_probs = acoustic.log_probs_windowed(wave)
    greedy = acoustic.greedy(log_probs)
    spans = _cuts(wave, greedy.frames)
    letters = []
    for start, end in spans:
        inside = (greedy.frames >= start / FRAME_S) & (greedy.frames < end / FRAME_S)
        letters.append("".join(c for c, keep in zip(greedy.letters, inside) if keep))
    located = [locator.locate(text) for text in letters]
    places = _settle(letters, located, locator)

    parts: list[Aligned] = []
    found_words = [0] * len(spans)
    overlap = int(OVERLAP_S / FRAME_S)
    for k, ((start, end), place) in enumerate(zip(spans, places)):
        if place is not None:
            a, b = place.letter_start - MARGIN_LETTERS, place.letter_end + MARGIN_LETTERS
        else:
            # Not placed by its letters, perhaps because most of it is not Quran. Whatever
            # Quran it holds lies between its neighbours' passages, so offer it that text.
            before = next((p for p in reversed(places[:k]) if p is not None), None)
            after = next((p for p in places[k + 1 :] if p is not None), None)
            if before is None and after is None:
                continue
            a = before.letter_end - BEHIND_LETTERS if before is not None else after.letter_start - AHEAD_LETTERS
            b = after.letter_start + BEHIND_LETTERS if after is not None else before.letter_end + AHEAD_LETTERS
            if not 0 < b - a <= 2 * AHEAD_LETTERS:
                continue
        own0 = int(start / FRAME_S) if k else 0
        own1 = int(end / FRAME_S) if k + 1 < len(spans) else log_probs.shape[0]
        f0, f1 = max(own0 - overlap, 0), min(own1 + overlap, log_probs.shape[0])
        a, b = max(a, 0), min(b, len(corpus.letters) - 1)
        # Widen to whole words, so the alignment never starts or stops inside one.
        while a > 0 and corpus.letter_word[a - 1] == corpus.letter_word[a]:
            a -= 1
        while b + 1 < len(corpus.letters) and corpus.letter_word[b + 1] == corpus.letter_word[b]:
            b += 1
        part = align(log_probs[f0:f1], corpus, a, b, free_ends=True, other_cost=OTHER_COST)
        if part is None:
            continue
        # A word belongs to the piece its middle falls in. Its first letter can be marked too
        # early and its last too late, so neither edge is a safe guide.
        middle = (part.second + part.penult) // 2 + f0
        mine = (middle >= own0) & (middle < own1)
        if parts and mine.any():
            # Two neighbours can both claim the word at their shared edge.
            i = int(np.flatnonzero(mine)[0])
            previous = (parts[-1].second[-1] + parts[-1].penult[-1]) // 2
            if part.words[i] == parts[-1].words[-1] and middle[i] - previous < 25:
                mine[i] = False
        if mine.any():
            restart = part.restart[mine]
            restart[0] = False  # a jump made inside the neighbour's stretch is not this piece's
            found_words[k] = int(mine.sum())
            parts.append(Aligned(
                part.words[mine], part.first[mine] + f0, part.last[mine] + f0, part.second[mine] + f0,
                part.penult[mine] + f0, part.whole[mine], restart, part.confidence[mine],
                ragged([frames + f0 for frames in part.letters[mine]]), part.score,
            ))  # fmt: skip
    pieces = [Piece(s, e, loc, place, n) for (s, e), loc, place, n in zip(spans, located, places, found_words)]
    if not parts:
        return Transcript([], pieces)
    whole = Aligned(*(np.concatenate([getattr(p, name) for p in parts]) for name in (
        "words", "first", "last", "second", "penult", "whole", "restart", "confidence", "letters",
    )), score=float(np.mean([p.score for p in parts])))  # fmt: skip
    whole = _drop_strays(whole, corpus)
    starts, ends = snapped(wave, whole, corpus)
    words = []
    previous = None
    for i, w in enumerate(whole.words):
        if w == FILLER:
            # A basmala that opens a surah belongs to the surah of the word after it.
            later = [int(x) for x in whole.words[i + 1 : i + 2] if x != FILLER]
            surah = corpus.words[later[0]].surah if later else 0
            words.append(TimedWord(surah, 0, 0, float(starts[i]), float(ends[i]), False, float(whole.confidence[i]), ()))
            continue
        cw = corpus.words[int(w)]
        went_back = bool(whole.restart[i]) or (previous is not None and int(w) <= previous)
        words.append(TimedWord(
            cw.surah, cw.ayah, cw.index, float(starts[i]), float(ends[i]), went_back, float(whole.confidence[i]),
            letter_times(cw.letters, whole.letters[i], float(starts[i]), float(ends[i])),
        ))  # fmt: skip
        previous = int(w)
    return Transcript(words, pieces)
