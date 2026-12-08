"""A whole recording, of any length and with no hints, to timed words.

The recording is cut at silences into pieces of up to half a minute. Each piece is located
in the Quran on its own; neighbouring pieces then settle which of several identical
passages was meant; and each piece is aligned to the text around its place, free to start
and stop at any word there, so repeats, skips and stretches that are not Quran come out as
what they are.

The model can mark a word's last letter well after the word has ended, so a cut in a silence
may still separate a word from one of its letters. Each piece is therefore aligned together
with a few seconds of its neighbours, and two neighbours hand over at a word they agree on.
"""

from dataclasses import dataclass, replace

import edlib
import numpy as np

from .acoustic import BLANK, FRAME_S, SILENT, Acoustic
from .align import Aligned, align, token_count
from .audio import SAMPLE_RATE
from .locate import Located, Location, Locator
from .signal import sounding
from .text import FILLER, Corpus
from .timing import late, pauses, snapped

PIECE_S = 30.0
MIN_PIECE_S = 8.0
MIN_SCORE = 0.55  # below this share of matching letters a piece is not placed by its letters
SURE_SCORE = 0.7  # matching this well in one place only is a sound match
STRONG_SCORE = 0.8  # and this well is convincing without any neighbour agreeing
FAIR_SCORE = 0.5  # a match this weak counts only if it is clearly better than any other place
CLEAR_MARGIN = 0.1  # "clearly better": this far above the best match anywhere else
ALONE_LETTERS = 25  # a piece shorter than this cannot start a passage by itself
# unless it is the whole recording, when there is no neighbour to wait for. Then fewer letters
# will do if nearly all of them match, and fewer still when the caller has said which surah
# or ayahs to look in: (letters, score) with no such hint, and with one.
ONLY = (10, 0.9)
ONLY_HINTED = (8, 0.8)
# Each formula in the model's letters, how many letters may differ, and the words of the Quran
# it must not be taken for. Ayah 16:98 ends "fasta'idh billahi mina sh-shaytani r-rajim": all
# of the isti'adha but its first word, and two letters from that.
FORMULAS = [("اعوذباللهمنالشيطنالرجيم", 3, "فاستعذباللهمنالشيطنالرجيم"), ("صدقاللهالعظيم", 2, None)]
AHEAD_LETTERS = 1500  # how far past the last piece the next one is looked for first
BEHIND_LETTERS = 300  # and how far before its end, for a reciter who went back
MARGIN_LETTERS = 100  # text offered to the alignment on each side of where a piece was located
OVERLAP_S = 4.0  # each piece is aligned together with this much of its neighbours
OTHER_COST = 3.0
TIED_SCORE = 0.8  # a piece matching several places this well is reported as one of them
# A word at either end of the recording is dropped if it was heard more faintly than this
# and takes up no more than this many frames beyond one for each of its letters.
END_CONFIDENCE = 0.2
END_SPARE_FRAMES = 2
AGREE_FRAMES = 3  # two alignments agree on a word if they put its middle this close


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
    could_be: list[Location]  # with no words found: the places its letters fit equally well


@dataclass(frozen=True, slots=True)
class Transcript:
    words: list[TimedWord]
    pieces: list[Piece]
    formulas: list[tuple[float, float]]  # where an isti'adha or closing formula was said


def _cuts(wave: np.ndarray, letter_frames: np.ndarray) -> list[tuple[float, float]]:
    """Cut the recording at silences into pieces no longer than about PIECE_S.

    The last piece is left longer than that if what a cut would leave after it is too few
    letters to be placed alone. One breath of al-Fatiha ended on a "daalleen" held for
    eight seconds; cut off with the silence after it, those few letters were a piece that
    nothing could place, and the word was lost.
    """
    total = wave.shape[0] / SAMPLE_RATE
    runs = sounding(wave, min_gap_s=0.2, min_run_s=0.06)
    quiet = [(a[1] + b[0]) / 2 for a, b in zip(runs, runs[1:])]  # the middle of each silence
    letter_s = letter_frames * FRAME_S
    cuts = [0.0]
    while total - cuts[-1] > PIECE_S + MIN_PIECE_S:
        lo, hi = cuts[-1] + MIN_PIECE_S, cuts[-1] + PIECE_S
        inside = [q for q in quiet if lo <= q <= hi]
        near = letter_s[(letter_s >= lo) & (letter_s <= hi)]
        if inside:
            cut = inside[-1]
        elif near.size >= 2:
            # No silence found (noise, or one long breath): cut in the widest gap between letters.
            k = int(np.diff(near).argmax())
            cut = float((near[k] + near[k + 1]) / 2)
        else:
            cut = hi
        if 0 < (letter_s >= cut).sum() < ALONE_LETTERS:
            break
        cuts.append(cut)
    cuts.append(total)
    return list(zip(cuts, cuts[1:]))


def _formulas(letters: str, frames: np.ndarray) -> list[tuple[int, int]]:
    """Frame ranges holding a formula said around recitation that is not part of the Quran:
    the isti'adha before it and "sadaqa Allahu al-azim" after it. Left in, each would be
    explained with look-alike words from a nearby ayah."""
    found = []
    for formula, allowed, alike in FORMULAS:
        text, offset = letters, 0
        while len(text) >= len(formula) - allowed:
            hit = edlib.align(formula, text, mode="HW", task="locations", k=allowed)
            if hit["editDistance"] < 0:
                break
            a, b = hit["locations"][0]
            # Read with the letters before it, it may be the Quran's own words, and nearer to them.
            ending = letters[max(offset + a - len(alike), 0) : offset + b + 1] if alike else ""
            if not alike or edlib.align(alike, ending, mode="HW", task="distance")["editDistance"] >= hit["editDistance"]:
                found.append((int(frames[offset + a]), int(frames[offset + b])))
            text, offset = text[b + 1 :], offset + b + 1
    return found


def _settle(
    letters: list[str], located: list[Located | None], locator: Locator, within: tuple[int, int] | None = None
) -> list[Location | None]:
    """Choose one location per piece.

    Recitation mostly carries on from where it was, so each piece is looked for first just
    after the piece before it. A piece starts a new passage only if it matches one place in
    the whole Quran and does so convincingly: very well, or clearly better than anywhere
    else, or in step with a neighbour that does the same. A weak lone match is usually a
    stretch of something that is not Quran which happens to resemble a verse.

    `within` is the span of the text the caller said the recording is from, if any.
    """
    n = len(located)
    places: list[Location | None] = [None] * n
    only_letters, only_score = ONLY_HINTED if within is not None else ONLY

    def fair(i: int) -> Location | None:
        loc = located[i]
        if loc is None or len(loc.locations) != 1 or loc.score < FAIR_SCORE:
            return None
        clear = loc.runner_up is None or loc.score - loc.runner_up >= CLEAR_MARGIN
        return loc.locations[0] if loc.score >= SURE_SCORE or clear else None

    def alone(i: int) -> Location | None:
        """Convincing with no help from its neighbours. A handful of letters can match
        anything, so it must be long enough."""
        loc = located[i]
        if fair(i) is None:
            return None
        clear = loc.runner_up is None or loc.score - loc.runner_up >= CLEAR_MARGIN
        if len(letters[i]) < ALONE_LETTERS:
            whole_recording = n == 1 and len(letters[i]) >= only_letters and loc.score >= only_score and clear
            return loc.locations[0] if whole_recording else None
        return loc.locations[0] if loc.score >= STRONG_SCORE or (loc.score >= SURE_SCORE and clear) or (
            clear and loc.score - (loc.runner_up or 0.0) >= 2 * CLEAR_MARGIN
        ) else None  # fmt: skip

    def follows(a: Location, b: Location) -> bool:
        return a.letter_end - BEHIND_LETTERS <= b.letter_start <= a.letter_end + AHEAD_LETTERS

    def near(i: int, lo: int, hi: int) -> Location | None:
        if within is not None:
            lo, hi = max(lo, within[0]), min(hi, within[1] + 1)
        local = locator.locate(letters[i], (lo, hi))
        if local is None or local.score < MIN_SCORE:
            return None
        if located[i] is not None and len(located[i].locations) == 1 and located[i].score > local.score + 0.1:
            return None  # it fits somewhere else much better
        return local.locations[0]

    def opens(i: int) -> Location | None:
        """The place this piece gives if it starts a new passage, or None."""
        if alone(i):
            return alone(i)
        here = fair(i)
        if here is None:
            return None
        after = fair(i + 1) if i + 1 < n else None
        before = fair(i - 1) if i > 0 else None
        if (after and follows(here, after)) or (before and follows(before, here)):
            return here
        return None

    anchor: Location | None = None
    for i in range(n):
        found = near(i, anchor.letter_end - BEHIND_LETTERS, anchor.letter_end + AHEAD_LETTERS) if anchor else None
        found = found or opens(i)
        if found is not None:
            places[i] = anchor = found
    # Pieces before the first placed one of each passage: look just ahead of it.
    anchor = None
    for i in range(n - 1, -1, -1):
        if places[i] is not None:
            anchor = places[i]
        elif anchor is not None:
            found = near(i, anchor.letter_start - AHEAD_LETTERS, anchor.letter_start + BEHIND_LETTERS)
            if found is not None:
                places[i] = anchor = found
            else:
                anchor = None  # the run back from this passage has ended
    return places


def _middles(al: Aligned) -> np.ndarray:
    """A frame inside each word. Its first letter can be marked too early and its last too
    late, so neither edge is a safe guide to where the word is."""
    return (al.second + al.penult) // 2


def _handover(first: Aligned, second: Aligned, cut: int, reach: int) -> tuple[int, int, bool]:
    """Where a piece hands over to the next: how many words the first keeps, the index of
    the first word the second keeps, and whether the two agreed on where.

    Both were aligned across the cut between them. Where they agree on a word, the same
    word at the same moment, the first keeps everything up to it and the second everything
    after, so however differently the two read the rest, no word is lost between them or
    given twice. If they agree nowhere near the cut, each keeps the words whose middle is
    on its side of it.
    """
    mid1, mid2 = _middles(first), _middles(second)
    best = None
    for i in np.flatnonzero(np.abs(mid1 - cut) <= reach):
        same = np.flatnonzero((second.words == first.words[i]) & (np.abs(mid2 - mid1[i]) <= AGREE_FRAMES))
        if same.size and (best is None or abs(mid1[i] - cut) < abs(mid1[best[0]] - cut)):
            best = (int(i), int(same[np.abs(mid2[same] - mid1[i]).argmin()]))
    if best is not None:
        return best[0] + 1, best[1] + 1, True
    stop, start = int((mid1 < cut).sum()), int((mid2 < cut).sum())
    if 0 < stop and start < second.words.shape[0]:
        # Both can still claim the word at their shared edge.
        if second.words[start] == first.words[stop - 1] and mid2[start] - mid1[stop - 1] < 25:
            start += 1
    return stop, start, False


def _goes_back_past_its_start(al: Aligned) -> bool:
    """Whether the words go back to before the first word that was read."""
    read = al.words[al.words != FILLER]
    return read.size > 1 and bool((np.minimum.accumulate(read)[:-1] > read[1:]).any())


def letter_times(
    letters: str, frames: np.ndarray, start: float, end: float, lead_s: dict[str, float], behind: int = 0
) -> tuple[float, ...]:
    """When each letter of a word begins, from the frames at which the model marked them.

    The model marks a letter a little after its sound begins, by an amount that depends on
    the sound; that usual delay (`lead_s`, the model's own) is taken off. The first letter
    begins with the word and no letter begins before the one ahead of it or after the word
    ends.

    The last `behind` letters were marked late (timing.late), so nothing says when they
    were said: they share out evenly what is left of the word after the letter before them.
    """
    if len(frames) != len(letters):
        return ()
    in_time = len(letters) - behind
    times = [start]
    for letter, frame in zip(letters[1:in_time], frames[1:in_time]):
        times.append(min(max(frame * FRAME_S - lead_s.get(letter, 0.0), times[-1]), end))
    times.extend(times[-1] + (end - times[-1]) * k / (behind + 1) for k in range(1, behind + 1))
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
    return al if joined.all() else al.take(joined)


def _drop_faint_ends(al: Aligned) -> Aligned:
    """Drop a first or last word that was barely heard and has no room to have been said.

    The alignment may start and stop at any word, so a word at either end of the recording
    is held up by nothing but its own letters. A stray sound there, such as a last syllable
    marked twice, is cheaply explained as one more word squeezed in at a frame a letter.
    A word really said at an end can be heard as faintly, when it is drawn out and sung, but
    it then takes many frames; and a quick word is heard far better than this.
    """
    def invented(i: int) -> bool:
        squeezed = al.last[i] - al.first[i] + 1 <= len(al.letters[i]) + END_SPARE_FRAMES
        return bool(al.confidence[i] < END_CONFIDENCE and squeezed)

    keep = np.ones(al.words.shape[0], dtype=bool)
    lo, hi = 0, keep.shape[0] - 1
    while lo <= hi and invented(lo):
        keep[lo] = False
        lo += 1
    while hi > lo and invented(hi):
        keep[hi] = False
        hi -= 1
    return al if keep.all() else al.take(keep)


def transcribe(
    wave: np.ndarray, acoustic: Acoustic, corpus: Corpus, locator: Locator,
    *, within: tuple[int, int] | None = None,
) -> Transcript:  # fmt: skip
    """Timed words for a whole recording. `within` is an inclusive span of `corpus.letters`
    (see `Corpus.span`) for a caller who knows which surah or ayahs are recited: nothing is
    then looked for outside it, which settles phrases that occur in several surahs and lets
    a short clip be placed on less evidence."""
    log_probs = acoustic.log_probs_windowed(wave)
    greedy = acoustic.greedy(log_probs)
    spoken = _formulas(greedy.letters, greedy.frames)
    if spoken:
        # Hide them from everything that follows, as if the reciter had been silent there.
        log_probs = log_probs.copy()
        for a, b in spoken:
            log_probs[max(a - 2, 0) : b + 3] = SILENT
            log_probs[max(a - 2, 0) : b + 3, BLANK] = 0.0
        greedy = acoustic.greedy(log_probs)
    spans = _cuts(wave, greedy.frames)
    letters = []
    for start, end in spans:
        inside = (greedy.frames >= start / FRAME_S) & (greedy.frames < end / FRAME_S)
        letters.append("".join(c for c, keep in zip(greedy.letters, inside) if keep))
    search = (within[0], within[1] + 1) if within is not None else None
    located = [locator.locate(text, search) for text in letters]
    places = _settle(letters, located, locator, within)
    for k, place in enumerate(places):
        # A piece that is one formula and nothing else, said too unclearly to be caught above
        # or only in part: most of the isti'adha also closes an ayah (16:98), and the piece
        # would be placed there. If its letters sit inside a formula at least as well as they
        # sit anywhere in the Quran, it is the formula.
        if place is None or located[k] is None or not letters[k]:
            continue
        inside = max(
            1 - edlib.align(letters[k], formula, mode="HW", task="distance")["editDistance"] / len(letters[k])
            for formula, _, _ in FORMULAS
        )
        if inside >= located[k].score:
            mine = greedy.frames[(greedy.frames >= spans[k][0] / FRAME_S) & (greedy.frames < spans[k][1] / FRAME_S)]
            spoken.append((int(mine[0]), int(mine[-1])))
            places[k] = None

    aligned: list[tuple[int, Aligned, int, int]] = []  # piece, its words in recording frames, its own frames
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
        if within is not None:
            a, b = max(a, within[0]), min(b, within[1])
            if a > b:
                continue
        # Widen to whole words, so the alignment never starts or stops inside one.
        while a > 0 and corpus.letter_word[a - 1] == corpus.letter_word[a]:
            a -= 1
        while b + 1 < len(corpus.letters) and corpus.letter_word[b + 1] == corpus.letter_word[b]:
            b += 1
        if place is None and token_count(corpus, a, b) > f1 - f0:
            # Its neighbours leave more text open than this much sound could hold. Offered
            # that much, speech that is not Quran finds look-alike words somewhere in it:
            # the end of a basmala was read as two words of the ayah that followed.
            if before is not None and after is not None:
                continue
            # With a passage on one side only, whatever Quran the piece holds is next to that
            # passage: it is offered as much of the text there as its sound could hold. (The
            # opening of a surah, with a translator speaking before and after it, is such a
            # piece; nothing placed it, and its ayah was lost.)
            room = (f1 - f0) // 3  # letters to either side of where that passage meets it
            edge = after.letter_start if after is not None else before.letter_end
            a, b = max(a, edge - room), min(b, edge + room)
            while a > 0 and corpus.letter_word[a - 1] == corpus.letter_word[a]:
                a -= 1
            while b + 1 < len(corpus.letters) and corpus.letter_word[b + 1] == corpus.letter_word[b]:
                b += 1
            if token_count(corpus, a, b) > f1 - f0:
                continue
        part = align(log_probs[f0:f1], corpus, a, b, free_ends=True, other_cost=OTHER_COST)
        if part is None:
            continue
        if (k == 0 or found_words[k - 1] == 0) and _goes_back_past_its_start(part):
            # Nothing was recited before this piece, so there was nothing there to go back
            # to. Two ayahs that open alike do this: the opening is read as the later one,
            # then a jump back joins the earlier one, which is the one being recited. So does
            # an unclear isti'adha: its sounds are read as some short word further on, said
            # twice, before a jump back to where the recitation starts.
            straight = align(
                log_probs[f0:f1], corpus, a, b, free_ends=True, other_cost=OTHER_COST, from_the_start=True
            )
            if straight is not None:
                part = straight
        part = part.shifted(f0)
        middle = _middles(part)
        found_words[k] = int(((middle >= own0) & (middle < own1)).sum())
        aligned.append((k, part, own0, own1))

    # Each piece was aligned with a few seconds of its neighbours; settle who keeps which words.
    keep = []
    for k, part, own0, own1 in aligned:
        middle = _middles(part)
        keep.append([int((middle < own0).sum()), int((middle < own1).sum()), False])
    for i in range(len(aligned) - 1):
        (k, first, _, cut), (after, second, _, _) = aligned[i], aligned[i + 1]
        if after == k + 1:
            keep[i][1], keep[i + 1][0], keep[i + 1][2] = _handover(first, second, cut, overlap)
    parts: list[Aligned] = []
    for (k, part, _, _), (lo, hi, agreed) in zip(aligned, keep):
        found_words[k] = max(hi - lo, 0)
        if hi <= lo:
            continue
        kept = part.take(slice(lo, hi))
        if not agreed:
            restart = kept.restart.copy()
            restart[0] = False  # a jump made inside the neighbour's stretch is not this piece's
            kept = replace(kept, restart=restart)
        parts.append(kept)
    said = [(a * FRAME_S, (b + 1) * FRAME_S) for a, b in spoken]
    pieces = [
        Piece(s, e, loc, place, n, loc.locations if not n and loc and len(loc.locations) > 1 and loc.score >= TIED_SCORE else [])
        for (s, e), loc, place, n in zip(spans, located, places, found_words)
    ]  # fmt: skip
    if not parts:
        return Transcript([], pieces, said)
    whole = _drop_faint_ends(_drop_strays(Aligned.joined(parts), corpus))
    if whole.words.shape[0] == 0:
        return Transcript([], pieces, said)
    quiet = pauses(wave)
    behind = late(whole, quiet)[0] if quiet is not None else np.zeros(whole.words.shape[0], dtype=np.int64)
    starts, ends = snapped(wave, whole, corpus, lead_s=acoustic.lead_s, quiet=quiet)
    # A letter marked late was heard, only not when it was said: the model's two readings of
    # that moment disagree on where to write it, which says nothing against the word.
    confidence = whole.confidence.copy()
    for i in np.flatnonzero(behind):
        confidence[i] = np.exp(whole.sure[i][: -behind[i]].mean())
    words = []
    previous = None
    for i, w in enumerate(whole.words):
        if w == FILLER:
            # A basmala that opens a surah belongs to the surah of the word after it.
            later = [int(x) for x in whole.words[i + 1 : i + 2] if x != FILLER]
            surah = corpus.words[later[0]].surah if later else 0
            words.append(TimedWord(surah, 0, 0, float(starts[i]), float(ends[i]), False, float(confidence[i]), ()))
            continue
        cw = corpus.words[int(w)]
        went_back = bool(whole.restart[i]) or (previous is not None and int(w) <= previous)
        words.append(TimedWord(
            cw.surah, cw.ayah, cw.index, float(starts[i]), float(ends[i]), went_back, float(confidence[i]),
            letter_times(cw.letters, whole.letters[i], float(starts[i]), float(ends[i]), acoustic.lead_s, int(behind[i])),
        ))  # fmt: skip
        previous = int(w)
    return Transcript(words, pieces, said)
