"""Turn aligned letter frames into word start and end times.

The acoustic model marks each letter with a short spike somewhere inside the sound and says
nothing about where the sound begins or ends, so the edges of a word are worked out here.
"""

import numpy as np

from .acoustic import FRAME_S
from .align import Aligned
from .letters import SHADDA, _key, letters
from .signal import still
from .text import FILLER, Corpus, Word

SUN_LETTERS = "تثدذرزسشصضطظلن"
# A stop begins when the mouth closes for it, and is heard when it is let go. The delays of the
# letter marks were measured against a phone-level aligner, which starts a ta or a kaf at the
# closing but a qaf where it is let go. The closing is sooner by this much: 78 ms at the
# median over 785 qaf-initial words read on after a vowel in experiment 10's passages, where
# the fall of the level shows it (experiment 12), and within 20 ms of that for two in three.
CLOSES_SOONER_S = {"ق": 0.08}


def first_sound(letters: str) -> str:
    """The first consonant heard when the word follows another without a pause.

    After "al-" that is the lam, unless the next letter is a sun letter, which swallows it.
    """
    if letters.startswith("ال") and len(letters) > 2:
        return letters[2] if letters[2] in SUN_LETTERS else "ل"
    return letters[:1]


def leads(corpus: Corpus, words: np.ndarray, lead_s: dict[str, float]) -> np.ndarray:
    """Seconds by which each word's first-letter mark trails the start of its first sound;
    `lead_s` is the acoustic model's delay for each sound (acoustic.LEAD_S)."""
    sounds = ["" if w == FILLER else first_sound(corpus.words[int(w)].letters) for w in words]
    return np.array([lead_s.get(s, 0.0) + CLOSES_SOONER_S.get(s, 0.0) if s else 0.0 for s in sounds])


def spikes(wave: np.ndarray, aligned: Aligned, corpus: Corpus | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The naive reading: a word runs from its first letter's frame to the end of its last."""
    return aligned.first * FRAME_S, (aligned.last + 1) * FRAME_S


def pauses(
    wave: np.ndarray, *, min_gap_s: float = 0.15, min_run_s: float = 0.06, **detector
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """When each silence begins and when it ends, counting the stretch before the first sound
    and the one after the last, and which of them are faint. None if nothing sounds at all.

    A faint one is a stretch where nothing was found silent but the level lies at the
    background's (signal.rests): a pause on a recording with room sound or echo in its
    pauses, or a sound held softly.
    """
    quiet = still(wave, min_gap_s=min_gap_s, min_run_s=min_run_s, **detector)
    if not quiet:
        return None
    return np.array([q[0] for q in quiet]), np.array([q[1] for q in quiet]), np.array([q[2] for q in quiet])


_STOPS = set("ۖۗۚۛۜۘۙ")  # written where a reader may stop
_OPEN_TANWEEN = set("ࣰࣱࣲۭۢ")  # a tanween written as one that is not said plainly, and the small meem of one turned to meem
_TANWEEN = set("ًٌٍ") | _OPEN_TANWEEN
_OWN_SOUND = set("َُِْۡ") | _TANWEEN  # a vowel, or the sign that a letter has none and is said plainly


def _held(letter: str, after: str | None) -> bool:
    """Whether `letter` is a nasal sound that is held, `after` being the letter that follows it.

    The script shows it. A doubled noon or meem is held. A noon or a meem that is hidden in the
    letter after it, or merged into it, is written bare, with neither a vowel nor the sign of
    having none; a tanween so treated is written with its two strokes apart. Only before a lam
    or a ra is a noon lost with no nasal sound.
    """
    nasal = _key(letter) in "نم"
    if nasal and SHADDA in letter:
        return True
    marks = set(letter)
    if marks & _OPEN_TANWEEN or (nasal and not marks & _OWN_SOUND and after is not None):
        return after is None or _key(after) not in "لر"
    return False


def hummed(before: Word, word: Word) -> bool:
    """Whether a nasal sound is held where `before` is read on into `word`, the next word of its ayah:
    in one of the two letters either side of the join.

    Such a sound is held for two counts, softly, and on a recording with room sound in its
    pauses it is no louder than they are. Not where the text marks a place to stop: there a
    reader mostly stops, and holds no nasal.
    """
    if (before.surah, before.ayah) != (word.surah, word.ayah) or word.index != before.index + 1 or _STOPS & set(before.text):
        return False
    last, first = letters(before.text), letters(word.text)
    if len(last) > 1 and _TANWEEN & set(last[-2]) and _key(last[-1]) in "اي":
        last = last[:-1]  # a letter written after a tanween and not said
    if not last or not first:
        return False
    near = [*last[-2:], *first[:3]]
    return any(_held(u, after) for u, after in zip(near[: len(last[-2:]) + 2], [*near[1:], None]))


def late(
    aligned: Aligned, quiet: tuple[np.ndarray, np.ndarray], *, slack_s: float = 0.06, room_s: float = 0.15
) -> tuple[np.ndarray, np.ndarray]:
    """How many of each word's last letters the model marked late, after the word was over,
    and when the silence they were marked in began (infinity for a word with none).

    A model can hold back the end of a word that a long pause follows. The "oon" that ends
    an ayah, drawn out, is often marked in the middle of the pause, or only as the next
    ayah begins, or as the recording ends; the larger model does it at one ayah end in four.
    Nothing is said while nothing sounds. So a word's last letter is late if it is marked
    inside a silence, or so soon before the next word (or the end) that there was no time
    after the silence to say it: less than `room_s`. Every letter of the word marked since
    that silence began is late with it. With time after it, a silence inside a word is a
    stop held closed, as in "shi'tum", and its letters are where they are marked.
    """
    quiet_from, quiet_to = quiet[:2]
    then = np.concatenate([aligned.first[1:] * FRAME_S, quiet_to[-1:]])  # when the next word is first marked
    count = np.zeros(aligned.first.shape[0], dtype=np.int64)
    since = np.full(aligned.first.shape[0], np.inf)
    for i, frames in enumerate(aligned.letters):
        marks = frames * FRAME_S
        k = int(np.searchsorted(quiet_from + slack_s, marks[-1], side="right")) - 1  # the last silence begun by then
        if k > 0 and (marks[-1] + FRAME_S <= quiet_to[k] or then[i] - quiet_to[k] < room_s):
            behind = int((marks >= quiet_from[k] + slack_s).sum())
            if behind < marks.size:  # a word marked whole after a silence is simply there
                count[i], since[i] = behind, quiet_from[k]
    return count, since


def snapped(
    wave: np.ndarray, aligned: Aligned, corpus: Corpus | None = None,
    *, lead_s: dict[str, float] | None = None, quiet: tuple[np.ndarray, np.ndarray] | None = None,
    min_gap_s: float = 0.15, slack_s: float = 0.06, min_run_s: float = 0.06, room_s: float = 0.15,
    closures: bool = True, **detector,
) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """Word edges moved to the edges of the silences around them.

    Between two words spoken without a break, the first ends where the second starts: at
    the second's first letter, moved earlier by the usual delay of that letter's mark when
    `corpus` and the model's delays `lead_s` are given. Where there is silence between
    them, the first word ends as the silence begins and the second starts as it ends, and
    anything between two silences there (a breath) belongs to neither word.

    The model sometimes marks a word's last letter late, at the far end of the pause that
    follows it, or the next word's first letter early. So a silence counts as lying between
    two words if it comes after the first word's next-to-last letter and before the second
    word's second letter, or, where its last letters were marked late (see `late`), if it
    is the silence they were marked in or a later one.

    Not every silence is a pause. A stop is held closed before it is let go, a doubled one
    for a quarter of a second and more ("rabbi", "hatta", the qaf that ends "bil-haqq"),
    and nothing sounds meanwhile. Such a silence has letters of one word marked on both
    sides of it: it begins after the second word's first letter was marked, or it ends
    before the first word's last letter was (one not marked late). It is inside that word
    and parts nothing. Of the silences of 0.15 s or more next to a word boundary in the
    test passages, one in nine is of this kind; a phone-level aligner agrees for 52 of 55.

    Where the sound only begins after the letters of the first word or two were marked, a
    word would be left no time at all: the time from there to the next word's second
    letter is then shared out by their letters.

    Nor is a faint silence (see `pauses`) a pause where the words meet in a held nasal
    sound (`hummed`): the level alone cannot tell that sound from a room's, and the text can.

    `quiet` is the silences, for a caller that has found them already (`pauses`), and
    `closures=False` takes every silence for a pause, as a way of measuring the difference.
    """
    n = aligned.first.shape[0]
    starts = aligned.first * FRAME_S
    if corpus is not None and lead_s and n > 1:
        # Never earlier than the frame in which the word before was still being marked.
        starts[1:] = np.maximum(starts[1:] - leads(corpus, aligned.words[1:], lead_s), aligned.last[:-1] * FRAME_S)
    ends = np.concatenate([starts[1:], [(aligned.last[-1] + 1) * FRAME_S]])
    quiet = quiet or pauses(wave, min_gap_s=min_gap_s, min_run_s=min_run_s, **detector)
    if quiet is None:
        return starts, ends
    quiet_from, quiet_to = quiet[:2]
    faint = quiet[2] if len(quiet) > 2 else np.zeros(quiet_from.shape[0], dtype=bool)
    hum = np.zeros(max(n - 1, 0), dtype=bool)
    if corpus is not None and faint.any():
        hum = np.array([a != FILLER and b != FILLER and hummed(corpus.words[int(a)], corpus.words[int(b)]) for a, b in zip(aligned.words[:-1], aligned.words[1:])], dtype=bool)  # fmt: skip
    # A silence ending the word starts no earlier than this: after its next-to-last letter,
    # or with the silence its last letters were marked in, if they were marked late.
    behind, since = late(aligned, quiet, slack_s=slack_s, room_s=room_s)
    after = np.minimum(aligned.penult * FRAME_S - slack_s, since)
    # When each word's last letter was marked, of those not marked late: a silence over by then is inside the word.
    said = np.array([marks[len(marks) - 1 - int(k)] for marks, k in zip(aligned.letters, behind)]) * FRAME_S
    begun = (aligned.first + 1) * FRAME_S  # and one that begins once a word's first letter is marked is inside that
    before = (aligned.second + 1) * FRAME_S + slack_s  # a silence opening the word ends no later
    single = aligned.second == aligned.first
    before = np.where(single, (aligned.first + 1) * FRAME_S + slack_s, before)
    # Each silence goes to one boundary only: of those it could lie in, the one whose letter
    # marks it sits most squarely between.
    last_s, next_s = (aligned.last[:-1] + 1) * FRAME_S, aligned.first[1:] * FRAME_S
    taken = np.zeros(max(n - 1, 0), dtype=bool)
    for q0, q1, soft in zip(quiet_from, quiet_to, faint):
        fits = (after[:-1] <= q0) & (before[1:] >= q1)
        if closures:
            fits &= (said[:-1] < q1) & (begun[1:] > q0)
        if soft:
            fits &= ~hum
        fits = np.flatnonzero(fits)
        if fits.size == 0:
            continue
        i = int(fits[np.abs((last_s[fits] + next_s[fits]) / 2 - (q0 + q1) / 2).argmin()])
        ends[i] = min(ends[i], q0) if taken[i] else q0
        starts[i + 1] = max(starts[i + 1], q1) if taken[i] else q1
        taken[i] = True
    opening = (quiet_to <= before[0]) & (quiet_to >= aligned.first[0] * FRAME_S - 0.5)
    if opening.any():
        starts[0] = quiet_to[opening].max()
    closing = (quiet_from >= after[-1]) & (quiet_from <= (aligned.last[-1] + 1) * FRAME_S + 8.0)
    if closing.any():
        ends[-1] = quiet_from[closing].min()
    for i in range(n - 1):
        if ends[i] <= starts[i]:  # a word given no time: its letters were marked before its sound began
            second = aligned.second[i + 1] * FRAME_S
            until = second if starts[i] < second < ends[i + 1] else ends[i + 1]
            if until > starts[i]:
                share = len(aligned.letters[i])
                ends[i] = starts[i + 1] = starts[i] + (until - starts[i]) * share / (share + 1)
    return starts, np.maximum(ends, starts + 0.01)
