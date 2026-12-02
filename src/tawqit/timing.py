"""Turn aligned letter frames into word start and end times.

The acoustic model marks each letter with a short spike somewhere inside the sound and says
nothing about where the sound begins or ends, so the edges of a word are worked out here.
"""

from collections.abc import Callable

import numpy as np

from .acoustic import FRAME_S
from .align import Aligned
from .audio import SAMPLE_RATE
from .signal import sounding
from .text import FILLER, Corpus

SUN_LETTERS = "تثدذرزسشصضطظلن"


def first_sound(letters: str) -> str:
    """The first consonant heard when the word follows another without a pause.

    After "al-" that is the lam, unless the next letter is a sun letter, which swallows it.
    """
    if letters.startswith("ال") and len(letters) > 2:
        return letters[2] if letters[2] in SUN_LETTERS else "ل"
    return letters[:1]


# How long after a word's first sound begins the model marks its first letter, in seconds,
# by that sound. Measured against a phone-level aligner (experiment 3) on four reciters and
# checked on four others; the last six rest on under 60 words each. Hissing and voiceless
# sounds are marked late; nasals, r and q are marked as they begin.
LEAD_S = {
    "ء": -0.006, "ا": -0.003, "ب": 0.040, "ت": 0.051, "ج": 0.011, "ح": 0.037, "خ": 0.056, "د": 0.016,
    "ذ": 0.022, "ر": -0.010, "س": 0.062, "ش": 0.070, "ص": 0.036, "ع": 0.010, "ف": 0.050, "ق": -0.016,
    "ك": 0.056, "ل": 0.009, "م": -0.006, "ن": -0.010, "ه": 0.013, "و": 0.004, "ي": 0.040,
    "ث": 0.041, "ز": 0.029, "ض": 0.0, "ط": 0.029, "ظ": 0.020, "غ": 0.009,
}  # fmt: skip


def leads(corpus: Corpus, words: np.ndarray) -> np.ndarray:
    """Seconds by which each word's first-letter mark trails the start of its first sound."""
    return np.array([0.0 if w == FILLER else LEAD_S.get(first_sound(corpus.words[int(w)].letters), 0.0) for w in words])


Method = Callable[[np.ndarray, Aligned, Corpus], tuple[np.ndarray, np.ndarray]]


def spikes(wave: np.ndarray, aligned: Aligned, corpus: Corpus | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The naive reading: a word runs from its first letter's frame to the end of its last."""
    return aligned.first * FRAME_S, (aligned.last + 1) * FRAME_S


def snapped(
    wave: np.ndarray, aligned: Aligned, corpus: Corpus | None = None,
    *, min_gap_s: float = 0.15, slack_s: float = 0.06, min_run_s: float = 0.06, **detector,
) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """Word edges moved to the edges of the silences around them.

    Between two words spoken without a break, the first ends where the second starts: at
    the second's first letter, moved earlier by the usual delay of that letter's mark when
    `corpus` is given. Where there is silence between them, the first word ends as the
    silence begins and the second starts as it ends, and anything between two silences
    there (a breath) belongs to neither word.

    The model sometimes marks a word's last letter late, at the far end of the pause that
    follows it, or the next word's first letter early. So a silence counts as lying between
    two words if it comes after the first word's next-to-last letter and before the second
    word's second letter.
    """
    n = aligned.first.shape[0]
    starts = aligned.first * FRAME_S
    if corpus is not None and n > 1:
        # Never earlier than the frame in which the word before was still being marked.
        starts[1:] = np.maximum(starts[1:] - leads(corpus, aligned.words[1:]), aligned.last[:-1] * FRAME_S)
    ends = np.concatenate([starts[1:], [(aligned.last[-1] + 1) * FRAME_S]])
    runs = sounding(wave, min_gap_s=min_gap_s, min_run_s=min_run_s, **detector)
    if not runs:
        return starts, ends
    total = wave.shape[0] / SAMPLE_RATE
    quiet_from = np.array([0.0] + [b for _, b in runs])
    quiet_to = np.array([a for a, _ in runs] + [total])
    after = aligned.penult * FRAME_S - slack_s  # a silence ending the word starts no earlier
    before = (aligned.second + 1) * FRAME_S + slack_s  # a silence opening the word ends no later
    single = aligned.second == aligned.first
    before = np.where(single, (aligned.first + 1) * FRAME_S + slack_s, before)
    # Each silence goes to one boundary only: of those it could lie in, the one whose letter
    # marks it sits most squarely between.
    last_s, next_s = (aligned.last[:-1] + 1) * FRAME_S, aligned.first[1:] * FRAME_S
    taken = np.zeros(max(n - 1, 0), dtype=bool)
    for q0, q1 in zip(quiet_from, quiet_to):
        fits = np.flatnonzero((after[:-1] <= q0) & (before[1:] >= q1))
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
    return starts, np.maximum(ends, starts + 0.01)


def plain(wave: np.ndarray, aligned: Aligned, corpus: Corpus | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Snapped to silences, but without the per-sound delay: kept for comparison."""
    return snapped(wave, aligned, None)


METHODS: dict[str, Method] = {"spikes": spikes, "snapped, no delay table": plain, "snapped": snapped}
