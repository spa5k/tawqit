"""Word joins inside running speech, moved to where a second model marks them.

The letter model says which word is being read and, by its letter marks, roughly when one
word gives way to the next. A second model (experiment 12: Cohere Transcribe 2 trained
further on recitation) says, for every 10 ms of a recording, how strongly a word starts
there, with no idea which word. Near where the letter model put a join, such a mark can be
the better time for it.

What the marks are worth is known for two kinds of join only, those where the signal shows
the moment (`shown`): a word that begins with a hiss straight after a sound that is none,
and one that begins with a ta, a kaf, a qaf or a fa straight after a vowel, where the level
falls as the mouth closes. The model was trained on those moments and finds them on reciters
it never heard: within 20 ms for 95% of the first kind, against 64% for the letter model and
83% for the phone-level aligner, and for 95 to 100% of the second, against 71 to 85% and 72
to 94%. At every other join it was trained on the letter model's own times and gives them
back, 10 ms away at the median, and nothing says which of the two is nearer. So only joins
of those two kinds are moved.

Where a reciter pauses, both edges are read off the silence (timing.py), which is more
exact than either model, and no mark is looked at.
"""

import numpy as np

from .letters import _key, letters

MARK_S = 0.01  # the marks come one for each 10 ms of sound
REACH_S = 0.15  # how far from where a join was put a mark is looked for
SHORTEST_S = 0.03  # no join is moved to leave a word shorter than this
TOUCHING_S = 0.005  # two words with less than this between them are joined
FAR = 0.05  # what each 10 ms between a mark and the join takes off the mark's strength
STAY = 0.0  # leaving a join where it is counts as a mark at even odds
HISSES = "سشص"
NOISY = "سشصزثفذظ"  # after one of these a hiss has no clear beginning
CLOSING = "تكقف"  # the mouth closes for these, and after a vowel the level shows it
SUN = "تثدذرزسشصضطظلن"
VOWELS = set("َُِ")


def joined(
    starts: np.ndarray, ends: np.ndarray, marks: np.ndarray, movable: np.ndarray, *, reach_s: float = REACH_S
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Word starts and ends with each movable join moved to a mark near it, and which words now start on a mark.

    `marks[f]` is how strongly a word starts at `f * MARK_S` seconds, as a logit.
    `movable[i]` says the join before word `i` may move.

    A mark counts for its strength, less FAR for each step from the join: the strongest is
    taken, and of two alike the nearer. (Their probabilities would not do: a mark is strong over
    several steps, all of them near certain, and the nearest of those is not its peak.)
    Movable joins that follow one another are settled together: each takes a mark of its own,
    in order, no two nearer than SHORTEST_S. A join with no mark near it at better than even
    odds stays where it is. The word before a join ends where the join goes, or where it ended
    already if that was earlier.
    """
    starts, ends = np.array(starts, dtype=np.float64), np.array(ends, dtype=np.float64)
    n, frames = starts.shape[0], marks.shape[0]
    on_mark = np.zeros(n, dtype=bool)
    worth = marks.astype(np.float64)
    least = int(round(SHORTEST_S / MARK_S))
    steps = np.arange(-int(round(reach_s / MARK_S)), int(round(reach_s / MARK_S)) + 1)
    i = 1
    while i < n:
        if not movable[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and movable[j + 1]:
            j += 1
        at = np.rint(starts[i : j + 1] / MARK_S).astype(int)  # joins i..j, the words i-1..j between them
        earliest = int(round(starts[i - 1] / MARK_S)) + least
        latest = min(int(round(ends[j] / MARK_S)) - least, frames - 1)
        total, back, before = None, [], None
        for k, a in enumerate(at):
            f = a + steps
            room = (f >= earliest + k * least) & (f <= latest - (at.shape[0] - 1 - k) * least)
            w = i + k
            if w + 1 < n and starts[w + 1] - ends[w] > TOUCHING_S:  # the word ends before the next begins: it keeps some length
                room &= f <= int(round(ends[w] / MARK_S)) - least
            value = worth[np.clip(f, 0, frames - 1)] - FAR * np.abs(steps)
            value[steps == 0] = max(value[steps == 0][0], STAY)
            value = np.where(room, value, -np.inf)
            if total is None:
                total = value
                back.append(None)
            else:
                best = np.maximum.accumulate(total)
                source = np.maximum.accumulate(np.where(total >= best, np.arange(total.shape[0]), 0))
                last = np.searchsorted(before, f - least, side="right") - 1  # the latest place the join before may have
                total = value + np.where(last >= 0, best[np.maximum(last, 0)], -np.inf)
                back.append(source[np.maximum(last, 0)])
            before = f
        if np.isfinite(total.max()):
            c = int(total.argmax())
            for k in range(at.shape[0] - 1, -1, -1):
                f, w = at[k] + steps[c], i + k
                on_mark[w] = worth[f] >= STAY
                if steps[c]:
                    touching = starts[w] - ends[w - 1] <= TOUCHING_S
                    starts[w] = f * MARK_S
                    ends[w - 1] = starts[w] if touching else min(ends[w - 1], starts[w])
                if back[k] is not None:
                    c = int(back[k][c])
        i = j + 1
    return starts, ends, on_mark


def shown(before: dict, word: dict) -> bool:
    """Whether the signal itself shows where `word` begins when it is read straight after `before`:
    with a hiss, after a sound that is none; or with a closing of the mouth, after a vowel. (After
    "al-" the first sound heard is the lam, or the letter that swallows it.) Both are rows of a result."""
    if not before["word"] or not word["word"]:
        return False
    keys = [_key(u) for u in letters(word["text"])]
    first = (keys[2] if keys[2] in SUN else "ل") if keys[:2] == ["ا", "ل"] and len(keys) > 2 else keys[0]
    last = letters(before["text"])[-1]
    if first in HISSES:
        return _key(last) not in NOISY
    return first in CLOSING and (bool(VOWELS & set(last)) or _key(last) in "اوي")


def mark(words: list[dict], marks: np.ndarray) -> dict:
    """Move the joins the signal shows to the marks, in place; how many there were, and how many moved.

    `words` are rows as `tawqit` writes them, with the finer timing or without. Two words are
    joined if the engine heard nothing between them (`coarse`, where the finer timing has kept
    the engine's own times). A word whose start is now a mark gets `marked: true`. Letter times
    keep inside their word.
    """
    n = len(words)
    movable = np.zeros(n, dtype=bool)
    for i in range(1, n):
        a, b = words[i - 1], words[i]
        gap = b["coarse"][0] - a["coarse"][1] if "coarse" in a and "coarse" in b else b["start"] - a["end"]
        movable[i] = gap <= TOUCHING_S and shown(a, b)
    if not movable.any():
        return {"joins the signal shows": 0, "moved to a mark": 0}
    old = np.array([w["start"] for w in words])
    starts, ends, on_mark = joined(old, np.array([w["end"] for w in words]), np.asarray(marks), movable)
    for w, start, end, sure in zip(words, starts, ends, on_mark):
        w["start"], w["end"] = round(float(start), 3), round(float(end), 3)
        if sure:
            w["marked"] = True
        else:
            w.pop("marked", None)
        if w.get("letters"):
            times = [min(max(t, w["start"]), w["end"]) for t in w["letters"]]
            w["letters"] = [w["start"], *times[1:]]
    return {"joins the signal shows": int(movable.sum()), "moved to a mark": int((np.abs(starts - old) > 1e-6).sum())}
