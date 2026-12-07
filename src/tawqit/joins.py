"""Sounds that two words share.

Recited without a pause between them, two words often meet in one sound that belongs to both:
a noon or a tanween merged into the letter after it or hidden in it, a meem that meets a meem
or a ba, a letter swallowed by its neighbour, a long vowel drawn out because a hamza follows.
Timing by word and by letter has no place for such a sound. It has to be cut somewhere, and a
written noon can be left with no time at all. So each one is listed as a join: the two words,
the letters of each that take part, the rule, and when the shared sound began and ended.

Which words join is read off the tajweed rules marked on their letters, and only where the
reciter did not pause between the two. When the sound was heard comes from the phone-level
aligner (refine.py); without it the time is a rough one from the letter times, and the join
says so.

An ayah's last word read on into the next ayah joins it too. The text marks nothing there,
since it assumes a stop, so that join is worked out from the spelling (reading.spelt).
"""

from .letters import letters
from .reading import DRAWN, HIDDEN, MERGED, follows, marked, spelt

PAUSE_S = 0.05  # words further apart than this share nothing: the reciter stopped between them

# Three kinds of join (the names are reading.py's). MERGED: the first word's letter is not
# said by itself, it becomes part of the second word's first. HIDDEN: it is held as a nasal
# sound, shaped by the letter that follows. DRAWN: a long vowel ending the first word,
# lengthened because the second begins with a hamza.
NASAL = {"idghaam_ghunnah", "idghaam_shafawi"} | HIDDEN

_VOWELS = set("َُِ")  # fatha, damma, kasra
# Tanween in its plain and its "open" forms, and the small meem written for a tanween or a
# noon that turns to meem before ba.
_TANWEEN = set("ًࣰٌࣱٍࣲۭۢ")


def link(first: dict, second: dict) -> dict | None:
    """The sound two words share when the second is recited straight after the first, as
    {"rule", "from", "into"}: the rule, and the letters of each word that take part. None if
    the second is not the next word in the text, or they share nothing.

    A rule inside a word can reach its last letter (the kaf of "ladunka" is marked with the
    noon hidden before it), so the first word must also end the way a joining word does: on a
    letter with no vowel of its own, or on a tanween. And a letter is given one rule though
    two may hold on it: the zay of "kanzun" ends a noon hidden inside the word and carries a
    tanween merged into the lam that follows. The second word's first letter is marked with
    the rule that joins the two, and nothing inside its own word can reach it, so where it
    names such a rule that is the one taken.
    """
    how = follows(first, second)
    if how != "word":
        return spelt(first, second) if how == "ayah" else None
    rules, after = marked(first), marked(second)
    units = letters(first["text"])
    if not first["word"] or not after or after[0] == "hamzat_wasl" or len(units) != len(rules) or not rules:
        return None
    last = len(rules) - 1
    while last > 0 and rules[last] == "silent":
        last -= 1  # letters written after the sound that ends the word
    rule = rules[last]
    if rule in DRAWN:
        return {"rule": rule, "from": [last], "into": [0]}
    if _VOWELS & set(units[last]) and not _TANWEEN & set(units[last]):
        return None
    taking = [last]
    # A tanween is written on the letter before the alif that follows it.
    if last and rules[last - 1] == rule and _TANWEEN & set(units[last - 1]):
        taking.insert(0, last - 1)
    if after[0] in MERGED | HIDDEN:
        rule = after[0]
    elif last and len(taking) == 1 and rules[last - 1] == rule and not _VOWELS & set(units[last - 1]):
        return None  # the rule is the one inside the word, and nothing joins it to the next
    return {"rule": rule, "from": taking, "into": [0]} if rule in MERGED | HIDDEN else None


def find(words: list[dict], heard: dict[int, tuple[float, float, bool]] | None = None) -> list[dict]:
    """Every sound two neighbouring words share, in order.

    `heard` gives, by the index of the first word, when the sound was heard and whether that
    is the aligner's own answer or a correction of it (refine.merge fills it in). A join
    without one gets a rough time from the letters: for a merged sound, the second word's
    first letter; for a hidden one or a long vowel, from the letter that carries it to the
    end of the first word. `fine` is true only for the aligner's own answer.
    """
    heard = heard or {}
    out = []
    for i in range(len(words) - 1):
        first, second = words[i], words[i + 1]
        if second["start"] - first["end"] > PAUSE_S:
            continue
        shared = link(first, second)
        if not shared:
            continue
        # The sound lies inside its two words, wherever the aligner put its phones.
        start, end, sure = heard.get(i, (0.0, 0.0, False))
        start, end = max(start, first["start"]), min(end, second["end"])
        placed, fine = end > start, sure and end > start
        if placed:
            pass
        elif shared["rule"] in MERGED:
            times = second.get("letters") or []
            start, end = second["start"], times[1] if len(times) > 1 else second["end"]
        else:
            times = first.get("letters") or []
            at = shared["from"][-1 if shared["rule"] in HIDDEN else 0]
            start, end = times[at] if at < len(times) else first["start"], first["end"]
        out.append(
            {
                "words": [i, i + 1],
                "rule": shared["rule"],
                "from": shared["from"],
                "into": shared["into"],
                "start": round(start, 3),
                "end": round(max(end, start), 3),
                "sound": "nasal" if shared["rule"] in NASAL else "vowel" if shared["rule"] in DRAWN else None,
                "fine": fine,
            }
        )
    return out
