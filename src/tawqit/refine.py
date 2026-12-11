"""Finer timing from a phone-level aligner, inside the frame the engine has already found.

The engine knows which words were recited and where the reciter paused, and its word edges
next to a pause are good. What it cannot do well is time the sounds inside a run of joined
words: it marks letters in 40 ms steps and has no notion of a vowel. A phone-level aligner
(the Montreal Forced Aligner with the Quran-Lab Hafs model) can, given the right words for a
short stretch. So each recording is cut into breath groups, the words between two pauses, and
the aligner times every sound in each group. From that come:

  - word boundaries inside a group (the group's own two edges stay the engine's);
  - when each letter begins, and how long each held sound (a long vowel, a nasal) lasts.

The aligner runs elsewhere (tools/mfa_modal.py); this module writes what it needs and folds
back what it returns.
"""

import json
import re
import wave as wave_files
from pathlib import Path

import numpy as np

from . import joins
from .audio import SAMPLE_RATE
from .letters import _key, assign, letters
from .signal import BAND_HOP_S
from .text import Corpus
from .timing import CLOSES_SOONER_S, first_sound

PAUSE_S = 0.05  # words further apart than this are in different breath groups
MAX_GROUP_S = 25.0
PAD_S = 0.2  # silence kept around a group, for the aligner to settle in
# The aligner's times run early by this much: measured against where a hiss begins and where
# speech starts after a silence (experiment 3), 30 ms in both.
SHIFT_S = 0.03
EDGE_DOUBT_S = 0.5  # how far inside the engine's edge the aligner's must be to prompt a second look
MIN_WORD_S = 0.02  # no word is left shorter than this
LULL_LEVEL = 0.16
LULL_S = 0.12
BURST_RISE = 0.3  # a jump this large in sound activity within 30 ms
# How far from where the engine heard a word begin the aligner's boundary may be and still be
# believed. The engine's own error there is about 20 ms at the median and 66 ms at the 90th
# percentile (experiment 2).
NEAR_EARLY_S = 0.15
NEAR_LATE_S = 0.12
ASTRAY_S = 0.1  # how far outside its word a letter of the aligner's may fall before its letters are not taken
MERGING = joins.MERGED | joins.HIDDEN
NASAL = set("ںن۾م")
SHORT = {"َ", "ُ", "ِ"}  # the short vowels, in the aligner's phones
# A short vowel this long before a held nasal this short: the aligner has given the nasal to
# the vowel. Its model's notes say as much, that a boundary inside a run of voiced sounds is
# not to be trusted. A short vowel is one count; a reciter does not hold it for a third of a
# second and then pass over the nasal the rule tells them to hold.
SWALLOWED_VOWEL_S = 0.35
SWALLOWED_NASAL_S = 0.06
# A noon merged into the next word's first letter, or a meem into a meem, is a doubled letter,
# and a doubled letter is two: the first, without a vowel, ends its word and the second begins
# the next. So such a sound is cut in the middle, half to each word. The aligner's dictionary
# gives nearly all of it to the second word, which leaves a word like "min" a few hundredths
# of a second long. Only where the aligner's own timing of the sound is believable.
HALVED = {"idghaam_ghunnah", "idghaam_shafawi"}
HALVED_S = (0.06, 2.0)
# The short vowel that begins each long one, in the aligner's phones.
SHORT_OF = {"ا": "َ", "ٲ": "َ", "ۥ": "ُ", "ۦ": "ِ"}


def reference_words(path: str | Path) -> dict[tuple[int, int], list[str]]:
    """The Quran in the spelling the aligner's dictionary is keyed on (Tanzil Uthmani 1.1)."""
    words: dict[tuple[int, int], list[str]] = {}
    surah = 0
    pattern = r'<sura index="(\d+)"|<aya index="(\d+)" text="([^"]*)"'
    for m in re.finditer(pattern, Path(path).read_text(encoding="utf-8")):
        if m.group(1):
            surah = int(m.group(1))
        else:
            words[(surah, int(m.group(2)))] = m.group(3).split()
    return words


def groups(words: list[dict]) -> list[list[int]]:
    """Runs of words recited without a pause, as indices into `words`."""
    out: list[list[int]] = []
    for i, w in enumerate(words):
        joined = out and w["start"] - words[i - 1]["end"] <= PAUSE_S
        if joined and w["end"] - words[out[-1][0]]["start"] <= MAX_GROUP_S:
            out[-1].append(i)
        else:
            out.append([i])
    return out


def _tokens(word: dict, reference: dict, corpus: Corpus) -> list[str] | None:
    """The word as the aligner's dictionary spells it; a basmala unit is four of its words."""
    if word["word"] == 0:
        return reference[(1, 1)]
    key = (word["surah"], word["ayah"])
    first, last = corpus.ayah_words[key]
    if len(reference[key]) != last - first + 1:
        return None  # the two texts split this ayah into words differently
    return [reference[key][word["word"] - 1]]


def prepare(
    name: str, words: list[dict], wave: np.ndarray, reference: dict, corpus: Corpus, out: Path, stem: str = ""
) -> list[dict]:
    """Write one clip and its text per breath group under `out/name/`; return what was written.

    The aligner adapts to each folder as one voice, so `name` should be the reciter; `stem`
    keeps apart the clips of several recordings by the same reciter.
    """
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    total = wave.shape[0] / SAMPLE_RATE
    index = []
    for g, members in enumerate(groups(words)):
        tokens = [_tokens(words[i], reference, corpus) for i in members]
        if any(t is None for t in tokens):
            continue
        before = words[members[0] - 1]["end"] if members[0] else 0.0
        after = words[members[-1] + 1]["start"] if members[-1] + 1 < len(words) else total
        lo = max(words[members[0]]["start"] - PAD_S, before, 0.0)
        hi = min(words[members[-1]]["end"] + PAD_S, after, total)
        clip = np.clip(wave[int(lo * SAMPLE_RATE) : int(hi * SAMPLE_RATE)] * 32767, -32768, 32767).astype(np.int16)
        if clip.shape[0] < SAMPLE_RATE // 10:
            continue
        with wave_files.open(str(folder / f"{stem}{g:05d}.wav"), "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(SAMPLE_RATE)
            f.writeframes(clip.tobytes())
        (folder / f"{stem}{g:05d}.lab").write_text(" ".join(t for ts in tokens for t in ts), encoding="utf-8")
        index.append({"id": f"{name}/{stem}{g:05d}", "words": members, "offset": lo, "tokens": [len(t) for t in tokens]})
    return index


def _vowels_with_their_letters(runs: list, phones: list) -> list:
    """Give a long vowel's letter the short vowel that begins it.

    The aligner's dictionary writes a long vowel as a short one followed by a lengthening
    ("fu" + "u:"). The two are one sound, and where the aligner divides them means nothing. A
    reader sees the consonant and then the vowel letter held, so the whole vowel goes to the
    vowel letter and counts towards its length.
    """
    out = list(runs)
    previous = None
    for j, run in enumerate(out):
        if run is None:
            continue
        head = phones[run[0]][2]
        if (
            previous is not None
            and head.endswith("+")
            and phones[run[0] - 1][2] == SHORT_OF.get(head[0])
            and out[previous][1] == run[0]
            and out[previous][1] - out[previous][0] > 1
        ):
            out[previous] = (out[previous][0], run[0] - 1)
            out[j] = (run[0] - 1, run[1])
        previous = j
    return out


def _lull(activity: np.ndarray, lo: float, hi: float, *, last: bool) -> float | None:
    """The edge of a lull between `lo` and `hi` seconds: where the first one begins, or with
    `last` where the last one ends. A lull is LULL_S or more of sound fainter than LULL_LEVEL,
    a looser test than the engine's own for silence. None if the sound never lets up."""
    a, b = max(int(lo / BAND_HOP_S), 0), min(int(hi / BAND_HOP_S), activity.shape[0])
    quiet = np.concatenate([[False], activity[a:b] < LULL_LEVEL, [False]])
    edges = np.flatnonzero(quiet[1:] != quiet[:-1])
    lulls = [(s, e) for s, e in zip(edges[::2], edges[1::2]) if (e - s) * BAND_HOP_S >= LULL_S]
    if not lulls:
        return None
    if last:
        return (a + lulls[-1][1]) * BAND_HOP_S
    start = a + lulls[0][0]
    while start > 0 and activity[start - 1] < LULL_LEVEL:
        start -= 1  # the lull was already under way where the search began
    return start * BAND_HOP_S


def _burst(activity: np.ndarray, lo: float, hi: float) -> float | None:
    """Where the sound jumps up sharply between `lo` and `hi` seconds, as a new voice does
    when it starts; None if it only carries on or fades."""
    a, b = max(int(lo / BAND_HOP_S), 3), min(int(hi / BAND_HOP_S), activity.shape[0])
    if b <= a:
        return None
    rise = activity[a:b] - activity[a - 3 : b - 3]
    at = int(rise.argmax())
    return (a + at - 3) * BAND_HOP_S if rise[at] >= BURST_RISE else None


def _shared(rule: str, first: list, second: list, vowel_s: float) -> tuple[float, float, bool] | None:
    """When the sound two words share was heard, from the phones of each, and whether that is
    the aligner's own answer; None if the phones do not show it.

    The aligner's dictionary writes such a sound in several ways. A merged noon may be left
    out of the first word, with the second word's first sound doubled, or be written at the
    end of the first word as the sound it turned into. A hidden noon or meem is a held nasal
    at the end of the first word, and a drawn-out vowel a long one there.

    Where the aligner gave a held nasal to the short vowel before it (see SWALLOWED_VOWEL_S),
    the nasal is taken to begin `vowel_s` into that vowel, the usual length of a short vowel
    in this recording, and the answer is marked as not the aligner's own.
    """
    if not first or not second:
        return None
    tail, head = first[-1], second[0]
    held = tail[2].endswith("+")
    if rule in joins.DRAWN:
        if not held or tail[2][0] not in SHORT_OF:
            return None
        begins = len(first) > 1 and first[-2][2] == SHORT_OF[tail[2][0]]
        return (first[-2][0] if begins else tail[0], tail[1], True)
    if rule in joins.MERGED:
        same = held and (tail[2][0] in NASAL or tail[2][0] == head[2][0])
        carried = 1 if same else 0  # phones of the first word that are part of the sound
        start, end = (tail[0] if same else head[0]), head[1]
    elif held and tail[2][0] in NASAL:
        carried, start, end = 1, tail[0], tail[1]
    else:
        return None
    before = first[-1 - carried] if len(first) > carried else None
    swallowed = (
        rule in joins.NASAL and before is not None and before[2] in SHORT
        and before[1] - before[0] >= SWALLOWED_VOWEL_S and end - start <= SWALLOWED_NASAL_S
    )  # fmt: skip
    return (before[0] + vowel_s, end, False) if swallowed else (start, end, True)


def _short_vowel(index: list[dict], aligned: dict) -> float:
    """The usual length of a short vowel in a recording's alignment, in seconds."""
    lengths = [
        p[1] - p[0]
        for group in index
        for p in (aligned.get(group["id"]) or {"phones": []})["phones"]
        if p[2] in SHORT
    ]
    return float(np.median(lengths)) if lengths else 0.1


def merge(
    words: list[dict], index: list[dict], aligned: dict, activity: np.ndarray | None = None,
    shared: dict[int, tuple[float, float, bool]] | None = None,
) -> dict:  # fmt: skip
    """Fold the aligner's answer into `words` in place; return counts of what happened.

    `shared`, if given, is filled with when each sound that two words share was heard, and
    whether that is the aligner's own answer, by the index of the first of the two (see
    joins.find). A doubled sound among them moves the boundary of its two words to its middle
    (see HALVED).

    A word the aligner timed gets `fine: true`, letter times from its phones, and for each
    letter `held`, how long its held sound lasted (None if it has none), and `sound`, whether
    that was a long vowel or a nasal. Its old times are kept
    in `coarse`. A group the aligner could not do is left as it was. `activity` is the
    recording's sound activity (signal.activity), used to second-guess a group's outer edges.
    """
    done = skipped = kept = strayed = 0
    vowel_s = _short_vowel(index, aligned)
    for group in index:
        answer = aligned.get(group["id"])
        spoken = [w for w in answer["words"] if w[2] not in ("", "<eps>")] if answer else []
        if len(spoken) != sum(group["tokens"]):
            skipped += len(group["words"])
            continue
        phones = [p for p in answer["phones"] if p[2] not in ("", "sil", "spn")]
        at = 0
        spans = []
        for count in group["tokens"]:
            spans.append((spoken[at][0], spoken[at + count - 1][1]))
            at += count
        members = group["words"]
        shift = group["offset"] + SHIFT_S
        for i in members:
            word = words[i]
            if "coarse" in word:  # merging again: start from the engine's own times
                word["start"], word["end"] = word["coarse"]
                word["letters"] = word["coarse_letters"]
            word["coarse"] = [word["start"], word["end"]]
            word["coarse_letters"] = word["letters"]
        # Where one word gives way to the next inside the group. The aligner is finer than the
        # engine but sometimes slides a boundary a long way, taking a breath or a held vowel
        # for the next word's first sound. The engine's letter marks say roughly when each
        # word begins, so the aligner's boundary is taken only near that; otherwise the
        # engine's stands. Where tajweed merges the two words into one held nasal sound, the
        # engine's marks fall anywhere inside it, and there the aligner is given more room:
        # back to the last sound before the nasal.
        said = [[p for p in phones if p[0] >= a - 1e-6 and p[1] <= b + 1e-6] for a, b in spans]
        edges = []
        halved: dict[int, tuple[float, float, list[int]]] = {}  # by place in the group of the first word
        for k in range(1, len(members)):
            before, word = words[members[k - 1]], words[members[k]]
            wanted, heard = spans[k][0] + shift, word["coarse"][0]
            times = before["coarse_letters"]
            merged = (before.get("rules") or [None])[-1] in MERGING or (word.get("rules") or [None])[0] in MERGING
            if merged:
                earliest = (times[-2] if len(times) > 1 else before["coarse"][0]) - NEAR_EARLY_S
            else:
                earliest = heard - NEAR_EARLY_S
            near = earliest <= wanted <= heard + NEAR_LATE_S
            # A qaf the aligner starts where it is let go, the engine where the mouth closes for
            # it (timing.CLOSES_SOONER_S): there the engine's start stands.
            closing = bool(word["word"]) and first_sound("".join(_key(u) for u in letters(word["text"]))) in CLOSES_SOONER_S
            edges.append(wanted if near and not closing else heard)
            kept += not near or closing
            # A sound the two words share (joins.py). It is looked for only where the aligner's
            # boundary is believed: where that slid, its phones on either side are no better.
            # Nor where the aligner left a gap between the two, or the sound it names has a
            # lull inside it: then it has taken a pause for part of a held sound.
            together = near and spans[k][0] - spans[k - 1][1] <= joins.PAUSE_S
            link = joins.link(before, word) if together else None
            sound = link and _shared(link["rule"], said[k - 1], said[k], vowel_s)
            if sound and (activity is None or _lull(activity, sound[0] + shift, sound[1] + shift, last=False) is None):
                start, end = sound[0] + shift, sound[1] + shift
                if shared is not None:
                    shared[members[k - 1]] = (start, end, sound[2])
                if link["rule"] in HALVED and sound[2] and HALVED_S[0] <= end - start <= HALVED_S[1]:
                    halved[k - 1] = (start, end, link["from"])
                    edges[-1] = (start + end) / 2
        for k, (i, (a, b)) in enumerate(zip(members, spans)):
            word = words[i]
            # The group's own two edges are next to a pause, where the engine is the better
            # judge: it reads them off the silence. But it needs a clear silence, and where
            # other speech follows closely (a translator, say) it can run a word on into it.
            # So where the aligner puts the edge far inside the engine's, the stretch between
            # is searched for a fainter lull, or failing that a sudden burst of new sound, and
            # the edge moves there. If the voice simply carries on (a long final madd, which
            # the aligner cuts short), it stays.
            if k:
                word["start"] = round(edges[k - 1], 3)
            elif activity is not None and a + shift - word["start"] > EDGE_DOUBT_S:
                found = _lull(activity, word["start"], a + shift + 0.1, last=True)
                # Never so late that the word has no time left before the next one.
                if found and found < (edges[0] if len(members) > 1 else word["end"]) - MIN_WORD_S:
                    word["start"] = round(found, 3)
            # Where the engine's start was kept and the aligner has the whole word over by
            # then, the two disagree on where the word is at all. Its end from the one and
            # its start from the other left it 20 ms long: it keeps the engine's times.
            apart = b + shift <= word["start"] + MIN_WORD_S
            if k + 1 < len(members):
                # The aligner may have found a short gap after the word; keep it, but never
                # let the word run past where the next one starts.
                # A word that shares a doubled sound with the next ends in the middle of it.
                end = edges[k] if k in halved or apart else min(b + shift, edges[k])
                word["end"] = round(max(end, word["start"] + MIN_WORD_S), 3)
            elif not apart and activity is not None and word["end"] - (b + shift) > EDGE_DOUBT_S:
                found = _lull(activity, b + shift - 0.3, word["end"], last=False)
                # No lull at all: another voice may have come straight in on top of the fade.
                found = found or _burst(activity, b + shift - 0.15, min(b + shift + 0.6, word["end"]))
                if found and found > word["start"] + MIN_WORD_S:
                    word["end"] = round(found, 3)
            mine = said[k]
            runs = _vowels_with_their_letters(assign(word["text"], [p[2] for p in mine]), mine)
            rules = word.get("rules") or []
            starts: list[float | None] = []
            held: list[float | None] = []
            kinds: list[str | None] = []
            for j, run in enumerate(runs):
                if run is None:
                    starts.append(None)
                    held.append(None)
                    kinds.append(None)
                    continue
                starts.append(mine[run[0]][0] + shift)
                long, kind = 0.0, None
                for at in range(run[0], run[1]):
                    symbol = mine[at][2]
                    if not symbol.endswith("+"):
                        continue
                    if symbol[0] in SHORT_OF:
                        kind = "vowel"
                        long += mine[at][1] - mine[at][0]
                        if at > run[0] and mine[at - 1][2] == SHORT_OF[symbol[0]]:
                            long += mine[at - 1][1] - mine[at - 1][0]
                    elif symbol[0] in NASAL or (symbol[0] in "وي" and j < len(rules) and rules[j] == "idghaam_ghunnah"):
                        kind = kind or "nasal"
                        long += mine[at][1] - mine[at][0]
                held.append(round(long, 3) if long else None)
                kinds.append(kind if long else None)
            # Where the word's edges are not the aligner's (the engine's were kept, see above),
            # the aligner may have the word's sounds somewhere else: partly in the word before
            # or after. Its letters, held to the word's edges, would pile up on them, one letter
            # taking the whole word. There the engine's letters stand.
            astray = any(t is not None and not word["start"] - ASTRAY_S <= t <= word["end"] + ASTRAY_S for t in starts[1:])
            # A silent letter has no moment of its own: it goes with the next sounded letter.
            following = word["end"]
            for j in range(len(starts) - 1, -1, -1):
                if starts[j] is None:
                    starts[j] = following
                following = starts[j]
            if starts:
                starts[0] = word["start"]
            # A doubled sound counts whole for the letter of each word that is in it, and a
            # noon the aligner left out as merged begins where the sound does.
            if k in halved:
                start, end, taking = halved[k]
                if len(taking) == 1 and runs[taking[0]] is None and taking[0] > 0:
                    starts[taking[0]] = max(start, starts[taking[0] - 1])
                held[taking[0]], kinds[taking[0]] = round(end - start, 3), "nasal"
            if k - 1 in halved and held:
                held[0], kinds[0] = round(halved[k - 1][1] - halved[k - 1][0], 3), "nasal"
            if apart or astray:
                starts, held, kinds = word["coarse_letters"], [None] * len(starts), [None] * len(starts)
            word["letters"] = [round(min(max(t, word["start"]), word["end"]), 3) for t in starts]
            word["held"] = held
            word["sound"] = kinds
            word["fine"] = not (apart or astray)
            done += not (apart or astray)
            kept += apart
            strayed += astray and not apart
    return {"refined": done, "left as they were": skipped, "boundaries left to the engine": kept, "letters left to the engine": strayed}


def count_unit(words: list[dict]) -> float | None:
    """Seconds per count for this reciter: half the usual length of a natural madd, which is
    two counts by definition. A natural madd is a long vowel no rule lengthens further. None
    if there are too few to say."""
    natural = [
        h for w in words if w.get("fine")
        for h, kind, rule in zip(w.get("held", []), w.get("sound", []), w.get("rules") or [None] * len(w.get("held", [])))
        if h and kind == "vowel" and rule in (None, "madd_2")
    ]  # fmt: skip
    return round(float(np.median(natural)) / 2, 4) if len(natural) >= 15 else None


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))
