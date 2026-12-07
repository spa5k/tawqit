"""Reading as it was recited: where the reciter stopped, and the rules that change with it.

The tajweed rules marked on the text assume each ayah is read straight through and stopped at
its end. A reciter also stops inside an ayah and reads on past the end of one, and then other
rules hold:

  - stopping on a word, nothing of it runs into the next: a noon or tanween is not merged or
    hidden, a long vowel is not drawn out for the hamza that would have followed. Its last
    letter loses its vowel, so a long vowel or a soft waw or ya before it may be drawn out to
    2, 4 or 6 counts, and a last letter of qalqalah bounces. A tanween of fatha is read as a
    long a, and the small waw or ya after a pronoun's ha is not read at all;
  - beginning on a word, its first letter takes nothing in from the word before, and an alif
    of joining is sounded;
  - reading on past the end of an ayah, its last word joins the next one's first as any two
    words do, and the rules of stopping on it do not hold.

`settle` changes each word's rules to those that held as it was recited, keeping the text's
own in `written`, and lists every stop against the stopping signs written in the mushaf.

How far this can be trusted: the rules for stopping were checked by taking the rules off every
ayah's last word and putting them back, against the annotation's own marks there, and the
rules for joining across an ayah's end against every pair of words the annotation joins
inside one (see experiments/exp09_reading).
"""

from .letters import _key, letters

JOINED_S = 0.05  # words closer than this were recited as one run
# Words further apart than this had a stop between them. A shorter silence may be a stop or
# only the closing of the mouth before a hard letter, so in between nothing is concluded: the
# word keeps the rules the text marks and no stop is listed.
STOPPED_S = 0.3

# What joins two words. The first word's letter is not said by itself: it becomes part of the
# second word's first.
MERGED = {"idghaam_ghunnah", "idghaam_no_ghunnah", "idghaam_shafawi", "idghaam_mutajanisayn", "idghaam_mutaqaribayn"}
# It is held as a nasal sound, shaped by the letter that follows.
HIDDEN = {"ikhfa", "ikhfa_shafawi", "iqlab"}
# A long vowel ending the first word, lengthened because the second begins with a hamza.
DRAWN = {"madd_munfasil"}

_VOWELS = set("َُِ")  # fatha, damma, kasra
_FATHA = "َ"
_SUKUN = set("ْۡ")
_SHADDA = "ّ"
_FATHATAN = set("ًࣰ")
# Tanween in its plain and its "open" forms, and the small meem written for a tanween or a
# noon that turns to meem before ba.
_TANWEEN = set("ًࣰٌࣱٍࣲۭۢ")
_DAGGER_ALIF = "ٰ"
_SMALL = set("ۥۦۧ")  # a small waw or ya: a long vowel written as a mark
_WASL = "ٱ"
_HAMZA = set("ءأإآ")
_HAMZA_MARKS = {"\u0654", "\u0655"}  # a hamza written as a mark above or below its seat
_UNREAD = "۠"  # on an alif that is read only when stopped on, as in "ana"
# Marks that say nothing of how a letter sounds: the maddah, pause signs, the hizb and sajdah
# signs, direction marks.
_NOTES = set("ٓۤۖۗۘۙۚۛۜ۞۩۠۟‏")
_QALQALAH = set("قطبجد")
_THROAT = set("هعحغخ")

# The stopping signs of the Madinah mushaf, by the mark written after the word.
SIGNS = {
    "ۘ": "must stop",
    "ۗ": "better to stop",
    "ۚ": "may stop",
    "ۖ": "better to go on",
    "ۙ": "do not stop",
    "ۛ": "stop at one of two",
    "ۜ": "saktah",
}


def sign_of(text: str) -> str | None:
    """The stopping sign written after a word, if there is one. The small seen that marks a
    saktah is also written inside a word, over a sad that is read as seen; only a sign after
    the word's last letter counts."""
    units = letters(text)
    return next((SIGNS[ch] for ch in units[-1] if ch in SIGNS), None) if units else None


def _plain(unit: str) -> str:
    return "".join(ch for ch in unit if ch not in _NOTES)


def _bare(unit: str) -> bool:
    """A letter with no vowel of its own: nothing on it, or a sukun."""
    return not set(unit) & (_VOWELS | _TANWEEN | {_SHADDA})


def _long(units: list[str], k: int) -> bool:
    """Whether letter `k` is, or carries, a long vowel: an alif, waw or ya with nothing on it,
    a dagger alif, or a small waw or ya."""
    if _UNREAD in units[k]:
        return False
    return _plain(units[k]) in ("ا", "و", "ي", "ى") and k > 0 or bool(set(units[k]) & ({_DAGGER_ALIF} | _SMALL))


def _soft(units: list[str], k: int) -> bool:
    """A waw or ya with a sukun after a fatha: the soft letters, drawn out before a stop."""
    return k > 0 and _key(units[k]) in "وي" and bool(set(units[k]) & _SUKUN) and _FATHA in units[k - 1]


def _last_sounded(units: list[str], rules: list) -> int:
    """The letter a reader ends the word on: the last one not written silent."""
    k = len(units) - 1
    while k > 0 and rules[k] == "silent":
        k -= 1
    return k


def _tanween_pair(units: list[str], last: int) -> bool:
    """A tanween of fatha written on the letter before a last alif."""
    return last > 0 and _plain(units[last]) in ("ا", "ى") and bool(set(units[last - 1]) & _TANWEEN)


def _opens_with_hamza(unit: str) -> bool:
    """Whether a word's first letter is a hamza: written whole, or as a mark on an alif. A
    hamza carried on a line after the first letter ("bi-ayatina") belongs to the second."""
    unit = _plain(unit)
    return unit[:1] in _HAMZA or (unit[:1] == "ا" and bool(set(unit) & _HAMZA_MARKS))


def marked(word: dict) -> list:
    """A word's rules as the text marks them, whatever `settle` has made of them since."""
    return word.get("written") or word.get("rules") or []


def spelt(first: dict, second: dict) -> dict | None:
    """The sound two words share by their spelling alone, as {"rule", "from", "into"}.

    For an ayah's last word and the next ayah's first, where the text marks nothing because
    it assumes a stop. A noon without a vowel or a tanween merges into ya, noon, meem and waw
    with a nasal sound and into lam and ra without one, turns to meem before ba, stays clear
    before a hamza or a throat letter, and is hidden before the rest. A meem without a vowel
    is hidden before ba and merges into meem. A long vowel is drawn out before a hamza.
    Nothing is shared across a saktah. Letters merged for being alike (a dal into a ta) are
    not looked for.
    """
    units, rules, opening = letters(first["text"]), marked(first), letters(second["text"])
    if not units or len(units) != len(rules) or not opening or _WASL in opening[0] or sign_of(first["text"]) == "saktah":
        return None
    last = _last_sounded(units, rules)
    hamza = _opens_with_hamza(opening[0])
    taking = [last - 1, last] if _tanween_pair(units, last) else [last]
    carrier = units[taking[0]]
    if set(carrier) & _TANWEEN or (_key(units[last]) == "ن" and _bare(units[last])):
        into = _key(opening[0])
        if hamza or into in _THROAT:
            return None
        rule = "idghaam_ghunnah" if into in "ينمو" else "idghaam_no_ghunnah" if into in "لر" else "iqlab" if into == "ب" else "ikhfa"
    elif _key(units[last]) == "م" and _bare(units[last]) and _key(opening[0]) in "بم" and not hamza:
        rule = "ikhfa_shafawi" if _key(opening[0]) == "ب" else "idghaam_shafawi"
    elif hamza and _long(units, last) and not set(units[last]) & _SUKUN:
        rule = "madd_munfasil"
    else:
        return None
    return {"rule": rule, "from": taking, "into": [0]}


def stopped(units: list[str], rules: list) -> list:
    """The rules of a word when the reciter stops on it, from its rules read on."""
    out = list(rules)
    last = _last_sounded(units, out)
    pair = _tanween_pair(units, last)
    # What ran into the next word no longer does.
    for k in [last - 1, last] if pair else [last]:
        # A noon hidden inside the word marks the letter after it too; that one stays.
        inner = k > 0 and out[k - 1] == out[k] and _key(units[k - 1]) in "نم" and _bare(units[k - 1])
        if out[k] in MERGED | HIDDEN and (_bare(units[k]) or set(units[k]) & _TANWEEN) and not inner:
            out[k] = None
        elif out[k] in DRAWN:
            out[k] = "madd_2" if set(units[k]) & ({_DAGGER_ALIF} | _SMALL) else None
    if set(units[last]) & _SMALL and _key(units[last]) == "ه" and out[last] == "madd_2":
        out[last] = None  # the pronoun's ha is stopped on bare: "lahu" becomes "lah"
        ends_long = False
    else:
        ends_long = _long(units, last) or pair or bool(set(units[last]) & _FATHATAN)
    if ends_long:
        return out
    if last and (_long(units, last - 1) or _soft(units, last - 1)) and out[last - 1] in (None, "madd_2"):
        out[last - 1] = "madd_246"
    if _key(units[last]) in _QALQALAH and out[last] is None:
        out[last] = "qalqalah"
    return out


def read_on(units: list[str], rules: list) -> list:
    """The rules of an ayah's last word when the reciter does not stop on it: the reverse of
    `stopped`, short of the join with the next word, which `spelt` gives."""
    out = list(rules)
    last = _last_sounded(units, out)
    if last and out[last - 1] == "madd_246":
        out[last - 1] = "madd_2" if set(units[last - 1]) & ({_DAGGER_ALIF} | _SMALL) else None
    if out[last] == "qalqalah" and not _bare(units[last]):
        out[last] = None
    if set(units[last]) & _SMALL and _key(units[last]) == "ه" and out[last] is None:
        out[last] = "madd_2"
    return out


def follows(first: dict, second: dict) -> str | None:
    """How `second` follows `first` in the text: "word" inside an ayah, "ayah" as the first
    word of the next one, or None if it does not."""
    if not first["word"] or first["surah"] != second["surah"]:
        return None
    if first["ayah"] == second["ayah"]:
        return "word" if second["word"] == first["word"] + 1 else None
    return "ayah" if second["ayah"] == first["ayah"] + 1 and second["word"] == 1 else None


def restore(words: list[dict]) -> None:
    """Put back each word's rules as the text marks them, undoing an earlier `settle`."""
    for word in words:
        if "written" in word:
            word["rules"] = word.pop("written")


def _set(word: dict, rules: list) -> None:
    if rules != word["rules"]:
        word.setdefault("written", word["rules"])
        word["rules"] = rules


def ayah_ends(words: list[dict], lengths: dict[tuple[int, int], int]) -> set[int]:
    """Which of `words` end an ayah, given the number of words in each ayah."""
    return {i for i, w in enumerate(words) if w["word"] and w["word"] == lengths.get((w["surah"], w["ayah"]))}


def settle(words: list[dict], joins: list[dict], ends: set[int]) -> dict:
    """Change every word's rules to those that held as it was recited, in place, and return
    what the reciter did at each place a reader can stop.

    `joins` are the sounds shared between words (joins.find) and `ends` the indices of the
    words that end an ayah. The answer has `stops`, one for every stop: the word stopped on,
    when, whether it ends an ayah, the stopping sign written there, and whether the reciter
    then went on, went back or went elsewhere; and `passed`, the places read through where
    the text looks for a stop: an ayah's end, a sign that says "must stop", a saktah.
    """
    restore(words)
    gaps = [b["start"] - a["end"] for a, b in zip(words, words[1:])]
    joined = {j["words"][0]: j for j in joins}
    stops, passed = [], []
    changed: list[tuple[dict, list]] = []
    for i, word in enumerate(words):
        if not word["word"]:
            continue
        units, rules = letters(word["text"]), list(word.get("rules") or [])
        after = words[i + 1] if i + 1 < len(words) else None
        stop = after is None or gaps[i] >= STOPPED_S
        how = follows(word, after) if after is not None else None
        sign = sign_of(word["text"])
        if stop:
            then = "ended" if after is None else "went on" if how else "went back" if _behind(word, after) else "went elsewhere"
            stops.append(
                {
                    "word": i,
                    "start": word["end"],
                    "end": after["start"] if after is not None else None,
                    "where": "ayah end" if i in ends else "inside",
                    "sign": sign,
                    "then": then,
                }
            )
        elif sign in ("must stop", "saktah") and after is not None and gaps[i] <= JOINED_S and i not in ends:
            passed.append({"word": i, "at": word["end"], "sign": sign})
        if len(units) != len(rules) or not rules:
            continue
        if stop and i not in ends:
            rules = stopped(units, rules)
        elif not stop and i in ends and gaps[i] <= JOINED_S and how:
            rules = read_on(units, rules)
            passed.append({"word": i, "at": word["end"], "sign": "ayah end"})
        if i in joined and how == "ayah":  # the text marks nothing here; say what was recited
            for k in joined[i]["from"]:
                rules[k] = joined[i]["rule"]
        # The word's first letter: it takes in the end of the word before only when joined to
        # it, and an alif of joining is silent only when something is read before it.
        before = (i - 1) in joined
        began = i == 0 or gaps[i - 1] >= STOPPED_S
        if before and follows(words[i - 1], word) == "ayah" and joined[i - 1]["rule"] not in DRAWN:
            rules[0] = joined[i - 1]["rule"]
        elif not before and rules[0] in MERGED | HIDDEN and (began or not follows(words[i - 1], word)):
            rules[0] = None
        if began and rules[0] == "hamzat_wasl":
            rules[0] = None
        changed.append((word, rules))
    for word, rules in changed:
        _set(word, rules)
    return {"stops": stops, "passed": passed}


def _behind(word: dict, after: dict) -> bool:
    """Whether `after` lies at or before `word` in the text."""
    return (after["surah"], after["ayah"], after["word"]) <= (word["surah"], word["ayah"], word["word"])


# Judging how a held sound was kept. A count is not a fixed time: it is whatever the reciter
# makes it, and what the rules ask is that sounds of one kind be held alike. So each held
# sound is measured against the reciter's own usual length for its rule, and only one held
# for under half of that or over twice it is called short or long.
SHORT, LONG = 0.5, 2.0
ENOUGH = 8  # with fewer sounds of a kind than this, nothing is said about any of them
# Not judged: a long vowel before a stop, which may be 2, 4 or 6 counts as the reciter likes;
# and a long vowel before a hamza in its own word (madd muttasil), whose measured lengths
# here are not believable: its usual length comes out anywhere from 1 to 9 counts from one
# reciter to the next, and a quarter of them fall under half of it.
JUDGED = {
    "madd_2", "madd_munfasil", "madd_6", "ghunnah",
    "ikhfa", "ikhfa_shafawi", "iqlab", "idghaam_ghunnah", "idghaam_shafawi",
}  # fmt: skip


def judge(words: list[dict], joins: list[dict]) -> dict:
    """How the reciter kept each rule that asks for a held sound.

    Takes the held sounds the phone-level aligner timed: those inside a word from its
    letters, those shared by two words from `joins`. Returns `usual`, by rule, the usual
    length in seconds and how many sounds it rests on (a long vowel with no rule on it counts
    as madd_2, the natural madd), and `off`, the sounds held for under half or over twice
    the usual for their rule, each with its word, its letter or its join, and its length.
    """
    shared: dict[int, set[int]] = {}
    for join in joins:
        shared.setdefault(join["words"][0], set()).update(join["from"])
        shared.setdefault(join["words"][1], set()).update(join["into"])
    heard: dict[str, list[dict]] = {}
    for i, word in enumerate(words):
        if not word.get("fine"):
            continue
        rules = word.get("rules") or []
        for k, (held, kind) in enumerate(zip(word.get("held") or [], word.get("sound") or [])):
            if not held or k in shared.get(i, ()):
                continue
            rule = rules[k] if k < len(rules) else None
            rule = "madd_2" if rule is None and kind == "vowel" else rule
            if rule in JUDGED:
                heard.setdefault(rule, []).append({"word": i, "letter": k, "rule": rule, "held": held})
    for n, join in enumerate(joins):
        if join["fine"] and join["sound"] and join["rule"] in JUDGED:
            heard.setdefault(join["rule"], []).append(
                {"word": join["words"][0], "join": n, "rule": join["rule"], "held": round(join["end"] - join["start"], 3)}
            )
    usual, off = {}, []
    for rule, sounds in heard.items():
        lengths = sorted(s["held"] for s in sounds)
        middle = lengths[len(lengths) // 2]
        usual[rule] = {"seconds": round(middle, 3), "sounds": len(sounds)}
        if len(sounds) < ENOUGH:
            continue
        for sound in sounds:
            if sound["held"] < SHORT * middle or sound["held"] > LONG * middle:
                off.append({**sound, "usual": round(middle, 3), "verdict": "short" if sound["held"] < middle else "long"})
    return {"usual": usual, "off": sorted(off, key=lambda s: (s["word"], s.get("letter", 99)))}
