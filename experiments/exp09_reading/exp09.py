"""Experiment 9: can the rules of stopping and of reading on be worked out from the letters?

The tajweed annotation assumes every ayah is read straight through and stopped at its end, so
it holds both kinds of evidence, in different places:

  - at the 6,236 ayah ends it marks the rules of stopping: a long vowel before the last letter
    that may be drawn out, a last letter of qalqalah that bounces;
  - between the words inside an ayah it marks the rules of reading on: what a noon, a tanween
    or a meem does before the next word's first letter, a long vowel drawn out before a hamza.

reading.py works both out from the letters, for the places the annotation says nothing about:
a stop inside an ayah, and an ayah end read past. Here each is tested where the annotation
does speak.

    uv run python -I experiments/exp09_reading/exp09.py
"""

import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from tawqit import joins, reading  # noqa: E402
from tawqit.letters import Tajweed, letters  # noqa: E402
from tawqit.text import Corpus  # noqa: E402

DATA = ROOT / "data"


def main() -> None:
    corpus = Corpus(DATA / "text" / "hafs_uthmani.json")
    tajweed = Tajweed(DATA / "vendor" / "quran-tajweed")
    words = [
        {"surah": w.surah, "ayah": w.ayah, "word": w.index, "text": w.text, "rules": tajweed.rules(w.surah, w.ayah, w.index, w.text)}
        for w in corpus.words
    ]
    final = {last for _, last in corpus.ayah_words.values()}

    # 1. Stopping. Take the rules of stopping off each ayah's last word, as if it were read
    # on, then work them out again from its letters. They should come back as marked.
    same = 0
    wrong: dict[str, list[str]] = defaultdict(list)
    for i in sorted(final):
        word = words[i]
        units, rules = letters(word["text"]), word["rules"]
        if len(units) != len(rules):
            wrong["letters and rules differ in number"].append(word["text"])
            continue
        back = reading.stopped(units, reading.read_on(units, rules))
        if back == rules:
            same += 1
            continue
        k = next(k for k in range(len(rules)) if back[k] != rules[k])
        place = "last letter" if k == len(rules) - 1 else "letter before last" if k == len(rules) - 2 else "earlier letter"
        wrong[f"{place}: marked {rules[k]}, worked out {back[k]}"].append(f"{word['surah']}:{word['ayah']} {word['text']}")
    print(f"1. stopping: {same} of {len(final)} ayah-final words come back as marked ({same / len(final):.2%})")
    for kind, examples in sorted(wrong.items(), key=lambda kv: -len(kv[1])):
        print(f"   {len(examples):5}  {kind}   e.g. {', '.join(examples[:4])}")

    # 2. Reading on. For each pair of neighbouring words inside an ayah, the join the
    # annotation marks against the one their spelling gives.
    table: Counter = Counter()
    shown: dict[tuple, list[str]] = defaultdict(list)
    for a, b in zip(words, words[1:]):
        if (a["surah"], a["ayah"], a["word"] + 1) != (b["surah"], b["ayah"], b["word"]):
            continue
        marked, spelt = joins.link(a, b), reading.spelt(a, b)
        key = (marked and marked["rule"], spelt and spelt["rule"])
        table[key] += 1
        if key[0] != key[1] and len(shown[key]) < 4:
            shown[key].append(f"{a['surah']}:{a['ayah']}:{a['word']} {a['text']} {b['text']}")
    pairs = sum(table.values())
    agree = sum(n for (m, s), n in table.items() if m == s)
    joined = sum(n for (m, s), n in table.items() if m or s)
    both = sum(n for (m, s), n in table.items() if m and m == s)
    print(f"\n2. reading on: {pairs} pairs of words; the two agree on {agree} ({agree / pairs:.2%})")
    print(f"   of the {joined} pairs either one joins, they name the same rule for {both} ({both / joined:.2%})")
    for (m, s), n in sorted(table.items(), key=lambda kv: -kv[1]):
        if m != s:
            print(f"   {n:5}  marked {str(m):22} spelling gives {str(s):22} e.g. {'; '.join(shown[(m, s)][:3])}")
    letters_same = sum(
        1
        for a, b in zip(words, words[1:])
        if (a["surah"], a["ayah"], a["word"] + 1) == (b["surah"], b["ayah"], b["word"])
        and (m := joins.link(a, b)) and (s := reading.spelt(a, b)) and m["rule"] == s["rule"] and m["from"] == s["from"]
    )  # fmt: skip
    print(f"   where they name the same rule, they also name the same letters in {letters_same} of {both}")


if __name__ == "__main__":
    main()
