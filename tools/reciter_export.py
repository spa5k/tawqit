"""Check a reciter's whole Quran as tools/reciter_modal.py left it, and write it out as a dataset.

    uv run python tools/reciter_export.py data/reciters/hani_ar-rifai

Prints, surah by surah, what was found against what the surah holds, and writes
`timings.json` beside the results: for each surah its ayahs in order, each with when it
starts and ends and its words as [word, start, end], in milliseconds of that surah's
recording. Where a reciter read an ayah or a word more than once, `ayahs` gives the last
reading and `repeats` counts the others; `heard` gives every reading, in the order heard,
as [ayah, word, start, end, confidence], for following the recording as it plays. `unsure`
lists the words the acoustic model gave less than an even chance.
"""

import json
import sys
from collections import Counter
from pathlib import Path

from tawqit.text import Corpus

DATA = Path(__file__).resolve().parents[1] / "data"
UNSURE = 0.5


def main(folder: Path) -> None:
    corpus = Corpus(DATA / "text" / "hafs_uthmani.json")
    in_surah: dict[int, list[tuple[int, int]]] = {}
    for w in corpus.words:
        in_surah.setdefault(w.surah, []).append((w.ayah, w.index))
    out, total = {}, Counter()
    print(f"{'surah':>5} {'minutes':>8} {'words':>7} {'found':>7} {'ayahs':>6} {'whole':>6} {'elsewhere':>9} {'unsure':>7} {'again':>6}  not found")
    for path in sorted(folder.glob("[0-9][0-9][0-9].json")):
        record, surah = json.loads(path.read_text(encoding="utf-8")), int(path.stem)
        words = [w for w in record["words"] if w["word"] > 0]
        here = [w for w in words if w["surah"] == surah]
        last = {(w["ayah"], w["word"]): w for w in here}  # a word read again: its last reading
        expected = in_surah[surah]
        missing = [key for key in expected if key not in last]
        ayahs = sorted({a for a, _ in expected})
        whole = [a for a in ayahs if all((a, i) in last for b, i in expected if b == a)]
        unsure = [key for key, w in last.items() if w["confidence"] < UNSURE]
        row = {
            "minutes": record["seconds"] / 60, "words": len(expected), "found": len(expected) - len(missing), "ayahs": len(ayahs),
            "whole": len(whole), "elsewhere": len(words) - len(here), "unsure": len(unsure), "again": len(here) - len(last),
        }  # fmt: skip
        total.update(row)
        total["took"] += record["took"]
        some = ", ".join(f"{a}:{i}" for a, i in missing[:6]) + (" …" if len(missing) > 6 else "")
        print(f"{surah:>5} {row['minutes']:>8.1f} {row['words']:>7} {row['found']:>7} {row['ayahs']:>6} {row['whole']:>6} "
              f"{row['elsewhere']:>9} {row['unsure']:>7} {row['again']:>6}  {some}")  # fmt: skip
        verses = []
        for a in ayahs:
            mine = [last[(a, i)] for b, i in expected if b == a and (a, i) in last]
            if not mine:
                continue
            verses.append({
                "ayah": a, "start": round(min(w["start"] for w in mine) * 1000), "end": round(max(w["end"] for w in mine) * 1000),
                "words": [[w["word"], round(w["start"] * 1000), round(w["end"] * 1000)] for w in mine],
            })  # fmt: skip
        out[surah] = {
            "audio": record["audio"], "model": record.get("model"), "seconds": record["seconds"], "ayahs": verses,
            "missing": [list(key) for key in missing], "unsure": [list(key) for key in sorted(unsure)], "repeats": row["again"],
            "heard": [[w["ayah"], w["word"], round(w["start"] * 1000), round(w["end"] * 1000), round(w["confidence"], 2)] for w in here],
        }  # fmt: skip
    n = len(out)
    print(f"\n{n} surahs, {total['minutes'] / 60:.1f} hours of audio, timed {total['minutes'] * 60 / max(total['took'], 1e-9):.0f} times faster than real time")
    print(f"words found: {total['found']} of {total['words']} ({total['found'] / max(total['words'], 1):.2%})")
    print(f"ayahs with every word: {total['whole']} of {total['ayahs']} ({total['whole'] / max(total['ayahs'], 1):.2%})")
    print(f"words unsure of: {total['unsure']} ({total['unsure'] / max(total['found'], 1):.2%}); words read again: {total['again']}; "
          f"words placed in another surah: {total['elsewhere']}")  # fmt: skip
    (folder / "timings.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(folder / "timings.json")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
