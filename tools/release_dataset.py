"""Write the timed reciters out as the published dataset, tawqit-quran-timings.

    uv run python tools/release_dataset.py OUT_FOLDER SLUG=RESULTS_FOLDER [SLUG=RESULTS_FOLDER ...]

Each RESULTS_FOLDER holds one reciter's 114 results (NNN.json, as tools/reciter_modal.py or
tools/reciter_local.sh leave them, with `audio` set to the recording's address). SLUG is one of
RECITERS below. Written into OUT_FOLDER:

    reciters.jsonl          one row a reciter: who, which recordings, how much was found
    surahs/SLUG.jsonl       one row a surah: its recording, its length, what was not found
    ayahs/SLUG.jsonl        one row an ayah: when its last reading starts and ends
    words/SLUG.jsonl        one row a word as it was read, repeats included, with its letters

Times are whole milliseconds of the recording as decoded from its start. The recordings
themselves are not included; each surah's row says where it is.
"""

import json
import sys
from pathlib import Path

from tawqit.text import Corpus

DATA = Path(__file__).resolve().parents[1] / "data"
UNSURE = 0.5
# quran.com's reciter ids: their own word timings for the same recordings are what the
# engine's were compared against.
RECITERS = {
    "hani-ar-rifai": ("Hani ar-Rifai", "murattal", 5),
    "as-sudais": ("Abdur-Rahman as-Sudais", "murattal", 3),
    "ash-shuraym": ("Sa'ud ash-Shuraym", "murattal", 10),
    "ash-shatri": ("Abu Bakr ash-Shatri", "murattal", 4),
    "al-husary": ("Mahmoud Khalil al-Husary", "murattal", 6),
    "al-minshawi": ("Muhammad Siddiq al-Minshawi", "murattal", 9),
    "abdul-basit": ("Abdul Basit Abdus-Samad", "murattal", 2),
    "abdul-basit-mujawwad": ("Abdul Basit Abdus-Samad", "mujawwad", 1),
    "ad-dussary": ("Yasser ad-Dussary", "murattal", 97),
    "al-tunaiji": ("Khalifah al-Tunaiji", "murattal", 161),
}


def ms(t: float) -> int:
    return round(t * 1000)


def letters(w: dict) -> list[dict]:
    """The word's letters as written, each with when it is heard and its tajweed rule."""
    cuts, times = w.get("cuts") or [], w.get("letters") or []
    if not cuts or len(cuts) != len(times):
        return []
    text, rules = w["text"], w.get("rules") or [None] * len(cuts)
    ends = [*times[1:], w["end"]]
    return [
        {"text": text[a:b], "start_ms": ms(s), "end_ms": ms(max(e, s)), "rule": r}
        for a, b, s, e, r in zip(cuts, [*cuts[1:], len(text)], times, ends, rules)
    ]


def reciter(slug: str, folder: Path, out: Path, in_surah: dict) -> dict:
    name, style, qurancom = RECITERS[slug]
    surahs, ayahs, words = [], [], []
    total = {"words": 0, "found": 0, "unsure": 0, "repeats": 0, "seconds": 0.0}
    for path in sorted(folder.glob("[0-9][0-9][0-9].json")):
        record, surah = json.loads(path.read_text(encoding="utf-8")), int(path.stem)
        here = [w for w in record["words"] if w["word"] > 0 and w["surah"] == surah]
        last = {(w["ayah"], w["word"]): w for w in here}  # a word read again: its last reading
        expected = in_surah[surah]
        missing = [list(key) for key in expected if key not in last]
        unsure = sum(w["confidence"] < UNSURE for w in last.values())
        total["words"] += len(expected)
        total["found"] += len(expected) - len(missing)
        total["unsure"] += unsure
        total["repeats"] += len(here) - len(last)
        total["seconds"] += record["seconds"]
        surahs.append({
            "reciter": slug, "surah": surah, "audio_url": record["audio"], "duration_ms": ms(record["seconds"]),
            "words": len(expected), "words_found": len(expected) - len(missing), "missing": missing,
            "unsure": unsure, "repeats": len(here) - len(last),
        })  # fmt: skip
        for a in sorted({a for a, _ in expected}):
            mine = [last[(a, i)] for b, i in expected if b == a and (a, i) in last]
            if mine:
                ayahs.append({
                    "reciter": slug, "surah": surah, "ayah": a, "start_ms": ms(min(w["start"] for w in mine)),
                    "end_ms": ms(max(w["end"] for w in mine)), "words": len(mine),
                })  # fmt: skip
        for w in here:
            words.append({
                "reciter": slug, "surah": surah, "ayah": w["ayah"], "word": w["word"], "text": w["text"],
                "start_ms": ms(w["start"]), "end_ms": ms(w["end"]), "confidence": round(w["confidence"], 3),
                "repeat": bool(w["repeat"]), "last_reading": last[(w["ayah"], w["word"])] is w,
                "refined": bool(w.get("fine")), "letters": letters(w),
            })  # fmt: skip
    for sub, rows in (("surahs", surahs), ("ayahs", ayahs), ("words", words)):
        (out / sub).mkdir(parents=True, exist_ok=True)
        with (out / sub / f"{slug}.jsonl").open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    row = {
        "reciter": slug, "name": name, "style": style, "riwayah": "Hafs", "qurancom_recitation_id": qurancom,
        "surahs": len(surahs), "hours": round(total["seconds"] / 3600, 2), "words": total["words"],
        "words_found": total["found"], "unsure": total["unsure"], "repeats": total["repeats"],
    }  # fmt: skip
    print(f"{slug}: {row['surahs']} surahs, {row['hours']} h, {row['words_found']} of {row['words']} words, "
          f"{row['unsure']} unsure, {row['repeats']} read again")  # fmt: skip
    return row


def main(out: Path, pairs: list[str]) -> None:
    corpus = Corpus(DATA / "text" / "hafs_uthmani.json")
    in_surah: dict[int, list[tuple[int, int]]] = {}
    for w in corpus.words:
        in_surah.setdefault(w.surah, []).append((w.ayah, w.index))
    out.mkdir(parents=True, exist_ok=True)
    rows = [reciter(slug, Path(folder), out, in_surah) for slug, folder in (p.split("=", 1) for p in pairs)]
    with (out / "reciters.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2:])
