"""Check each per-ayah source file against its label: does it hold the ayah its name says?

    uv run python -I experiments/exp01_locate/audit.py
"""

import json
from multiprocessing import Pool
from pathlib import Path

import edlib

from tawqit.acoustic import Acoustic
from tawqit.audio import SAMPLE_RATE, decode
from tawqit.locate import Locator
from tawqit.text import Corpus

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
MODEL = DATA / "vendor" / "quran-asr-tiny"
_state: dict = {}


def _init() -> None:
    corpus = Corpus(DATA / "text" / "hafs_uthmani.json")
    _state.update(
        corpus=corpus,
        locator=Locator(corpus),
        acoustic=Acoustic(MODEL / "model.int8.onnx", MODEL / "tokens.txt", threads=1),
    )


def _check(job: tuple[str, int, int]) -> dict:
    reciter, surah, ayah = job
    corpus: Corpus = _state["corpus"]
    wave = decode(str(DATA / "audio" / "everyayah" / reciter / f"{surah:03d}{ayah:03d}.mp3"))
    heard = _state["acoustic"].greedy(_state["acoustic"].log_probs_windowed(wave)).letters
    first, last = corpus.ayah_words[(surah, ayah)]
    label = "".join(w.letters for w in corpus.words[first : last + 1])
    distance = edlib.align(heard, label, mode="NW", task="distance")["editDistance"] if heard else len(label)
    located = _state["locator"].locate(heard)
    found = None
    if located:
        loc = located.locations[0]
        found = (corpus.ref(loc.first_word), corpus.ref(loc.last_word), len(located.locations))
    return {
        "reciter": reciter, "surah": surah, "ayah": ayah, "seconds": wave.shape[0] / SAMPLE_RATE,
        "heard_letters": len(heard), "label_letters": len(label), "error": distance / len(label), "found": found,
    }  # fmt: skip


def main() -> None:
    passages = json.loads((DATA / "exp01" / "passages.json").read_text())
    jobs = sorted({(p["reciter"], p["surah"], a) for p in passages for a in p["ayahs"]})
    with Pool(14, initializer=_init) as pool:
        rows = pool.map(_check, jobs, chunksize=8)
    (DATA / "exp01" / "audit.json").write_text(json.dumps(rows))
    bad = [r for r in rows if r["error"] > 0.5]
    print(f"{len(rows)} files; {len(bad)} whose recognised letters differ from the label by more than half")
    for r in sorted(bad, key=lambda r: -r["error"]):
        print(
            f"  {r['reciter'][:26]:26s} {r['surah']}:{r['ayah']:<4} {r['seconds']:6.1f}s "
            f"heard {r['heard_letters']:>4} letters, label {r['label_letters']:>4}, error {r['error']:.0%}, located {r['found']}"
        )
    errors = sorted(r["error"] for r in rows)
    print("error vs label, all files: median %.1f%%, p90 %.1f%%, p99 %.1f%%" % tuple(
        100 * errors[int(len(errors) * q)] for q in (0.5, 0.9, 0.99)))  # fmt: skip
    for lo, hi in [(0.15, 0.3), (0.3, 0.5)]:
        print(f"files with error between {lo:.0%} and {hi:.0%}: {sum(lo < e <= hi for e in errors)}")


if __name__ == "__main__":
    main()
