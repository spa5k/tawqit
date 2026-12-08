"""Experiment 4: whole recordings, with no hints.

    uv run python -I experiments/exp04_files/exp04.py FILE [FILE ...]

Prints what was found in each file and writes the timed words next to the results as JSON.
"""

import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

from tawqit.acoustic import Acoustic
from tawqit.audio import SAMPLE_RATE, decode
from tawqit.locate import Locator
from tawqit.text import Corpus
from tawqit.track import transcribe

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
# Another acoustic model with the same alphabet can be tried by naming its folder in TAWQIT_MODEL.
MODEL = Path(os.environ.get("TAWQIT_MODEL") or DATA / "vendor" / "quran-asr-tiny")
OUT = DATA / "exp04"


def clock(t: float) -> str:
    return f"{int(t // 60):02d}:{t % 60:05.2f}"


def main(files: list[str]) -> None:
    corpus = Corpus(DATA / "text" / "hafs_uthmani.json")
    locator = Locator(corpus)
    acoustic = Acoustic(MODEL / "model.int8.onnx", MODEL / "tokens.txt", threads=4)
    in_ayah = Counter((w.surah, w.ayah) for w in corpus.words)
    OUT.mkdir(parents=True, exist_ok=True)
    for file in files:
        wave = decode(file)
        seconds = wave.shape[0] / SAMPLE_RATE
        started = time.perf_counter()
        result = transcribe(wave, acoustic, corpus, locator)
        took = time.perf_counter() - started
        words = [w for w in result.words if w.word > 0]
        print(f"\n===== {file}\n{clock(seconds)} of audio in {took:.1f} s ({seconds / took:.0f}x real time)")
        empty = [p for p in result.pieces if p.words == 0]
        print(f"{len(result.pieces)} pieces, {len(empty)} with no Quran found in them: " + ", ".join(
            f"{clock(p.start)}-{clock(p.end)}" for p in empty
        ))  # fmt: skip
        conf = sorted(w.confidence for w in words)
        if conf:
            print(f"word confidence: lowest {conf[0]:.2f}, 1st percentile {conf[len(conf) // 100]:.2f}, median {conf[len(conf) // 2]:.2f}")
        tied = sum(1 for p in result.pieces if p.located is not None and len(p.located.locations) > 1)
        print(f"{tied} pieces matched more than one place and were settled by their neighbours")
        if not words:
            continue
        # Runs of consecutive ayahs, in the order recited.
        runs: list[list] = []
        for w in words:
            key = (w.surah, w.ayah)
            if runs and runs[-1][0] == w.surah and key >= runs[-1][1] and w.ayah <= runs[-1][2][1] + 1 and not (w.repeat and key < runs[-1][2]):
                runs[-1][2] = max(runs[-1][2], key)
                runs[-1][4] = w.end
            else:
                runs.append([w.surah, key, key, w.start, w.end])
        print(f"{len(words)} words timed, {sum(w.repeat for w in words)} places where the reciter went back; ayahs in order of recitation:")
        for surah, first, last, start, end in runs[:40]:
            print(f"  {clock(start)}-{clock(end)}  {surah}:{first[1]} to {surah}:{last[1]}")
        if len(runs) > 40:
            print(f"  ... and {len(runs) - 40} more runs")
        heard = Counter((w.surah, w.ayah) for w in {(w.surah, w.ayah, w.word): w for w in words}.values())
        partial = [(k, heard[k], in_ayah[k]) for k in sorted(heard) if heard[k] < in_ayah[k]]
        print(f"{len(heard)} ayahs heard, {len(heard) - len(partial)} with every word; incomplete: " + ", ".join(
            f"{s}:{a} ({n}/{m})" for (s, a), n, m in partial[:25]
        ))  # fmt: skip
        gaps = [(a.end, b.start) for a, b in zip(result.words, result.words[1:]) if b.start - a.end > 4]
        print("silences or unexplained stretches over 4 s between words: " + ", ".join(f"{clock(a)}-{clock(b)}" for a, b in gaps[:20]))
        name = "_".join(Path(file).with_suffix("").parts[-2:])
        (OUT / f"{name}.json").write_text(json.dumps([
            {"surah": w.surah, "ayah": w.ayah, "word": w.word, "start": round(w.start, 3), "end": round(w.end, 3),
             "repeat": w.repeat, "confidence": round(w.confidence, 3)}
            for w in result.words
        ]))  # fmt: skip


if __name__ == "__main__":
    main(sys.argv[1:])
