"""Command line: recordings in, timed words out as JSON.

    tawqit FILE [FILE ...]      # transcribe into data/demo/
    tawqit --refresh            # redo every recording already there

Each recording becomes one JSON file that the demo page (demo/) reads and reloads by itself.
"""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

from .acoustic import Acoustic
from .audio import SAMPLE_RATE, decode, playable
from .locate import Locator
from .letters import Tajweed, spans
from .text import Corpus
from .track import Transcript, transcribe

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"


def rows(result: Transcript, corpus: Corpus, tajweed: Tajweed | None) -> list[dict]:
    """The timed words as plain rows, with their text, letters and tajweed rules."""
    first, last = corpus.ayah_words[(1, 1)]
    basmala = " ".join(w.text for w in corpus.words[first : last + 1])
    out = []
    for w in result.words:
        row = asdict(w)
        row["start"], row["end"] = round(w.start, 3), round(w.end, 3)
        row["confidence"] = round(w.confidence, 3)
        row["text"] = corpus.words[corpus.ayah_words[(w.surah, w.ayah)][0] + w.word - 1].text if w.word else basmala
        # Where each letter starts in the text, when it starts in the audio, and its tajweed rule.
        row["cuts"] = [a for a, _ in spans(row["text"])]
        row["letters"] = [round(t, 3) for t in w.letters] if len(w.letters) == len(row["cuts"]) else []
        row["rules"] = tajweed.rules(w.surah, w.ayah, w.word, row["text"]) if tajweed and w.word else []
        out.append(row)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Transcribe recitation audio to timed words.")
    parser.add_argument("files", nargs="*", type=Path)
    parser.add_argument("--out", type=Path, default=DATA / "demo")
    parser.add_argument("--model", type=Path, default=DATA / "vendor" / "quran-asr-tiny")
    parser.add_argument("--text", type=Path, default=DATA / "text" / "hafs_uthmani.json")
    parser.add_argument("--tajweed", type=Path, default=DATA / "vendor" / "quran-tajweed")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--refresh", action="store_true", help="redo every recording already in --out")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    files = [f.resolve() for f in args.files]
    if args.refresh:
        known = [Path(json.loads(p.read_text(encoding="utf-8"))["audio"]) for p in sorted(args.out.glob("*.json"))]
        files += [f for f in known if f not in files and f.exists()]
    if not files:
        parser.error("no recordings given")

    corpus = Corpus(args.text)
    locator = Locator(corpus)
    acoustic = Acoustic(args.model / "model.int8.onnx", args.model / "tokens.txt", threads=args.threads)
    tajweed = Tajweed(args.tajweed) if (args.tajweed / "tajweed.json").exists() else None
    for file in files:
        old = args.out / f"{name_of(file)}.json"
        title = json.loads(old.read_text(encoding="utf-8")).get("title") if old.exists() else None
        print(write(file, args.out, acoustic, corpus, locator, tajweed, title=title))


def name_of(file: Path) -> str:
    return "_".join(file.with_suffix("").parts[-2:])


def write(
    file: Path, out: Path, acoustic: Acoustic, corpus: Corpus, locator: Locator, tajweed: Tajweed | None,
    *, title: str | None = None,
) -> str:  # fmt: skip
    """Transcribe one recording into `out`; returns a one-line summary."""
    wave = decode(str(file))
    seconds = wave.shape[0] / SAMPLE_RATE
    started = time.perf_counter()
    result = transcribe(wave, acoustic, corpus, locator)
    took = time.perf_counter() - started
    words = rows(result, corpus, tajweed)
    name = name_of(file)
    play = out / "audio" / f"{name}.flac"
    if not play.exists() or play.stat().st_mtime < file.stat().st_mtime:
        play.parent.mkdir(parents=True, exist_ok=True)
        playable(str(file), str(play))
    record = {
        "name": name,
        "title": title,
        "audio": str(file),
        "play": str(play),  # the same audio, in a form a player can seek in exactly
        "seconds": round(seconds, 2),
        "took": round(took, 2),
        "made": time.strftime("%Y-%m-%d %H:%M:%S"),
        "pieces": [{"start": round(p.start, 2), "end": round(p.end, 2), "words": p.words} for p in result.pieces],
        "formulas": [[round(a, 2), round(b, 2)] for a, b in result.formulas],
        "words": words,
    }
    # Written whole and then moved into place, so the page never reads half a file.
    partial = out / f".{name}.partial"
    partial.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    partial.replace(out / f"{name}.json")
    return f"{name}: {len(words)} words from {seconds / 60:.1f} min of audio in {took:.1f} s"


if __name__ == "__main__":
    main()
