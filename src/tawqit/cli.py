"""Command line: recordings in, timed words out as JSON.

    tawqit FILE [FILE ...]              # transcribe into data/demo/
    tawqit --surah 1 FILE               # the caller knows the surah: look nowhere else
    tawqit --surah 2 --ayahs 255 FILE   # or the ayah, or a range of them such as 1-5
    tawqit --refresh                    # redo every recording already there

Without a hint a clip of a few words can fit several places in the Quran. It is then given
no words, and the places it fits equally well are listed as `could_be`.

Besides the words, each result lists `joins`: the sounds that two words recited without a
pause share, such as a noon merged into the next word's first letter (see joins.py).

Each recording becomes one JSON file that the demo page (demo/) reads and reloads by itself.

`--marks FOLDER` names a folder of marks made by tools/marks.py: where a second, larger model
hears words start. A recording with marks there has the joins the signal shows moved to them
(edges.py), and its result says so, as `marks`.

The acoustic model is tawqit-small where data/vendor has it, and quran-asr-tiny where it
does not; `--model FOLDER` names another. Each result says which made it, as `model`.
"""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .acoustic import Acoustic
from .audio import SAMPLE_RATE, decode, playable
from .edges import mark
from .joins import find as find_joins
from .reading import ayah_ends, settle
from .locate import Locator
from .letters import Tajweed, spans
from .text import Corpus
from .track import Transcript, transcribe

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
MAX_CHOICES = 12  # how many equally good places are listed for a clip that fits several
# The acoustic models, best first. tawqit-small is quran-asr-small trained further on recitation
# cut anywhere (experiments/exp10_finetune); it is not published, so a fresh copy of this
# project has only quran-asr-tiny until it is made or put there.
MODELS = ("tawqit-small", "quran-asr-tiny")


def default_model() -> Path:
    """The best acoustic model that is in data/vendor."""
    for name in MODELS:
        if (DATA / "vendor" / name / "model.int8.onnx").exists():
            return DATA / "vendor" / name
    return DATA / "vendor" / MODELS[-1]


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
    parser.add_argument("--model", type=Path, default=default_model())
    parser.add_argument("--text", type=Path, default=DATA / "text" / "hafs_uthmani.json")
    parser.add_argument("--tajweed", type=Path, default=DATA / "vendor" / "quran-tajweed")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--refresh", action="store_true", help="redo every recording already in --out")
    parser.add_argument("--surah", type=int, help="the surah the given files are from, if known")
    parser.add_argument("--ayahs", help="with --surah: one ayah, or a range such as 1-5")
    parser.add_argument("--marks", type=Path, help="folder of marks made by tools/marks.py, to move joins to")
    args = parser.parse_args()
    if args.ayahs and not args.surah:
        parser.error("--ayahs needs --surah")
    hint = None
    if args.surah:
        first, _, last = (args.ayahs or "").partition("-")
        hint = {"surah": args.surah, "ayahs": [int(first), int(last or first)] if first else None}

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
    print(f"acoustic model: {acoustic.name}")
    given = set(files[: len(args.files)])
    for file in files:
        old = args.out / f"{name_of(file)}.json"
        before = json.loads(old.read_text(encoding="utf-8")) if old.exists() else {}
        # A file named on the command line takes the hint given there; one being redone keeps its own.
        mine = hint if file in given else before.get("hint")
        # Its marks are in the folder named here, or where they were when it was last done.
        marks = args.marks / f"{name_of(file)}.npy" if args.marks else Path(before["marks"]) if before.get("marks") else None
        try:
            print(write(file, args.out, acoustic, corpus, locator, tajweed, title=before.get("title"), hint=mine, marks=marks))
        except ValueError as error:  # a surah or ayah that does not exist
            parser.error(str(error))


def name_of(file: Path) -> str:
    return "_".join(file.with_suffix("").parts[-2:])


def write(
    file: Path, out: Path, acoustic: Acoustic, corpus: Corpus, locator: Locator, tajweed: Tajweed | None,
    *, title: str | None = None, hint: dict | None = None, marks: Path | None = None,
) -> str:  # fmt: skip
    """Transcribe one recording into `out`; returns a one-line summary.

    `hint` is what the caller knows of where the recording is from: {"surah": n, "ayahs":
    [first, last] or None}. `marks` is the recording's file of marks, if it has one.
    """
    within = corpus.span(hint["surah"], *(hint["ayahs"] or ())) if hint else None
    wave = decode(str(file))
    seconds = wave.shape[0] / SAMPLE_RATE
    started = time.perf_counter()
    result = transcribe(wave, acoustic, corpus, locator, within=within)
    took = time.perf_counter() - started
    words = rows(result, corpus, tajweed)
    marks = marks if marks is not None and marks.exists() else None
    moved = mark(words, np.load(marks)[:, 0]) if marks else None
    # The sounds two words share, then each word's rules as they held where the reciter
    # stopped and where they read on (reading.py).
    shared = find_joins(words)
    reading = settle(words, shared, ayah_ends(words, corpus.ayah_lengths))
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
        "model": acoustic.name,
        "made": time.strftime("%Y-%m-%d %H:%M:%S"),
        "hint": hint,
        "marks": str(marks) if marks else None,
        "pieces": [
            {
                "start": round(p.start, 2), "end": round(p.end, 2), "words": p.words,
                # With no words found: the places its letters fit equally well, as first and last word.
                "could_be": [[corpus.ref(c.first_word), corpus.ref(c.last_word)] for c in p.could_be[:MAX_CHOICES]],
            }
            for p in result.pieces
        ],  # fmt: skip
        "formulas": [[round(a, 2), round(b, 2)] for a, b in result.formulas],
        "words": words,
        # Sounds that two words recited without a pause share (see joins.py).
        "joins": shared,
        # Every stop, against the stopping signs of the mushaf, and the places read through
        # where the text looks for one.
        "stops": reading["stops"],
        "passed": reading["passed"],
    }
    # Written whole and then moved into place, so the page never reads half a file.
    partial = out / f".{name}.partial"
    partial.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    partial.replace(out / f"{name}.json")
    summary = f"{name}: {len(words)} words from {seconds / 60:.1f} min of audio in {took:.1f} s"
    if moved:
        summary += f"; {moved['moved to a mark']} of {moved['joins the signal shows']} joins the signal shows moved to a mark"
    choices = [f"{a} to {b}" for p in record["pieces"] for a, b in p["could_be"]]
    return summary + (f"; fits equally well at {', '.join(choices)}" if choices and not words else "")


if __name__ == "__main__":
    main()
