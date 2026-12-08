"""Experiment 3: word boundaries against a second aligner of a different kind.

    uv run python -I experiments/exp03_reference/exp03.py labs      # texts for the reference run
    modal run experiments/exp03_reference/mfa_modal.py              # the reference run itself
    uv run python -I experiments/exp03_reference/exp03.py compare
    TAWQIT_MODEL=FOLDER uv run python -I experiments/exp03_reference/exp03.py compare FOLDER/delays.json

The second form is for an acoustic model that has no table of delays yet: it writes the
table beside the model, where the engine looks for it.
"""

import json
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp02_align"))
import exp02  # noqa: E402
from tawqit.acoustic import FRAME_S  # noqa: E402
from tawqit.text import FILLER, bare  # noqa: E402
from tawqit.timing import first_sound, snapped  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
AUDIO = DATA / "audio" / "everyayah"
OUT = DATA / "exp03"
# The reference model's dictionary is keyed on this edition of the text (Tanzil Uthmani 1.1,
# CC BY 3.0, as shipped by quran-transcript).
REFERENCE_TEXT = DATA / "text" / "quran-transcript" / "uthmani.xml"
REFERENCE_EARLY_S = 0.030  # the reference aligner puts a word's start this long before its sound
FEW = 40  # a sound with fewer words than this among the reciters learned from is taken over all of them


def reference_words() -> dict[tuple[int, int], list[str]]:
    raw = REFERENCE_TEXT.read_text(encoding="utf-8")
    words: dict[tuple[int, int], list[str]] = {}
    surah = 0
    for m in re.finditer(r'<sura index="(\d+)"|<aya index="(\d+)" text="([^"]*)"', raw):
        if m.group(1):
            surah = int(m.group(1))
        else:
            words[(surah, int(m.group(2)))] = m.group(3).split()
    return words


def labs() -> None:
    words = reference_words()
    out: dict[str, dict[str, str]] = {}
    for folder in sorted(p for p in AUDIO.iterdir() if p.is_dir()):
        for file in sorted(folder.glob("*.mp3")):
            key = (int(file.stem[:3]), int(file.stem[3:]))
            out.setdefault(folder.name, {})[file.stem] = " ".join(words[key])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "labs.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print({k: len(v) for k, v in out.items()})


def _passage(job: tuple[int, dict]) -> dict | None:
    """Every boundary of one passage that has a truth, as estimated by each system."""
    index, passage = job
    corpus = exp02._state["corpus"]
    mfa = exp02._state["mfa"]
    a = exp02._aligned_passage(job)
    if a is None:
        return None
    al = a["aligned"]
    surah, reciter = passage["surah"], passage["reciter"]
    starts, ends = snapped(a["wave"], al, corpus, lead_s=exp02._state["acoustic"].lead_s)
    spoken_once = {int(w) for w in al.words if w != FILLER and (al.words == w).sum() == 1}
    place = {int(w): i for i, w in enumerate(al.words)}

    # The reference aligner's words on the passage's clock.
    ref_start: dict[int, float] = {}
    ref_end: dict[int, float] = {}
    offset = 0.0
    for ayah, seconds in zip(passage["ayahs"], passage["durations"]):
        w0, w1 = corpus.ayah_words[(surah, ayah)]
        entries = [e for e in mfa.get(f"{reciter}/{surah:03d}{ayah:03d}", {}).get("words", []) if bare(e[2])]
        if len(entries) == w1 - w0 + 1:
            for k, (s, e, _) in enumerate(entries):
                ref_start[w0 + k] = offset + s
                ref_end[w0 + k] = offset + e
        offset += seconds

    out: dict = {"reciter": reciter, "usable": a["range_db"] >= exp02.MIN_RANGE_DB, "rows": [], "pairs": []}

    def add(kind: str, word: int, early: float, late: float, ours: float, raw: float, ref: dict) -> None:
        if word in ref and word in spoken_once:
            out["rows"].append((kind, exp02._outside(raw, early, late), exp02._outside(ours, early, late), exp02._outside(ref[word], early, late)))

    for k, ayah in enumerate(passage["ayahs"]):
        w0, w1 = corpus.ayah_words[(surah, ayah)]
        if w0 in place and not np.isnan(a["onsets"][k, 0]):
            add("ayah_start", w0, *a["onsets"][k], starts[place[w0]], al.first[place[w0]] * FRAME_S, ref_start)
        if w1 in place and not np.isnan(a["offsets"][k, 0]):
            add("ayah_end", w1, *a["offsets"][k], ends[place[w1]], (al.last[place[w1]] + 1) * FRAME_S, ref_end)
    for row in a["pauses"]:
        gap_lo, gap_hi = (al.last[:-1] + 1) * FRAME_S, al.first[1:] * FRAME_S
        overlap = np.minimum(gap_hi, row[2]) - np.maximum(gap_lo, row[1])
        i = int(overlap.argmax())
        if overlap[i] >= 0.5 * (row[2] - row[1]):
            add("pause_end", int(al.words[i]), row[0], row[1], ends[i], (al.last[i] + 1) * FRAME_S, ref_end)
            add("pause_start", int(al.words[i + 1]), row[2], row[3], starts[i + 1], al.first[i + 1] * FRAME_S, ref_start)
    for i, onset in exp02.find_hisses(al, corpus, a["clean"]):
        if starts[i] == ends[i - 1]:
            add("hiss_start", int(al.words[i]), onset, onset, starts[i], al.first[i] * FRAME_S, ref_start)
    # Every word start with no pause before it: our letter mark against the reference.
    for i in range(1, len(al.words)):
        w = int(al.words[i])
        if w in ref_start and w in spoken_once and starts[i] == ends[i - 1]:
            out["pairs"].append((corpus.words[w].letters[:3], float(al.first[i] * FRAME_S - ref_start[w]), float(starts[i] - ref_start[w])))
    return out


def _init(mfa: dict) -> None:
    exp02._init_eval("clean")
    exp02._state["mfa"] = mfa


def compare() -> None:
    result = json.loads((OUT / "mfa.json").read_text(encoding="utf-8"))
    passages = json.loads(exp02.PASSAGES.read_text())
    audit = json.loads((DATA / "exp01" / "audit.json").read_text())
    bad = {(a["reciter"], a["surah"]) for a in audit if a["error"] > 0.5}
    jobs = [(i, p) for i, p in enumerate(passages) if (p["reciter"], p["surah"]) not in bad]
    with Pool(exp02.PROCS, initializer=_init, initargs=(result["files"],)) as pool:
        done = [r for r in pool.map(_passage, jobs) if r is not None]
    print(f"reference aligner {result['version']}: {len(result['files'])} ayah files aligned; {len(done)} passages compared")
    header = f"{'':<34} {'n':>5} {'bias':>7} {'median':>7} {'p90':>7} {'<=20ms':>7} {'<=50ms':>7} {'<=100ms':>7} {'>300ms':>7}"
    for kind, title in [
        ("ayah_start", "ayah start"), ("ayah_end", "ayah end"),
        ("pause_start", "word start after a pause"), ("pause_end", "word end before a pause"),
        ("hiss_start", "word start with no pause before it (hissing first sound only)"),
    ]:  # fmt: skip
        rows = [r for d in done if d["usable"] or kind == "hiss_start" for r in d["rows"] if r[0] == kind]
        print(f"\n== {title}; error against the signal, ms\n{header}")
        for col, name in [(1, "letter model, its marks"), (2, "letter model, snapped to silence"), (3, "reference aligner (MFA)")]:
            print(exp02._row(name, np.array([r[col] for r in rows])))

    pairs = [p for d in done for p in d["pairs"]]
    diff = np.array([p[1] for p in pairs])
    print(f"\n== every word start with no pause before it: the letter model's mark minus the reference, ms\n{header}")
    print(exp02._row("all such words", diff))

    classes = sorted({first_sound(p[0]) for p in pairs})
    print("\nby first sound (median difference in ms, number of words):")
    print("  " + "  ".join(f"{c} {np.median([p[1] for p in pairs if first_sound(p[0]) == c]) * 1000:+.0f} ({sum(first_sound(p[0]) == c for p in pairs)})" for c in classes))
    # Does a per-sound correction learned on some reciters carry to the others?
    reciters = sorted({d["reciter"] for d in done})
    held = set(reciters[::2])
    learn = [p for d in done if d["reciter"] not in held for p in d["pairs"]]
    shift = {c: float(np.median([p[1] for p in learn if first_sound(p[0]) == c] or [0.0])) for c in classes}
    test = np.array([p[1] - shift.get(first_sound(p[0]), 0.0) for d in done if d["reciter"] in held for p in d["pairs"]])
    plain = np.array([p[1] for d in done if d["reciter"] in held for p in d["pairs"]])
    print(f"\nheld-out reciters {sorted(held)}:\n{header}")
    print(exp02._row("letter mark as it is", plain))
    print(exp02._row("minus one fixed shift", plain - float(np.median([p[1] for p in learn]))))
    print(exp02._row("minus a shift per first sound", test))
    print(exp02._row("as the engine now reports it", np.array([p[2] for d in done if d["reciter"] in held for p in d["pairs"]])))
    print("\nshift per first sound learned on the other reciters, in ms:")
    print("  " + ", ".join(f'"{c}": {shift[c] * 1000:.0f}' for c in classes if sum(first_sound(p[0]) == c for p in learn) >= FEW))

    # The table as the engine holds it (acoustic.LEAD_S): the delay after the sound itself begins.
    table = {}
    for c in classes:
        learned = sum(first_sound(p[0]) == c for p in learn) >= FEW
        everywhere = float(np.median([p[1] for p in pairs if first_sound(p[0]) == c]))
        table[c] = round((shift[c] if learned else everywhere) - REFERENCE_EARLY_S, 3)
    # As in the tables there: on its 28 words the reference puts this sound after the mark, as it does no other.
    table["ض"] = 0.0
    print("\nthe table for the engine, in s:\n  " + json.dumps(table, ensure_ascii=False))
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(json.dumps(table, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    {"labs": labs, "compare": compare}[sys.argv[1]]()
