"""Another set of word timings beside the engine's, on the same recordings, against what the signal shows.

    TAWQIT_MODEL=data/vendor/tawqit-small uv run python -I experiments/exp12_transcribe/versus.py \
        RESULTS_FOLDER THEIR_TIMINGS_FOLDER AUDIO_FOLDER [MARKS_FOLDER]

THEIR_TIMINGS_FOLDER holds NNN.json as {"ayah": [[word, start_ms, end_ms, confidence], ...]}, the form of
voltarostudio/quran-word-timings-mp3quran (`timings/RECITER/`); AUDIO_FOLDER the recordings those are of, as
NNN.mp3; RESULTS_FOLDER what `tawqit` made of the same files (NNN.json, or NAME_NNN.json). With MARKS_FOLDER
(tools/marks.py) the engine's joins the signal shows are moved to the marks first.

For each word of ours read straight on after the one before: where a hiss begins (the word starts with one,
after a voiced sound) and where the mouth closes (it starts with a stop, after a vowel), and how far each
side's start is from it, only where both lead to the same place in the signal. Then ayah ends and starts
against the loudness, as `tools/reference_qurancom.py check` reads them.
"""
import json
import sys
from pathlib import Path

import numpy as np

results, theirs_dir, audio = map(Path, sys.argv[1:4])
marks_dir = Path(sys.argv[4]) if len(sys.argv) > 4 else None
repo = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(repo / "experiments" / "exp12_transcribe"), str(repo / "experiments" / "exp02_align")]
import exp02  # noqa: E402
import exp12  # noqa: E402
from tawqit import edges  # noqa: E402
from tawqit.audio import decode  # noqa: E402
from tawqit.signal import HOP_S, envelope_db, levels, speech_runs  # noqa: E402

RATE = 16000
hiss = {"ours": [], "theirs": []}
close: dict = {}
asked = {"hiss": 0}
pause = {k: [] for k in ("end ours", "end theirs", "start ours", "start theirs")}
quiet_pause = {k: [] for k in pause}
counts = {"ours": 0, "theirs": 0, "paired": 0}
apart = []
for path in sorted(results.glob("*.json")):
    record = json.loads(path.read_text(encoding="utf-8"))
    stem = path.stem[-3:]
    their_file = theirs_dir / f"{stem}.json"
    if "words" not in record or not their_file.exists():
        continue
    surah = int(stem)
    words = record["words"]
    if marks_dir is not None:
        file = next(marks_dir.glob(f"*{stem}.npy"), None)
        if file is not None:
            edges.mark(words, np.load(file)[:, 0])
    theirs = [(int(a), int(w), s / 1000, e / 1000) for a, rows in json.loads(their_file.read_text(encoding="utf-8")).items() for w, s, e, *_ in rows]
    by_key: dict = {}
    for k, (a, w, s, e) in enumerate(theirs):
        by_key.setdefault((a, w), []).append(k)
    paired: list = [None] * len(words)
    for i, w in enumerate(words):
        if w["word"] > 0 and w["surah"] == surah:
            near = [k for k in by_key.get((w["ayah"], w["word"]), []) if abs(theirs[k][2] - w["start"]) <= 3.0]
            if near:
                paired[i] = theirs[min(near, key=lambda k: abs(theirs[k][2] - w["start"]))]
    counts["ours"] += sum(w["word"] > 0 for w in words)
    counts["theirs"] += len(theirs)
    counts["paired"] += sum(p is not None for p in paired)
    wave = decode(str(audio / f"{stem}.mp3"))
    lv = exp12.level(wave)
    for i in range(1, len(words)):
        a, b, p = words[i - 1], words[i], paired[i]
        if p is None:
            continue
        apart.append(b["start"] - p[2])
        if not a["word"] or b["start"] - a["end"] > edges.TOUCHING_S:
            continue
        if edges.shown(a, b) and not exp12.closes(a["text"], b["text"]):
            asked["hiss"] += 1
            lo = max(b["start"] - 0.6, 0.0)
            ratio = exp02.hiss(wave[int(lo * RATE) : int((b["start"] + 0.6) * RATE)])
            found = [exp02.hiss_onset(ratio, t - lo) for t in (b["start"], p[2])]
            if all(f is not None for f in found) and abs(found[0] - found[1]) < 0.005:  # both judged by the same hiss
                hiss["ours"].append(b["start"] - lo - found[0])
                hiss["theirs"].append(p[2] - lo - found[1])
            continue
        sound = exp12.closes(a["text"], b["text"])
        if sound:
            row = close.setdefault(sound, [0, []])
            row[0] += 1
            found = [exp12.closing_onset(lv, float(t)) for t in (b["start"], p[2])]
            if all(f is not None for f in found) and abs(found[0] - found[1]) < 0.005:
                row[1].append([b["start"] - found[0], p[2] - found[1]])
    # ayah ends and starts against the loudness, as tools/reference_qurancom.py check does
    env = envelope_db(wave)
    lvl = levels(env)
    runs = speech_runs(env, lvl, min_gap_s=0.25)
    if len(runs) < 2:
        continue
    offs = np.array([(r.off_early, r.off_late) for r in runs])
    ons = np.array([(r.on_early, r.on_late) for r in runs])

    def outside(t: float, spans: np.ndarray) -> float:
        early, late = spans[np.abs(spans.mean(axis=1) - t).argmin()]
        return t - late if t > late else t - early if t < early else 0.0

    mine: dict = {}
    for w, p in zip(words, paired):
        if w["word"] > 0 and w["surah"] == surah:
            mine.setdefault(w["ayah"], []).append((w, p))
    for ayah, rows in mine.items():
        if any(w["repeat"] for w, _ in rows) or rows[0][1] is None or rows[-1][1] is None:
            continue
        got = (outside(rows[-1][0]["end"], offs), outside(rows[-1][1][3], offs), outside(rows[0][0]["start"], ons), outside(rows[0][1][2], ons))
        for store in (pause, quiet_pause) if lvl.loud - lvl.floor >= 30 else (pause,):
            if abs(got[0]) < 1.0 or abs(got[1]) < 1.0:
                store["end ours"].append(got[0])
                store["end theirs"].append(got[1])
            if abs(got[2]) < 1.0 or abs(got[3]) < 1.0:
                store["start ours"].append(got[2])
                store["start theirs"].append(got[3])


def row(label: str, d: list) -> str:
    e = np.array(d) * 1000
    a = np.abs(e)
    return (f"{label:<44} {e.size:>6} {np.median(e):>+7.0f} {np.median(a):>7.0f} {np.percentile(a, 90):>7.0f} "
            f"{(a <= 20).mean():>7.1%} {(a <= 50).mean():>7.1%} {(a <= 100).mean():>8.1%} {(a > 300).mean():>7.1%}")


print(f"words: ours {counts['ours']}, theirs {counts['theirs']}, paired {counts['paired']}")
d = np.abs(np.array(apart)) * 1000
print(f"word starts, ours against theirs: median {np.median(d):.0f} ms apart, within 50 ms {(d <= 50).mean():.1%}, within 100 ms {(d <= 100).mean():.1%}, over 300 ms {(d > 300).mean():.1%}")
header = f"{'':<44} {'n':>6} {'bias':>7} {'median':>7} {'p90':>7} {'<=20ms':>7} {'<=50ms':>7} {'<=100ms':>8} {'>300ms':>7}"
print(f"\n== word starts with no pause, against where a hiss begins ({asked['hiss']} asked)\n{header}")
for who in ("ours", "theirs"):
    print(row(f"hissing first sound: {who}", hiss[who]))
print(f"\n== word starts with no pause, after a vowel, against where the mouth closes\n{header}")
for sound, (n, rows) in sorted(close.items(), key=lambda kv: -len(kv[1][1])):
    e = np.array(rows)
    if e.shape[0] >= 15:
        print(row(f"{sound} ({n} asked): ours", e[:, 0]))
        print(row(f"{sound}: theirs", e[:, 1]))
for title, store in (("all recordings", pause), ("recordings of 30 dB or more from loud to quiet", quiet_pause)):
    if store["end ours"]:
        print(f"\n== ayah edges against where the sound stops and starts, {title}\n{header}")
        for k in ("end ours", "end theirs", "start ours", "start theirs"):
            print(row(f"ayah {k}", store[k]))
