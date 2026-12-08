"""Set a reciter's timings beside quran.com's own for the same recordings.

    uv run python tools/reference_qurancom.py fetch 5                        # reciter 5: Hani ar-Rifai
    uv run python tools/reference_qurancom.py compare 5 data/reciters/hani_ar-rifai_qurancom
    uv run python tools/reference_qurancom.py show 5 data/reciters/hani_ar-rifai_qurancom AUDIO_FOLDER "Hani ar-Rifai"

`fetch` asks quran.com's public API for the reciter's word timings, a file per surah, into
data/reference/qurancom/ID/. They are quran.com's and are not kept in this repository.

`compare` needs the engine's results for the very recordings those timings are of (the
`audio_url` each of quran.com's files names; tools/reciter_modal.py with that as its
source). It pairs each word the engine timed with quran.com's segment for the same word,
the nearest in time where the reciter read it more than once, prints how far apart the two
put its start and its end, and writes the pairing into each result as `reference`.

    uv run python tools/reference_qurancom.py check 5 data/reciters/hani_ar-rifai_qurancom AUDIO_FOLDER

`check` asks the recordings themselves about the one thing they can say: where sound stops
before a silence and starts after one. It reads those places off the loudness of each
recording (as experiment 2 does for its truth, by another detector than the engine's own)
and measures how far from them each side puts the end of an ayah's last word and the
start of its first. quran.com starts a word where the one before it ended, silence and
all, so its starts are not held to the second.

Elsewhere neither is the truth, and only listening says which is nearer; `show` puts the
results in data/demo/ for the page, which draws both and lists where they differ most.
AUDIO_FOLDER holds the recordings as NNN.mp3.
"""

import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

from tawqit.audio import decode, playable
from tawqit.signal import HOP_S, envelope_db, levels, speech_runs

DATA = Path(__file__).resolve().parents[1] / "data"
API = "https://api.quran.com/api/v4/chapter_recitations/{reciter}/{surah}?segments=true"
FAR_S = 3.0  # a reading of a word this far from quran.com's is another reading of it
PAUSE_S = 0.15  # a silence this long before a word: its start is next to a pause


def fetch(reciter: str) -> None:
    out = DATA / "reference" / "qurancom" / reciter
    out.mkdir(parents=True, exist_ok=True)
    for surah in range(1, 115):
        path = out / f"{surah:03d}.json"
        if path.exists():
            continue
        request = urllib.request.Request(API.format(reciter=reciter, surah=surah), headers={"User-Agent": "research-client"})
        with urllib.request.urlopen(request, timeout=60) as response:
            path.write_bytes(response.read())
        time.sleep(0.2)
    print(f"{len(list(out.glob('*.json')))} surahs: {out}")


def _pair(words: list[dict], theirs: list[tuple[int, int, float, float]]) -> list[list[float] | None]:
    """For each row of `words`, quran.com's start and end for that reading of the word."""
    by_key: dict[tuple[int, int], list[int]] = {}
    for k, (ayah, word, _, _) in enumerate(theirs):
        by_key.setdefault((ayah, word), []).append(k)
    out: list[list[float] | None] = [None] * len(words)
    wanted: dict[tuple[int, int], list[int]] = {}
    for i, w in enumerate(words):
        if w["word"] > 0:
            wanted.setdefault((w["ayah"], w["word"]), []).append(i)
    for key, rows in wanted.items():
        choices = sorted((abs(words[i]["start"] - theirs[k][2]), i, k) for i in rows for k in by_key.get(key, []))
        used_i, used_k = set(), set()
        for apart, i, k in choices:
            if apart <= FAR_S and i not in used_i and k not in used_k:
                out[i] = [theirs[k][2], theirs[k][3]]
                used_i.add(i)
                used_k.add(k)
    return out


def _read(reciter: str, folder: Path):
    """Each surah's result with quran.com's file for it, where both are there."""
    reference = DATA / "reference" / "qurancom" / reciter
    for path in sorted(folder.glob("[0-9][0-9][0-9].json")):
        theirs_file = json.loads((reference / path.name).read_text(encoding="utf-8"))["audio_file"]
        yield path, json.loads(path.read_text(encoding="utf-8")), theirs_file


def _row(label: str, d: list[float]) -> str:
    e = np.array(d) * 1000
    a = np.abs(e)
    return (f"{label:<40} {e.size:>6} {np.median(e):>+7.0f} {np.median(a):>7.0f} {np.percentile(a, 90):>7.0f} "
            f"{(a <= 20).mean():>7.1%} {(a <= 50).mean():>7.1%} {(a <= 100).mean():>8.1%} {(a > 300).mean():>7.1%}")  # fmt: skip


def compare(reciter: str, folder: Path) -> None:
    kinds: dict[str, list[float]] = {k: [] for k in (
        "word start", "word start after a pause", "word start, no pause", "word end", "word end before a pause",
        "word end, no pause", "ayah start", "ayah end",
    )}  # fmt: skip
    ours_only = theirs_only = other_recording = uncounted = 0
    for path, record, theirs_file in _read(reciter, folder):
        surah, words = int(path.stem), record["words"]
        if Path(theirs_file["audio_url"]).name != Path(record["audio"]).name:
            other_recording += 1
        theirs, spans = [], {}
        for verse in theirs_file["timestamps"]:
            ayah = int(verse["verse_key"].split(":")[1])
            spans[ayah] = (verse["timestamp_from"] / 1000, verse["timestamp_to"] / 1000)
            theirs += [(ayah, int(s[0]), s[1] / 1000, s[2] / 1000) for s in verse["segments"] if len(s) == 3]
        # An ayah quran.com numbers more words in than this text has is divided otherwise there.
        mine = {}
        for w in words:
            if w["word"] > 0 and w["surah"] == surah:
                mine[w["ayah"]] = max(mine.get(w["ayah"], 0), w["word"])
        odd = {a for a, n, _, _ in theirs if n > mine.get(a, 10**6)}
        uncounted += len(odd)
        theirs = [t for t in theirs if t[0] not in odd]
        paired = _pair([w if w["surah"] == surah and w["ayah"] not in odd else {**w, "word": 0} for w in words], theirs)
        ours_only += sum(p is None and w["word"] > 0 and w["ayah"] not in odd for p, w in zip(paired, words))
        theirs_only += len({(a, n) for a, n, _, _ in theirs} - {(w["ayah"], w["word"]) for w in words if w["word"] > 0})
        for i, (w, p) in enumerate(zip(words, paired)):
            if p is None:
                continue
            after_pause = i == 0 or w["start"] - words[i - 1]["end"] >= PAUSE_S
            before_pause = i + 1 == len(words) or words[i + 1]["start"] - w["end"] >= PAUSE_S
            kinds["word start"].append(w["start"] - p[0])
            kinds["word start after a pause" if after_pause else "word start, no pause"].append(w["start"] - p[0])
            kinds["word end"].append(w["end"] - p[1])
            kinds["word end before a pause" if before_pause else "word end, no pause"].append(w["end"] - p[1])
        # An ayah read once by both: where it starts and where it ends.
        rows: dict[int, list[dict]] = {}
        for w, p in zip(words, paired):
            if p is not None:
                rows.setdefault(w["ayah"], []).append(w)
        for ayah, heard in rows.items():
            if ayah in spans and not any(w["repeat"] for w in heard):
                kinds["ayah start"].append(min(w["start"] for w in heard) - spans[ayah][0])
                kinds["ayah end"].append(max(w["end"] for w in heard) - spans[ayah][1])
        record["reference"] = {
            "source": "quran.com", "from": API.format(reciter=reciter, surah=surah), "words": paired,
            "ayahs": {str(a): list(s) for a, s in spans.items()},
        }  # fmt: skip
        path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    if other_recording:
        print(f"WARNING: {other_recording} surahs were timed from another file than the one quran.com's timings are of")
    print("the engine's time less quran.com's, in ms; bias is the median difference, the rest are of its size")
    print(f"{'':<40} {'n':>6} {'bias':>7} {'median':>7} {'p90':>7} {'<=20ms':>7} {'<=50ms':>7} {'<=100ms':>8} {'>300ms':>7}")
    for label, d in kinds.items():
        print(_row(label, d))
    print(f"\nwords the engine timed that quran.com has no segment for: {ours_only}")
    print(f"words quran.com has a segment for that the engine did not time: {theirs_only}")
    print(f"ayahs left out, numbered into more words by quran.com than by this text: {uncounted}")


def _edges(job: tuple[str, str, str]) -> dict:
    """One surah: its loudness range, and for each ayah read once how far each side's end and
    start are from where the sound stops and starts, in seconds (0 inside the fade)."""
    result, theirs_path, audio = job
    record = json.loads(Path(result).read_text(encoding="utf-8"))
    theirs_file = json.loads(Path(theirs_path).read_text(encoding="utf-8"))["audio_file"]
    env = envelope_db(decode(audio))
    lv = levels(env)
    runs = speech_runs(env, lv, min_gap_s=0.25)
    offs = np.array([(r.off_early, r.off_late) for r in runs])
    ons = np.array([(r.on_early, r.on_late) for r in runs])

    def outside(t: float, spans: np.ndarray) -> float:
        early, late = spans[np.abs(spans.mean(axis=1) - t).argmin()]
        return t - late if t > late else t - early if t < early else 0.0

    surah = int(Path(result).stem)
    mine: dict[int, list[dict]] = {}
    for w in record["words"]:
        if w["word"] > 0 and w["surah"] == surah:
            mine.setdefault(w["ayah"], []).append(w)
    rows = []
    for verse in theirs_file["timestamps"]:
        ayah = int(verse["verse_key"].split(":")[1])
        heard, segments = mine.get(ayah, []), [s for s in verse["segments"] if len(s) == 3]
        if not heard or not segments or any(w["repeat"] for w in heard) or len(runs) < 2:
            continue
        rows.append((
            outside(heard[-1]["end"], offs), outside(segments[-1][2] / 1000, offs),
            outside(heard[0]["start"], ons), outside(segments[0][1] / 1000, ons), heard[0]["start"] / (env.shape[0] * HOP_S),
        ))  # fmt: skip
    return {"surah": surah, "range": lv.loud - lv.floor, "rows": rows}


def check(reciter: str, folder: Path, audio: Path) -> None:
    from multiprocessing import Pool

    jobs = [
        (str(path), str(DATA / "reference" / "qurancom" / reciter / path.name), str(audio / f"{path.stem}.mp3"))
        for path in sorted(folder.glob("[0-9][0-9][0-9].json"))
    ]
    with Pool(3) as pool:
        done = pool.map(_edges, jobs)
    ranges = np.array([d["range"] for d in done])
    print(f"{len(done)} recordings; loud to quiet {np.median(ranges):.0f} dB at the median, {(ranges >= 30).sum()} of them 30 dB or more")
    print("experiment 2 takes its truth only from recordings of 30 dB or more; with less, a fade is harder to see the end of\n")
    header = f"{'':<44} {'n':>6} {'bias':>7} {'median':>7} {'p90':>7} {'<=20ms':>7} {'<=50ms':>7} {'<=100ms':>8} {'>300ms':>7}"
    for title, quiet in (("all recordings", 0.0), ("recordings of 30 dB or more", 30.0)):
        rows = np.array([r for d in done if d["range"] >= quiet for r in d["rows"]])
        if not rows.size:
            continue
        # An ayah whose last word neither side puts near a stop of the sound was read on into the next.
        stopped = (np.abs(rows[:, 0]) < 1.0) | (np.abs(rows[:, 1]) < 1.0)
        began = (np.abs(rows[:, 2]) < 1.0) | (np.abs(rows[:, 3]) < 1.0)
        print(f"== {title}: against where the sound stops and starts, in ms\n{header}")
        print(_row("ayah's last word ends: the engine", rows[stopped, 0]))
        print(_row("ayah's last word ends: quran.com", rows[stopped, 1]))
        print(_row("ayah's first word starts: the engine", rows[began, 2]))
        print(_row("ayah's first word starts: quran.com", rows[began, 3]))
        print("quran.com's ends, by where in the recording the ayah is:")
        for a in (0.0, 0.25, 0.5, 0.75):
            part = stopped & (rows[:, 4] >= a) & (rows[:, 4] < a + 0.25)
            if part.sum() > 20:
                print(_row(f"  {a:.0%} to {a + 0.25:.0%} of the way through", rows[part, 1]))
        print()


def show(reciter: str, folder: Path, audio: Path, title: str) -> None:
    out = DATA / "demo"
    (out / "audio").mkdir(parents=True, exist_ok=True)
    for path, record, _ in _read(reciter, folder):
        name = f"qurancom_{folder.name.removesuffix('_qurancom')}_{path.stem}"
        source, play = audio / f"{path.stem}.mp3", out / "audio" / f"{name}.flac"
        if not play.exists():
            playable(str(source), str(play))
        record.update(name=name, title=title, audio=str(source), play=str(play))
        (out / f"{name}.json").write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    print(f"in {out}: the page lists them under quran.com")


if __name__ == "__main__":
    command, reciter, *rest = sys.argv[1:]
    if command == "fetch":
        fetch(reciter)
    elif command == "compare":
        compare(reciter, Path(rest[0]))
    elif command == "check":
        check(reciter, Path(rest[0]), Path(rest[1]))
    else:
        show(reciter, Path(rest[0]), Path(rest[1]), rest[2] if len(rest) > 2 else Path(rest[0]).name)
