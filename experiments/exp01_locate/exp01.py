"""Experiment 1: can a small letter model plus exhaustive text search locate arbitrary clips?

Passages are consecutive per-ayah recordings from reciters the acoustic model did not train
on, so the ayah boundaries inside each passage are known exactly. Random crops (which start
and stop mid-ayah) are degraded in several ways, recognised, and searched for in the whole
Quran with no hint of surah or ayah.

    uv run python -I experiments/exp01_locate/exp01.py fetch
    uv run python -I experiments/exp01_locate/exp01.py run
    uv run python -I experiments/exp01_locate/exp01.py report
"""

import json
import os
import random
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from tawqit.acoustic import Acoustic
from tawqit.audio import SAMPLE_RATE, decode
from tawqit.augment import CONDITIONS, degrade
from tawqit.locate import Locator
from tawqit.text import Corpus

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
# Another acoustic model with the same alphabet can be tried by naming its folder in TAWQIT_MODEL;
# its results are kept apart from quran-asr-tiny's.
MODEL = Path(os.environ.get("TAWQIT_MODEL") or DATA / "vendor" / "quran-asr-tiny")
PROCS = int(os.environ.get("TAWQIT_PROCS") or 14)  # fewer on a machine that must stay cool
TEXT = DATA / "text" / "hafs_uthmani.json"
AUDIO = DATA / "audio" / "everyayah"
OUT = DATA / "exp01"
RESULTS = OUT / ("results.jsonl" if MODEL.name == "quran-asr-tiny" else f"results.{MODEL.name}.jsonl")

# None of these folders is in quran-asr-tiny's training list (code/config/full.yaml). The first
# two are its own held-out test reciters at another bitrate; the rest it never saw at all.
RECITERS = [
    "Hani_Rifai_192kbps",
    "Ibrahim_Akhdar_32kbps",
    "Muhsin_Al_Qasim_192kbps",
    "Khaalid_Abdullaah_al-Qahtaanee_192kbps",
    "Nabil_Rifa3i_48kbps",
    "aziz_alili_128kbps",
    "mahmoud_ali_al_banna_32kbps",
    "Parhizgar_48kbps",
]
PASSAGES_PER_RECITER = 30
TARGET_S = 45.0
MAX_AYAHS = 12
DURATIONS = [3, 5, 10, 20, 30]
SEED = 20261202


# ---------------------------------------------------------------- fetch


def _ayah_file(reciter: str, surah: int, ayah: int) -> Path | None:
    path = AUDIO / reciter / f"{surah:03d}{ayah:03d}.mp3"
    if path.exists() and path.stat().st_size > 0:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://everyayah.com/data/{reciter}/{surah:03d}{ayah:03d}.mp3"
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "research-client"})
            with urllib.request.urlopen(req, timeout=60) as r:
                body = r.read()
            if body:
                path.write_bytes(body)
                time.sleep(0.2)
                return path
        except Exception:
            time.sleep(1 + attempt)
    return None


def _fetch_reciter(args: tuple[str, list[tuple[int, int]], dict[int, int]]) -> list[dict]:
    reciter, starts, ayah_count = args
    passages = []
    for surah, start in starts:
        ayahs: list[int] = []
        durations: list[float] = []

        def add(ayah: int, front: bool = False) -> bool:
            path = _ayah_file(reciter, surah, ayah)
            if path is None:
                return False
            try:
                seconds = decode(str(path)).shape[0] / SAMPLE_RATE
            except RuntimeError:
                return False
            if seconds < 0.3:
                return False
            if front:
                ayahs.insert(0, ayah)
                durations.insert(0, seconds)
            else:
                ayahs.append(ayah)
                durations.append(seconds)
            return True

        ayah = start
        while ayah <= ayah_count[surah] and sum(durations) < TARGET_S and len(ayahs) < MAX_AYAHS:
            if not add(ayah):
                break
            ayah += 1
        ayah = start - 1
        while ayah >= 1 and ayahs and sum(durations) < TARGET_S and len(ayahs) < MAX_AYAHS:
            if not add(ayah, front=True):
                break
            ayah -= 1
        if ayahs and sum(durations) >= 5:
            passages.append({"reciter": reciter, "surah": surah, "ayahs": ayahs, "durations": durations})
    print(f"{reciter}: {len(passages)} passages", flush=True)
    return passages


def fetch() -> None:
    corpus = Corpus(TEXT)
    ayah_count: dict[int, int] = {}
    for surah, ayah in corpus.ayah_words:
        ayah_count[surah] = max(ayah_count.get(surah, 0), ayah)
    keys = sorted(corpus.ayah_words)
    rng = random.Random(SEED)
    jobs = [(r, [rng.choice(keys) for _ in range(PASSAGES_PER_RECITER)], ayah_count) for r in RECITERS]
    with ThreadPoolExecutor(len(RECITERS)) as pool:
        passages = [p for group in pool.map(_fetch_reciter, jobs) for p in group]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "passages.json").write_text(json.dumps(passages))
    total = sum(sum(p["durations"]) for p in passages)
    print(f"{len(passages)} passages, {total / 60:.1f} minutes")


# ---------------------------------------------------------------- run

_state: dict = {}


def _init() -> None:
    corpus = Corpus(TEXT)
    _state["corpus"] = corpus
    _state["locator"] = Locator(corpus)
    _state["acoustic"] = Acoustic(MODEL / "model.int8.onnx", MODEL / "tokens.txt", threads=1)


def _run_passage(job: tuple[int, dict]) -> list[dict]:
    index, passage = job
    corpus: Corpus = _state["corpus"]
    locator: Locator = _state["locator"]
    acoustic: Acoustic = _state["acoustic"]
    rng = np.random.default_rng(SEED + index)
    waves = [
        decode(str(AUDIO / passage["reciter"] / f"{passage['surah']:03d}{a:03d}.mp3")) for a in passage["ayahs"]
    ]
    wave = np.concatenate(waves)
    edges = np.concatenate([[0], np.cumsum([w.shape[0] for w in waves])]) / SAMPLE_RATE
    total = wave.shape[0] / SAMPLE_RATE
    rows = []
    for duration in DURATIONS:
        if total < duration:
            continue
        t0 = float(rng.uniform(0, total - duration))
        t1 = t0 + duration
        clip = wave[int(t0 * SAMPLE_RATE) : int(t1 * SAMPLE_RATE)]
        overlapped, inside = [], []
        for k, ayah in enumerate(passage["ayahs"]):
            overlap = min(t1, edges[k + 1]) - max(t0, edges[k])
            if overlap > 0.05:
                overlapped.append(ayah)
            if edges[k] >= t0 and edges[k + 1] <= t1:
                inside.append(ayah)
        surah = passage["surah"]
        allowed = (corpus.ayah_words[(surah, overlapped[0])][0], corpus.ayah_words[(surah, overlapped[-1])][1])
        required = (
            (corpus.ayah_words[(surah, inside[0])][0], corpus.ayah_words[(surah, inside[-1])][1]) if inside else None
        )
        for condition in CONDITIONS:
            audio = degrade(clip, condition, rng)
            started = time.perf_counter()
            log_probs = acoustic.log_probs_windowed(audio)
            greedy = acoustic.greedy(log_probs)
            acoustic_ms = (time.perf_counter() - started) * 1000
            started = time.perf_counter()
            located = locator.locate(greedy.letters)
            search_ms = (time.perf_counter() - started) * 1000
            rows.append({
                "reciter": passage["reciter"], "surah": surah, "duration": duration, "condition": condition,
                "allowed": allowed, "required": required,
                "letters": len(greedy.letters),
                "letter_confidence": float(greedy.confidence.mean()) if greedy.confidence.size else None,
                "score": located.score if located else None,
                "runner_up": located.runner_up if located else None,
                "locations": [(loc.first_word, loc.last_word) for loc in located.locations[:50]] if located else [],
                "acoustic_ms": acoustic_ms, "search_ms": search_ms,
            })  # fmt: skip
    return rows


def run() -> None:
    passages = json.loads((OUT / "passages.json").read_text())
    started = time.time()
    with Pool(PROCS, initializer=_init) as pool, RESULTS.open("w") as out:
        clips = 0
        for done, rows in enumerate(pool.imap_unordered(_run_passage, list(enumerate(passages))), start=1):
            for row in rows:
                out.write(json.dumps(row) + "\n")
            clips += len(rows)
            if done % 40 == 0:
                print(f"{done}/{len(passages)} passages, {clips} clips, {time.time() - started:.0f}s", flush=True)
    print(f"{clips} clips in {time.time() - started:.0f}s")


# ---------------------------------------------------------------- report


def _placed(location: list[int], row: dict) -> bool:
    """The location lies within the ayahs the clip touches (one word of slack at each edge)."""
    lo, hi = row["allowed"]
    return lo - 1 <= location[0] and location[1] <= hi + 1


def _complete(location: list[int], row: dict) -> bool:
    """The location spans every ayah the clip holds whole."""
    if row["required"] is None:
        return True
    need_first, need_last = row["required"]
    return location[0] <= need_first + 1 and location[1] >= need_last - 1


def _outcome(row: dict) -> str:
    locations = row["locations"]
    if not locations:
        return "none"
    if len(locations) > 1:
        return "tied" if any(_placed(loc, row) for loc in locations) else "wrong"
    if not _placed(locations[0], row):
        return "wrong"
    return "right" if _complete(locations[0], row) else "partial"


def _table(rows: list[dict], key: str, order: list) -> None:
    print(f"\n{key:>10} {'clips':>6} {'right':>7} {'right, partial':>15} {'tied':>6} {'wrong':>6} {'no answer':>10}")
    for value in order:
        group = [_outcome(r) for r in rows if r[key] == value]
        if not group:
            continue
        share = {k: group.count(k) / len(group) for k in ("right", "partial", "tied", "wrong", "none")}
        label = str(value)[:26]
        print(
            f"{label:>10} {len(group):>6} {share['right']:>7.1%} {share['partial']:>15.1%} "
            f"{share['tied']:>6.1%} {share['wrong']:>6.1%} {share['none']:>10.1%}"
        )


def report() -> None:
    rows = [json.loads(line) for line in RESULTS.open()]
    audit_path = OUT / "audit.json"
    if audit_path.exists():
        # Passages built from a source file that does not hold the ayah its name says.
        bad = {(a["reciter"], a["surah"]) for a in json.loads(audit_path.read_text()) if a["error"] > 0.5}
        kept = [r for r in rows if (r["reciter"], r["surah"]) not in bad]
        print(f"dropped {len(rows) - len(kept)} clips cut from mislabelled source files: {sorted(bad)}")
        rows = kept
    print(f"{len(rows)} clips, {len({r['reciter'] for r in rows})} reciters")
    print("right: one answer, in the right place, spanning the clip. partial: right place, part of the clip.")
    print("tied: several equal answers, the true one among them. wrong: placed somewhere else.")
    for condition in CONDITIONS:
        print(f"\n===== {condition}")
        _table([r for r in rows if r["condition"] == condition], "duration", DURATIONS)
    print("\n===== clips of 10 s and longer, by condition")
    _table([r for r in rows if r["duration"] >= 10], "condition", CONDITIONS)
    print("\n===== clips of 10 s and longer, by reciter")
    _table([r for r in rows if r["duration"] >= 10], "reciter", RECITERS)

    print("\n===== refusing when unsure: answer only with one location, a minimum score and a margin")
    print(f"{'clips':>8} {'min score':>10} {'min margin':>11} {'answered':>9} {'wrong among answered':>21}")
    for label, group in [("3-5 s", [r for r in rows if r["duration"] < 10]), (">=10 s", [r for r in rows if r["duration"] >= 10])]:
        for min_score, min_margin in [(0.0, 0.0), (0.7, 0.1), (0.8, 0.2), (0.9, 0.3)]:
            answered = [
                r for r in group
                if len(r["locations"]) == 1 and r["score"] >= min_score and r["score"] - r["runner_up"] >= min_margin
            ]  # fmt: skip
            wrong = sum(1 for r in answered if not _placed(r["locations"][0], r))
            print(
                f"{label:>8} {min_score:>10} {min_margin:>11} {len(answered) / len(group):>9.1%} "
                f"{wrong / max(1, len(answered)):>21.2%}"
            )

    acoustic = np.array([r["acoustic_ms"] for r in rows])
    search = np.array([r["search_ms"] for r in rows])
    audio_s = sum(r["duration"] for r in rows)
    print(f"\nacoustic pass: {audio_s / (acoustic.sum() / 1000):.0f}x real time on one core")
    print(f"search: median {np.median(search):.1f} ms, p95 {np.percentile(search, 95):.1f} ms per clip")


if __name__ == "__main__":
    {"fetch": fetch, "run": run, "report": report}[sys.argv[1]]()
