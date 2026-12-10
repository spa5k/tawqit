"""Experiment 2: how close are word and ayah boundaries to the signal?

Passages are the consecutive per-ayah recordings of experiment 1, joined end to end. Truth
comes from the signal, not from another aligner:

  - every ayah's first word starts where speech starts in that ayah's file, and its last word
    ends where speech stops in it;
  - wherever the reciter pauses inside an ayah, the word before the pause ends at the start
    of the silence and the word after it starts at the end of the silence.

A voice does not start or stop at an instant, so each truth is a short span (from "certainly
still speaking" to "died away") and the error is how far outside that span an estimate falls.
Most words are spoken without a pause before them, and there the signal marks the boundary
only in special cases. One is used here: a word whose first sound is a hissing consonant
(seen, sheen or sad) after a word that ends in a voiced sound. The hiss begins abruptly and
is easy to find in the upper part of the spectrum.

The edges are a truth only on recordings whose background is far under the voice. One thing
is known on every recording: the files being single ayahs, the reciter stopped between each
two. So for each reciter the report counts at how many joins of two ayahs a pause was found.

    uv run python -I experiments/exp02_align/exp02.py prepare      (once for each acoustic model)
    uv run python -I experiments/exp02_align/exp02.py evaluate [condition] [method ...]
    uv run python -I experiments/exp02_align/exp02.py tracker [condition]
"""

import os
import json
import sys
import time
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from tawqit.acoustic import FRAME_S, Acoustic
from tawqit.align import align
from tawqit.audio import SAMPLE_RATE, decode
from tawqit.augment import degrade
from tawqit.locate import Locator
from tawqit.signal import HOP, HOP_S, envelope_db, levels, speech_runs
from tawqit.text import FILLER, Corpus
from tawqit.timing import snapped, spikes
from tawqit.track import transcribe

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
# Another acoustic model with the same alphabet can be tried by naming its folder in TAWQIT_MODEL.
MODEL = Path(os.environ.get("TAWQIT_MODEL") or DATA / "vendor" / "quran-asr-tiny")
TEXT = DATA / "text" / "hafs_uthmani.json"
AUDIO = DATA / "audio" / "everyayah"
PASSAGES = DATA / "exp01" / "passages.json"
OUT = DATA / "exp02"
CACHE = OUT / "cache"  # each passage's sound and the truth read from it
SCORES = OUT / "scores" / MODEL.name  # and what one acoustic model made of it
TRUTH_PAUSE_S = 0.25
MIN_RANGE_DB = 30  # truth is read only from recordings whose background is this far under the voice
PROCS = int(os.environ.get("TAWQIT_PROCS") or 14)  # fewer on a machine that must stay cool

ALIGN_ARGS = ""  # JSON of keyword arguments for align(), for trying settings

_state: dict = {}
# Ways of turning letter marks into word edges, to set side by side; "snapped" is the engine's
# own, with the delay table of whichever acoustic model is in use (filled in by _init_eval).
METHODS: dict = {"spikes": spikes, "snapped, no delay table": snapped, "snapped": snapped}


def _init() -> None:
    _state["acoustic"] = Acoustic(MODEL / "model.int8.onnx", MODEL / "tokens.txt", threads=1)


def _prepare(job: tuple[int, dict]) -> int:
    index, passage = job
    acoustic: Acoustic = _state["acoustic"]
    signal = CACHE / f"{index:04d}.npz"
    if signal.exists():
        wave = np.load(signal)["wave"].astype(np.float32) / 32767
    else:
        waves = [
            decode(str(AUDIO / passage["reciter"] / f"{passage['surah']:03d}{a:03d}.mp3")) for a in passage["ayahs"]
        ]
        wave = np.concatenate(waves)
        env = envelope_db(wave)
        lv = levels(env)
        cuts = np.concatenate([[0], np.cumsum([w.shape[0] for w in waves])]) // HOP
        onsets, offsets, pauses = [], [], []
        for a, b in zip(cuts, cuts[1:]):
            runs = speech_runs(env[a:b], lv, min_gap_s=TRUTH_PAUSE_S)
            start = a * HOP_S
            if runs:
                onsets.append((start + runs[0].on_early, start + runs[0].on_late))
                offsets.append((start + runs[-1].off_early, start + runs[-1].off_late))
                pauses.extend(
                    (start + p.off_early, start + p.off_late, start + q.on_early, start + q.on_late)
                    for p, q in zip(runs, runs[1:])
                )
            else:
                onsets.append((np.nan, np.nan))
                offsets.append((np.nan, np.nan))
        np.savez(
            signal,
            wave=(wave * 32767).astype(np.int16),
            onsets=np.array(onsets),
            offsets=np.array(offsets),
            pauses=np.array(pauses).reshape(-1, 4),
            range_db=lv.loud - lv.floor,
        )
        wave = (wave * 32767).astype(np.int16).astype(np.float32) / 32767  # as it is read back
    np.save(SCORES / f"{index:04d}.npy", acoustic.log_probs_windowed(wave))
    return index


def prepare() -> None:
    passages = json.loads(PASSAGES.read_text())
    CACHE.mkdir(parents=True, exist_ok=True)
    SCORES.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with Pool(PROCS, initializer=_init) as pool:
        for _ in pool.imap_unordered(_prepare, list(enumerate(passages))):
            pass
    print(f"{len(passages)} passages prepared in {time.time() - started:.0f}s")


def _aligned_passage(job: tuple[int, dict]) -> dict | None:
    """Locate and align one passage with no hints; None if it lands in the wrong place."""
    index, passage = job
    corpus: Corpus = _state["corpus"]
    locator: Locator = _state["locator"]
    acoustic: Acoustic = _state["acoustic"]
    data = np.load(CACHE / f"{index:04d}.npz")
    wave = data["wave"].astype(np.float32) / 32767
    log_probs = np.load(SCORES / f"{index:04d}.npy")
    condition = _state["condition"]
    if condition != "clean":
        wave = degrade(wave, condition, np.random.default_rng(index))
        log_probs = acoustic.log_probs_windowed(wave)
    located = locator.locate(acoustic.greedy(log_probs).letters)
    surah, ayahs = passage["surah"], passage["ayahs"]
    lo = corpus.ayah_words[(surah, ayahs[0])][0]
    hi = corpus.ayah_words[(surah, ayahs[-1])][1]
    if located is None or len(located.locations) != 1:
        return None
    loc = located.locations[0]
    if loc.first_word < lo - 1 or loc.last_word > hi + 1:
        return None
    aligned = align(log_probs, corpus, loc.letter_start, loc.letter_end, **_state["align"])
    if aligned is None:
        return None
    return {
        "aligned": aligned, "wave": wave, "clean": data["wave"].astype(np.float32) / 32767,
        "onsets": data["onsets"], "offsets": data["offsets"], "pauses": data["pauses"],
        "range_db": float(data["range_db"]),
    }  # fmt: skip


def _init_eval(condition: str, variants: dict[str, dict] | None = None) -> None:
    _init()
    lead_s = _state["acoustic"].lead_s
    METHODS["snapped"] = partial(snapped, lead_s=lead_s)
    if variants is not None:
        METHODS.clear()
        METHODS.update({name: partial(snapped, lead_s=lead_s, **kw) for name, kw in variants.items()})
    _state["condition"] = condition
    _state["align"] = json.loads(ALIGN_ARGS) if ALIGN_ARGS else {}
    corpus = Corpus(TEXT)
    _state["corpus"] = corpus
    _state["locator"] = Locator(corpus)


HELD_OUT = {"Hani_Rifai_192kbps", "Khaalid_Abdullaah_al-Qahtaanee_192kbps", "Nabil_Rifa3i_48kbps", "aziz_alili_128kbps"}
SIBILANTS = "سشص"
NOISY_ENDINGS = "سشصزثفذظ"
_HISS_HOP = 40  # 2.5 ms


def hiss(wave: np.ndarray) -> np.ndarray:
    """Energy above 3.5 kHz over energy under 2 kHz, in dB, every 2.5 ms."""
    size = 256
    n = (wave.shape[0] - size) // _HISS_HOP + 1
    idx = np.arange(n)[:, None] * _HISS_HOP + np.arange(size)[None, :]
    power = np.abs(np.fft.rfft(wave[idx] * np.hanning(size), axis=1)) ** 2
    freq = np.fft.rfftfreq(size, 1 / SAMPLE_RATE)
    high = power[:, (freq >= 3500) & (freq <= 7500)].sum(axis=1)
    low = power[:, (freq >= 100) & (freq <= 2000)].sum(axis=1)
    return 10 * np.log10((high + 1e-10) / (low + 1e-10))


def hiss_onset(ratio: np.ndarray, near: float) -> float | None:
    """When the hiss nearest to `near` begins, or None if there is no clear one."""
    offset = 128 / SAMPLE_RATE  # a frame is centred half a window after its first sample
    step = _HISS_HOP / SAMPLE_RATE
    a = max(int((near - 0.25 - offset) / step), 0)
    b = min(int((near + 0.25 - offset) / step), ratio.shape[0])
    if b - a < 100:
        return None
    seg = ratio[a:b]
    lo, hi = np.percentile(seg, [15, 90])
    if hi - lo < 18:
        return None
    above = seg > (lo + hi) / 2
    padded = np.concatenate([[False], above, [False]])
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    best = None
    for s, e in zip(edges[::2], edges[1::2]):
        if e - s < 24 or s < 24:  # a hiss lasts 60 ms or more, with 60 ms of voice before it
            continue
        if np.median(seg[s - 24 : s]) > lo + 0.3 * (hi - lo):
            continue
        t = (a + s) * step + offset
        if best is None or abs(t - near) < abs(best - near):
            best = t
    return best if best is not None and abs(best - near) <= 0.15 else None


def find_hisses(al, corpus: Corpus, clean: np.ndarray) -> list[tuple[int, float]]:
    """Spoken words that begin with a hiss straight after a voiced sound, and when the hiss begins."""
    ratio = hiss(clean)
    found = []
    for i in range(1, len(al.words)):
        if al.words[i] == FILLER or al.words[i - 1] == FILLER or al.restart[i]:
            continue
        letters = corpus.words[int(al.words[i])].letters
        sound = letters[2:3] if letters.startswith("ال") else letters[:1]
        if sound and sound in SIBILANTS and corpus.words[int(al.words[i - 1])].letters[-1] not in NOISY_ENDINGS:
            onset = hiss_onset(ratio, float(al.first[i] * FRAME_S))
            if onset is not None:
                found.append((i, onset))
    return found


def _outside(t: float, early: float, late: float) -> float:
    """Signed distance from the span in which the edge truly lies; 0 inside it."""
    return float(min(t - early, 0.0) + max(t - late, 0.0))


def _errors(job: tuple[int, dict]) -> dict | None:
    """Signed boundary errors in seconds for every timing method, for one passage."""
    passage = job[1]
    corpus: Corpus = _state["corpus"]
    a = _aligned_passage(job)
    if a is None:
        return None
    al = a["aligned"]
    words, first, last = al.words, al.first, al.last
    surah = passage["surah"]
    # A repeated word is spoken more than once: an ayah starts at the first time its first
    # word is spoken and ends at the last time its last word is.
    first_time: dict[int, int] = {}
    last_time: dict[int, int] = {}
    for i, w in enumerate(words):
        if w != FILLER:
            first_time.setdefault(int(w), i)
            last_time[int(w)] = i
    out: dict = {
        "reciter": passage["reciter"], "methods": {}, "pause_unplaced": 0, "pauses": 0, "words": int(len(words)),
        "restarts": int(al.restart.sum()), "range_db": a["range_db"],
    }  # fmt: skip
    out["start_width"] = [float(b - a_) for a_, b in a["onsets"] if not np.isnan(a_)] + [float(r[3] - r[2]) for r in a["pauses"]]
    out["end_width"] = [float(b - a_) for a_, b in a["offsets"] if not np.isnan(a_)] + [float(r[1] - r[0]) for r in a["pauses"]]

    # Which pair of neighbouring spoken words straddles each pause: judged from the letter
    # frames alone, so it is the same for every timing method.
    pause_pairs = []
    for row in a["pauses"]:
        s0, s1 = row[1], row[2]
        gap_lo = (last[:-1] + 1) * FRAME_S
        gap_hi = first[1:] * FRAME_S
        overlap = np.minimum(gap_hi, s1) - np.maximum(gap_lo, s0)
        i = int(overlap.argmax())
        out["pauses"] += 1
        if overlap[i] < 0.5 * (s1 - s0):
            out["pause_unplaced"] += 1
            continue
        pause_pairs.append((i, row))

    hisses = find_hisses(al, corpus, a["clean"])

    for name, method in METHODS.items():
        starts, ends = method(a["wave"], al, corpus)
        errors = {"ayah_start": [], "ayah_end": [], "pause_end": [], "pause_start": []}
        for k, ayah in enumerate(passage["ayahs"]):
            w0, w1 = corpus.ayah_words[(surah, ayah)]
            if w0 in first_time and al.whole[first_time[w0]] and not np.isnan(a["onsets"][k, 0]):
                errors["ayah_start"].append(_outside(starts[first_time[w0]], *a["onsets"][k]))
            if w1 in last_time and al.whole[last_time[w1]] and not np.isnan(a["offsets"][k, 0]):
                errors["ayah_end"].append(_outside(ends[last_time[w1]], *a["offsets"][k]))
        for i, row in pause_pairs:
            errors["pause_end"].append(_outside(ends[i], row[0], row[1]))
            errors["pause_start"].append(_outside(starts[i + 1], row[2], row[3]))
        ayah_of = [None if w == FILLER else (corpus.words[int(w)].surah, corpus.words[int(w)].ayah) for w in words]
        errors["between"] = [bool(starts[i] - ends[i - 1] > 0.05) for i in range(1, len(words)) if ayah_of[i] and ayah_of[i - 1] and ayah_of[i] != ayah_of[i - 1]]
        errors["hiss_start"] = [float(starts[i] - t) for i, t in hisses if starts[i] == ends[i - 1]]
        errors["hiss_start_held_out"] = errors["hiss_start"] if passage["reciter"] in HELD_OUT else []
        out["methods"][name] = errors
    return out


def _row(label: str, e: np.ndarray) -> str:
    if e.size == 0:
        return f"{label:<34} (none)"
    a = np.abs(e)
    return (
        f"{label:<34} {e.size:>5} {np.median(e) * 1000:>+7.0f} {np.median(a) * 1000:>7.0f} "
        f"{np.percentile(a, 90) * 1000:>7.0f} {(a <= 0.02).mean():>7.1%} {(a <= 0.05).mean():>7.1%} "
        f"{(a <= 0.1).mean():>7.1%} {(a > 0.3).mean():>7.1%}"
    )


def evaluate(condition: str, only: list[str]) -> None:
    passages = json.loads(PASSAGES.read_text())
    audit = json.loads((DATA / "exp01" / "audit.json").read_text())
    bad = {(a["reciter"], a["surah"]) for a in audit if a["error"] > 0.5}
    jobs = [(i, p) for i, p in enumerate(passages) if (p["reciter"], p["surah"]) not in bad]
    with Pool(PROCS, initializer=_init_eval, initargs=(condition,)) as pool:
        results = pool.map(_errors, jobs)
    aligned = [r for r in results if r is not None]
    kept = [r for r in aligned if r["range_db"] >= MIN_RANGE_DB]
    print(f"background at least {MIN_RANGE_DB} dB under the voice, so usable as truth, by reciter:")
    for reciter in sorted({r["reciter"] for r in aligned}):
        mine = [r for r in aligned if r["reciter"] == reciter]
        print(
            f"  {reciter:<40} {sum(r['range_db'] >= MIN_RANGE_DB for r in mine):>3} of {len(mine):>3} passages, "
            f"median range {np.median([r['range_db'] for r in mine]):.0f} dB, "
            f"{sum(r['restarts'] for r in mine)} repeats found in {sum(r['words'] for r in mine)} words"
        )
    pauses = sum(r["pauses"] for r in kept)
    unplaced = sum(r["pause_unplaced"] for r in kept)
    print(f"condition: {condition} (truth is always taken from the clean audio)")
    print(f"{len(kept)} of {len(jobs)} passages located and aligned, {sum(r['words'] for r in kept)} words")
    print(f"{pauses} pauses inside ayahs, {unplaced} of them not between two words according to the alignment")
    for key, label in [("start_width", "starts"), ("end_width", "ends")]:
        w = np.array([v for r in kept for v in r[key]]) * 1000
        print(f"truth span for {label}: median {np.median(w):.0f} ms wide, p90 {np.percentile(w, 90):.0f} ms")
    header = f"{'':<34} {'n':>5} {'bias':>7} {'median':>7} {'p90':>7} {'<=20ms':>7} {'<=50ms':>7} {'<=100ms':>7} {'>300ms':>7}"
    names = [n for n in METHODS if not only or n in only]
    for kind, title in [
        ("ayah_start", "ayah start (first word starts)"),
        ("ayah_end", "ayah end (last word ends)"),
        ("pause_start", "word start after a pause"),
        ("pause_end", "word end before a pause"),
        ("hiss_start", "word start with no pause before it (hissing first sound only)"),
        ("hiss_start_held_out", "the same, only the four reciters the delay table was not made from"),
    ]:
        print(f"\n== {title}; error in ms, bias is the median signed error\n{header}")
        for name in names:
            pool = aligned if kind.startswith("hiss") else kept  # a hiss can be found on any recording
            e = np.array([x for r in pool for x in r["methods"][name][kind]])
            print(_row(name, e))
    print("\n== joins of two ayahs at which a pause was found (the files are single ayahs, so there is one at each), by reciter")
    reciters = sorted({r["reciter"] for r in aligned}, key=lambda x: -np.median([r["range_db"] for r in aligned if r["reciter"] == x]))
    print(f"{'':<34} " + " ".join(f"{x[:14]:>14}" for x in reciters))
    print(f"{'loud to quiet, dB':<34} " + " ".join(f"{np.median([r['range_db'] for r in aligned if r['reciter'] == x]):>14.0f}" for x in reciters))
    for name in names:
        if name == "spikes":
            continue  # it leaves a gap after every word
        cells = [[f for r in aligned if r["reciter"] == x for f in r["methods"][name]["between"]] for x in reciters]
        print(f"{name:<34} " + " ".join(f"{f'{sum(c)} of {len(c)}':>14}" for c in cells))
    if len(names) == 1:
        name = names[0]
        print(f"\n== {name}, word start with no pause before it, by reciter\n{header}")
        for reciter in sorted({r["reciter"] for r in kept}):
            e = np.array([x for r in aligned if r["reciter"] == reciter for x in r["methods"][name]["hiss_start"]])
            print(_row(reciter[:34], e))


def _tracked(job: tuple[int, dict]) -> dict:
    """One passage through the whole-recording tracker, which is told nothing about it."""
    index, passage = job
    corpus: Corpus = _state["corpus"]
    data = np.load(CACHE / f"{index:04d}.npz")
    wave = data["wave"].astype(np.float32) / 32767
    condition = _state["condition"]
    if condition != "clean":
        wave = degrade(wave, condition, np.random.default_rng(index))
    result = transcribe(wave, _state["acoustic"], corpus, _state["locator"])
    words = [w for w in result.words if w.word > 0]
    surah = passage["surah"]
    expected = {
        (surah, ayah, k + 1)
        for ayah in passage["ayahs"]
        for k in range(corpus.ayah_words[(surah, ayah)][1] - corpus.ayah_words[(surah, ayah)][0] + 1)
    }
    heard = {(w.surah, w.ayah, w.word) for w in words}
    first: dict = {}
    last: dict = {}
    for w in words:
        first.setdefault((w.surah, w.ayah, w.word), w)
        last[(w.surah, w.ayah, w.word)] = w
    errors: dict[str, list[float]] = {"ayah_start": [], "ayah_end": [], "pause_start": [], "pause_end": []}
    usable = float(data["range_db"]) >= MIN_RANGE_DB
    if usable:
        for k, ayah in enumerate(passage["ayahs"]):
            n = corpus.ayah_words[(surah, ayah)][1] - corpus.ayah_words[(surah, ayah)][0] + 1
            if (surah, ayah, 1) in first and not np.isnan(data["onsets"][k, 0]):
                errors["ayah_start"].append(_outside(first[(surah, ayah, 1)].start, *data["onsets"][k]))
            if (surah, ayah, n) in last and not np.isnan(data["offsets"][k, 0]):
                errors["ayah_end"].append(_outside(last[(surah, ayah, n)].end, *data["offsets"][k]))
        starts = np.array([w.start for w in words])
        for row in data["pauses"]:
            i = int(np.searchsorted(starts, (row[1] + row[2]) / 2)) - 1
            if 0 <= i < len(words) - 1:
                errors["pause_end"].append(_outside(words[i].end, row[0], row[1]))
                errors["pause_start"].append(_outside(words[i + 1].start, row[2], row[3]))
    ayahs_whole = sum(
        all((surah, ayah, k + 1) in heard for k in range(corpus.ayah_words[(surah, ayah)][1] - corpus.ayah_words[(surah, ayah)][0] + 1))
        for ayah in passage["ayahs"]
    )
    return {
        "reciter": passage["reciter"], "errors": errors, "expected": len(expected), "found": len(expected & heard),
        "stray": len(heard - expected), "ayahs": len(passage["ayahs"]), "ayahs_whole": ayahs_whole,
        "unplaced": sum(p.words == 0 for p in result.pieces), "pieces": len(result.pieces),
        "confidence": [w.confidence for w in words if (w.surah, w.ayah, w.word) in expected],
        "stray_confidence": [w.confidence for w in words if (w.surah, w.ayah, w.word) not in expected],
    }  # fmt: skip


def tracker(condition: str) -> None:
    """The same truth, but through the whole-recording tracker with no hints at all."""
    passages = json.loads(PASSAGES.read_text())
    audit = json.loads((DATA / "exp01" / "audit.json").read_text())
    bad = {(a["reciter"], a["surah"]) for a in audit if a["error"] > 0.5}
    jobs = [(i, p) for i, p in enumerate(passages) if (p["reciter"], p["surah"]) not in bad]
    with Pool(PROCS, initializer=_init_eval, initargs=(condition,)) as pool:
        done = pool.map(_tracked, jobs)
    expected, found = sum(r["expected"] for r in done), sum(r["found"] for r in done)
    ayahs, whole = sum(r["ayahs"] for r in done), sum(r["ayahs_whole"] for r in done)
    print(f"condition: {condition}; {len(done)} passages, each given to the tracker with no hints")
    print(f"words found: {found} of {expected} ({found / expected:.2%}); words reported that are not in the passage: {sum(r['stray'] for r in done)}")
    print(f"ayahs with every word found: {whole} of {ayahs} ({whole / ayahs:.2%})")
    print(f"pieces with no Quran found in them: {sum(r['unplaced'] for r in done)} of {sum(r['pieces'] for r in done)}")
    conf = np.array([c for r in done for c in r["confidence"]])
    print("confidence of right words, percentiles 0.1/1/5/50:", np.round(np.percentile(conf, [0.1, 1, 5, 50]), 2))
    print(f"right words the model was unsure of (confidence under 0.5): {(conf < 0.5).mean():.2%}")
    print("confidence of words not in the passage:", np.round(sorted(c for r in done for c in r["stray_confidence"]), 2))
    header = f"{'':<34} {'n':>5} {'bias':>7} {'median':>7} {'p90':>7} {'<=20ms':>7} {'<=50ms':>7} {'<=100ms':>7} {'>300ms':>7}"
    print(f"\nboundary error in ms, on the recordings quiet enough to give a truth\n{header}")
    for kind, title in [
        ("ayah_start", "ayah start"), ("ayah_end", "ayah end"),
        ("pause_start", "word start after a pause"), ("pause_end", "word end before a pause"),
    ]:  # fmt: skip
        print(_row(title, np.array([x for r in done for x in r["errors"][kind]])))


def sweep(conditions: list[str]) -> None:
    """One line per condition and setting, pooling the four kinds of edge: for trying settings."""
    variants = {
        "level .08": {},
        "level .12": {"level": 0.12},
        "level .08, sounds of 60 ms up": {"min_run_s": 0.06},
        "level .08, silences of 100 ms up": {"min_gap_s": 0.1},
        "level .08, silences of 250 ms up": {"min_gap_s": 0.25},
    }
    passages = json.loads(PASSAGES.read_text())
    jobs = list(enumerate(passages))
    print(f"{'condition':<8} {'setting':<30} {'n':>5} {'<=20ms':>7} {'<=50ms':>7} {'>300ms':>7}   starts <=20  ends <=20")
    for condition in conditions:
        with Pool(PROCS, initializer=_init_eval, initargs=(condition, variants)) as pool:
            kept = [r for r in pool.map(_errors, jobs) if r is not None and r["range_db"] >= MIN_RANGE_DB]
        for name in variants:
            m = [r["methods"][name] for r in kept]
            s = np.abs(np.array([x for r in m for k in ("ayah_start", "pause_start") for x in r[k]]))
            e = np.abs(np.array([x for r in m for k in ("ayah_end", "pause_end") for x in r[k]]))
            a = np.concatenate([s, e])
            print(
                f"{condition:<8} {name:<30} {a.size:>5} {(a <= 0.02).mean():>7.1%} {(a <= 0.05).mean():>7.1%} "
                f"{(a > 0.3).mean():>7.1%}   {(s <= 0.02).mean():>10.1%} {(e <= 0.02).mean():>10.1%}"
            )


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare()
    elif sys.argv[1] == "tracker":
        tracker(sys.argv[2] if len(sys.argv) > 2 else "clean")
    elif sys.argv[1] == "sweep":
        sweep(sys.argv[2:])
    else:
        evaluate(sys.argv[2] if len(sys.argv) > 2 else "clean", sys.argv[3:])
