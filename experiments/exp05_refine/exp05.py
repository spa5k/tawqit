"""Experiment 5: does a phone-level aligner inside each breath group sharpen the timing?

The 238 test passages go through the tracker with no hints, are cut into breath groups, and
each group is timed by the Montreal Forced Aligner (tools/mfa_modal.py). Before and after are
compared against the one landmark the signal gives inside running speech: the moment a hissing
consonant (seen, sheen, sad) begins after a voiced sound. That is checked at the start of a
word and, for letters, inside a word.

    uv run python -I experiments/exp05_refine/exp05.py prepare
    modal run tools/mfa_modal.py --corpus data/exp05/corpus --out data/exp05/mfa.json --run exp05
    uv run python -I experiments/exp05_refine/exp05.py evaluate
"""

import copy
import json
import shutil
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp02_align"))
import exp02  # noqa: E402
from tawqit import refine  # noqa: E402
from tawqit.cli import rows  # noqa: E402
from tawqit.letters import Tajweed, _key, letters  # noqa: E402
from tawqit.signal import activity  # noqa: E402
from tawqit.track import transcribe  # noqa: E402

DATA = exp02.DATA
# quran-asr-tiny's run is in data/exp05; another model's (TAWQIT_MODEL) in a folder of its own.
OUT = DATA / ("exp05" if exp02.MODEL.name == "quran-asr-tiny" else f"exp05_{exp02.MODEL.name}")
REFERENCE = DATA / "text" / "quran-transcript" / "uthmani.xml"


def _track(job: tuple[int, dict]) -> tuple[int, str, list[dict], list[dict]]:
    index, passage = job
    corpus = exp02._state["corpus"]
    wave = np.load(exp02.CACHE / f"{index:04d}.npz")["wave"].astype(np.float32) / 32767
    words = rows(transcribe(wave, exp02._state["acoustic"], corpus, exp02._state["locator"]), corpus, None)
    groups = refine.prepare(passage["reciter"], words, wave, exp02._state["reference"], corpus, OUT / "corpus", f"{index:04d}_")
    return index, passage["reciter"], words, groups


def _init() -> None:
    exp02._init_eval("clean")
    exp02._state["reference"] = refine.reference_words(REFERENCE)


def _jobs() -> list[tuple[int, dict]]:
    passages = json.loads(exp02.PASSAGES.read_text())
    audit = json.loads((DATA / "exp01" / "audit.json").read_text())
    bad = {(a["reciter"], a["surah"]) for a in audit if a["error"] > 0.5}
    return [(i, p) for i, p in enumerate(passages) if (p["reciter"], p["surah"]) not in bad]


def prepare() -> None:
    shutil.rmtree(OUT / "corpus", ignore_errors=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with Pool(exp02.PROCS, initializer=_init) as pool:
        done = pool.map(_track, _jobs())
    tracked = {str(i): {"reciter": r, "words": w, "groups": g} for i, r, w, g in done}
    (OUT / "tracked.json").write_text(json.dumps(tracked, ensure_ascii=False), encoding="utf-8")
    print(f"{len(done)} passages, {sum(len(v['words']) for v in tracked.values())} words, {sum(len(v['groups']) for v in tracked.values())} breath groups")


def _row(label: str, errors: list[float], asked: int) -> str:
    e = np.array(errors)
    a = np.abs(e)
    return (
        f"{label:<26} {asked:>6} {e.size / asked:>8.1%} {np.median(e) * 1000:>+7.0f} {np.median(a) * 1000:>7.0f} "
        f"{np.percentile(a, 90) * 1000:>7.0f} {(a <= 0.02).mean():>7.1%} {(a <= 0.05).mean():>7.1%}"
    )


def evaluate() -> None:
    tracked = json.loads((OUT / "tracked.json").read_text(encoding="utf-8"))
    passages = json.loads(exp02.PASSAGES.read_text())
    corpus = exp02.Corpus(exp02.TEXT)
    tajweed = Tajweed(DATA / "vendor" / "quran-tajweed")
    aligned = json.loads((OUT / "mfa.json").read_text(encoding="utf-8"))["files"]
    edge_errors = {name: {"ayah start": [], "ayah end": []} for name in ("before", "after, edges kept", "after")}
    word_errors = {"before": [], "after": []}
    letter_errors = {"before": [], "after": []}
    asked = {"word": 0, "letter": 0}
    moved = []
    totals = {"refined": 0, "left as they were": 0, "boundaries left to the engine": 0}
    for index, entry in tracked.items():
        before = entry["words"]
        for w in before:
            w["rules"] = tajweed.rules(w["surah"], w["ayah"], w["word"], w["text"]) if w["word"] else []
        after = copy.deepcopy(before)
        cache = np.load(exp02.CACHE / f"{int(index):04d}.npz")
        clean = cache["wave"].astype(np.float32) / 32767
        for k, v in refine.merge(after, entry["groups"], aligned, activity(clean)).items():
            totals[k] += v
        kept = copy.deepcopy(before)
        refine.merge(kept, entry["groups"], aligned)
        if float(cache["range_db"]) >= exp02.MIN_RANGE_DB:
            passage = passages[int(index)]
            for name, version in (("before", before), ("after, edges kept", kept), ("after", after)):
                first: dict = {}
                last: dict = {}
                for w in version:
                    first.setdefault((w["ayah"], w["word"]), w)
                    last[(w["ayah"], w["word"])] = w
                for k, ayah in enumerate(passage["ayahs"]):
                    w0, w1 = corpus.ayah_words[(passage["surah"], ayah)]
                    if (ayah, 1) in first and not np.isnan(cache["onsets"][k, 0]):
                        edge_errors[name]["ayah start"].append(exp02._outside(first[(ayah, 1)]["start"], *cache["onsets"][k]))
                    if (ayah, w1 - w0 + 1) in last and not np.isnan(cache["offsets"][k, 0]):
                        edge_errors[name]["ayah end"].append(exp02._outside(last[(ayah, w1 - w0 + 1)]["end"], *cache["offsets"][k]))
        ratio = exp02.hiss(clean)
        for i, (b, a) in enumerate(zip(before, after)):
            if not a.get("fine") or not b["word"]:
                continue
            keys = [_key(u) for u in letters(b["text"])]
            if len(keys) != len(b["letters"]) or len(keys) != len(a["letters"]):
                continue
            joined = i > 0 and b["start"] == before[i - 1]["end"] and before[i - 1]["word"]
            if joined:
                moved.append(a["start"] - b["start"])
            for k, key in enumerate(keys):
                if key not in exp02.SIBILANTS:
                    continue
                if k == 0 or (k == 2 and keys[:2] == ["ا", "ل"]):
                    # The word's first sound; it must follow a voiced sound with no pause.
                    if not joined or _key(letters(before[i - 1]["text"])[-1]) in exp02.NOISY_ENDINGS:
                        continue
                    kind, errors, times = "word", word_errors, (b["start"], a["start"])
                elif keys[k - 1] not in exp02.NOISY_ENDINGS:
                    kind, errors, times = "letter", letter_errors, (b["letters"][k], a["letters"][k])
                else:
                    continue
                asked[kind] += 1
                for name, t in zip(("before", "after"), times):
                    onset = exp02.hiss_onset(ratio, t)
                    if onset is not None:
                        errors[name].append(t - onset)
    print(f"words refined: {totals['refined']}; left as they were because the aligner gave no usable answer: {totals['left as they were']}")
    print(f"word boundaries where the aligner was far from what the engine heard, and the engine's was kept: {totals['boundaries left to the engine']} of {len(moved)}")
    m = np.abs(np.array(moved))
    print(f"unpaused word starts moved by the refinement: median {np.median(m) * 1000:.0f} ms, over 100 ms {(m > 0.1).mean():.1%}, over 300 ms {(m > 0.3).mean():.1%}")
    print("\n== ayah edges against the signal, on the recordings quiet enough to give a truth; error in ms")
    print(f"{'':<34} {'n':>5} {'bias':>7} {'median':>7} {'p90':>7} {'<=20ms':>7} {'<=50ms':>7} {'<=100ms':>7} {'>300ms':>7}")
    for kind in ("ayah start", "ayah end"):
        for name, label in (("before", "engine alone"), ("after, edges kept", "refined, engine's edges kept"), ("after", "refined, edges second-guessed")):
            print(exp02._row(f"{kind}: {label}"[:34], np.array(edge_errors[name][kind])))
    header = f"{'':<26} {'asked':>6} {'found':>8} {'bias':>7} {'median':>7} {'p90':>7} {'<=20ms':>7} {'<=50ms':>7}"
    print("\nA hiss is looked for within 150 ms of each estimate, so \"found\" falls when an estimate is far off.")
    for title, errors, n in [
        ("word start with no pause before it, hissing first sound", word_errors, asked["word"]),
        ("letter start inside a word, hissing letter after a voiced one", letter_errors, asked["letter"]),
    ]:
        print(f"\n== {title}; error in ms\n{header}")
        print(_row("engine alone", errors["before"], n))
        print(_row("with phone-level refinement", errors["after"], n))


if __name__ == "__main__":
    {"prepare": prepare, "evaluate": evaluate}[sys.argv[1]]()
