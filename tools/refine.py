"""Refine the timing of the recordings in data/demo/ with a phone-level aligner.

    uv run python tools/refine.py prepare        # cut breath groups into data/refine/corpus/
    uv run python tools/mfa_local.py             # align them on this machine, or
    modal run tools/mfa_modal.py --corpus data/refine/corpus --out data/refine/mfa.json
    uv run python tools/refine.py merge          # fold the answer into data/demo/*.json

`prepare NAME ...` and `mfa_local.py NAME ...` do only the recordings named and leave the
others' breath groups and answers as they are.

Running `tawqit` on a recording again discards its refinement; repeat the three steps.

A recording that `tawqit` was given marks for (`--marks`) has the joins the signal shows moved
to them again after the merge, since there the marks are the more exact (tawqit/edges.py).
For results made without marks, or made elsewhere:

    uv run python tools/refine.py marks RESULTS_FOLDER MARKS_FOLDER OUT_FOLDER

writes each result of RESULTS_FOLDER into OUT_FOLDER with those joins moved, and leaves the
rest of it as it was. The marks of a result are MARKS_FOLDER/NAME.npy, NAME being the
result's `name` or its file's.
"""

import json
import shutil
import sys
from pathlib import Path

import numpy as np

from tawqit import edges, joins, reading, refine
from tawqit.audio import decode
from tawqit.signal import activity
from tawqit.text import Corpus

DATA = Path(__file__).resolve().parents[1] / "data"
DEMO = DATA / "demo"
WORK = DATA / "refine"
REFERENCE = DATA / "text" / "quran-transcript" / "uthmani.xml"


def prepare(only: list[str]) -> None:
    corpus = Corpus(DATA / "text" / "hafs_uthmani.json")
    reference = refine.reference_words(REFERENCE)
    index = refine.load(WORK / "index.json") if only and (WORK / "index.json").exists() else {}
    if not only:
        shutil.rmtree(WORK / "corpus", ignore_errors=True)
    for path in sorted(DEMO.glob("*.json")):
        recording = refine.load(path)
        if only and recording["name"] not in only:
            continue
        shutil.rmtree(WORK / "corpus" / recording["name"], ignore_errors=True)
        index[recording["name"]] = refine.prepare(
            recording["name"], recording["words"], decode(recording["audio"]), reference, corpus, WORK / "corpus"
        )
        print(f"{recording['name']}: {len(index[recording['name']])} breath groups")
    (WORK / "index.json").write_text(json.dumps(index), encoding="utf-8")


def merge() -> None:
    index = refine.load(WORK / "index.json")
    aligned = refine.load(WORK / "mfa.json")["files"]
    lengths = Corpus(DATA / "text" / "hafs_uthmani.json").ayah_lengths
    for path in sorted(DEMO.glob("*.json")):
        recording = refine.load(path)
        reading.restore(recording["words"])  # the aligner's answer is read against the text's own rules
        shared: dict[int, tuple[float, float, bool]] = {}
        counts = {}
        if recording["name"] in index:
            sound = activity(decode(recording["audio"]))
            counts = refine.merge(recording["words"], index[recording["name"]], aligned, sound, shared)
            if recording.get("marks") and Path(recording["marks"]).exists():
                counts.update(edges.mark(recording["words"], np.load(recording["marks"])[:, 0]))
        counts.update(_settle(recording, shared, lengths, recording["name"] in index))
        partial = path.with_name(f".{path.stem}.partial")
        partial.write_text(json.dumps(recording, ensure_ascii=False), encoding="utf-8")
        partial.replace(path)
        print(f"{recording['name']}: {counts}, one count = {recording.get('count_s')} s")


def _settle(recording: dict, shared: dict, lengths: dict, refined: bool) -> dict:
    """What follows from the words' times: the sounds two words share, the stops, and how held sounds were kept."""
    words = recording["words"]
    # A recording the aligner has not seen still gets its joins, timed roughly.
    recording["joins"] = joins.find(words, shared)
    # Each word's rules as they held where the reciter stopped and where they read on.
    recording.update(reading.settle(words, recording["joins"], reading.ayah_ends(words, lengths)))
    counts = {"sounds shared by two words": len(recording["joins"]), "stops": len(recording["stops"]),
              "words whose rules changed": sum("written" in w for w in words)}  # fmt: skip
    if refined:
        # After the rules are settled: a long vowel drawn out before a stop is no natural madd.
        recording["count_s"] = refine.count_unit(words)
        recording["judged"] = reading.judge(words, recording["joins"])
        counts["held sounds off the reciter's usual"] = len(recording["judged"]["off"])
    return counts


def marks(results: Path, folder: Path, out: Path) -> None:
    lengths = Corpus(DATA / "text" / "hafs_uthmani.json").ayah_lengths
    out.mkdir(parents=True, exist_ok=True)
    total: dict = {}
    for path in sorted(results.glob("*.json")):
        recording = refine.load(path)
        if not isinstance(recording, dict) or "words" not in recording:
            continue
        file = next((f for f in (folder / f"{recording['name']}.npy", folder / f"{path.stem}.npy") if f.exists()), None)
        if file is None:
            print(f"{path.name}: no marks")
            continue
        reading.restore(recording["words"])
        counts = edges.mark(recording["words"], np.load(file)[:, 0])
        recording["marks"] = str(file)
        # The sounds two words share keep the times they had; what rests on the words' times is worked out again.
        shared = {j["words"][0]: (j["start"], j["end"], j["fine"]) for j in recording.get("joins", [])}
        _settle(recording, shared, lengths, "judged" in recording)
        (out / path.name).write_text(json.dumps(recording, ensure_ascii=False), encoding="utf-8")
        for k, v in counts.items():
            total[k] = total.get(k, 0) + v
    print(f"{results}: {total}")


if __name__ == "__main__":
    if sys.argv[1] == "marks":
        marks(*map(Path, sys.argv[2:5]))
    elif sys.argv[1] == "prepare":
        prepare(sys.argv[2:])
    else:
        {"merge": merge}[sys.argv[1]]()
