"""Refine the timing of the recordings in data/demo/ with a phone-level aligner.

    uv run python tools/refine.py prepare        # cut breath groups into data/refine/corpus/
    modal run tools/mfa_modal.py --corpus data/refine/corpus --out data/refine/mfa.json
    uv run python tools/refine.py merge          # fold the answer into data/demo/*.json

Running `tawqit` on a recording again discards its refinement; repeat the three steps.
"""

import json
import shutil
import sys
from pathlib import Path

from tawqit import joins, refine
from tawqit.audio import decode
from tawqit.signal import activity
from tawqit.text import Corpus

DATA = Path(__file__).resolve().parents[1] / "data"
DEMO = DATA / "demo"
WORK = DATA / "refine"
REFERENCE = DATA / "text" / "quran-transcript" / "uthmani.xml"


def prepare() -> None:
    corpus = Corpus(DATA / "text" / "hafs_uthmani.json")
    reference = refine.reference_words(REFERENCE)
    shutil.rmtree(WORK / "corpus", ignore_errors=True)
    index = {}
    for path in sorted(DEMO.glob("*.json")):
        recording = refine.load(path)
        index[recording["name"]] = refine.prepare(
            recording["name"], recording["words"], decode(recording["audio"]), reference, corpus, WORK / "corpus"
        )
        print(f"{recording['name']}: {len(index[recording['name']])} breath groups")
    (WORK / "index.json").write_text(json.dumps(index), encoding="utf-8")


def merge() -> None:
    index = refine.load(WORK / "index.json")
    aligned = refine.load(WORK / "mfa.json")["files"]
    for path in sorted(DEMO.glob("*.json")):
        recording = refine.load(path)
        shared: dict[int, tuple[float, float]] = {}
        counts = {}
        if recording["name"] in index:
            sound = activity(decode(recording["audio"]))
            counts = refine.merge(recording["words"], index[recording["name"]], aligned, sound, shared)
            recording["count_s"] = refine.count_unit(recording["words"])
        # A recording the aligner has not seen still gets its joins, timed roughly.
        recording["joins"] = joins.find(recording["words"], shared)
        counts["sounds shared by two words"] = len(recording["joins"])
        partial = path.with_name(f".{path.stem}.partial")
        partial.write_text(json.dumps(recording, ensure_ascii=False), encoding="utf-8")
        partial.replace(path)
        print(f"{recording['name']}: {counts}, one count = {recording.get('count_s')} s")


if __name__ == "__main__":
    {"prepare": prepare, "merge": merge}[sys.argv[1]]()
