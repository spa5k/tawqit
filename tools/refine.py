"""Refine the timing of the recordings in data/demo/ with a phone-level aligner.

    uv run python tools/refine.py prepare        # cut breath groups into data/refine/corpus/
    uv run python tools/mfa_local.py             # align them on this machine, or
    modal run tools/mfa_modal.py --corpus data/refine/corpus --out data/refine/mfa.json
    uv run python tools/refine.py merge          # fold the answer into data/demo/*.json

`prepare NAME ...` and `mfa_local.py NAME ...` do only the recordings named and leave the
others' breath groups and answers as they are.

Running `tawqit` on a recording again discards its refinement; repeat the three steps.
"""

import json
import shutil
import sys
from pathlib import Path

from tawqit import joins, reading, refine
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
        # A recording the aligner has not seen still gets its joins, timed roughly.
        recording["joins"] = joins.find(recording["words"], shared)
        counts["sounds shared by two words"] = len(recording["joins"])
        # Each word's rules as they held where the reciter stopped and where they read on.
        ends = reading.ayah_ends(recording["words"], lengths)
        recording.update(reading.settle(recording["words"], recording["joins"], ends))
        counts["stops"] = len(recording["stops"])
        counts["words whose rules changed"] = sum("written" in w for w in recording["words"])
        if recording["name"] in index:
            # After the rules are settled: a long vowel drawn out before a stop is no natural madd.
            recording["count_s"] = refine.count_unit(recording["words"])
            recording["judged"] = reading.judge(recording["words"], recording["joins"])
            counts["held sounds off the reciter's usual"] = len(recording["judged"]["off"])
        partial = path.with_name(f".{path.stem}.partial")
        partial.write_text(json.dumps(recording, ensure_ascii=False), encoding="utf-8")
        partial.replace(path)
        print(f"{recording['name']}: {counts}, one count = {recording.get('count_s')} s")


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare(sys.argv[2:])
    else:
        {"merge": merge}[sys.argv[1]]()
