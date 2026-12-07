"""Experiment 11, step 1: what another aligner needs to be put beside the engine.

Cohere Transcribe 2 (Apache 2.0, December 2026) is a general speech recogniser for 14
languages, Arabic among them, that also times the words of a text it is given, in 10 ms
steps. This experiment asks how its word edges compare with the engine's on Quran recitation,
on experiment 2's quiet passages, where the signal gives a truth.

This step writes out each passage's spoken words in order, the engine's own times for them,
and every edge with a truth. It runs in the project's environment:

    TAWQIT_MODEL=data/vendor/quran-asr-small uv run python -I experiments/exp11_cohere/passages.py data/exp11/passages.json

Steps 2 and 3 (`align.py`, `read.py`) need an environment of their own, with torch,
torchaudio and transformers from its main branch, and the model's files in a folder:

    python -I experiments/exp11_cohere/align.py MODEL_DIR data/exp11/passages.json data/exp02/cache data/exp11/times.json
    python -I experiments/exp11_cohere/read.py  MODEL_DIR data/exp11/passages.json data/exp02/cache
"""
import json, sys
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "experiments" / "exp02_align"))
import exp02
from tawqit.acoustic import FRAME_S
from tawqit.text import FILLER

exp02._init_eval("clean")
corpus = exp02._state["corpus"]
passages = json.loads(exp02.PASSAGES.read_text())
audit = json.loads((exp02.DATA / "exp01" / "audit.json").read_text())
bad = {(a["reciter"], a["surah"]) for a in audit if a["error"] > 0.5}
out = []
for index, p in enumerate(passages):
    if (p["reciter"], p["surah"]) in bad:
        continue
    a = exp02._aligned_passage((index, p))
    if a is None or a["range_db"] < exp02.MIN_RANGE_DB:
        continue
    al = a["aligned"]
    starts, ends = exp02.METHODS["snapped"](a["wave"], al, corpus)
    first_time, last_time = {}, {}
    for i, w in enumerate(al.words):
        if w != FILLER:
            first_time.setdefault(int(w), i)
            last_time[int(w)] = i
    checks = []
    for k, ayah in enumerate(p["ayahs"]):
        w0, w1 = corpus.ayah_words[(p["surah"], ayah)]
        if w0 in first_time and al.whole[first_time[w0]] and not np.isnan(a["onsets"][k, 0]):
            checks.append(["ayah_start", first_time[w0], *map(float, a["onsets"][k])])
        if w1 in last_time and al.whole[last_time[w1]] and not np.isnan(a["offsets"][k, 0]):
            checks.append(["ayah_end", last_time[w1], *map(float, a["offsets"][k])])
    for row in a["pauses"]:
        gap_lo, gap_hi = (al.last[:-1] + 1) * FRAME_S, al.first[1:] * FRAME_S
        overlap = np.minimum(gap_hi, row[2]) - np.maximum(gap_lo, row[1])
        i = int(overlap.argmax())
        if overlap[i] >= 0.5 * (row[2] - row[1]):
            checks.append(["pause_end", i, float(row[0]), float(row[1])])
            checks.append(["pause_start", i + 1, float(row[2]), float(row[3])])
    for i, t in exp02.find_hisses(al, corpus, a["clean"]):
        if starts[i] == ends[i - 1]:
            checks.append(["hiss_start", i, float(t), float(t)])
    out.append({
        "index": index, "reciter": p["reciter"], "surah": p["surah"], "ayahs": p["ayahs"],
        "words": ["بِسْمِ ٱللَّهِ ٱلرَّحْمَٰنِ ٱلرَّحِيمِ" if w == FILLER else corpus.words[int(w)].text for w in al.words],
        "starts": [float(x) for x in starts], "ends": [float(x) for x in ends], "checks": checks,
    })  # fmt: skip
Path(sys.argv[1]).write_text(json.dumps(out, ensure_ascii=False))
print(len(out), "passages,", sum(len(p["words"]) for p in out), "words,", sum(len(p["checks"]) for p in out), "edges with a truth")
