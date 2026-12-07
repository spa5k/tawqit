"""Experiment 10: training material for teaching the acoustic model continuous recitation.

The acoustic models were trained on single ayahs, each beginning and ending in silence. Cut
through a phrase they drop letters, and before a long pause they hold a word's last letters
back (see `Acoustic.log_probs_windowed` and `timing.late`). The engine works around both.
This experiment prepares what is needed to train the faults out instead: passages of
consecutive ayahs by reciters the model was trained on, each timed word by word with the
engine itself, so that `train.py` can cut them anywhere between two words and knows which
letters belong to which stretch of sound.

    uv run python -I experiments/exp10_finetune/exp10.py fetch
    uv run python -I experiments/exp10_finetune/exp10.py prepare

None of the eight reciters the engine is measured on (experiment 1) is used here.
"""

import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp01_locate"))
import exp01  # noqa: E402

from tawqit.acoustic import Acoustic  # noqa: E402
from tawqit.align import align  # noqa: E402
from tawqit.audio import SAMPLE_RATE, decode  # noqa: E402
from tawqit.locate import Locator  # noqa: E402
from tawqit.text import FILLER, Corpus  # noqa: E402
from tawqit.timing import snapped  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
MODEL = DATA / "vendor" / "quran-asr-small"  # the model to be trained further times its own material
TEXT = DATA / "text" / "hafs_uthmani.json"
AUDIO = DATA / "audio" / "everyayah_train"
OUT = DATA / "exp10"
WAVES = OUT / "waves"

# Folders of everyayah.com from the training list of quran-asr-small (its code/config/base.yaml):
# murattal and mujawwad, slow and fast, old recordings and new.
RECITERS = [
    "Alafasy_64kbps",
    "Husary_64kbps",
    "Minshawy_Murattal_128kbps",
    "Minshawy_Mujawwad_64kbps",
    "Abdul_Basit_Murattal_64kbps",
    "Abdurrahmaan_As-Sudais_64kbps",
    "Saood_ash-Shuraym_64kbps",
    "Maher_AlMuaiqly_64kbps",
    "Abu_Bakr_Ash-Shaatree_64kbps",
    "Hudhaify_64kbps",
    "Muhammad_Ayyoub_64kbps",
    "Abdullah_Basfar_64kbps",
    "Yasser_Ad-Dussary_128kbps",
    "Nasser_Alqatami_128kbps",
    "Ali_Jaber_64kbps",
    "Fares_Abbad_64kbps",
]
PASSAGES_PER_RECITER = 120
SEED = 20261208
BASMALA_WORDS = "بسم الله الرحمن الرحيم"
MAX_UNSURE = 0.05  # a passage with more of its words in doubt than this is not trusted as a label

_state: dict = {}


def fetch() -> None:
    assert not set(RECITERS) & set(exp01.RECITERS)
    corpus = Corpus(TEXT)
    ayah_count: dict[int, int] = {}
    for surah, ayah in corpus.ayah_words:
        ayah_count[surah] = max(ayah_count.get(surah, 0), ayah)
    keys = sorted(corpus.ayah_words)
    rng = random.Random(SEED)
    exp01.AUDIO = AUDIO  # the same fetching as experiment 1, into another folder
    jobs = [(r, [rng.choice(keys) for _ in range(PASSAGES_PER_RECITER)], ayah_count) for r in RECITERS]
    with ThreadPoolExecutor(len(RECITERS)) as pool:
        passages = [p for group in pool.map(exp01._fetch_reciter, jobs) for p in group]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "fetched.json").write_text(json.dumps(passages))
    print(f"{len(passages)} passages, {sum(sum(p['durations']) for p in passages) / 3600:.1f} hours")


def _init() -> None:
    corpus = Corpus(TEXT)
    _state.update(
        corpus=corpus,
        locator=Locator(corpus),
        acoustic=Acoustic(MODEL / "model.int8.onnx", MODEL / "tokens.txt", threads=1),
    )


def _prepare(job: tuple[int, dict]) -> dict | None:
    """One passage's sound, and each word spoken in it with the times it starts and ends."""
    index, passage = job
    corpus: Corpus = _state["corpus"]
    acoustic: Acoustic = _state["acoustic"]
    surah, ayahs = passage["surah"], passage["ayahs"]
    try:
        wave = np.concatenate([decode(str(AUDIO / passage["reciter"] / f"{surah:03d}{a:03d}.mp3")) for a in ayahs])
    except RuntimeError:
        return None
    wave = (wave * 32767).astype(np.int16)
    heard = wave.astype(np.float32) / 32767
    log_probs = acoustic.log_probs_windowed(heard)
    located = _state["locator"].locate(acoustic.greedy(log_probs).letters)
    lo = corpus.ayah_words[(surah, ayahs[0])][0]
    hi = corpus.ayah_words[(surah, ayahs[-1])][1]
    if located is None or len(located.locations) != 1:
        return None
    loc = located.locations[0]
    if loc.first_word < lo - 1 or loc.last_word > hi + 1:
        return None
    aligned = align(log_probs, corpus, loc.letter_start, loc.letter_end)
    # Only passages read straight through, every word whole and few of them in doubt.
    if aligned is None or aligned.restart.any() or not aligned.whole.all():
        return None
    if (aligned.confidence < 0.5).mean() > MAX_UNSURE:
        return None
    starts, ends = snapped(heard, aligned, corpus, lead_s=acoustic.lead_s)
    words = [
        [BASMALA_WORDS if w == FILLER else corpus.words[int(w)].letters, round(float(a), 3), round(float(b), 3)]
        for w, a, b in zip(aligned.words, starts, ends)
    ]
    np.save(WAVES / f"{index:05d}.npy", wave)
    return {
        "index": index, "reciter": passage["reciter"], "surah": surah, "ayahs": ayahs,
        "seconds": round(wave.shape[0] / SAMPLE_RATE, 2), "words": words,
    }  # fmt: skip


def prepare() -> None:
    fetched = json.loads((OUT / "fetched.json").read_text())
    WAVES.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with Pool(int(os.environ.get("TAWQIT_PROCS") or 14), initializer=_init) as pool:
        done = [p for p in pool.imap(_prepare, list(enumerate(fetched)), chunksize=4) if p is not None]
    (OUT / "passages.json").write_text(json.dumps(done, ensure_ascii=False))
    hours = sum(p["seconds"] for p in done) / 3600
    print(f"{len(done)} of {len(fetched)} passages kept, {hours:.1f} hours, in {time.time() - started:.0f}s")
    for reciter in RECITERS:
        mine = [p for p in done if p["reciter"] == reciter]
        print(f"  {reciter:44} {len(mine):4} passages {sum(p['seconds'] for p in mine) / 3600:5.2f} h")


if __name__ == "__main__":
    {"fetch": fetch, "prepare": prepare}[sys.argv[1]]()
