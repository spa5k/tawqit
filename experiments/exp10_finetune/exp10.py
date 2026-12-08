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

Studio reciters alone pull the model away from ordinary people reading into a phone (the
learners of experiment 7 lost three points). So the same is done with single ayahs from
Tarteel's TLOG (tarteel-ai/tlog on Hugging Face, CC-BY-4.0), which the model was first
trained on. Its page asks for its terms to be accepted, so it needs a token of an account
that has done so, in HF_TOKEN or in the file HF_TOKEN_FILE names:

    uv run python -I experiments/exp10_finetune/exp10.py fetch-tlog
    uv run --with pyarrow python -I experiments/exp10_finetune/exp10.py prepare-tlog

TLOG's labels are not checked (its page says so): a clip is kept only where the engine,
given no hint, finds the ayah its name claims, read straight through. About a third are.

And for some clips to be heard in a real room, the measured room responses of OpenSLR 28
(Ko et al. 2017, Apache-2.0), from a copy of the archive that downloads faster than the
original; `train.py rooms` makes of it what the training reads:

    uv run python -I experiments/exp10_finetune/exp10.py fetch-rooms
"""

import hashlib
import json
import os
import random
import sys
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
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

# TLOG's clean part is 411 files in the order of their clips' names, which begin with surah and
# ayah: every eleventh file is some ten gigabytes spread over the whole Quran.
TLOG_AUDIO = DATA / "audio" / "tlog"
TLOG_OUT = OUT / "tlog"
TLOG_SOURCE = "https://huggingface.co/datasets/tarteel-ai/tlog/resolve/9fe4f7e6d1b372c2c11157d6d2f0f91ca344eb51/data"
TLOG_FILES = [f"clean-{k:05d}-of-00411.parquet" for k in range(0, 411, 11)]
TLOG_SECONDS = (1.5, 90.0)  # clips shorter or longer than this are left out

# rirs_noises.zip of https://www.openslr.org/28/, as held at Hugging Face: the same 1,311,166,223 bytes.
ROOMS = DATA / "audio" / "rooms" / "rirs_noises.zip"
ROOMS_SOURCE = "https://huggingface.co/datasets/EaseZh/rirs_noises/resolve/db444a693a1d7eee01d7d70e05bb4b0327511700/rirs_noises.zip"
ROOMS_SHA256 = "3b50cfde915b3984738169b4beb341e9f6b8062ae4c2076146c5db71c2c05dc7"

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


def _timed(wave: np.ndarray, surah: int, ayahs: list[int]) -> list | None:
    """Each word spoken in `wave`, said to be these ayahs, with the times it starts and ends.

    None unless the engine finds those ayahs there, read straight through, and is sure of them.
    """
    corpus: Corpus = _state["corpus"]
    acoustic: Acoustic = _state["acoustic"]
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
    return [
        [BASMALA_WORDS if w == FILLER else corpus.words[int(w)].letters, round(float(a), 3), round(float(b), 3)]
        for w, a, b in zip(aligned.words, starts, ends)
    ]


def _prepare(job: tuple[int, dict]) -> dict | None:
    """One passage's sound, and each word spoken in it with the times it starts and ends."""
    index, passage = job
    surah, ayahs = passage["surah"], passage["ayahs"]
    try:
        wave = np.concatenate([decode(str(AUDIO / passage["reciter"] / f"{surah:03d}{a:03d}.mp3")) for a in ayahs])
    except RuntimeError:
        return None
    wave = (wave * 32767).astype(np.int16)
    words = _timed(wave, surah, ayahs)
    if words is None:
        return None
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


# ---------------------------------------------------------------- ordinary people, from TLOG


class _Stay(urllib.request.HTTPRedirectHandler):
    """Redirects are followed by hand, so that the token goes to Hugging Face and nowhere else."""

    def redirect_request(self, *args, **kwargs):
        return None


def _token() -> str:
    if os.environ.get("HF_TOKEN_FILE"):
        return Path(os.environ["HF_TOKEN_FILE"]).read_text().strip()
    return os.environ.get("HF_TOKEN") or sys.exit("TLOG needs a Hugging Face token: set HF_TOKEN or HF_TOKEN_FILE")


def _fetch_tlog(name: str) -> int:
    path = TLOG_AUDIO / name
    if path.exists():
        return path.stat().st_size
    url, opener = f"{TLOG_SOURCE}/{name}", urllib.request.build_opener(_Stay)
    for _ in range(5):
        headers = {"User-Agent": "research-client"}
        if urllib.parse.urlsplit(url).hostname == "huggingface.co":
            headers["Authorization"] = f"Bearer {_token()}"
        try:
            with opener.open(urllib.request.Request(url, headers=headers), timeout=600) as response:
                part = path.with_suffix(".part")
                with part.open("wb") as out:
                    while chunk := response.read(1 << 20):
                        out.write(chunk)
                part.replace(path)
                return path.stat().st_size
        except urllib.error.HTTPError as error:
            if error.code not in (301, 302, 303, 307, 308):
                raise
            url = urllib.parse.urljoin(url, error.headers["Location"])
    raise RuntimeError(f"{name}: too many redirects")


def fetch_tlog() -> None:
    TLOG_AUDIO.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        sizes = list(pool.map(_fetch_tlog, TLOG_FILES))
    print(f"{len(sizes)} files, {sum(sizes) / 1e9:.1f} GB")


def _decode_bytes(sound: bytes) -> np.ndarray:
    """A sound file held in memory to 16 kHz mono int16."""
    cmd = ["ffmpeg", "-v", "error", "-i", "pipe:0", "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "s16le", "-"]
    out = subprocess.run(cmd, input=sound, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if out.returncode != 0:
        raise RuntimeError(out.stderr.decode(errors="replace")[:300])
    return np.frombuffer(out.stdout, dtype=np.int16).copy()


def _prepare_tlog(name: str) -> tuple[int, float, list[dict]]:
    """One file of TLOG: how many clips and hours it holds, and the clips the engine is sure of."""
    import pyarrow.parquet as pq  # only needed here

    corpus: Corpus = _state["corpus"]
    number = int(name.split("-")[1])
    file = pq.ParquetFile(TLOG_AUDIO / name)
    row, seen, hours, kept = -1, 0, 0.0, []
    for group in range(file.metadata.num_row_groups):
        for item in file.read_row_group(group).to_pylist():
            row += 1
            # A clip's name is surah_ayah_number: that is all that says what is read in it.
            parts = (item["audio"]["path"] or "").split("_")
            if len(parts) != 3 or not (parts[0].isdigit() and parts[1].isdigit()):
                continue
            surah, ayah = int(parts[0]), int(parts[1])
            if (surah, ayah) not in corpus.ayah_words:
                continue
            try:
                wave = _decode_bytes(item["audio"]["bytes"])
            except RuntimeError:
                continue
            seconds = wave.shape[0] / SAMPLE_RATE
            seen, hours = seen + 1, hours + seconds / 3600
            if not TLOG_SECONDS[0] <= seconds <= TLOG_SECONDS[1]:
                continue
            words = _timed(wave, surah, [ayah])
            if words is None:
                continue
            index = number * 10000 + row
            np.save(TLOG_OUT / "waves" / f"{index:05d}.npy", wave)
            kept.append({
                "index": index, "reciter": "tlog", "surah": surah, "ayahs": [ayah],
                "seconds": round(seconds, 2), "words": words,
            })  # fmt: skip
    return seen, hours, kept


def prepare_tlog() -> None:
    (TLOG_OUT / "waves").mkdir(parents=True, exist_ok=True)
    names = [n for n in TLOG_FILES if (TLOG_AUDIO / n).exists()]
    started, seen, hours, done = time.time(), 0, 0.0, []
    with Pool(int(os.environ.get("TAWQIT_PROCS") or 14), initializer=_init) as pool:
        for k, (n, h, kept) in enumerate(pool.imap_unordered(_prepare_tlog, names), start=1):
            seen, hours = seen + n, hours + h
            done.extend(kept)
            print(f"{k} of {len(names)} files, {len(done)} of {seen} clips kept, {time.time() - started:.0f}s", flush=True)
    done.sort(key=lambda p: p["index"])
    (TLOG_OUT / "passages.json").write_text(json.dumps(done, ensure_ascii=False))
    print(f"{len(done)} of {seen} clips kept, {sum(p['seconds'] for p in done) / 3600:.1f} of {hours:.1f} hours")
    print(f"ayahs read: {len({(p['surah'], p['ayahs'][0]) for p in done})}")


def fetch_rooms() -> None:
    ROOMS.parent.mkdir(parents=True, exist_ok=True)
    if not ROOMS.exists():
        request = urllib.request.Request(ROOMS_SOURCE, headers={"User-Agent": "research-client"})
        with urllib.request.urlopen(request, timeout=600) as response, ROOMS.with_suffix(".part").open("wb") as out:
            while chunk := response.read(1 << 20):
                out.write(chunk)
        ROOMS.with_suffix(".part").replace(ROOMS)
    digest = hashlib.sha256()
    with ROOMS.open("rb") as file:
        while chunk := file.read(1 << 20):
            digest.update(chunk)
    if digest.hexdigest() != ROOMS_SHA256:
        sys.exit(f"{ROOMS} is not the file this experiment was run with")
    print(f"{ROOMS}: {ROOMS.stat().st_size / 1e9:.1f} GB")


if __name__ == "__main__":
    {
        "fetch": fetch, "prepare": prepare, "fetch-tlog": fetch_tlog, "prepare-tlog": prepare_tlog,
        "fetch-rooms": fetch_rooms,
    }[sys.argv[1]]()  # fmt: skip
