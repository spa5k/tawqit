"""Experiment 7: learners. Short phone recordings by people who are not Arabic speakers.

The data is the Quranic Audio Dataset (RetaSy/quranic_audio_dataset on Hugging Face; Salameh
et al., arXiv 2405.02675): 6,828 clips from about 1,290 volunteers in 82 countries, each made
in answer to a prompt. Most prompts are one ayah of al-Fatiha or of a short surah; some are
part of a long ayah; some are not Quran at all (the adhan, the tashahhud, an isti'adha).
About 1,200 clips were also judged by people: read correctly, read wrongly, cut short, more
than the prompt, some other ayah, or nothing to do with the Quran.

It has no timings. What it can say is whether the engine finds the prompted words in a
learner's voice, and whether it stays silent on what is not Quran. Every clip is run twice:
with no hint, and told the surah the prompt is from, as an app that set the prompt would know.
Its card gives no licence, so the audio is fetched for testing and nothing from it is kept in
the repository.

    uv run --with pyarrow python -I experiments/exp07_learners/exp07.py fetch
    uv run python -I experiments/exp07_learners/exp07.py run
    uv run python -I experiments/exp07_learners/exp07.py report
"""

import os
import hashlib
import json
import sys
import urllib.request
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import edlib
import numpy as np

from tawqit.acoustic import Acoustic
from tawqit.audio import decode
from tawqit.locate import Locator
from tawqit.text import FILLER, Corpus, bare
from tawqit.track import transcribe

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
# Another acoustic model with the same alphabet can be tried by naming its folder in TAWQIT_MODEL.
MODEL = Path(os.environ.get("TAWQIT_MODEL") or DATA / "vendor" / "quran-asr-tiny")
TEXT = DATA / "text" / "hafs_uthmani.json"
AUDIO = DATA / "audio" / "retasy"
OUT = DATA / "exp07"

SOURCE = "https://huggingface.co/datasets/RetaSy/quranic_audio_dataset/resolve/b1fcc39cbc045f367bb07e39025a0e3aaeabf34f/data"
SHARDS = {
    "train-00000-of-00003.parquet": "2f6d5a315ec56b4be09483c70eee0d770a77a2c79e3caba501537ea25de77f4b",
    "train-00001-of-00003.parquet": "690a2300fbdd367260804012b9b09874e70dbae49eebee4582d6dfc7d367f82c",
    "train-00002-of-00003.parquet": "b47cd259d9768cfab5e6b3868ee006db81900f0db13fe8f9e760afc9a690193a",
}

# What the dataset calls each group of prompts, and the surah or single ayah it is taken from.
# Two groups are supplications quoted from the Quran, looked for anywhere in it. The rest are
# not Quran, though a phrase in them may also occur in it.
PASSAGES: dict[str, tuple[int, int | None]] = {
    "Al-Faatihah": (1, None), "Al-NABAA": (78, None), "Al-Qadr": (97, None), "Al-Asr": (103, None),
    "Al-Humazah": (104, None), "Al-Fil": (105, None), "Quraish": (106, None), "Al-Maaoon": (107, None),
    "Al-Kauthar": (108, None), "Al-Kafiroon": (109, None), "An-Nasr": (110, None), "Al-Masad": (111, None),
    "Al-Ikhlas": (112, None), "Al-Falaq": (113, None), "An-Nas": (114, None),
    "Ayat al-Kursi": (2, 255), "Ayat Ramadan": (2, 185),
    "Adhkar after prayer": (2, 255),  # Ayat al-Kursi again, among phrases that are not Quran
}  # fmt: skip
QUOTED = {"Dua for Protection", "Dua from the Quran"}
IN_PASSAGE = 0.75  # share of a prompt's letters that must match for it to be that passage
ELSEWHERE = 0.9  # and for a quoted supplication to count as found


# ---------------------------------------------------------------- fetch


def fetch() -> None:
    import pyarrow.parquet as pq  # only needed here

    folder = AUDIO / "parquet"
    folder.mkdir(parents=True, exist_ok=True)
    for name, expected in SHARDS.items():
        path = folder / name
        if not path.exists():
            request = urllib.request.Request(f"{SOURCE}/{name}", headers={"User-Agent": "research-client"})
            with urllib.request.urlopen(request, timeout=1800) as response:
                path.write_bytes(response.read())
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            sys.exit(f"{name} is not the file this experiment was run with")
    clips = AUDIO / "clips"
    clips.mkdir(exist_ok=True)
    index = []
    for name in SHARDS:
        for row in pq.ParquetFile(folder / name).read().to_pylist():
            file = clips / f"{len(index):05d}.wav"  # named by position; the names inside the data are not used
            if not file.exists():
                file.write_bytes(row["audio"]["bytes"])
            index.append({
                "file": file.name, "group": row["Surah"], "prompt": row["Aya"], "seconds": row["duration_ms"] / 1000,
                "label": row["final_label"], "golden": row["golden"], "reciter": row["reciter_id"],
                "country": row["reciter_country"], "gender": row["reciter_gender"], "age": row["reciter_age"],
            })  # fmt: skip
    (AUDIO / "index.json").write_text(json.dumps(index, ensure_ascii=False), encoding="utf-8")
    print(f"{len(index)} clips, {sum(r['seconds'] for r in index) / 3600:.1f} hours")


# ---------------------------------------------------------------- what each prompt is


def _letter_span(corpus: Corpus, first_word: int, last_word: int) -> tuple[int, int]:
    return int(np.flatnonzero(corpus.letter_word == first_word)[0]), int(np.flatnonzero(corpus.letter_word == last_word)[-1])


def expected(corpus: Corpus, group: str, prompt: str) -> list[list[int]]:
    """Where the prompt's text is in the Quran, as first and last word of each place; empty if nowhere."""
    letters = bare(prompt)
    if not letters:
        return []
    if group in PASSAGES:
        surah, ayah = PASSAGES[group]
        ayahs = [k for k in corpus.ayah_words if k[0] == surah and (ayah is None or k[1] == ayah)]
        lo, hi = _letter_span(corpus, corpus.ayah_words[ayahs[0]][0], corpus.ayah_words[ayahs[-1]][1])
        floor = IN_PASSAGE
    elif group in QUOTED:
        lo, hi = 0, len(corpus.letters) - 1
        floor = ELSEWHERE
    else:
        return []
    hit = edlib.align(letters, corpus.letters[lo : hi + 1], mode="HW", task="locations")
    if 1 - hit["editDistance"] / len(letters) < floor:
        return []
    places: list[list[int]] = []
    for a, b in hit["locations"]:
        words = corpus.word_range(lo + a, lo + b)
        if words is not None and list(words) not in places and not (places and words[0] <= places[-1][1]):
            places.append(list(words))
    return places


# ---------------------------------------------------------------- run

_state: dict = {}


def _init() -> None:
    corpus = Corpus(TEXT)
    _state.update(corpus=corpus, locator=Locator(corpus), acoustic=Acoustic(MODEL / "model.int8.onnx", MODEL / "tokens.txt", threads=1))


def _reported(result, corpus: Corpus) -> dict:
    return {
        "words": [corpus.ayah_words[(w.surah, w.ayah)][0] + w.word - 1 if w.word else FILLER for w in result.words],
        "confidence": [round(w.confidence, 3) for w in result.words],
        "could_be": [[p.first_word, p.last_word] for piece in result.pieces for p in piece.could_be],
    }


def _one(job: tuple[int, dict]) -> dict:
    i, row = job
    corpus, locator, acoustic = _state["corpus"], _state["locator"], _state["acoustic"]
    out = {"i": i, "words": [], "could_be": [], "told": None, "heard": "", "located": None, "error": None}
    try:
        wave = decode(str(AUDIO / "clips" / row["file"]))
        out.update(_reported(transcribe(wave, acoustic, corpus, locator), corpus))
        if row["group"] in PASSAGES:
            # Again, told which surah (or which long ayah) the prompt is from, as an app would know.
            within = corpus.span(*PASSAGES[row["group"]])
            out["told"] = _reported(transcribe(wave, acoustic, corpus, locator, within=within), corpus)
        # The search alone, before the tracker decides whether to believe it.
        heard = acoustic.greedy(acoustic.log_probs_windowed(wave)).letters
        out["heard"] = heard
        found = locator.locate(heard)
        if found is not None:
            out["located"] = {
                "score": found.score, "runner_up": found.runner_up,
                "places": [[p.first_word, p.last_word] for p in found.locations],
            }  # fmt: skip
    except Exception as error:  # a clip too short or too broken to decode is counted, not fatal
        out["error"] = repr(error)
    return out


def run() -> None:
    index = json.loads((AUDIO / "index.json").read_text(encoding="utf-8"))
    # Split across machines by `e2bx par`: shard k of n takes every n-th clip and writes its own file.
    shard, shards = int(os.environ.get("E2BX_SHARD", 0)), int(os.environ.get("E2BX_SHARDS", 1))
    jobs = list(enumerate(index))[shard::shards]
    with Pool(12 if shards == 1 else os.cpu_count(), initializer=_init) as pool:
        done = pool.map(_one, jobs, chunksize=16)
    OUT.mkdir(parents=True, exist_ok=True)
    name = "results.json" if shards == 1 else f"results.shard-{shard:02d}-of-{shards:02d}.json"
    (OUT / name).write_text(json.dumps(done, ensure_ascii=False), encoding="utf-8")
    print(f"{len(done)} clips; {sum(r['error'] is not None for r in done)} could not be read")


def merge() -> None:
    """Join the shard files of a split run into results.json, in clip order."""
    parts = sorted(OUT.glob("results.shard-*.json"))
    done = sorted((r for p in parts for r in json.loads(p.read_text(encoding="utf-8"))), key=lambda r: r["i"])
    if [r["i"] for r in done] != list(range(len(done))):
        sys.exit(f"{len(parts)} shard files hold {len(done)} clips, with gaps or repeats")
    (OUT / "results.json").write_text(json.dumps(done, ensure_ascii=False), encoding="utf-8")
    for p in parts:
        p.unlink()
    print(f"{len(done)} clips from {len(parts)} shards")


# ---------------------------------------------------------------- report


def _outcome(words: list[int], places: list[list[int]], corpus: Corpus) -> str:
    """What the engine reported for a clip whose prompt is at `places`."""
    said = [w for w in words if w != FILLER]
    if not words:
        return "nothing"
    if not said:
        return "a basmala" if not places else "elsewhere"
    inside = [any(a <= w <= b for a, b in places) for w in said]
    surahs = {corpus.words[a].surah for a, _ in places}
    near = [corpus.words[w].surah in surahs for w in said]
    if all(inside):
        return "the prompt"
    if any(inside) and all(near):
        return "the prompt and more of its surah"
    if any(inside):
        return "the prompt and other text"
    return "other text of its surah" if all(near) else "elsewhere"


ORDER = ["the prompt", "the prompt and more of its surah", "the prompt and other text", "other text of its surah", "elsewhere", "nothing"]


def _on(places: list[list[int]], spots: list[list[int]]) -> bool:
    return any(a <= q <= b or p <= a <= q for p, q in spots for a, b in places)


def _line(title: str, rows: list[dict]) -> str:
    n = len(rows)
    if not n:
        return f"{title:<34} {0:>5}"
    counts = Counter(r["outcome"] for r in rows)
    cells = " ".join(f"{counts[k] / n:>8.1%}" for k in ORDER)
    offered = sum(r["offered"] for r in rows) / n
    return f"{title:<34} {n:>5} {cells} {offered:>8.1%} {sum(r['search_right'] for r in rows) / n:>8.1%}"


def _tables(rows: list[dict], corpus: Corpus) -> None:
    quran = [r for r in rows if r["places"]]
    other = [r for r in rows if not r["places"]]
    header = f"{'':<34} {'clips':>5} " + " ".join(f"{h:>8}" for h in ["prompt", "+surah", "+other", "surah", "elsewh.", "nothing", "choices", "search"])
    print(f"\nClips a person judged, prompt is Quran\n{header}")
    for label in ["correct", "in_correct", "in_complete", "multiple_aya", "not_match_aya", "not_related_quran"]:
        print(_line(label, [r for r in quran if r["label"] == label]))
    print(_line("not judged", [r for r in quran if r["label"] is None]))

    read = [r for r in quran if r["label"] in ("correct", "in_correct")]
    print(f"\nClips judged to be the prompt (correct or in_correct), by length of the prompt in letters\n{header}")
    for lo, hi in [(1, 7), (8, 11), (12, 17), (18, 24), (25, 39), (40, 999)]:
        print(_line(f"{lo} to {hi} letters" if hi < 999 else f"{lo} letters or more", [r for r in read if lo <= r["letters"] <= hi]))
    print(_line("all of them", read))

    print(f"\nThe same clips, by prompt, for the prompts with most clips\n{header}")
    by_prompt = Counter((r["group"], r["prompt"]) for r in read)
    for (group, prompt), _ in by_prompt.most_common(12):
        mine = [r for r in read if (r["group"], r["prompt"]) == (group, prompt)]
        a, b = mine[0]["places"][0]
        where = f"{corpus.ref(a)}-{corpus.words[b].index}" + (f" (+{len(mine[0]['places']) - 1} more)" if len(mine[0]["places"]) > 1 else "")
        print(_line(f"{where} ({mine[0]['letters']} letters)", mine))

    print("\nClips that should give nothing")
    silent = [
        ("prompt is an isti'adha", [r for r in other if bare(r["prompt"]).startswith("اعوذ")]),
        ("prompt is other worship text", [r for r in other if not bare(r["prompt"]).startswith("اعوذ") and r["label"] != "not_related_quran"]),
        ("judged not related to the Quran", [r for r in rows if r["label"] == "not_related_quran"]),
    ]
    every = {r["i"]: r for _, mine in silent for r in mine}
    print(f"  all of these together: {len(every)} clips, words reported in {sum(bool(r['words']) for r in every.values())}, "
          f"choices offered in {sum(bool(r['could_be']) for r in every.values())}")  # fmt: skip
    for title, mine in silent:
        spoke = [r for r in mine if r["words"]]
        print(f"  {title:<34} {len(mine):>5} clips, words reported in {len(spoke)} ({len(spoke) / max(len(mine), 1):.1%}), "
              f"choices offered in {sum(bool(r['could_be']) for r in mine)}")  # fmt: skip
        for (group, prompt), n in Counter((r["group"], r["prompt"]) for r in spoke).most_common(5):
            said = Counter(corpus.ref(w).rsplit(":", 1)[0] for r in spoke if (r["group"], r["prompt"]) == (group, prompt) for w in set(r["words"]) if w != FILLER)
            print(f"      {n:>3} x {group}: {prompt[:50]}  -> {', '.join(k for k, _ in said.most_common(4)) or 'a basmala'}")


def report() -> None:
    corpus = Corpus(TEXT)
    index = json.loads((AUDIO / "index.json").read_text(encoding="utf-8"))
    done = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    known: dict[tuple[str, str], list[list[int]]] = {}
    plain, told = [], []
    for row, result in zip(index, done):
        key = (row["group"], row["prompt"])
        if key not in known:
            known[key] = expected(corpus, *key)
        places = known[key]
        located = result["located"]
        for rows, got in ((plain, result), (told, result["told"])):
            if got is None:
                continue
            rows.append({
                **row, "i": result["i"], "words": got["words"], "could_be": got["could_be"], "places": places,
                "letters": len(bare(row["prompt"])), "outcome": _outcome(got["words"], places, corpus),
                # Nothing reported, but the prompt is among the places offered as equally good.
                "offered": not got["words"] and _on(places, got["could_be"]),
                # The search's best fit, or one of its tied best fits, lies on the prompt.
                "search_right": bool(located) and _on(places, located["places"]),
            })  # fmt: skip
    print(f"{len(plain)} clips, {sum(r['seconds'] for r in plain) / 3600:.1f} hours, {len({r['reciter'] for r in plain})} reciters; "
          f"{sum(r['error'] is not None for r in done)} could not be read")  # fmt: skip
    print(f"prompts that are Quran: {len({(r['group'], r['prompt']) for r in plain if r['places']})} ({sum(bool(r['places']) for r in plain)} clips); "
          f"that are not: {len({(r['group'], r['prompt']) for r in plain if not r['places']})} ({sum(not r['places'] for r in plain)} clips)")  # fmt: skip
    print("\nColumns, as shares of the clips in each row: the engine reported only the prompted words; those and")
    print("more of the same surah; those and text from elsewhere; other words of the same surah only; only text")
    print("from elsewhere; nothing. Then: it reported nothing but offered the prompt among places that fit")
    print("equally well; and the whole-Quran letter search alone put the clip on the prompt (ties counted).")
    print("\n================ given no hint")
    _tables(plain, corpus)
    print(f"\n================ told the surah of the prompt, or the ayah for the two long ayahs ({len(told)} clips)")
    _tables(told, corpus)


if __name__ == "__main__":
    {"fetch": fetch, "run": run, "merge": merge, "report": report}[sys.argv[1]]()
