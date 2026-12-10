"""Experiment 12: train Cohere Transcribe 2 (nano) further on recitation, its timing outputs included.

The model (Apache 2.0, December 2026) reads speech and times the words of a text it is given: a
CTC output on the encoder's 8th block places each word roughly, in 80 ms steps, and a second
output on its 18th block marks word starts and ends every 10 ms. As published it is worse than
the engine on recitation (experiment 11). The library trains only the reading; here all three
are trained together, on experiment 10's passages, whose words the engine has timed.

Where a reciter pauses the engine's times are exact to about 20 ms, read off the silence;
inside running speech they are rougher, but for a word that begins with a hiss straight after a
voiced sound, where the signal shows the moment (experiment 2). So a start or end the signal
gives counts in full, any other counts for a quarter, and the frames just beside such another
are not held against the model at all.

    # each passage's words as the model is to read them, with their times (the project's own python);
    # with --engine the engine times them again with that model, and marks the starts a hiss gives
    uv run python -I experiments/exp12_transcribe/exp12.py label DATA_FOLDER [DATA_FOLDER ...] [--engine MODEL_DIR] [--to NAME]
    # what the published model's outputs do on held-back passages, before any training
    python experiments/exp12_transcribe/exp12.py probe --model MODEL_DIR --data DATA_FOLDER ...
    python experiments/exp12_transcribe/exp12.py train --model MODEL_DIR --data DATA_FOLDER ... --out RUN_DIR

    # a trained model's word edges on experiment 11's passages, against the signal and beside the engine's
    python experiments/exp12_transcribe/exp12.py measure RUN_DIR/model data/exp11/passages.json data/exp02/cache

    # the engine's own joins against the trained model's marks (tools/marks.py makes them, here for
    # data/exp02/cache/*.npz), on experiment 5's passages; the project's own python
    TAWQIT_MODEL=data/vendor/tawqit-small uv run python -I experiments/exp12_transcribe/exp12.py joins MARKS_FOLDER

    # the same check on whole recordings: results as they were, and with joins on marks (tools/refine.py marks)
    uv run python -I experiments/exp12_transcribe/exp12.py results BEFORE_FOLDER AFTER_FOLDER AUDIO_FOLDER

`probe`, `train` and `measure` need torch, torchaudio and transformers from its main branch, not
the project's environment. DATA_FOLDER is one made by experiment 10's `train.py pack`.

`measure` times the words two ways. The library's way lets each start and end move at most
0.48 s from where the rough output put the word. A reciter who holds a word's last sound for
two seconds before a pause is beyond that: the rough output's last letter comes early, and the
word is ended there. Our way leaves an end, and the next word's start, free anywhere in the gap
the rough output leaves between the two words, and takes each mark at its strongest frame.
"""

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np

RATE = 16000
FRAME_S = 0.01  # one frame of the spectrogram, and of the output that marks starts and ends
REST_S = 0.15  # a gap this long between two words is a pause
LONGEST_S, SHORTEST_S = 28.0, 2.0  # the model takes 30 s at most in training
BASMALA_ROW = "بسم الله الرحمن الرحيم"  # how experiment 10 writes a basmala no ayah holds
MARKS = re.compile("[ً-ٰٟۖ-ۭـ࣓-ࣿ]")
IN_SPEECH = 0.25  # what a start or end counts for where the signal does not give it
ROOM_PROB, NOISE_PROB, NOISE_SNR_DB = 0.6, 0.6, (12.0, 30.0)  # with --rooms: how many clips are heard in a room, and over a noise this far under them
BESIDE_PAUSE, BESIDE_SPEECH = 2, 5  # frames either side of an exact edge, and of another, not counted as "no edge here"
# A word that begins with one of these straight after a vowel begins as the mouth closes for it: the level falls
# 18 dB and more, stays down, and comes back. The engine and the phone-level aligner put a ta, a kaf or a fa
# there; a qaf they put where it is let go, 95 ms later at the median. So where a qaf's closing is not found, the
# engine's time is no label at all, and nothing is asked of the model for some way either side of it.
CLOSING = "تطكقف"
LET_GO_LATE = "ق"
BLIND = (15, 5)  # frames before and after such a start that nothing is asked for
LEVEL_HOP = 40  # 2.5 ms


def written(word: str) -> str:
    """A word of the Uthmani text without its marks, as experiment 11 gives the model its text."""
    return MARKS.sub("", word.replace("ٱ", "ا"))


_state: dict = {}


def level(wave: np.ndarray) -> np.ndarray:
    """Level in dB, 10 ms windows every 2.5 ms."""
    size, window = 160, np.hanning(160)
    n = (wave.shape[0] - size) // LEVEL_HOP + 1
    out = np.empty(max(n, 0))
    for a in range(0, n, 20000):  # a long recording, a part at a time
        idx = np.arange(a, min(a + 20000, n))[:, None] * LEVEL_HOP + np.arange(size)[None, :]
        out[a : a + idx.shape[0]] = 10 * np.log10((wave[idx] ** 2 * window).mean(axis=1) + 1e-10)
    return out


def closing_onset(lv: np.ndarray, near: float, fall_db: float = 18.0) -> float | None:
    """When the mouth closes, if it does so once within a quarter of a second of `near`: the level falls from a
    full voice, stays down for 30 to 200 ms, and comes back. None if it does not, or does so twice."""
    offset, step = 80 / RATE, LEVEL_HOP / RATE
    a, b = max(int((near - 0.25 - offset) / step), 0), min(int((near + 0.25 - offset) / step), lv.shape[0])
    if b - a < 100:
        return None
    seg = lv[a:b]
    lo, hi = np.percentile(seg, [10, 85])
    if hi - lo < fall_db:
        return None
    padded = np.concatenate([[False], seg < (lo + hi) / 2, [False]])
    turns = np.flatnonzero(padded[1:] != padded[:-1])
    found = None
    for s, e in zip(turns[::2], turns[1::2]):
        if not 12 <= e - s <= 80 or s < 24 or e > seg.shape[0] - 8:
            continue
        if np.median(seg[s - 24 : s]) < lo + 0.7 * (hi - lo):
            continue
        if found is not None:
            return None
        found = (a + s) * step + offset
    return found


def closes(before: str, word: str) -> str | None:
    """The first sound of `word` (Uthmani text, as is `before`) if the signal may show where it begins when
    read on after `before`: one of CLOSING, after a vowel. After "al-" the first sound heard is the lam, or
    the letter that swallows it."""
    from tawqit.letters import _key, letters

    keys = [_key(u) for u in letters(word)]
    if keys[:2] == ["ا", "ل"] and len(keys) > 2:
        first = keys[2] if keys[2] in "تثدذرزسشصضطظلن" else "ل"
    else:
        first = keys[0]
    last = letters(before)[-1]
    voiced = bool(set("َُِ") & set(last)) or _key(last) in "اوي"
    return first if first in CLOSING and voiced else None


def _kept(job: tuple[dict, str]) -> list | None:
    """A passage's words with the times experiment 10 gave them: [text, start, end, False], text None for a basmala row."""
    p, corpus = job[0], _state["corpus"]
    at, last, rows = corpus.ayah_words[(p["surah"], p["ayahs"][0])][0], corpus.ayah_words[(p["surah"], p["ayahs"][-1])][1], []
    for letters, start, end in p["words"]:
        if letters == BASMALA_ROW:
            rows.append([None, start, end, False])  # not a word of these ayahs: clips are cut clear of it
        elif at <= last and corpus.words[at].letters == letters:
            rows.append([written(corpus.words[at].text), start, end, False])
            at += 1
        else:
            return None
    return rows


def _timed(job: tuple[dict, str]) -> list | None:
    """A passage's words timed again by the engine, as experiment 10 does it, the last item saying whether the
    signal itself gives the word's start: it begins with a hiss straight after a voiced sound."""
    p, waves = job
    corpus, acoustic, exp02 = _state["corpus"], _state["acoustic"], _state["exp02"]
    heard = np.asarray(np.memmap(waves, dtype=np.int16, mode="r")[p["at"] : p["at"] + p["samples"]], dtype=np.float32) / 32767
    log_probs = acoustic.log_probs_windowed(heard)
    located = _state["locator"].locate(acoustic.greedy(log_probs).letters)
    lo, hi = corpus.ayah_words[(p["surah"], p["ayahs"][0])][0], corpus.ayah_words[(p["surah"], p["ayahs"][-1])][1]
    if located is None or len(located.locations) != 1:
        return None
    loc = located.locations[0]
    if loc.first_word < lo - 1 or loc.last_word > hi + 1:
        return None
    aligned = _state["align"](log_probs, corpus, loc.letter_start, loc.letter_end)
    if aligned is None or aligned.restart.any() or not aligned.whole.all() or (aligned.confidence < 0.5).mean() > 0.05:
        return None
    starts, ends = _state["snapped"](heard, aligned, corpus, lead_s=acoustic.lead_s)
    rows = [[None if w < 0 else written(corpus.words[int(w)].text), float(a), float(b), False] for w, a, b in zip(aligned.words, starts, ends)]
    for i, onset in exp02.find_hisses(aligned, corpus, heard):
        if starts[i] == ends[i - 1] and abs(onset - starts[i]) <= 0.15 and rows[i - 1][1] < onset < rows[i][2]:
            rows[i][1] = rows[i - 1][2] = float(onset)
            rows[i][3] = True
    if _state["closings"]:
        lv = level(heard)
        for i in range(1, len(rows)):
            w, v = int(aligned.words[i]), int(aligned.words[i - 1])
            if w < 0 or v < 0 or aligned.restart[i] or starts[i] != ends[i - 1] or rows[i][3]:
                continue
            sound = closes(corpus.words[v].text, corpus.words[w].text)
            if sound is None:
                continue
            onset = closing_onset(lv, float(starts[i]))
            if onset is not None and abs(onset - starts[i]) <= 0.2 and rows[i - 1][1] < onset < rows[i][2]:
                rows[i][1] = rows[i - 1][2] = float(onset)
                rows[i][3] = True
            elif sound in LET_GO_LATE:
                rows[i][3] = None  # the engine's time is where the sound is let go: no label
    return [[text, round(a, 3), round(b, 3), sure] for text, a, b, sure in rows]


def _init(engine: str | None, closings: bool = False) -> None:
    from tawqit.text import Corpus

    root = Path(__file__).resolve().parents[2]
    _state["corpus"] = Corpus(root / "data" / "text" / "hafs_uthmani.json")
    _state["closings"] = closings
    if engine:
        sys.path.insert(0, str(root / "experiments" / "exp02_align"))
        import exp02
        from tawqit.acoustic import Acoustic
        from tawqit.align import align
        from tawqit.locate import Locator
        from tawqit.timing import snapped

        _state.update(exp02=exp02, align=align, snapped=snapped, locator=Locator(_state["corpus"]),
                      acoustic=Acoustic(Path(engine) / "model.int8.onnx", Path(engine) / "tokens.txt", threads=1))  # fmt: skip


def label(folders: list[str], engine: str | None, to: str, procs: int, closings: bool = False) -> None:
    """Beside each folder's passages, their words in the spelling the model reads, each with its times."""
    from multiprocessing import Pool

    with Pool(procs, initializer=_init, initargs=(engine, closings)) as pool:
        for folder in map(Path, folders):
            passages = json.loads((folder / "passages.json").read_text(encoding="utf-8"))
            out = pool.map(_timed if engine else _kept, [(p, str(folder / "waves.bin")) for p in passages], chunksize=8)
            (folder / to).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
            kept = [rows for rows in out if rows]
            print(f"{folder}: {len(kept)} of {len(out)} passages kept, {sum(len(r) for r in kept)} words, "
                  f"{sum(row[3] is True for r in kept for row in r)} starts the signal gives, "
                  f"{sum(row[3] is None for r in kept for row in r)} left without a label", flush=True)  # fmt: skip


# ---------------------------------------------------------------------------------------------- clips


def stretches(passages: list, labels: list) -> list:
    """Each run of words a clip may be cut from: a passage, or the part of one clear of a basmala row."""
    out = []
    for p, rows in zip(passages, labels):
        if not rows:
            continue
        run = []
        for k, row in enumerate([*rows, [None]]):
            if row[0] is not None:
                run.append(k)
            elif run:
                mine = [rows[i] for i in run]
                before = mine[0][1] - (rows[run[0] - 1][2] if run[0] else 0.0)  # silence, or a basmala's end, before the first word
                after = (rows[run[-1] + 1][1] if run[-1] + 1 < len(rows) else p["seconds"]) - mine[-1][2]
                out.append({
                    "p": p, "text": [r[0] for r in mine], "starts": np.array([r[1] for r in mine]), "ends": np.array([r[2] for r in mine]),
                    "sure": np.array([r[3] is True for r in mine]), "blind": np.array([r[3] is None for r in mine]),
                    "before": before, "after": after, "seconds": mine[-1][2] - mine[0][1],
                })  # fmt: skip
                run = []
    return [s for s in out if s["seconds"] >= SHORTEST_S or len(s["text"]) >= 2]


def cut(s: dict, rng: np.random.Generator) -> dict | None:
    """A clip of at most LONGEST_S from a stretch: where it starts and ends, its words, and each word's edges."""
    starts, ends, n = s["starts"], s["ends"], len(s["text"])
    gap = np.concatenate([[s["before"]], starts[1:] - ends[:-1], [s["after"]]])  # gap[k] is before word k; gap[n] after the last
    gap = np.maximum(gap, 0.0)  # a last word's end can pass its recording's by a rounding
    rest = gap >= REST_S
    rest[0] = rest[n] = True  # a stretch starts and ends in silence, or at a basmala read apart
    opens = np.flatnonzero(rest[:n])
    i = int(rng.choice(opens)) if rng.random() < 0.85 else int(rng.integers(n))
    target = rng.uniform(4.0, LONGEST_S - 1.5)
    j = i
    while j + 1 < n and ends[j + 1] - starts[i] <= target:
        j += 1
    if ends[j] - starts[i] > LONGEST_S - 1.5:
        return None  # one word longer than a clip may be
    closes = np.flatnonzero(rest[i + 1 : j + 2])
    if closes.size and rng.random() < 0.85:
        j = i + int(closes[-1])
    lead = float(rng.uniform(0, min(gap[i], 0.6))) if rest[i] else 0.0
    tail = float(rng.uniform(0, min(gap[j + 1], 0.9))) if rest[j + 1] else 0.0
    a, b = starts[i] - lead, ends[j] + tail
    return {
        "a": float(a), "b": float(b), "text": s["text"][i : j + 1],
        "starts": starts[i : j + 1] - a, "ends": ends[i : j + 1] - a,
        # exact: at a pause, or where a hiss begins the word (which is also where the word before it ends)
        "start_at_pause": rest[i : j + 1] | s["sure"][i : j + 1], "end_at_pause": rest[i + 1 : j + 2] | np.append(s["sure"][i + 1 : j + 1], False),
        # no label: such a start, and the end of the word before it, which is the same moment
        "start_blind": s["blind"][i : j + 1] & ~rest[i : j + 1], "end_blind": np.append(s["blind"], False)[i + 1 : j + 2] & ~rest[i + 1 : j + 2],
    }  # fmt: skip


def edges(clip: dict, frames: int, other: float = IN_SPEECH) -> tuple[np.ndarray, np.ndarray]:
    """For each frame of a clip, whether a word starts and whether one ends there, and how much each answer counts."""
    target = np.zeros((frames, 2), dtype=np.float32)
    weight = np.ones((frames, 2), dtype=np.float32)
    for channel, (times, at_pause, blind) in enumerate(((clip["starts"], clip["start_at_pause"], clip["start_blind"]),
                                                        (clip["ends"], clip["end_at_pause"], clip["end_blind"]))):  # fmt: skip
        where = np.clip(np.rint(times / FRAME_S).astype(int), 0, frames - 1)
        for f, pause, unknown in zip(where, at_pause, blind):
            if unknown:
                weight[max(f - BLIND[0], 0) : f + BLIND[1] + 1, channel] = 0.0
            else:
                reach = BESIDE_PAUSE if pause else BESIDE_SPEECH
                weight[max(f - reach, 0) : f + reach + 1, channel] = 0.0
        for f, pause, unknown in zip(where, at_pause, blind):
            if not unknown:
                target[f, channel] = 1.0
                weight[f, channel] = 1.0 if pause else other
    return target, weight


class Batches:
    """Item `step` is a whole batch of clips, made from the step's own random numbers."""

    def __init__(self, folders: list[str], labels: str, model: str, steps: int, batch_seconds: float, seed: int, held_back: bool, other: float = IN_SPEECH,
                 rooms: str | None = None, min_range: float = 0.0):  # fmt: skip
        self.model, self.steps, self.batch_seconds, self.seed, self.other = model, steps, batch_seconds, seed, other
        self.rooms, self.room_sound = rooms, None
        self.stretches = []
        for folder in map(Path, folders):
            passages = json.loads((folder / "passages.json").read_text(encoding="utf-8"))
            words = json.loads((folder / labels).read_text(encoding="utf-8"))
            for p in passages:
                p["waves"] = str(folder / "waves.bin")
            keep = [k for k in range(len(passages)) if (k % 25 == 0) == held_back]  # experiment 10 holds back the same ones
            if min_range and not held_back:
                # A recording with room sound in its pauses: the engine misses some of them, and each one missed
                # would be taught as a place where nobody stopped.
                sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))  # the training's own Python has no tawqit
                from tawqit.signal import envelope_db, levels

                packed = np.memmap(folder / "waves.bin", dtype=np.int16, mode="r")
                had = len(keep)
                keep = [k for k in keep if words[k] and _range(packed, passages[k], envelope_db, levels) >= min_range]
                print(f"{folder}: {had - len(keep)} of {had} passages left out, having under {min_range:.0f} dB from loud to quiet or no labels", flush=True)
            mine = stretches([passages[k] for k in keep], [words[k] for k in keep])
            print(f"{folder}: {len(mine)} stretches, {sum(s['seconds'] for s in mine) / 3600:.1f} h {'held back' if held_back else 'to learn from'}", flush=True)
            self.stretches += mine
        odds = np.array([s["seconds"] for s in self.stretches])
        self.odds = odds / odds.sum()
        self.packed, self.processor = {}, None

    def __len__(self) -> int:
        return self.steps

    def __getitem__(self, step: int) -> dict:
        from transformers import AutoProcessor

        if self.processor is None:
            self.processor = AutoProcessor.from_pretrained(self.model)
            self.prompt = self.processor.apply_transcription_request(np.zeros(RATE, dtype=np.float32), language="ar", tokenize=False)[0]
            self.blank = self.processor.alignment_tokenizer.convert_tokens_to_ids(self.processor.word_start_token)
        rng = np.random.default_rng([self.seed, step])
        clips, total = [], 0.0
        while total < self.batch_seconds:
            s = self.stretches[int(rng.choice(len(self.stretches), p=self.odds))]
            c = cut(s, rng)
            if c is None:
                continue
            path = s["p"]["waves"]
            if path not in self.packed:
                self.packed[path] = np.memmap(path, dtype=np.int16, mode="r")
            lo = s["p"]["at"] + int(round(c["a"] * RATE))
            hi = min(s["p"]["at"] + int(round(c["b"] * RATE)), s["p"]["at"] + s["p"]["samples"])
            c["wave"] = np.asarray(self.packed[path][lo:hi], dtype=np.float32) / 32767
            if self.rooms:
                if self.room_sound is None:
                    held = np.load(self.rooms)
                    self.room_sound, self.room_edges, self.room_odds = held["sound"], held["edges"], held["rings"] / held["rings"].sum()
                k = int(rng.choice(len(self.room_odds), p=self.room_odds)) if rng.random() < ROOM_PROB else None
                c["wave"] = spoiled(c["wave"], rng, None if k is None else self.room_sound[self.room_edges[k] : self.room_edges[k + 1]])
            labels = [ids for _, ids in self.processor._map_to_ctc_labels(" ".join(c["text"]), False)]
            if len(labels) != len(c["text"]) or not all(labels):
                continue  # a word the timing output has no letters for
            c["ctc"] = [i for ids in labels for i in ids]
            clips.append(c)
            total += c["wave"].shape[0] / RATE
        text = [self.prompt + " ".join(c["text"]) + "<|endoftext|>" for c in clips]
        batch = self.processor(audio=[c["wave"] for c in clips], text=text, output_labels=True, sampling_rate=RATE, return_tensors="pt")
        frames = batch["input_features"].shape[1]
        made = [edges(c, int(batch["attention_mask"][k].sum()), self.other) for k, c in enumerate(clips)]
        target = np.zeros((len(clips), frames, 2), dtype=np.float32)
        weight = np.zeros((len(clips), frames, 2), dtype=np.float32)
        for k, (t, w) in enumerate(made):
            target[k, : t.shape[0]], weight[k, : w.shape[0]] = t, w
        import torch

        return {
            "input_features": batch["input_features"], "attention_mask": batch["attention_mask"],
            "decoder_input_ids": batch["decoder_input_ids"], "labels": batch["labels"],
            "edge_target": torch.from_numpy(target), "edge_weight": torch.from_numpy(weight),
            "ctc_labels": torch.tensor([i for c in clips for i in c["ctc"]], dtype=torch.long),
            "ctc_lengths": torch.tensor([len(c["ctc"]) for c in clips], dtype=torch.long),
            "blank": self.blank, "seconds": total,
            "at_pause": [(c["starts"], c["start_at_pause"], c["ends"], c["end_at_pause"]) for c in clips],
        }  # fmt: skip


def _range(packed, p: dict, envelope_db, levels) -> float:
    lv = levels(envelope_db(np.asarray(packed[p["at"] : p["at"] + p["samples"]], dtype=np.float32) / 32767))
    return lv.loud - lv.floor


def spoiled(wave: np.ndarray, rng: np.random.Generator, room: np.ndarray | None) -> np.ndarray:
    """A clip as a worse recording of the same reading: in a measured room, and over a steady noise.

    The room's sound and the noise fill the pauses, as they do on most recordings of the best-known reciters,
    while the labels stay those of the clean sound: when the reciter stopped, and when he began again.
    """
    if room is not None:
        from scipy import signal

        wave = signal.oaconvolve(wave, room)[: wave.shape[0]].astype(np.float32)
    if rng.random() < NOISE_PROB:
        spectrum = np.fft.rfft(rng.standard_normal(wave.shape[0]))
        spectrum[1:] /= np.arange(1, spectrum.shape[0]) ** rng.uniform(0.0, 0.6)  # from white to pink
        noise = np.fft.irfft(spectrum, wave.shape[0])
        gain = np.sqrt(np.mean(wave**2) + 1e-9) / (np.sqrt(np.mean(noise**2)) * 10 ** (rng.uniform(*NOISE_SNR_DB) / 20))
        wave = (wave + gain * noise).astype(np.float32)
    return wave


# ---------------------------------------------------------------------------------------------- the model


def losses(model, batch: dict, device, edge_gain: float) -> dict:
    """The three costs of one batch: the reading, the rough placing of words, and their starts and ends."""
    import torch
    import torch.nn.functional as F

    features = batch["input_features"].to(device, dtype=model.dtype)
    mask = batch["attention_mask"].to(device)
    encoded = model.model.encoder(features, attention_mask=mask, output_hidden_states=True)
    read = model(
        encoder_outputs=encoded, attention_mask=mask,
        decoder_input_ids=batch["decoder_input_ids"].to(device), labels=batch["labels"].to(device),
    )  # fmt: skip
    timing = model.get_alignment_logits(encoded, features, mask)
    # Words placed roughly: CTC over the encoder's frames. As published, this output is only good among the
    # letters of the text in hand (over all of its 14,965 classes one unused class wins every frame), which is
    # how the library aligns with it, so the cost is counted the same way: each clip among its own classes.
    wide = timing.word_timestamp_logits.float()
    step = model.config.encoder_config.subsampling_factor
    lengths = torch.div(mask.sum(1) + step - 1, step, rounding_mode="floor").clamp(max=wide.shape[1])
    placed, at = wide.new_zeros(()), 0
    for k, n in enumerate(batch["ctc_lengths"].tolist()):
        labels = batch["ctc_labels"][at : at + n].to(device)
        at += n
        classes, targets = torch.cat([labels, labels.new_tensor([batch["blank"]])]).unique(return_inverse=True)
        blank = int((classes == batch["blank"]).nonzero()[0])
        log_probs = wide[k, : lengths[k], classes].log_softmax(-1)
        placed = placed + F.ctc_loss(log_probs[:, None], targets[None, :-1], lengths[k : k + 1], labels.new_tensor([n]), blank=blank,
                                     reduction="sum", zero_infinity=True) / n  # fmt: skip
    placed = placed / len(batch["ctc_lengths"])
    # starts and ends: one yes or no for each frame
    logits = timing.word_boundary_logits.float()
    target, weight = batch["edge_target"].to(device), batch["edge_weight"].to(device)
    each = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    each = each * weight * torch.where(target > 0, edge_gain, 1.0)
    marked = (each.sum() / weight.sum().clamp(min=1))
    return {"read": read.loss.float(), "placed": placed, "edges": marked, "logits": logits.detach()}


def near(logits: np.ndarray, batch: dict) -> dict:
    """How near each labelled start and end the output's strongest frame within 0.1 s of it lies, in frames (signed):
    apart for the edges the signal gives exactly (at a pause, or a hiss) and for the others."""
    found = {"start_exact": [], "start_other": [], "end_exact": [], "end_other": []}
    strength = {k: [] for k in found}
    for k, (starts, start_pause, ends, end_pause) in enumerate(batch["at_pause"]):
        frames = int(batch["attention_mask"][k].sum())
        for channel, name, times, pauses in ((0, "start", starts, start_pause), (1, "end", ends, end_pause)):
            for t, pause in zip(np.asarray(times).tolist(), np.asarray(pauses).tolist()):  # the loader hands them on as tensors
                f = min(max(int(round(t / FRAME_S)), 0), frames - 1)
                lo, hi = max(f - 10, 0), min(f + 11, frames)
                window = logits[k, lo:hi, channel]
                key = f"{name}_{'exact' if pause else 'other'}"
                found[key].append(lo + int(window.argmax()) - f)
                strength[key].append(float(window.max()))
    return {k: (np.array(v), np.array(strength[k])) for k, v in found.items()}


def report(seen: dict) -> str:
    rows = []
    for name, (lag, strength) in seen.items():
        if lag.size:
            rows.append(f"{name.replace('_', ' '):>18}: n {lag.size:5d}  peak {np.median(lag) * 10:+4.0f} ms from it (median)  within 20 ms {np.mean(np.abs(lag) <= 2):5.1%}"
                        f"  strongest logit there {np.median(strength):+5.1f}")  # fmt: skip
    return "\n".join(rows)


def loader(batches: Batches, workers: int):
    import torch

    return torch.utils.data.DataLoader(batches, batch_size=None, shuffle=False, num_workers=workers, prefetch_factor=2 if workers else None, persistent_workers=bool(workers))


def check(model, held, device, edge_gain: float) -> tuple[dict, str]:
    import torch

    model.eval()
    sums, n, lags = {"read": 0.0, "placed": 0.0, "edges": 0.0}, 0, None
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        for batch in held:
            got = losses(model, batch, device, edge_gain)
            for k in sums:
                sums[k] += got[k].item()
            n += 1
            seen = near(got["logits"].cpu().numpy(), batch)
            lags = seen if lags is None else {k: (np.concatenate([lags[k][0], v[0]]), np.concatenate([lags[k][1], v[1]])) for k, v in seen.items()}
    model.train()
    return {k: v / n for k, v in sums.items()}, report(lags)


def load(path: str, device):
    import torch
    from transformers import AutoModelForSpeechSeq2Seq

    return AutoModelForSpeechSeq2Seq.from_pretrained(path, dtype=torch.float32).to(device)


def probe(args) -> None:
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load(args.model, device)
    held = loader(Batches(args.data, args.labels, args.model, args.batches, args.batch_seconds, 7, True), args.workers)
    costs, table = check(model, held, device, args.edge_gain)
    print("held back, as published: " + "  ".join(f"{k} {v:.4f}" for k, v in costs.items()))
    print(table)


def train(args) -> None:
    import torch

    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    model = load(args.model, device)
    model.train()
    # Kept whole, the encoder's inner results for a 100 s batch and the optimizer's do not fit in 16 GB;
    # working them out again on the way back costs little time.
    getattr(model, "activation_checkpointing_enable", model.gradient_checkpointing_enable)()
    if args.freeze_decoder:
        for p in model.model.decoder.parameters():
            p.requires_grad_(False)
    heads = [p for n, p in model.named_parameters() if "alignment_head" in n]
    body = [p for n, p in model.named_parameters() if "alignment_head" not in n and p.requires_grad]
    opt = torch.optim.AdamW([{"params": body, "lr": args.lr}, {"params": heads, "lr": args.lr * args.heads_lr}], weight_decay=0.01)
    rate = lambda step: min((step + 1) / args.warmup, 0.5 * (1 + math.cos(math.pi * min(step / args.steps, 1.0))) * 0.95 + 0.05)
    schedule = torch.optim.lr_scheduler.LambdaLR(opt, rate)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    feed = loader(Batches(args.data, args.labels, args.model, args.steps, args.batch_seconds, args.seed, False, args.other, args.rooms, args.min_range), args.workers)
    held = loader(Batches(args.data, args.labels, args.model, args.valid_batches, args.batch_seconds, 7, True), 2)
    costs, table = check(model, held, device, args.edge_gain)
    print("step     0  held back: " + "  ".join(f"{k} {v:.4f}" for k, v in costs.items()) + "\n" + table, flush=True)
    started, heard, running = time.time(), 0.0, {}
    for step, batch in enumerate(feed, start=1):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            got = losses(model, batch, device, args.edge_gain)
        loss = args.read * got["read"] + args.placed * got["placed"] + args.edges * got["edges"]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(body + heads, 1.0)
        opt.step()
        schedule.step()
        heard += batch["seconds"]
        for k in ("read", "placed", "edges"):
            running[k] = 0.95 * running.get(k, got[k].item()) + 0.05 * got[k].item()
        if step % args.log_every == 0:
            took = time.time() - started
            print(f"step {step:5d}  " + "  ".join(f"{k} {v:.4f}" for k, v in running.items()) + f"  {heard / took:.0f}x real time  "
                  f"{(args.steps - step) * took / step / 60:.0f} min left  {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)  # fmt: skip
        if step % args.check_every == 0 or step == args.steps:
            costs, table = check(model, held, device, args.edge_gain)
            print(f"step {step:5d}  held back: " + "  ".join(f"{k} {v:.4f}" for k, v in costs.items()) + "\n" + table, flush=True)
    model.save_pretrained(out / "model")
    from transformers import AutoProcessor

    AutoProcessor.from_pretrained(args.model).save_pretrained(out / "model")
    print("saved", out / "model", flush=True)


def place(start_scores: np.ndarray, end_scores: np.ndarray, rough: list, window: int = 48, penalty: float = 0.05, shortest: int = 6) -> list | None:
    """Each word's start and end frame: the best-scoring frames, in order, each word at least `shortest` frames.

    `rough` is each word's (start, end) frame from the rough output. An edge may lie anywhere in the gap the rough
    output leaves beside it at no cost, and up to `window` frames outside that, at `penalty` a frame.
    """
    frames, n, at = start_scores.shape[0], len(rough), np.arange(start_scores.shape[0])
    total, back = None, []
    for k in range(2 * n):
        i, is_end = divmod(k, 2)
        if is_end:
            lo, hi = rough[i][1], (rough[i + 1][0] if i + 1 < n else rough[i][1])
        else:
            lo, hi = (rough[i - 1][1] if i else rough[i][0]), rough[i][0]
        lo, hi = min(lo, hi), max(lo, hi)
        away = np.maximum(lo - at, 0) + np.maximum(at - hi, 0)
        score = np.where(away <= window, (end_scores if is_end else start_scores) - penalty * away, -np.inf)
        if total is None:
            total = score
            back.append(None)
            continue
        best = np.maximum.accumulate(total)
        where = np.maximum.accumulate(np.where(total >= best, at, 0))
        gap = shortest if is_end else 0
        reach, source = np.full(frames, -np.inf), np.zeros(frames, dtype=int)
        reach[gap:], source[gap:] = best[: frames - gap], where[: frames - gap]
        total = score + reach
        back.append(source)
    if not np.isfinite(total.max()):
        return None
    f, placed = int(total.argmax()), []
    for k in range(2 * n - 1, -1, -1):
        placed.append(f)
        if back[k] is not None:
            f = int(back[k][f])
    placed.reverse()
    return [(placed[2 * i], placed[2 * i + 1]) for i in range(n)]


def measure(model_dir: str, passages_path: str, cache: str, limit: int | None) -> None:
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
    from transformers.models.cohere_asr_v2.modeling_cohere_asr_v2 import CohereAsrV2AlignmentLogits

    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    processor = AutoProcessor.from_pretrained(model_dir)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(model_dir, dtype=torch.float32).to(device).eval()
    passages = json.loads(Path(passages_path).read_text())[:limit]
    kinds = ["ayah_start", "ayah_end", "pause_start", "pause_end", "hiss_start"]
    errors = {who: {k: [] for k in kinds} for who in ("the engine", "the library's placing", "our placing")}
    timed = 0
    for p in passages:
        wave = np.load(Path(cache) / f"{p['index']:04d}.npz")["wave"].astype(np.float32) / 32767
        rows = [written(w).split() for w in p["words"]]  # a basmala is one row of four words
        text = " ".join(" ".join(r) for r in rows)
        inputs = processor.apply_transcription_request(wave, language="ar").to(device, dtype=model.dtype)
        with torch.inference_mode():
            encoded = model.model.encoder(inputs.input_features, attention_mask=inputs.attention_mask, output_hidden_states=True)
            logits = model.get_alignment_logits(encoded, inputs.input_features, inputs.attention_mask)

        def words(given) -> list | None:
            got = processor.align_word_timestamps(text, given, inputs.attention_mask, language="ar", audio_chunk_index=inputs.audio_chunk_index)
            got = got[0] if isinstance(got, list) else got
            return [c["timestamp"] for c in got["chunks"]] if len(got["chunks"]) == sum(len(r) for r in rows) else None

        library = words(logits)
        rough = words(CohereAsrV2AlignmentLogits(word_timestamp_logits=logits.word_timestamp_logits))
        if library is None or rough is None:
            continue
        lengths = inputs.attention_mask.sum(1).tolist()
        scores = torch.cat([logits.word_boundary_logits[k, :n] for k, n in enumerate(lengths)]).float()
        # As logits, not probabilities: a mark is strong over several frames, all of them near certain, and among
        # probabilities that are all nearly one the penalty for distance picks the frame, 11 ms early at the median.
        scores = scores.cpu().numpy().astype(np.float64)
        ours = place(scores[:, 0], scores[:, 1], [(int(round(a / FRAME_S)), int(round(b / FRAME_S))) for a, b in rough])
        ours = library if ours is None else [(a * FRAME_S, b * FRAME_S) for a, b in ours]
        timed += 1
        by_row, at = {"the library's placing": ([], []), "our placing": ([], [])}, 0
        for r in rows:
            for who, times in (("the library's placing", library), ("our placing", ours)):
                by_row[who][0].append(times[at][0])
                by_row[who][1].append(times[at + len(r) - 1][1])
            at += len(r)
        by_row["the engine"] = (p["starts"], p["ends"])
        for kind, row, early, late in p["checks"]:
            for who, (starts, ends) in by_row.items():
                t = starts[row] if kind.endswith("start") else ends[row]
                errors[who][kind].append(min(t - early, 0.0) + max(t - late, 0.0))
    print(f"{model_dir}: {timed} of {len(passages)} passages timed in full; error in ms, bias is the median signed error")
    print(f"{'':48} {'n':>5} {'bias':>7} {'median':>7} {'p90':>7} {'<=20ms':>7} {'<=50ms':>7} {'<=100ms':>7} {'>300ms':>7}")
    names = {"ayah_start": "ayah start", "ayah_end": "ayah end", "pause_start": "word start after a pause", "pause_end": "word end before a pause", "hiss_start": "word start, no pause (hiss)"}
    for kind in kinds:
        for who in errors:
            e = np.array(errors[who][kind])
            a = np.abs(e)
            if e.size:
                print(f"{names[kind] + ', ' + who:48} {e.size:>5} {np.median(e) * 1000:>+7.0f} {np.median(a) * 1000:>7.0f} {np.percentile(a, 90) * 1000:>7.0f} "
                      f"{(a <= 0.02).mean():>7.1%} {(a <= 0.05).mean():>7.1%} {(a <= 0.1).mean():>7.1%} {(a > 0.3).mean():>7.1%}")  # fmt: skip


def joins(marks_dir: str, tracked_file: str | None = None) -> None:
    """Experiment 5's check of words read on with no pause, with joins moved to the trained model's marks.

    The engine keeps the words and the pauses, and the model only says where, near a join the engine found, a
    word starts (tawqit.edges). First the joins the signal can judge, a word beginning with a hiss: for the
    engine, for the phone-level refinement, and for each with those joins moved. Then every other join, where
    nothing can judge: how far the marks, the engine and the refinement lie from one another.
    """
    import copy

    root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(root / "experiments" / "exp02_align"), str(root / "experiments" / "exp05_refine")]
    import exp02
    import exp05
    from tawqit import edges, refine
    from tawqit.letters import Tajweed
    from tawqit.signal import activity

    def exp02_hiss(before: dict, word: dict) -> bool:  # of the joins the signal shows, those a hiss shows
        return edges.shown(before, word) and not closes(before["text"], word["text"])

    tracked = json.loads(Path(tracked_file or exp05.OUT / "tracked.json").read_text(encoding="utf-8"))
    aligned = json.loads((exp05.OUT / "mfa.json").read_text(encoding="utf-8"))["files"]
    tajweed = Tajweed(exp02.DATA / "vendor" / "quran-tajweed")
    names = ["engine alone", "engine, joins on marks", "phone-level refinement", "refinement, joins on marks"]
    closed: dict = {}  # by first sound: for each join, how far each of three starts is from where the mouth closes
    errors, asked = {name: [] for name in names}, 0
    pairs = ("marks from engine", "refinement from engine", "marks from refinement")
    apart = {kind: {pair: [] for pair in pairs} for kind in ("a sound merged or hidden", "any other")}
    faint = {"hiss": [], "a sound merged or hidden": [], "any other": []}
    for index, entry in tracked.items():
        before = entry["words"]
        for w in before:
            w["rules"] = tajweed.rules(w["surah"], w["ayah"], w["word"], w["text"]) if w["word"] else []
        clean = np.load(exp02.CACHE / f"{int(index):04d}.npz")["wave"].astype(np.float32) / 32767
        marks = np.load(Path(marks_dir) / f"{int(index):04d}.npy").astype(np.float32)[:, 0]
        after = copy.deepcopy(before)
        refine.merge(after, entry["groups"], aligned, activity(clean))
        versions = [before, copy.deepcopy(before), after, copy.deepcopy(after)]
        edges.mark(versions[1], marks)
        edges.mark(versions[3], marks)
        starts, ends = np.array([w["start"] for w in before]), np.array([w["end"] for w in before])
        touching = np.concatenate([[False], starts[1:] - ends[:-1] <= edges.TOUCHING_S])
        everywhere = edges.joined(starts, ends, marks, touching)[0]  # every join moved, to see what the marks say there
        ratio, lv = exp02.hiss(clean), level(clean)
        for i in np.flatnonzero(touching):
            b, a = before[i], after[i]
            if not b["word"] or not before[i - 1]["word"]:
                continue
            sound = closes(before[i - 1]["text"], b["text"])
            if sound and a.get("fine"):
                times = (starts[i], everywhere[i], a["start"])
                found = [closing_onset(lv, float(t)) for t in times]
                row = closed.setdefault(sound, [0, []])
                row[0] += 1
                # only where all three lead to the same closing: else they are not judged by the same thing
                if all(f is not None for f in found) and max(found) - min(found) < 0.005:
                    row[1].append([t - f for t, f in zip(times, found)])
            at = int(round(starts[i] / edges.MARK_S))
            strongest = float(marks[max(at - 15, 0) : at + 16].max())
            if exp02_hiss(before[i - 1], b):
                faint["hiss"].append(strongest < 0)
                if not a.get("fine"):
                    continue
                asked += 1
                for name, version in zip(names, versions):
                    onset = exp02.hiss_onset(ratio, version[i]["start"])
                    if onset is not None:
                        errors[name].append(version[i]["start"] - onset)
                continue
            merging = (before[i - 1]["rules"] or [None])[-1] in refine.MERGING or (b["rules"] or [None])[0] in refine.MERGING
            kind = "a sound merged or hidden" if merging else "any other"
            faint[kind].append(strongest < 0)
            if a.get("fine"):
                for pair, d in zip(pairs, (everywhere[i] - starts[i], a["start"] - starts[i], everywhere[i] - a["start"])):
                    apart[kind][pair].append(d)
    print("== word start with no pause before it, hissing first sound; error in ms")
    print(f"{'':<26} {'asked':>6} {'found':>8} {'bias':>7} {'median':>7} {'p90':>7} {'<=20ms':>7} {'<=50ms':>7}")
    for name in names:
        print(exp05._row(name, errors[name], asked))
    print("\n== word start with no pause, after a vowel, against where the mouth closes for its first sound")
    print(f"{'':<4} {'asked':>6} {'found':>6}   " + "   ".join(f"{name + ': bias, <=20, <=50 ms':>34}" for name in ("engine alone", "marks", "refinement")))
    for sound, (n, rows) in sorted(closed.items(), key=lambda kv: -len(kv[1][1])):
        e = np.array(rows)
        if e.shape[0] >= 10:
            print(f"{sound:<4} {n:>6} {e.shape[0]:>6}   " + "   ".join(
                f"{np.median(e[:, k]) * 1000:>+16.0f} {np.mean(np.abs(e[:, k]) <= 0.02):>8.1%} {np.mean(np.abs(e[:, k]) <= 0.05):>8.1%}" for k in range(3)))
    print("\n== every other join: how far apart the three put it, in ms")
    print(f"{'':<50} {'n':>6} {'bias':>6} {'median':>7} {'p90':>6} {'>50ms':>7} {'>100ms':>7} {'>300ms':>7}")
    for kind, rows in apart.items():
        for pair, d in rows.items():
            d = np.array(d) * 1000
            a = np.abs(d)
            print(f"{kind + ': ' + pair:<50} {d.size:>6} {np.median(d):>+6.0f} {np.median(a):>7.0f} {np.percentile(a, 90):>6.0f} "
                  f"{(a > 50).mean():>7.1%} {(a > 100).mean():>7.1%} {(a > 300).mean():>7.1%}")  # fmt: skip
    print("\n== joins with no mark at better than even odds within 0.15 s of where the engine put them")
    for kind, v in faint.items():
        print(f"{kind:<26} {int(np.sum(v)):>5} of {len(v)}")


def _peaks(x: np.ndarray) -> np.ndarray:
    """The frames where a mark is over even odds and no frame within 30 ms is stronger."""
    out: list[int] = []
    for f in np.flatnonzero(x > 0):
        if x[f] >= x[max(f - 3, 0) : f + 4].max() and (not out or f - out[-1] > 3):
            out.append(int(f))
    return np.array(out, dtype=int)


def marked_rests(marks: np.ndarray) -> np.ndarray:
    """The pauses a model's marks show by themselves, as rows of (from, to) in seconds: a word ends, and the
    next thing marked is a word starting REST_S or more later."""
    starts, ends = _peaks(marks[:, 0]), _peaks(marks[:, 1])
    rows = []
    for k, e in enumerate(ends):
        later = starts[starts >= e - 2]
        if later.size and later[0] - e >= REST_S / FRAME_S and (k + 1 == ends.shape[0] or ends[k + 1] > later[0]):
            rows.append((e * FRAME_S, later[0] * FRAME_S))
    return np.array(rows).reshape(-1, 2)


def rests(marks_dirs: list[str]) -> None:
    """Does a model hear the pauses? Experiment 2's passages are single ayahs' files set end to end, so the
    reciter stopped at every join of two ayahs. For the engine and for each folder of marks: at how many of
    those joins a pause is found, by reciter; how many pauses are found inside ayahs, and how many of those
    where the two words meet in a held nasal sound, where there should be next to none. And the same for
    the engine's pauses with each model's added to them."""
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "experiments" / "exp02_align"))
    import exp02
    from tawqit.acoustic import FRAME_S as LETTER_S
    from tawqit.text import FILLER
    from tawqit.timing import hummed

    exp02._init_eval("clean")
    corpus = exp02._state["corpus"]
    passages = json.loads(exp02.PASSAGES.read_text())
    names = ["engine", *[Path(d).name for d in marks_dirs], *[f"engine or {Path(d).name}" for d in marks_dirs]]
    tally: dict = {}
    for index, p in enumerate(passages):
        files = [Path(d) / f"{index:04d}.npy" for d in marks_dirs]
        a = exp02._aligned_passage((index, p)) if all(f.exists() for f in files) else None
        if a is None:
            continue
        al = a["aligned"]
        starts, ends = exp02.METHODS["snapped"](a["wave"], al, corpus)
        shown = [marked_rests(np.load(f).astype(np.float32)) for f in files]
        mine = tally.setdefault(p["reciter"], {"range": [], **{n: {"between": [0, 0], "inside": 0, "nasal": [0, 0]} for n in names}})
        mine["range"].append(a["range_db"])
        for i in range(1, len(al.words)):
            if al.words[i] == FILLER or al.words[i - 1] == FILLER:
                continue
            before, word = corpus.words[int(al.words[i - 1])], corpus.words[int(al.words[i])]
            between, nasal = (before.surah, before.ayah) != (word.surah, word.ayah), hummed(before, word)
            lo, hi = al.last[i - 1] * LETTER_S - 0.3, al.first[i] * LETTER_S + 0.3  # around the two words' nearest letters
            found = [starts[i] - ends[i - 1] > 0.05, *[bool(((r[:, 0] < hi) & (r[:, 1] > lo) & (r[:, 0] > lo - 0.5) & (r[:, 1] < hi + 0.5)).any()) for r in shown]]
            found += [found[0] or f for f in found[1:]]  # what the marks would add to the engine's
            for name, f in zip(names, found):
                t = mine[name]
                if between:
                    t["between"][0] += f
                    t["between"][1] += 1
                else:
                    t["inside"] += f
                    t["nasal"][0] += f and nasal
                    t["nasal"][1] += nasal
    order = sorted(tally, key=lambda r: -np.median(tally[r]["range"]))
    print(f"{'':<28}" + "".join(f"{r[:13]:>15}" for r in order))
    print(f"{'loud to quiet, dB':<28}" + "".join(f"{np.median(tally[r]['range']):>15.0f}" for r in order))
    for title, cell in (("pause found between two ayahs", lambda t: f"{t['between'][0]} of {t['between'][1]}"), ("pauses found inside ayahs", lambda t: str(t["inside"])),
                        ("of them at a held nasal", lambda t: f"{t['nasal'][0]} of {t['nasal'][1]}")):  # fmt: skip
        print(f"\n{title}")
        for name in names:
            print(f"{name:<28}" + "".join(f"{cell(tally[r][name]):>15}" for r in order))


def results(before_dir: str, after_dir: str, audio_dir: str) -> None:
    """The hiss check on whole recordings: each word that begins with a hiss straight after a voiced sound, in
    results as they were and with their joins on marks, against where the hiss begins in the recording.
    AUDIO_FOLDER holds each result's recording under the result's file name (002.json: 002.mp3)."""
    root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(root / "experiments" / "exp02_align"), str(root / "experiments" / "exp05_refine")]
    import exp02
    import exp05
    from tawqit import edges
    from tawqit.audio import decode

    names = ["engine alone", "as they were", "joins on marks"]
    errors, asked, moved = {name: [] for name in names}, 0, []
    for path in sorted(Path(before_dir).glob("[0-9]*.json")):
        before = json.loads(path.read_text(encoding="utf-8"))["words"]
        after = json.loads((Path(after_dir) / path.name).read_text(encoding="utf-8"))["words"]
        wave = decode(str(next(Path(audio_dir).glob(f"{path.stem}.*"))))
        for i in range(1, len(before)):
            a, b = before[i - 1], before[i]
            if "coarse" not in a or "coarse" not in b or b["coarse"][0] - a["coarse"][1] > edges.TOUCHING_S:
                continue
            if not edges.shown(a, b) or closes(a["text"], b["text"]):  # a hiss, not a closing
                continue
            asked += 1
            moved.append(after[i]["start"] - b["start"])
            for name, t in zip(names, (b["coarse"][0], b["start"], after[i]["start"])):
                lo = max(t - 0.4, 0.0)  # the hiss is looked for within a quarter of a second of the time judged
                onset = exp02.hiss_onset(exp02.hiss(wave[int(lo * RATE) : int((t + 0.4) * RATE)]), t - lo)
                if onset is not None:
                    errors[name].append(t - lo - onset)
    m = np.abs(np.array(moved))
    print(f"{asked} joins; moved by the marks: {(m > 0).mean():.1%}, those by {np.median(m[m > 0]) * 1000:.0f} ms at the median, "
          f"over 50 ms {(m > 0.05).mean():.1%} of all, over 100 ms {(m > 0.1).mean():.1%}")  # fmt: skip
    print(f"{'':<26} {'asked':>6} {'found':>8} {'bias':>7} {'median':>7} {'p90':>7} {'<=20ms':>7} {'<=50ms':>7}")
    for name in names:
        print(exp05._row(name, errors[name], asked))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("label")
    t.add_argument("folders", nargs="+")
    t.add_argument("--engine", help="folder of the engine's letter model, to time the passages again with it")
    t.add_argument("--to", default="labels.json")
    t.add_argument("--procs", type=int, default=8)
    t.add_argument("--closings", action="store_true", help="with --engine: also mark the starts a closing of the mouth gives")
    for name in ("probe", "train"):
        p = sub.add_parser(name)
        p.add_argument("--model", required=True, help="folder with the model's files")
        p.add_argument("--data", required=True, nargs="+", help="folders made by experiment 10's `pack`, labelled by `label`")
        p.add_argument("--labels", default="labels.json", help="the labels' file in each folder")
        p.add_argument("--batch-seconds", type=float, default=100.0)
        p.add_argument("--workers", type=int, default=6)
        p.add_argument("--edge-gain", type=float, default=5.0, help="how much more a missed start or end costs than a false one")
    sub.choices["probe"].add_argument("--batches", type=int, default=24)
    r = sub.choices["train"]
    r.add_argument("--out", required=True)
    r.add_argument("--steps", type=int, default=3000)
    r.add_argument("--lr", type=float, default=1e-5)
    r.add_argument("--heads-lr", type=float, default=10.0, help="the timing outputs' learning rate, as a multiple of --lr")
    r.add_argument("--warmup", type=int, default=100)
    r.add_argument("--read", type=float, default=0.5, help="weight of the reading's cost")
    r.add_argument("--placed", type=float, default=0.5, help="weight of the cost of placing words roughly")
    r.add_argument("--edges", type=float, default=10.0, help="weight of the cost of starts and ends")
    r.add_argument("--other", type=float, default=IN_SPEECH, help="what a start or end counts for where the signal does not give it; 0 leaves those out")
    r.add_argument("--rooms", help="measured room responses (experiment 10's `rooms`): clips are heard in them, and over noise, with their labels kept")
    r.add_argument("--min-range", type=float, default=0.0, help="leave out passages with under this many dB from loud to quiet: their pauses are not all found")
    r.add_argument("--freeze-decoder", action="store_true")
    r.add_argument("--valid-batches", type=int, default=16)
    r.add_argument("--log-every", type=int, default=25)
    r.add_argument("--check-every", type=int, default=500)
    r.add_argument("--seed", type=int, default=1)
    m = sub.add_parser("measure")
    m.add_argument("model")
    m.add_argument("passages", help="experiment 11's passages.json")
    m.add_argument("cache", help="experiment 2's cache of the passages' sound")
    m.add_argument("--limit", type=int)
    j = sub.add_parser("joins")
    j.add_argument("marks", help="folder of the trained model's marks for experiment 2's cached passages (tools/marks.py)")
    j.add_argument("--tracked", help="the passages as the engine timed them, if not experiment 5's own file")
    c = sub.add_parser("results")
    sub.add_parser("rests").add_argument("marks", nargs="+", help="folders of marks for experiment 2's cached passages, one model each")
    c.add_argument("before", help="folder of results")
    c.add_argument("after", help="the same results with joins moved to marks")
    c.add_argument("audio", help="folder of their recordings")
    args = parser.parse_args()
    if args.command == "measure":
        measure(args.model, args.passages, args.cache, args.limit)
    elif args.command == "joins":
        joins(args.marks, args.tracked)
    elif args.command == "results":
        results(args.before, args.after, args.audio)
    elif args.command == "rests":
        rests(args.marks)
    elif args.command == "label":
        label(args.folders, args.engine, args.to, args.procs, args.closings)
    else:
        {"probe": probe, "train": train}[args.command](args)


if __name__ == "__main__":
    main()
