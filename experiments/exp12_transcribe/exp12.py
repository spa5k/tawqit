"""Experiment 12: train Cohere Transcribe 2 (nano) further on recitation, its timing outputs included.

The model (Apache 2.0, December 2026) reads speech and times the words of a text it is given: a
CTC output on the encoder's 8th block places each word roughly, in 80 ms steps, and a second
output on its 18th block marks word starts and ends every 10 ms. As published it is worse than
the engine on recitation (experiment 11). The library trains only the reading; here all three
are trained together, on experiment 10's passages, whose words the engine has timed.

Where a reciter pauses the engine's times are exact to about 20 ms, read off the silence;
inside running speech they are rougher. So a start or end at a pause counts in full, one inside
running speech counts for a quarter, and the frames just beside one inside running speech are
not held against the model at all.

    # the words of each passage as the model is to read them (run with the project's own python)
    uv run python -I experiments/exp12_transcribe/exp12.py texts DATA_FOLDER [DATA_FOLDER ...]
    # what the published model's outputs do on held-back passages, before any training
    python experiments/exp12_transcribe/exp12.py probe --model MODEL_DIR --data DATA_FOLDER ...
    python experiments/exp12_transcribe/exp12.py train --model MODEL_DIR --data DATA_FOLDER ... --out RUN_DIR

`probe` and `train` need torch, torchaudio and transformers from its main branch, not the
project's environment. DATA_FOLDER is one made by experiment 10's `train.py pack`. The result,
RUN_DIR/model, is measured with experiment 11's align.py.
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
IN_SPEECH = 0.25  # what a start or end inside running speech counts for
BESIDE_PAUSE, BESIDE_SPEECH = 2, 5  # frames either side of a start or end that are not counted as "no edge here"


def written(word: str) -> str:
    """A word of the Uthmani text without its marks, as experiment 11 gives the model its text."""
    return MARKS.sub("", word.replace("ٱ", "ا"))


def texts(folders: list[str]) -> None:
    """Beside each folder's passages, the same words in the spelling the model reads."""
    from tawqit.text import Corpus

    corpus = Corpus(Path(__file__).resolve().parents[2] / "data" / "text" / "hafs_uthmani.json")
    for folder in map(Path, folders):
        out, lost = [], 0
        for p in json.loads((folder / "passages.json").read_text(encoding="utf-8")):
            first = corpus.ayah_words[(p["surah"], p["ayahs"][0])][0]
            last = corpus.ayah_words[(p["surah"], p["ayahs"][-1])][1]
            at, row = first, []
            for letters, _, _ in p["words"]:
                if letters == BASMALA_ROW:
                    row.append(None)  # not a word of these ayahs: clips are cut clear of it
                elif at <= last and corpus.words[at].letters == letters:
                    row.append(written(corpus.words[at].text))
                    at += 1
                else:
                    row = None
                    break
            lost += row is None
            out.append(row)
        (folder / "texts.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
        print(f"{folder}: {len(out)} passages, {lost} whose words are not those ayahs in order and are left out")


# ---------------------------------------------------------------------------------------------- clips


def stretches(passages: list, words: list) -> list:
    """Each run of words a clip may be cut from: a passage, or the part of one clear of a basmala row."""
    out = []
    for p, row in zip(passages, words):
        if row is None:
            continue
        run = []
        for k, text in enumerate([*row, None]):
            if text is not None:
                run.append(k)
            elif run:
                out.append({"p": p, "rows": run, "text": [row[i] for i in run]})
                run = []
    for s in out:
        times = np.array([s["p"]["words"][i][1:] for i in s["rows"]], dtype=np.float64)
        s["starts"], s["ends"] = times[:, 0], times[:, 1]
        k0, k1, all_rows = s["rows"][0], s["rows"][-1], s["p"]["words"]
        s["before"] = s["starts"][0] - (all_rows[k0 - 1][2] if k0 else 0.0)  # silence, or a basmala's end, before the first word
        s["after"] = (all_rows[k1 + 1][1] if k1 + 1 < len(all_rows) else s["p"]["seconds"]) - s["ends"][-1]
        s["seconds"] = float(s["ends"][-1] - s["starts"][0])
    return [s for s in out if s["seconds"] >= SHORTEST_S or len(s["rows"]) >= 2]


def cut(s: dict, rng: np.random.Generator) -> dict | None:
    """A clip of at most LONGEST_S from a stretch: where it starts and ends, its words, and each word's edges."""
    starts, ends, n = s["starts"], s["ends"], len(s["rows"])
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
        "start_at_pause": rest[i : j + 1].copy(), "end_at_pause": rest[i + 1 : j + 2].copy(),
    }  # fmt: skip


def edges(clip: dict, frames: int) -> tuple[np.ndarray, np.ndarray]:
    """For each frame of a clip, whether a word starts and whether one ends there, and how much each answer counts."""
    target = np.zeros((frames, 2), dtype=np.float32)
    weight = np.ones((frames, 2), dtype=np.float32)
    for channel, (times, at_pause) in enumerate(((clip["starts"], clip["start_at_pause"]), (clip["ends"], clip["end_at_pause"]))):
        where = np.clip(np.rint(times / FRAME_S).astype(int), 0, frames - 1)
        for f, pause in zip(where, at_pause):
            reach = BESIDE_PAUSE if pause else BESIDE_SPEECH
            weight[max(f - reach, 0) : f + reach + 1, channel] = 0.0
        for f, pause in zip(where, at_pause):
            target[f, channel] = 1.0
            weight[f, channel] = 1.0 if pause else IN_SPEECH
    return target, weight


class Batches:
    """Item `step` is a whole batch of clips, made from the step's own random numbers."""

    def __init__(self, folders: list[str], model: str, steps: int, batch_seconds: float, seed: int, held_back: bool):
        self.model, self.steps, self.batch_seconds, self.seed = model, steps, batch_seconds, seed
        self.stretches = []
        for folder in map(Path, folders):
            passages = json.loads((folder / "passages.json").read_text(encoding="utf-8"))
            words = json.loads((folder / "texts.json").read_text(encoding="utf-8"))
            for p in passages:
                p["waves"] = str(folder / "waves.bin")
            keep = [k for k in range(len(passages)) if (k % 25 == 0) == held_back]  # experiment 10 holds back the same ones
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
            labels = [ids for _, ids in self.processor._map_to_ctc_labels(" ".join(c["text"]), False)]
            if len(labels) != len(c["text"]) or not all(labels):
                continue  # a word the timing output has no letters for
            c["ctc"] = [i for ids in labels for i in ids]
            clips.append(c)
            total += c["wave"].shape[0] / RATE
        text = [self.prompt + " ".join(c["text"]) + "<|endoftext|>" for c in clips]
        batch = self.processor(audio=[c["wave"] for c in clips], text=text, output_labels=True, sampling_rate=RATE, return_tensors="pt")
        frames = batch["input_features"].shape[1]
        made = [edges(c, int(batch["attention_mask"][k].sum())) for k, c in enumerate(clips)]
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
    """How near each true start and end the output's strongest frame within 0.1 s of it lies, in frames (signed)."""
    found = {"start_at_pause": [], "start_in_speech": [], "end_at_pause": [], "end_in_speech": []}
    strength = {k: [] for k in found}
    for k, (starts, start_pause, ends, end_pause) in enumerate(batch["at_pause"]):
        frames = int(batch["attention_mask"][k].sum())
        for channel, name, times, pauses in ((0, "start", starts, start_pause), (1, "end", ends, end_pause)):
            for t, pause in zip(np.asarray(times).tolist(), np.asarray(pauses).tolist()):  # the loader hands them on as tensors
                f = min(max(int(round(t / FRAME_S)), 0), frames - 1)
                lo, hi = max(f - 10, 0), min(f + 11, frames)
                window = logits[k, lo:hi, channel]
                key = f"{name}_{'at_pause' if pause else 'in_speech'}"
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
    held = loader(Batches(args.data, args.model, args.batches, args.batch_seconds, 7, True), args.workers)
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
    feed = loader(Batches(args.data, args.model, args.steps, args.batch_seconds, args.seed, False), args.workers)
    held = loader(Batches(args.data, args.model, args.valid_batches, args.batch_seconds, 7, True), 2)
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("texts")
    t.add_argument("folders", nargs="+")
    for name in ("probe", "train"):
        p = sub.add_parser(name)
        p.add_argument("--model", required=True, help="folder with the model's files")
        p.add_argument("--data", required=True, nargs="+", help="folders made by experiment 10's `pack`, with texts.json")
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
    r.add_argument("--freeze-decoder", action="store_true")
    r.add_argument("--valid-batches", type=int, default=16)
    r.add_argument("--log-every", type=int, default=25)
    r.add_argument("--check-every", type=int, default=500)
    r.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    if args.command == "texts":
        texts(args.folders)
    else:
        {"probe": probe, "train": train}[args.command](args)


if __name__ == "__main__":
    main()
