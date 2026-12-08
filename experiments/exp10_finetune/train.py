"""Train an acoustic model further, on recitation cut the way the engine cuts it.

    python train.py train  --code CODE --init model.pt --data data/exp10 --out data/exp10/run
    python train.py train  ... --data data/exp10 data/exp10/tlog --mix 0.5 0.5 --rooms data/exp10/rooms.npz
    python train.py blend  --init model.pt --checkpoint data/exp10/run/last.pt --share 0.5 --out blend.pt
    python train.py export --code CODE --checkpoint data/exp10/run/last.pt --to data/vendor/NAME
    python train.py rooms  --zip rirs_noises.zip --out data/exp10/rooms.npz
    python train.py pack   --data data/exp10/tlog --to data/exp10/packed/tlog

CODE is the `code` folder published with quran-asr-small (MIT, Abdou): its model, features,
text and augmentation are used as they are, so what is trained here loads and exports like
the original. This file needs torch and that folder only, not the engine, so it can run on
another machine that has a graphics card. It runs on CUDA, on Apple's MPS, or on the CPU.

What is different from the original training:

  - A clip is a stretch of a passage of several ayahs, cut anywhere: in a pause, between
    two words read without one, or part of the way through a word. Where a cut is not in a
    pause the model is asked for the whole words only: whatever it writes for the piece of
    a word left at that edge, or nothing, costs nothing (`STAR`).
  - The clip is scored in one piece, but each stretch of sound in it must account for its
    own letters: the CTC loss is taken breath by breath, a breath's frames running from
    just after the sound before it stopped to just after its own sound stops. A letter
    held back until the next breath no longer counts.
  - In the silence between breaths, and before and after the recitation, a letter costs:
    the model is asked for nothing there but blanks and word separators.
  - Some clips are heard in a real room: the sound is passed through a measured response
    of one (`--rooms`), where the original training had only a made-up decaying tail.
"""

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

FRAME_S = 0.04
RATE = 16000
BLANK, SEP = 0, 30
STAR = 31  # stands for anything at all, blank included, at an edge that cuts through speech
REACH_S = 1.0  # the most of a neighbouring word a clip takes in
REST_S = 0.5  # a silence this long between two words parts two breaths; a doubled stop can close for 0.45 s
SLACK_S = 0.1  # a breath's letters may be marked this long after its sound stops, or before it starts
LEAD_S = 0.6  # the most silence left before or after a clip cut in a pause
SHORTEST_S = 0.2  # a clip shorter than this is drawn again
BREATHS = 0.35  # share of clips that start and stop at a rest, as most of what the engine scores does

# The original training's degradations (its config/base.yaml), without the tempo extremes.
AUGMENT = SimpleNamespace(
    reverb_prob=0.4, reverb_rt60=(0.15, 0.8), lowpass_prob=0.4, lowpass_hz=(3400, 7500),
    noise_prob=0.5, noise_snr_db=(5, 35), gain_db=(-12, 6),
)  # fmt: skip
SPEC = SimpleNamespace(freq_masks=2, freq_mask_max=24, time_masks=8, time_mask_max=40, time_mask_ratio=0.05)
ROOM_PROB = 0.3  # share of clips heard in a measured room, when there are rooms; they get no made-up echo as well
SPEEDS, SPEED_PROB = (0.9, 1.0, 1.1), 0.6
TEMPO_PROB, TEMPO = 0.3, (0.8, 1.6)


def vendor(code: str):
    """The published training code's modules."""
    folder = str(Path(code).resolve())
    if folder not in sys.path:
        sys.path.insert(0, folder)
    from quran_asr import audio, data, features, model, text

    return SimpleNamespace(audio=audio, data=data, features=features, model=model, text=text)


# ---------------------------------------------------------------- clips


def cut(words: list, total_s: float, rng: np.random.Generator, longest: float):
    """A stretch of a passage, as (from, to, breaths, quiet, ragged).

    `from` and `to` are seconds of the passage; the times in the rest are seconds from
    `from`. `breaths` is a list of (words, end): the words of each stretch of sound and
    where their letters must have been marked by. `quiet` is the spans in which nothing is
    said. `ragged` says, for the start and for the end, whether the clip is cut there
    through speech and not in a rest.
    """
    n = len(words)
    starts, ends = np.array([w[1] for w in words]), np.array([w[2] for w in words])
    before = np.concatenate([[starts[0]], starts[1:] - ends[:-1]])  # silence before each word
    after = np.concatenate([before[1:], [total_s - ends[-1]]])
    rest_before = before >= REST_S
    rest_before[0] = True  # a passage begins and ends in silence, however little of it
    rest_after = np.concatenate([rest_before[1:], [True]])
    want = rng.uniform(min(2.0, longest), longest)
    whole = rng.random() < BREATHS
    i = int(rng.choice(np.flatnonzero(rest_before))) if whole else int(rng.integers(n))
    j = i
    while j + 1 < n and ends[j + 1] - starts[i] <= want:
        j += 1
    if whole:
        closes = np.flatnonzero(rest_after[i : j + 1])
        j = i + int(closes[-1]) if closes.size else j

    def beyond(rest: bool, gap: float, edge: bool, neighbour: int) -> float:
        """How far the clip reaches past the words asked for."""
        if rng.random() < 0.3:
            return 0.0
        if rest:
            keep_off = 0.0 if edge else 0.15  # clear of the neighbouring word
            return float(rng.uniform(0, max(min(gap - keep_off, LEAD_S), 0.0)))
        # No rest here: into the neighbouring word, across whatever short gap there is.
        return float(rng.uniform(0, max(min(gap + ends[neighbour] - starts[neighbour], REACH_S), 0.0)))

    a = starts[i] - beyond(rest_before[i], before[i], i == 0, i - 1)
    b = ends[j] + beyond(rest_after[j], after[j], j == n - 1, min(j + 1, n - 1))
    breaths, quiet, opened = [], [], i
    if rest_before[i] and starts[i] - a > SLACK_S:
        quiet.append((0.0, starts[i] - a - SLACK_S))
    for k in range(i + 1, j + 2):
        if k == j + 1 or rest_before[k]:
            breaths.append(([w[0] for w in words[opened:k]], b - a if k == j + 1 else ends[k - 1] + SLACK_S - a))
            if k <= j:
                quiet.append((ends[k - 1] + SLACK_S - a, starts[k] - SLACK_S - a))
            opened = k
    if rest_after[j] and b - ends[j] > SLACK_S:
        quiet.append((ends[j] + SLACK_S - a, b - a))
    return float(a), float(b), breaths, quiet, (not rest_before[i], not rest_after[j])


class Batches(torch.utils.data.Dataset):
    """Item `step` is a whole batch, made from the step's own random numbers."""

    def __init__(self, code: str, passages: list, steps: int, batch_seconds: float, seed: int, augment: bool, rooms: str | None):
        self.code, self.passages, self.steps = code, passages, steps
        self.batch_seconds, self.seed, self.augment, self.rooms = batch_seconds, seed, augment, rooms
        weights = np.array([p["weight"] for p in passages])
        self.weights = weights / weights.sum()
        self.room_sound: np.ndarray | None = None
        self.packed: dict[str, np.ndarray] = {}

    def __len__(self) -> int:
        return self.steps

    def wave(self, p: dict) -> np.ndarray:
        if "at" in p:  # a folder made by `pack`: all its sound in one file
            if p["waves"] not in self.packed:
                self.packed[p["waves"]] = np.memmap(p["waves"], dtype=np.int16, mode="r")
            return self.packed[p["waves"]][p["at"] : p["at"] + p["samples"]]
        # Opened each time: kept open, tens of thousands of clips are more files than a process may hold.
        return np.load(Path(p["waves"]) / f"{p['index']:05d}.npy", mmap_mode="r")

    def in_a_room(self, wave: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """The clip as heard in one of the measured rooms, no louder and no later than it was."""
        from scipy import signal  # the published code needs it too

        if self.room_sound is None:
            held = np.load(self.rooms)
            self.room_sound, self.room_edges = held["sound"], held["edges"]
            # A room is drawn by how long it rings: small rooms the made-up echo covers, large halls it does not.
            self.room_odds = held["rings"] / held["rings"].sum()
        k = int(rng.choice(len(self.room_odds), p=self.room_odds))
        response = self.room_sound[self.room_edges[k] : self.room_edges[k + 1]]
        return signal.oaconvolve(wave, response)[: len(wave)].astype(np.float32)

    def __getitem__(self, step: int):
        v, rng = vendor(self.code), np.random.default_rng((self.seed, step))  # each worker loads the code itself
        longest = float(np.exp(rng.uniform(np.log(3.0), np.log(30.0))))
        speed = float(rng.choice(SPEEDS)) if self.augment and rng.random() < SPEED_PROB else 1.0
        tempo = float(np.exp(rng.uniform(*np.log(TEMPO)))) if self.augment and rng.random() < TEMPO_PROB else 1.0
        feats, segments, quiets, texts = [], [], [], []
        while len(feats) < max(1, int(self.batch_seconds / longest)):
            p = self.passages[int(rng.choice(len(self.passages), p=self.weights))]
            a, b, breaths, quiet, ragged = cut(p["words"], p["seconds"], rng, min(longest, p["seconds"]))
            wave = self.wave(p)[int(a * RATE) : int(b * RATE)].astype(np.float32) / 32767
            given = wave.shape[0]
            if given < SHORTEST_S * RATE:  # a word the timing gave no length to, alone in its clip
                continue
            if self.augment:
                if speed != 1.0:
                    import soxr

                    wave = soxr.resample(wave, RATE, RATE / speed, quality="HQ").astype(np.float32)
                wave = v.audio.time_stretch(wave, tempo)
                if self.rooms and rng.random() < ROOM_PROB:
                    wave = v.audio.augment(self.in_a_room(wave, rng), SimpleNamespace(**{**vars(AUGMENT), "reverb_prob": 0.0}), rng)
                else:
                    wave = v.audio.augment(wave, AUGMENT, rng)
            scale = wave.shape[0] / max(given, 1) / FRAME_S  # seconds of the passage to frames of the clip
            f = v.features.fbank(torch.from_numpy(np.ascontiguousarray(wave)))
            if self.augment:
                f = v.data.spec_augment(f, SPEC, rng)
            feats.append(f)
            labels = [v.text.encode(("" if k == 0 else " ") + " ".join(ws)) for k, (ws, _) in enumerate(breaths)]
            segments.append(([math.ceil(end * scale) for _, end in breaths], labels, ragged))
            quiets.append([(math.ceil(q0 * scale), math.floor(q1 * scale)) for q0, q1 in quiet])
            texts.append(" ".join(" ".join(ws) for ws, _ in breaths))
        lens = torch.tensor([f.shape[0] for f in feats], dtype=torch.long)
        x = torch.zeros(len(feats), int(lens.max()), feats[0].shape[1])
        for k, f in enumerate(feats):
            x[k, : f.shape[0]] = f
        return x, lens, segments, quiets, texts


# ---------------------------------------------------------------- loss


def losses(lp: torch.Tensor, out_lens: torch.Tensor, segments: list, quiets: list | None):
    """(CTC per letter taken breath by breath, mean cost of a letter in a silence, breaths too short).

    At a ragged edge the text asked for is given a STAR, which costs nothing in any frame,
    and a frame of its own outside the clip so that it takes none from the words.

    This is not exact. A frame the model leaves blank beside such an edge can be read two
    ways, as blank or as STAR, and each way adds to the likelihood: the loss can fall a
    little under nothing, and it pays the model slightly for one more blank frame there
    (on made-up scores, 0.7 of a letter's cost for the first), so for marking a word late.
    That may be what is seen with more training: a word read on with no pause is marked
    36 ms after its sound begins by the published model, 35 ms after 750 steps and 42 ms
    after 2,500.

    Two stricter ways of scoring these edges were tried and both trained worse models. A
    STAR that may be any letter but not a blank cannot cover a piece of a word, written as
    letters with blanks between: the model learned to drop the letters beside the edge.
    The sum over none to four such STARs gave a model that wrote each letter for a single
    frame and dropped the second of a doubled letter.
    """
    anything = torch.cat([lp, lp.new_zeros(*lp.shape[:2], 1)], dim=2)
    only_star = lp.new_full((1, anything.shape[2]), -1e4)
    only_star[0, STAR] = 0.0
    pieces, targets, quiet_cost = [], [], []
    for n, (ends, labels, (ragged_start, ragged_end)) in enumerate(segments):
        frames = int(out_lens[n])
        edges = [0] + [min(e, frames) for e in ends[:-1]] + [frames]
        for k, label in enumerate(labels):
            piece = anything[n, edges[k] : max(edges[k + 1], edges[k] + 1)]
            if k == 0 and ragged_start:
                piece, label = torch.cat([only_star, piece]), [STAR, *label]
            if k == len(labels) - 1 and ragged_end:
                piece, label = torch.cat([piece, only_star]), [*label, STAR]
            pieces.append(piece)
            targets.append(torch.tensor(label, dtype=torch.long))
        for q0, q1 in quiets[n] if quiets is not None else []:
            q0, q1 = max(q0, 0), min(q1, frames)
            if q1 > q0:
                quiet_cost.append(-torch.logsumexp(lp[n, q0:q1][:, [BLANK, SEP]], dim=1))
    padded = torch.nn.utils.rnn.pad_sequence(pieces)  # [frames, breaths, vocabulary]
    in_lens = torch.tensor([p.shape[0] for p in pieces])
    tgt_lens = torch.tensor([t.shape[0] for t in targets])
    # A breath with fewer frames than letters cannot be written at all: it is left out.
    each = F.ctc_loss(padded, torch.cat(targets), in_lens, tgt_lens, blank=BLANK, reduction="none", zero_infinity=True)
    short = in_lens < tgt_lens
    ctc = each[~short].sum() / tgt_lens[~short].sum().clamp(min=1)
    quiet = torch.cat(quiet_cost).mean() if quiet_cost else lp.new_zeros(())
    return ctc, quiet, int(short.sum())


def misread(hyp: str, ref: str, free_start: bool, free_end: bool) -> int:
    """Edits to turn what was written into the text asked for, where anything written
    before it (`free_start`) or after it (`free_end`) is let be."""
    prev = [0 if free_start else k for k in range(len(hyp) + 1)]
    for i in range(1, len(ref) + 1):
        cur = [i] + [0] * len(hyp)
        for j in range(1, len(hyp) + 1):
            cur[j] = min(cur[j - 1] + 1, prev[j] + 1, prev[j - 1] + (ref[i - 1] != hyp[j - 1]))
        prev = cur
    return min(prev) if free_end else prev[-1]


def greedy(lp: torch.Tensor, frames: int) -> tuple[list[int], list[int]]:
    """Tokens written and the frame each is first written at."""
    ids = lp[:frames].argmax(dim=1).tolist()
    tokens, at = [], []
    for f in range(len(ids)):
        if ids[f] != BLANK and (f == 0 or ids[f] != ids[f - 1]):
            tokens.append(ids[f])
            at.append(f)
    return tokens, at


def build(v, checkpoint: dict, device) -> torch.nn.Module:
    model = v.model.build(SimpleNamespace(**checkpoint["model_config"]), len(v.text.VOCAB))
    model.load_state_dict(checkpoint["model"])
    return model.to(device)


def learn(model: torch.nn.Module, v) -> None:
    """Training mode, but with the normalisation statistics the model will be used with."""
    model.train()
    for m in model.modules():
        if isinstance(m, v.model.MaskedBatchNorm):
            m.eval()


def forward(model, x, lens, device, inter=()):
    """(log-probabilities, their lengths, the same after each layer in `inter`), on the CPU:
    CTC is not there on every device."""
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        lp, out_lens, *mid = model(x.to(device), lens.to(device), intermediate=inter)
    return lp.float().cpu(), out_lens.cpu(), [m.float().cpu() for m in (mid[0] if mid else [])]


@torch.no_grad()
def validate(model, v, loader, device) -> dict:
    model.eval()
    edits = letters = marks = in_quiet = 0
    ctc_sum = quiet_sum = count = 0.0
    for x, lens, segments, quiets, texts in loader:
        lp, out_lens, _ = forward(model, x, lens, device)
        ctc, quiet, _ = losses(lp, out_lens, segments, quiets)
        ctc_sum, quiet_sum, count = ctc_sum + float(ctc), quiet_sum + float(quiet), count + 1
        for n, ref in enumerate(texts):
            tokens, at = greedy(lp[n], int(out_lens[n]))
            hyp = v.text.decode(tokens).replace(" ", "")
            ref = ref.replace(" ", "")
            edits += misread(hyp, ref, *segments[n][2])
            letters += len(ref)
            silent = np.zeros(int(out_lens[n]) + 1, dtype=bool)
            for q0, q1 in quiets[n]:
                silent[max(q0, 0) : max(q1, 0)] = True
            for t, f in zip(tokens, at):
                if t != SEP:
                    marks += 1
                    in_quiet += bool(silent[f])
    return {
        "ctc": ctc_sum / count, "quiet": quiet_sum / count, "letter_error": edits / max(letters, 1),
        "letters_in_silence": in_quiet / max(marks, 1),
    }  # fmt: skip


# ---------------------------------------------------------------- train


def train(args) -> None:
    v = vendor(args.code)
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    mix = args.mix or [None] * len(args.data)
    assert len(mix) == len(args.data), "--mix needs one share for each --data folder"
    used, held = [], {}
    for folder, share in zip(map(Path, args.data), mix):
        passages = json.loads((folder / "passages.json").read_text(encoding="utf-8"))
        mine = [p for k, p in enumerate(passages) if k % 25 != 0]
        seconds = sum(p["seconds"] for p in mine)
        for p in passages:
            # A folder is drawn from by its share of the sound, and within it a passage by its length.
            p["waves"] = str(folder / ("waves.bin" if "at" in p else "waves"))
            p["weight"] = p["seconds"] * (1.0 if share is None else share / seconds)
        used += mine
        held[folder.name] = [p for k, p in enumerate(passages) if k % 25 == 0]
        print(f"{folder}: {len(mine)} passages to learn from ({seconds / 3600:.1f} h), {len(held[folder.name])} held back")
    print(device, flush=True)

    resume = out / "last.pt"
    checkpoint = torch.load(resume if resume.exists() else args.init, map_location="cpu", weights_only=True)
    model = build(v, checkpoint, device)
    first = checkpoint["step"] if resume.exists() else 0
    decay = [p for n, p in model.named_parameters() if p.ndim > 1]
    plain = [p for n, p in model.named_parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 1e-3}, {"params": plain, "weight_decay": 0.0}], lr=args.lr)
    if resume.exists():
        opt.load_state_dict(checkpoint["optimizer"])

    def rate(step: int) -> float:
        if step < args.warmup:
            return (step + 1) / args.warmup
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (step - args.warmup) / max(args.steps - args.warmup, 1)))

    def loader(passages, steps, augment, seed, offset=0):
        made = Batches(args.code, passages, steps, args.batch_seconds, seed, augment, args.rooms)
        return torch.utils.data.DataLoader(
            torch.utils.data.Subset(made, range(offset, steps)), batch_size=None, num_workers=args.workers,
            persistent_workers=False, prefetch_factor=4 if args.workers else None,
        )  # fmt: skip

    checks = {name: loader(passages, args.valid_batches, False, 7) for name, passages in held.items()}

    def report(step: int) -> None:
        for name, check in checks.items():
            seen = validate(model, v, check, device)
            print(f"step {step:5d}  held back, {name}: " + "  ".join(f"{k} {x:.4f}" for k, x in seen.items()), flush=True)
            with (out / "log.jsonl").open("a") as f:
                f.write(json.dumps({"step": step, "data": name, **seen}) + "\n")
        learn(model, v)

    def save(step: int) -> None:
        state = {"model": model.state_dict(), "model_config": checkpoint["model_config"], "step": step, "optimizer": opt.state_dict()}
        torch.save(state, out / "last.pt.tmp")
        (out / "last.pt.tmp").replace(out / "last.pt")
        # And the model alone as it was at each check, to compare how long is long enough.
        torch.save({k: state[k] for k in ("model", "model_config", "step")}, out / f"step_{step:05d}.pt")

    if first == 0:
        report(0)
    learn(model, v)
    inter = tuple(args.inter)
    started, running = time.time(), []
    for step, (x, lens, segments, quiets, _) in enumerate(loader(used, args.steps, True, args.seed, first), start=first):
        for group in opt.param_groups:
            group["lr"] = args.lr * rate(step)
        lp, out_lens, mid = forward(model, x, lens, device, inter)
        ctc, quiet, short = losses(lp, out_lens, segments, quiets)
        loss = ctc + args.quiet * quiet
        for other in mid:
            loss = loss + args.inter_weight * losses(other, out_lens, segments, None)[0]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        if torch.isfinite(norm):
            opt.step()
        running.append((float(ctc.detach()), float(quiet.detach()), short, float(lens.sum()) / 100))
        done = step + 1
        if done % args.log_every == 0:
            c, q, s, seconds = (sum(r[k] for r in running) for k in range(4))
            pace = seconds / (time.time() - started)
            print(f"step {done:5d}  ctc {c / len(running):.4f}  silence {q / len(running):.4f}  breaths too short {s}"
                  f"  {pace:.0f}x real time  {(args.steps - done) * (time.time() - started) / (done - first) / 60:.0f} min left", flush=True)  # fmt: skip
            running.clear()
            started, first = time.time(), done
        if done % args.check_every == 0 or done == args.steps:
            save(done)
            report(done)
            started = time.time()


# ---------------------------------------------------------------- blend


def blend(args) -> None:
    """A model part of the way from the published weights to the trained ones.

    Training on one kind of recording pulls a model away from the others it knew. Going
    only part of the way keeps some of each (Wortsman et al., "Robust fine-tuning of
    zero-shot models", 2022).
    """
    old = torch.load(args.init, map_location="cpu", weights_only=True)
    new = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    mixed = {
        key: torch.lerp(old["model"][key], value, args.share) if value.is_floating_point() else value
        for key, value in new["model"].items()
    }
    torch.save({"model": mixed, "model_config": new["model_config"], "step": new.get("step")}, args.out)
    print(f"{args.share:.0%} of the way from {args.init} to {args.checkpoint}: {args.out}")


# ---------------------------------------------------------------- export


def export(args) -> None:
    v = vendor(args.code)
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = v.model.use_plain_attention(build(v, checkpoint, torch.device("cpu"))).eval()
    to = Path(args.to)
    to.mkdir(parents=True, exist_ok=True)

    class Exportable(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, x, x_lens):
            log_probs, lens = self.inner(x, x_lens)
            return log_probs, lens.to(torch.int64)

    # What PyTorch says, to hold the exported files to. Asked first: exporting changes the model.
    feats = torch.randn(2, 900, 80) * 4 - 6
    lens = torch.tensor([900, 700], dtype=torch.int64)
    with torch.no_grad():
        ref = model(feats, lens)[0].numpy()

    whole = str(to / "model.onnx")
    x, x_lens = torch.randn(1, 600, 80), torch.tensor([600], dtype=torch.int64)
    torch.onnx.export(
        Exportable(model), (x, x_lens), whole, opset_version=17, dynamo=False,
        input_names=["x", "x_lens"], output_names=["log_probs", "log_probs_len"],
        dynamic_axes={"x": {0: "N", 1: "T"}, "x_lens": {0: "N"}, "log_probs": {0: "N", 1: "T_out"}, "log_probs_len": {0: "N"}},
    )  # fmt: skip
    m = onnx.load(whole)
    for key, value in {"model_type": "zipformer2_ctc", "vocab_size": str(len(v.text.VOCAB)), "subsampling_factor": "4"}.items():
        entry = m.metadata_props.add()
        entry.key, entry.value = key, value
    onnx.save(m, whole)
    quantize_dynamic(whole, str(to / "model.int8.onnx"), op_types_to_quantize=["MatMul"], weight_type=QuantType.QInt8)
    v.text.write_tokens(str(to / "tokens.txt"))
    licence = Path(args.code).resolve().parent / "LICENSE"
    if licence.exists():
        shutil.copy(licence, to / "LICENSE")

    for name in ("model.onnx", "model.int8.onnx"):
        got = ort.InferenceSession(str(to / name), providers=["CPUExecutionProvider"]).run(
            ["log_probs"], {"x": feats.numpy(), "x_lens": lens.numpy()}
        )[0]
        same = (got[0].argmax(1) == ref[0].argmax(1)).mean()
        print(f"{name}: largest difference from PyTorch {np.abs(got[0] - ref[0]).max():.3f}, same best token in {same:.1%} of frames")
    Path(whole).unlink()
    print(f"exported to {to} (step {checkpoint.get('step')})")


# ---------------------------------------------------------------- pack


def pack(args) -> None:
    """A folder of passages with all its sound in one file, to carry to another machine."""
    data, to = Path(args.data), Path(args.to)
    to.mkdir(parents=True, exist_ok=True)
    passages = json.loads((data / "passages.json").read_text(encoding="utf-8"))
    at = 0
    with (to / "waves.bin").open("wb") as out:
        for p in passages:
            wave = np.load(data / "waves" / f"{p['index']:05d}.npy")
            assert wave.dtype == np.int16
            out.write(wave.tobytes())
            p["at"], p["samples"] = at, int(wave.shape[0])
            at += wave.shape[0]
    (to / "passages.json").write_text(json.dumps(passages, ensure_ascii=False), encoding="utf-8")
    print(f"{len(passages)} passages, {at / RATE / 3600:.1f} hours: {to}")


# ---------------------------------------------------------------- rooms

ROOM_S = 3.0  # as much of a room's response as is kept


def rooms(args) -> None:
    """The measured room responses of OpenSLR 28 (rirs_noises.zip, Apache-2.0), ready to use.

    Each is brought to 16 kHz, begun a millisecond before its loudest point, so that sound
    passed through it is not made later, and scaled to leave the sound as loud as it was.
    """
    import io
    import zipfile

    import soundfile as sf
    import soxr

    sounds, families, all_rings = [], {}, []
    with zipfile.ZipFile(args.zip) as archive:
        for name in sorted(archive.namelist()):
            file = name.rsplit("/", 1)[-1]
            # The folder holds room noise as well; a response is named `_rir_`, or is one of the Aachen set.
            if "/real_rirs_isotropic_noises/" not in name or not file.endswith(".wav") or "noise" in file:
                continue
            wave, rate = sf.read(io.BytesIO(archive.read(name)), dtype="float32", always_2d=True)
            wave = wave[:, 0]
            if rate != RATE:
                wave = soxr.resample(wave, rate, RATE, quality="HQ").astype(np.float32)
            peak = int(np.abs(wave).argmax())
            wave = wave[max(peak - RATE // 1000, 0) : peak + int(ROOM_S * RATE)]
            energy = float(np.sqrt(np.sum(wave**2)))
            if wave.shape[0] < RATE // 100 or energy <= 0:
                continue
            sounds.append(wave / energy)
            # How long the room rings: the time by which all but a thousandth of the energy has arrived.
            rings = float(np.searchsorted(np.cumsum(sounds[-1] ** 2), 0.999)) / RATE
            families.setdefault(file.split("_")[0], []).append(rings)
            all_rings.append(rings)
    edges = np.concatenate([[0], np.cumsum([w.shape[0] for w in sounds])]).astype(np.int64)
    np.savez(args.out, sound=np.concatenate(sounds).astype(np.float32), edges=edges, rings=np.array(all_rings))
    print(f"{len(sounds)} rooms: {args.out}")
    for family, rings in sorted(families.items()):
        print(f"  {family:10} {len(rings):4}  rings for {np.median(rings):.2f} s at the median, {max(rings):.2f} s at most")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train")
    t.add_argument("--code", required=True)
    t.add_argument("--init", required=True, help="the published model.pt to start from")
    t.add_argument("--data", required=True, nargs="+", help="folders with passages.json and waves/ (exp10.py prepare)")
    t.add_argument("--mix", type=float, nargs="*", help="share of the sound drawn from each folder; by its hours if not given")
    t.add_argument("--rooms", help="measured room responses (the `rooms` command), for some clips to be heard in")
    t.add_argument("--out", required=True)
    t.add_argument("--steps", type=int, default=2000)
    t.add_argument("--batch-seconds", type=float, default=160.0, help="audio per batch; 400 suits a 16 GB card")
    t.add_argument("--lr", type=float, default=3e-5)
    t.add_argument("--warmup", type=int, default=100)
    t.add_argument("--quiet", type=float, default=1.0, help="weight of the cost of letters in silence")
    t.add_argument("--inter", type=int, nargs="*", default=[5], help="layers with an extra CTC loss, as in the original")
    t.add_argument("--inter-weight", type=float, default=0.3)
    t.add_argument("--workers", type=int, default=6)
    t.add_argument("--valid-batches", type=int, default=24)
    t.add_argument("--log-every", type=int, default=25)
    t.add_argument("--check-every", type=int, default=250)
    t.add_argument("--seed", type=int, default=1)
    t.set_defaults(run=train)
    b = sub.add_parser("blend")
    b.add_argument("--init", required=True)
    b.add_argument("--checkpoint", required=True)
    b.add_argument("--share", type=float, required=True, help="0 is the published model, 1 the trained one")
    b.add_argument("--out", required=True)
    b.set_defaults(run=blend)
    e = sub.add_parser("export")
    e.add_argument("--code", required=True)
    e.add_argument("--checkpoint", required=True)
    e.add_argument("--to", required=True)
    e.set_defaults(run=export)
    k = sub.add_parser("pack")
    k.set_defaults(run=pack)
    k.add_argument("--data", required=True)
    k.add_argument("--to", required=True)
    r = sub.add_parser("rooms")
    r.set_defaults(run=rooms)
    r.add_argument("--zip", required=True)
    r.add_argument("--out", required=True)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
