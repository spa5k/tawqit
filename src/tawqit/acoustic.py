"""The acoustic pass: audio to per-frame letter log-probabilities."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .audio import SAMPLE_RATE, fbank
from .signal import sounding

FRAME_S = 0.04  # 10 ms feature shift, subsampled by 4
BLANK = 0
WORD_SEP = 30
SILENT = -30.0  # log-probability of every letter where nothing can have been said
REST_S = 0.3  # a silence this long is a rest, where the recording can be cut
MIN_PIECE_S = 1.0  # nothing shorter is given to the model
HEARD = 0.5  # a breath is believed if the windows over it wrote at least this share of its letters

# How long after a sound begins each model marks its letter, in seconds, by the letter, for
# a word's first sound. Measured against a phone-level aligner (experiment 3) on four
# reciters and checked on four others, less the 30 ms by which that aligner is early itself;
# the last six of each rest on under 60 words. Hissing and voiceless sounds are marked
# late; nasals, r and q as they begin, or before. The larger model marks everything some
# 20 ms sooner than the smaller. A model trained here (tawqit-small) carries its own table,
# made the same way, in a delays.json beside it.
LEAD_S = {
    "quran-asr-tiny": {
        "ء": -0.006, "ا": -0.003, "ب": 0.040, "ت": 0.051, "ج": 0.011, "ح": 0.037, "خ": 0.056, "د": 0.016,
        "ذ": 0.022, "ر": -0.010, "س": 0.062, "ش": 0.070, "ص": 0.036, "ع": 0.010, "ف": 0.050, "ق": -0.016,
        "ك": 0.056, "ل": 0.009, "م": -0.006, "ن": -0.010, "ه": 0.013, "و": 0.004, "ي": 0.040,
        "ث": 0.041, "ز": 0.029, "ض": 0.0, "ط": 0.029, "ظ": 0.020, "غ": 0.009,
    },
    "quran-asr-small": {
        "ء": -0.012, "ا": -0.017, "ب": 0.020, "ت": 0.038, "ج": 0.001, "ح": 0.021, "خ": 0.037, "د": 0.010,
        "ذ": 0.011, "ر": -0.018, "س": 0.032, "ش": 0.040, "ص": 0.026, "ع": 0.004, "ف": 0.033, "ق": -0.040,
        "ك": 0.038, "ل": -0.006, "م": -0.020, "ن": -0.015, "ه": 0.001, "و": -0.011, "ي": 0.032,
        "ث": 0.035, "ز": -0.002, "ض": 0.0, "ط": 0.019, "ظ": 0.005, "غ": 0.009,
    },
}  # fmt: skip


@dataclass(slots=True)
class Greedy:
    letters: str  # bare letters, no separators
    frames: np.ndarray  # frame at which each letter is first emitted
    confidence: np.ndarray  # probability the model gave each letter at that frame


class Acoustic:
    def __init__(self, model_path: str | Path, tokens_path: str | Path, *, threads: int = 1):
        folder = Path(model_path).resolve().parent
        self.name = folder.name  # a model is known by its folder
        # Its delays are those measured for it and kept beside it (experiment 3 writes them), or
        # those above. None are known for any other model.
        beside = folder / "delays.json"
        self.lead_s: dict[str, float] = (
            json.loads(beside.read_text(encoding="utf-8")) if beside.exists() else LEAD_S.get(self.name, {})
        )
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])
        self.tokens = [
            line.rsplit(" ", 1)[0]
            for line in Path(tokens_path).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def log_probs(self, wave: np.ndarray) -> np.ndarray:
        """[frames, vocab] log-probabilities for one 16 kHz mono clip."""
        feats = fbank(wave)[None]
        out = self.session.run(
            ["log_probs"], {"x": feats, "x_lens": np.array([feats.shape[1]], dtype=np.int64)}
        )[0]
        return out[0]

    def log_probs_windowed(
        self, wave: np.ndarray, *, window_s: float = 8.0, hop_s: float = 4.0, batch_size: int = 16
    ) -> np.ndarray:
        """Log-probabilities for audio of any length, each moment scored more than once.

        The model was trained on single ayahs. It drops stretches of long inputs, so it is
        given no more than `window_s` at a time; and it expects its input to begin and end
        in silence: cut through a phrase, it drops the letters at the cut or holds them
        back. So the recording is first cut in the middle of its rests, into breaths.

        A breath no longer than a window is scored by itself, and those scores are used.
        A longer one is scored in overlapping windows that start and stop with it, the
        scores averaged with each window trusted most at its centre.

        Speech that is not recitation, a translation read between ayahs, is written as
        letters too when it is given alone. Every window that cuts through it writes it
        differently, though, so that the average over such windows is close to nothing. So
        each run of short breaths is scored in overlapping windows as well, and where those
        wrote under `HEARD` of the letters a breath gave alone, they are believed.
        """
        samples_per_frame = int(FRAME_S * SAMPLE_RATE)
        window, hop, least = int(window_s / FRAME_S), int(hop_s / FRAME_S), int(MIN_PIECE_S / FRAME_S)
        if wave.shape[0] <= window * samples_per_frame:
            return self.log_probs(wave)
        last = -(-wave.shape[0] // samples_per_frame)  # frames in the recording
        runs = sounding(wave, min_gap_s=REST_S, min_run_s=0.06)
        rests = [int((a[1] + b[0]) / 2 / FRAME_S) for a, b in zip(runs, runs[1:])]
        rests = [r for r in rests if last - r >= least]
        cuts = [0]
        while cuts[-1] < last:
            at = cuts[-1]
            near = [r for r in rests if at + least <= r <= at + window]
            # The last rest that keeps the breath within a window, or failing that the next.
            cuts.append(last if last - at <= window else near[-1] if near else next((r for r in rests if r > at + window), last))

        def over(start: int, stop: int) -> list[tuple[int, int]]:
            return [(at, min(at + window, stop)) for at in range(start, max(stop - window + hop, start + 1), hop)]

        breaths = [(a, b) for a, b in zip(cuts, cuts[1:]) if b - a <= window]
        windows: list[tuple[int, int]] = []
        begun = None  # where the run of short breaths now under way began
        for a, b in zip(cuts, cuts[1:]):
            if b - a <= window:
                begun = a if begun is None else begun
                continue
            windows += (over(begun, a) if begun is not None else []) + over(a, b)
            begun = None
        if begun is not None:
            windows += over(begun, last)

        spans = sorted(set(windows + breaths), key=lambda span: span[0] - span[1])  # like lengths together
        scored: dict[tuple[int, int], np.ndarray] = {}
        for at in range(0, len(spans), batch_size):  # bounded memory however long the audio
            group = spans[at : at + batch_size]
            feats = [fbank(wave[a * samples_per_frame : b * samples_per_frame]) for a, b in group]
            lengths = np.array([f.shape[0] for f in feats], dtype=np.int64)
            batch = np.zeros((len(feats), int(lengths.max()), feats[0].shape[1]), dtype=np.float32)
            for i, f in enumerate(feats):
                batch[i, : f.shape[0]] = f
            out, out_lengths = self.session.run(["log_probs", "log_probs_len"], {"x": batch, "x_lens": lengths})
            for i, (a, b) in enumerate(group):
                scored[(a, b)] = out[i, : min(int(out_lengths[i]), b - a)]

        acc = np.zeros((last, len(self.tokens)), dtype=np.float64)
        weight = np.zeros(last, dtype=np.float64)
        for first, stop in windows:
            out = scored[(first, stop)]
            n = out.shape[0]
            taper = np.minimum(np.arange(1, n + 1), np.arange(n, 0, -1)).astype(np.float64)
            acc[first : first + n] += out * taper[:, None]
            weight[first : first + n] += taper
        covered = weight > 0
        # The model writes a frame or so less than it is given, so the end of a breath can
        # be left with no scores: it lies in a rest, where nothing is said.
        scores = np.full(acc.shape, SILENT, dtype=np.float32)
        scores[:, BLANK] = 0.0
        mean = acc[covered] / weight[covered, None]
        mean -= np.log(np.exp(mean).sum(axis=1, keepdims=True))
        scores[covered] = mean
        for first, stop in breaths:
            out = scored[(first, stop)]
            n = out.shape[0]
            if self.greedy(scores[first : first + n]).frames.size >= HEARD * self.greedy(out).frames.size:
                scores[first : first + n] = out
        return scores[: int(np.flatnonzero(covered)[-1]) + 1]

    def greedy(self, log_probs: np.ndarray) -> Greedy:
        ids = log_probs.argmax(axis=1)
        keep = np.flatnonzero((ids != BLANK) & (ids != WORD_SEP) & (ids != np.concatenate([[-1], ids[:-1]])))
        return Greedy(
            letters="".join(self.tokens[i] for i in ids[keep]),
            frames=keep,
            confidence=np.exp(log_probs[keep, ids[keep]]),
        )
