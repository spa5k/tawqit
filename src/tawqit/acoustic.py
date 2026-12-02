"""The acoustic pass: audio to per-frame letter log-probabilities."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .audio import SAMPLE_RATE, fbank

FRAME_S = 0.04  # 10 ms feature shift, subsampled by 4
BLANK = 0
WORD_SEP = 30


@dataclass(slots=True)
class Greedy:
    letters: str  # bare letters, no separators
    frames: np.ndarray  # frame at which each letter is first emitted
    confidence: np.ndarray  # probability the model gave each letter at that frame


class Acoustic:
    def __init__(self, model_path: str | Path, tokens_path: str | Path, *, threads: int = 1):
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
        """Log-probabilities for audio of any length, from overlapping short windows.

        The model was trained on single ayahs and drops stretches of long inputs, so every
        moment is scored inside short windows and the overlapping scores are averaged, with
        each window trusted most at its centre.
        """
        samples_per_frame = int(FRAME_S * SAMPLE_RATE)
        window = int(window_s / FRAME_S) * samples_per_frame
        hop = int(hop_s / FRAME_S) * samples_per_frame
        if wave.shape[0] <= window:
            return self.log_probs(wave)
        starts = list(range(0, wave.shape[0] - window + hop, hop))
        total = wave.shape[0] // samples_per_frame + 1
        acc = np.zeros((total, len(self.tokens)), dtype=np.float64)
        weight = np.zeros(total, dtype=np.float64)
        for at in range(0, len(starts), batch_size):  # bounded memory however long the audio
            group = starts[at : at + batch_size]
            pieces = [fbank(wave[s : s + window]) for s in group]
            lengths = np.array([p.shape[0] for p in pieces], dtype=np.int64)
            batch = np.zeros((len(pieces), int(lengths.max()), pieces[0].shape[1]), dtype=np.float32)
            for i, piece in enumerate(pieces):
                batch[i, : piece.shape[0]] = piece
            out, out_lengths = self.session.run(["log_probs", "log_probs_len"], {"x": batch, "x_lens": lengths})
            for i, start in enumerate(group):
                n = int(out_lengths[i])
                first = start // samples_per_frame
                n = min(n, total - first)
                taper = np.minimum(np.arange(1, n + 1), np.arange(n, 0, -1)).astype(np.float64)
                acc[first : first + n] += out[i, :n] * taper[:, None]
                weight[first : first + n] += taper
        covered = weight > 0
        mean = acc[covered] / weight[covered, None]
        mean -= np.log(np.exp(mean).sum(axis=1, keepdims=True))
        return mean.astype(np.float32)

    def greedy(self, log_probs: np.ndarray) -> Greedy:
        ids = log_probs.argmax(axis=1)
        keep = np.flatnonzero((ids != BLANK) & (ids != WORD_SEP) & (ids != np.concatenate([[-1], ids[:-1]])))
        return Greedy(
            letters="".join(self.tokens[i] for i in ids[keep]),
            frames=keep,
            confidence=np.exp(log_probs[keep, ids[keep]]),
        )
