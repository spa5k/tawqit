"""Audio decoding and the log-mel features the acoustic model expects."""

import math
import subprocess

import numpy as np

SAMPLE_RATE = 16000
NUM_BINS = 80
_SHIFT = 160
_LENGTH = 400
_FFT = 512
_EPS = np.finfo(np.float32).eps
_BLOCK = 20000  # frames worked out together


def decode(path: str, *, filters: str | None = None) -> np.ndarray:
    """Any audio or video file to 16 kHz mono float32 in [-1, 1]."""
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-i", path, "-vn"]
    if filters:
        cmd += ["-af", filters]
    cmd += ["-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "-"]
    out = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if out.returncode != 0:
        raise RuntimeError(f"ffmpeg failed on {path}: {out.stderr.decode(errors='replace')[:300]}")
    return np.frombuffer(out.stdout, dtype=np.float32).copy()


def playable(path: str, out: str) -> None:
    """Write a copy of the audio that a player can seek in exactly: lossless FLAC, mono.

    Many MP3 files carry no seek table, and a player then guesses a position from the
    nominal bitrate. Where the frames are a touch smaller than that bitrate implies, the
    guess runs ahead: in one 25-minute recitation, by 0.8 s three minutes in and 5.6 s by
    twenty minutes. Timings are in the decoded audio's own time, so they need audio that
    seeks in that time too.
    """
    done = subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", path, "-vn", "-ac", "1", "-c:a", "flac", out],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
    )  # fmt: skip
    if done.returncode != 0:
        raise RuntimeError(f"ffmpeg failed on {path}: {done.stderr.decode(errors='replace')[:300]}")


def _mel(f: float) -> float:
    return 1127.0 * math.log(1.0 + f / 700.0)


def _mel_banks() -> np.ndarray:
    bins = _FFT // 2
    width = SAMPLE_RATE / _FFT
    low, high = _mel(20.0), _mel(SAMPLE_RATE / 2 - 400.0)
    delta = (high - low) / (NUM_BINS + 1)
    mels = np.array([_mel(width * i) for i in range(bins)])
    banks = np.zeros((NUM_BINS, bins), dtype=np.float64)
    for b in range(NUM_BINS):
        left, center, right = low + b * delta, low + (b + 1) * delta, low + (b + 2) * delta
        up = (mels - left) / (center - left)
        down = (right - mels) / (right - center)
        inside = (mels > left) & (mels < right)
        banks[b] = np.where(inside, np.where(mels <= center, up, down), 0.0)
    return banks.astype(np.float32)


_BANKS = _mel_banks()
_WINDOW = np.power(
    0.5 - 0.5 * np.cos(2 * math.pi * np.arange(_LENGTH, dtype=np.float64) / (_LENGTH - 1)), 0.85
).astype(np.float32)


def fbank(wave: np.ndarray) -> np.ndarray:
    """Kaldi-style 80-bin log-mel filterbank, 25 ms window, 10 ms shift: [frames, 80].

    Follows the recipe quran-asr-tiny was trained with (povey window, DC removal,
    pre-emphasis 0.97, 20 Hz to 7600 Hz, reflected edges, no dither).
    """
    n = wave.shape[0]
    t = (n + _SHIFT // 2) // _SHIFT
    out = np.empty((t, _BANKS.shape[0]), dtype=np.float32)
    for a in range(0, t, _BLOCK):  # a block of frames at a time: the whole of a long recording at once needs gigabytes
        idx = np.arange(a, min(a + _BLOCK, t))[:, None] * _SHIFT + _SHIFT // 2 - _LENGTH // 2 + np.arange(_LENGTH)[None, :]
        idx = np.where(idx < 0, -idx - 1, idx)
        idx = np.clip(np.where(idx >= n, 2 * n - 1 - idx, idx), 0, n - 1)
        frames = wave[idx].astype(np.float32)
        frames = frames - frames.mean(axis=1, keepdims=True)
        frames = np.concatenate([frames[:, :1] * (1 - 0.97), frames[:, 1:] - 0.97 * frames[:, :-1]], axis=1)
        frames = frames * _WINDOW
        spectrum = np.fft.rfft(frames, n=_FFT, axis=1)
        power = (spectrum.real**2 + spectrum.imag**2).astype(np.float32)
        out[a : a + idx.shape[0]] = np.log(np.maximum(power[:, : _FFT // 2] @ _BANKS.T, _EPS))
    return out
