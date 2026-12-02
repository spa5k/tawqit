"""Ways of spoiling clean recitation audio, for testing and later for training.

All of these are synthetic. The drone is a hummed chord, not real music, and the reverb is
decaying noise, not a measured room.
"""

import subprocess

import numpy as np

from .audio import SAMPLE_RATE

CONDITIONS = ["clean", "reverb", "noise", "drone", "phone", "fast"]


def _ffmpeg(wave: np.ndarray, args: list[str]) -> np.ndarray:
    raw_in = ["-f", "f32le", "-ar", str(SAMPLE_RATE), "-ac", "1", "-i", "-"]
    raw_out = ["-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "-"]
    cmd = ["ffmpeg", "-v", "error", "-nostdin", *raw_in, *args, *raw_out]
    out = subprocess.run(cmd, input=wave.tobytes(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    return np.frombuffer(out.stdout, dtype=np.float32).copy()


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x**2)) + 1e-9)


def _mix(wave: np.ndarray, other: np.ndarray, snr_db: float) -> np.ndarray:
    gain = _rms(wave) / (_rms(other) * 10 ** (snr_db / 20))
    return wave + gain * other


def _reverb(wave: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A long, diffuse tail like a large hall: noise with an exponential decay."""
    rt60 = rng.uniform(1.2, 3.0)
    t = np.arange(int(rt60 * SAMPLE_RATE)) / SAMPLE_RATE
    tail = rng.standard_normal(t.shape[0]) * np.exp(-6.9 * t / rt60)
    tail[: int(0.01 * SAMPLE_RATE)] = 0
    direct_to_reverb_db = rng.uniform(-3, 6)
    tail *= 10 ** (-direct_to_reverb_db / 20) / np.sqrt(np.sum(tail**2))
    tail[0] = 1.0
    n = wave.shape[0] + tail.shape[0] - 1
    size = 1 << (n - 1).bit_length()
    wet = np.fft.irfft(np.fft.rfft(wave, size) * np.fft.rfft(tail, size), size)[: wave.shape[0]]
    return wet.astype(np.float32)


def _pink(n: int, rng: np.random.Generator) -> np.ndarray:
    spectrum = np.fft.rfft(rng.standard_normal(n))
    spectrum[1:] /= np.sqrt(np.arange(1, spectrum.shape[0]))
    return np.fft.irfft(spectrum, n)


def _drone(n: int, rng: np.random.Generator) -> np.ndarray:
    """A sustained hummed chord: a synthetic stand-in for a vocal backing track, not real music."""
    t = np.arange(n) / SAMPLE_RATE
    root = rng.uniform(110, 220)
    out = np.zeros(n)
    for ratio in (1.0, 1.25, 1.5, 2.0):
        vibrato = 1 + 0.005 * np.sin(2 * np.pi * rng.uniform(4, 6) * t + rng.uniform(0, 6.28))
        phase = 2 * np.pi * np.cumsum(root * ratio * vibrato) / SAMPLE_RATE
        for harmonic in range(1, 6):
            out += np.sin(harmonic * phase) / harmonic
    return out * (1 + 0.2 * np.sin(2 * np.pi * 0.3 * t))


def degrade(wave: np.ndarray, condition: str, rng: np.random.Generator) -> np.ndarray:
    if condition == "clean":
        return wave
    if condition == "reverb":
        return _reverb(wave, rng)
    if condition == "noise":
        return _mix(wave, _pink(wave.shape[0], rng), 10).astype(np.float32)
    if condition == "drone":
        return _mix(wave, _drone(wave.shape[0], rng), 5).astype(np.float32)
    if condition == "phone":
        mp3 = subprocess.run(
            ["ffmpeg", "-v", "error", "-nostdin", "-f", "f32le", "-ar", str(SAMPLE_RATE), "-ac", "1", "-i", "-",
             "-af", "highpass=f=300,lowpass=f=3400", "-c:a", "libmp3lame", "-b:a", "16k", "-f", "mp3", "-"],
            input=wave.tobytes(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
        ).stdout  # fmt: skip
        out = subprocess.run(
            ["ffmpeg", "-v", "error", "-nostdin", "-f", "mp3", "-i", "-",
             "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "-"],
            input=mp3, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
        ).stdout  # fmt: skip
        decoded = np.frombuffer(out, dtype=np.float32).copy()
        # The codec delays the audio by some tens of milliseconds; line it back up so that
        # timings measured on the clean audio still apply.
        n = min(wave.shape[0], decoded.shape[0], 30 * SAMPLE_RATE)
        size = 1 << (2 * n - 1).bit_length()
        cross = np.fft.irfft(np.fft.rfft(decoded[:n], size) * np.conj(np.fft.rfft(wave[:n], size)), size)
        lag = int(np.argmax(cross[: SAMPLE_RATE // 4]))
        aligned = np.zeros_like(wave)
        m = min(wave.shape[0], decoded.shape[0] - lag)
        aligned[:m] = decoded[lag : lag + m]
        return aligned
    if condition == "fast":
        return _ffmpeg(wave, ["-af", "atempo=1.3"])
    raise ValueError(condition)
