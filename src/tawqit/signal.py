"""Signal-level cues: the loudness envelope and where speech starts and stops."""

from dataclasses import dataclass

import numpy as np

from .audio import SAMPLE_RATE, fbank

HOP = 80  # 5 ms
HOP_S = HOP / SAMPLE_RATE
_WIN = 320  # 20 ms


def envelope_db(wave: np.ndarray) -> np.ndarray:
    """RMS level in dB, 20 ms windows centred every 5 ms."""
    padded = np.concatenate([np.zeros(_WIN // 2, dtype=np.float64), wave.astype(np.float64) ** 2, np.zeros(_WIN // 2)])
    cumulative = np.concatenate([[0.0], np.cumsum(padded)])
    n = wave.shape[0] // HOP + 1
    starts = np.arange(n) * HOP
    power = (cumulative[starts + _WIN] - cumulative[starts]) / _WIN
    return 10 * np.log10(np.maximum(power, 1e-12))


@dataclass(frozen=True, slots=True)
class Levels:
    loud: float  # level of ordinary speech
    floor: float  # level of the background between phrases


def levels(env: np.ndarray) -> Levels:
    loud = float(np.percentile(env, 90))
    # Digital silence and the near-silence an MP3 encoder leaves at a cut say nothing about
    # the room, so they are left out of the background estimate.
    live = env[env > loud - 50]
    return Levels(loud, float(np.percentile(live, 5)))


def _quiet(loud, floor):
    """The level under which there is no voice: a margin above the background that narrows
    as the background rises, and never more than 30 dB under ordinary speech."""
    margin = np.clip(0.35 * (loud - floor), 4, 10)
    return np.maximum(loud - 30, floor + margin)


@dataclass(frozen=True, slots=True)
class Run:
    """One stretch of speech between pauses, in seconds.

    Each edge is a pair because a voice does not start or stop at an instant: speech is
    certainly under way by `on_late` and began rising at `on_early`; it is certainly still
    going at `off_early` and has died away by `off_late`. On a dry recording the two are a
    few milliseconds apart; with reverberation the tail can last a quarter of a second.
    """

    on_early: float
    on_late: float
    off_early: float
    off_late: float


def speech_runs(env: np.ndarray, lv: Levels, *, min_gap_s: float = 0.25) -> list[Run]:
    """Stretches of speech separated by silences of at least `min_gap_s`.

    A quiet sound such as a held nasal is not a pause: only a stretch at the background
    level is. A breath standing alone between two silences is not speech either.
    """
    quiet = float(_quiet(lv.loud, lv.floor))
    solid_level = max(lv.loud - 15, quiet + 2)
    padded = np.concatenate([[False], env < quiet, [False]])
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    min_gap = int(min_gap_s / HOP_S)
    silences = [(a, b) for a, b in zip(edges[::2], edges[1::2]) if b - a >= min_gap or a == 0 or b == env.shape[0]]
    bounds = [0] + [x for pair in silences for x in pair] + [env.shape[0]]
    runs = []
    for a, b in zip(bounds[::2], bounds[1::2]):
        solid = a + np.flatnonzero(env[a:b] >= solid_level)
        if solid.size < 6:
            continue
        i = int(solid[0])
        while i > a and env[i - 1] < env[i] - 0.75:
            i -= 1
        runs.append(Run(i * HOP_S, solid[0] * HOP_S, (solid[-1] + 1) * HOP_S, b * HOP_S))
    return runs


BAND_HOP_S = 0.01
_DB = 10 / np.log(10)  # log power to dB


def activity(wave: np.ndarray) -> np.ndarray:
    """How much of the spectrum stands above the background, 0 to 1, every 10 ms.

    Each mel band is judged against its own quiet level, so steady noise or a steady hum
    under the voice does not count as sound, and against its own loud level, so a faint
    breath or hiss does not either.
    """
    mel = fbank(wave) * _DB
    level = mel.max(axis=1)
    live = mel[level > np.percentile(level, 90) - 50]
    quiet = np.percentile(live, 5, axis=0)
    loud = np.percentile(live, 95, axis=0)
    threshold = _quiet(loud, quiet)
    span = np.maximum(loud - threshold, 6)
    return np.clip((mel - threshold) / span, 0, 1).mean(axis=1)


def sounding(
    wave: np.ndarray, *, min_gap_s: float = 0.15, level: float = 0.08, min_run_s: float = 0.03
) -> list[tuple[float, float]]:
    """Stretches of sound separated by silences of at least `min_gap_s`, in seconds.

    A run of sound shorter than `min_run_s` is a click, not speech.
    """
    padded = np.concatenate([[False], activity(wave) > level, [False]])
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    runs = [(a, b) for a, b in zip(edges[::2], edges[1::2]) if (b - a) * BAND_HOP_S >= min_run_s]
    merged: list[list[int]] = []
    for a, b in runs:
        if merged and (a - merged[-1][1]) * BAND_HOP_S < min_gap_s:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return [(a * BAND_HOP_S, b * BAND_HOP_S) for a, b in merged]
