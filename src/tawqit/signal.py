"""Signal-level cues: the loudness envelope and where speech starts and stops."""

from dataclasses import dataclass

import numpy as np

from .audio import SAMPLE_RATE, fbank

HOP = 80  # 5 ms
HOP_S = HOP / SAMPLE_RATE
_WIN = 320  # 20 ms


def envelope_db(wave: np.ndarray) -> np.ndarray:
    """RMS level in dB, 20 ms windows centred every 5 ms."""
    # The window of frame k is the hops k-2 to k+1, so the energy of each hop is summed first, a part of the
    # recording at a time: the whole of a long one squared in float64 is gigabytes.
    n = wave.shape[0] // HOP + 1
    hops = np.zeros(n + 3, dtype=np.float64)
    step = HOP * 100_000
    for a in range(0, wave.shape[0], step):
        x = wave[a : a + step].astype(np.float64) ** 2
        x = np.concatenate([x, np.zeros(-x.shape[0] % HOP)])
        hops[2 + a // HOP : 2 + a // HOP + x.shape[0] // HOP] = x.reshape(-1, HOP).sum(axis=1)
    power = (hops[:n] + hops[1 : n + 1] + hops[2 : n + 2] + hops[3 : n + 3]) / _WIN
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


REST_UNDER_DB = 12.0  # how far under ordinary speech the level must be to pass for the background's
REST_FLOOR_DB = 2.0  # and how near the floor itself it must come,
REST_HOLD_S = 0.1  # for this long on end


def rests(wave: np.ndarray, *, min_gap_s: float = 0.15) -> list[tuple[float, float]]:
    """Stretches of `min_gap_s` or more with the level at the background's, in seconds.

    This is the plain loudness, where `activity` weighs each band against that band's own
    quietest moments. On a recording whose pauses hold room sound or echo not far under
    the voice, those moments come while the reciter is reading (a band is emptier between
    two overtones of a held vowel than it ever is in a pause), every pause then reads as
    sound to `activity`, and only the level shows it.

    A stretch counts if the level stays under the one beneath which there is no voice, and
    REST_UNDER_DB under ordinary speech, and for REST_HOLD_S on end comes within
    REST_FLOOR_DB of the floor. Under steady noise the first two leave nothing, and
    `activity` is the better judge there. A sound held softly, a nasal above all, can sink
    as low as a room's, which is why these are kept apart from the silences (`still`).

    Experiment 2's passages are single ayahs' files set end to end, so there is a pause at
    each join of two ayahs. On its four reciters with under 20 dB from loud to quiet a
    pause is found at 285 of those 444 joins without these, and at 370 with them. Looser
    settings find some 30 more, and take soft sounds for pauses as well: the start of a
    seen, on a recording that has lost its upper bands, sooner than anything.
    """
    env = envelope_db(wave)
    lv = levels(env)
    at = np.zeros(env.shape[0] + 1, dtype=np.int64)
    for a, b in _runs(env < lv.floor + REST_FLOOR_DB, REST_HOLD_S):
        at[a + 1 : b + 1] = 1
    at = np.cumsum(at)
    near = env < min(float(_quiet(lv.loud, lv.floor)), lv.loud - REST_UNDER_DB)
    seconds = wave.shape[0] / SAMPLE_RATE
    return [(a * HOP_S, min(b * HOP_S, seconds)) for a, b in _runs(near, min_gap_s) if at[b] > at[a]]


def still(wave: np.ndarray, *, min_gap_s: float = 0.15, min_run_s: float = 0.06, **detector) -> list[tuple[float, float, bool]]:
    """Every stretch of `min_gap_s` or more in which nothing sounds, in order, as (from, to, faint), in seconds.

    The first is the stretch before the first sound and the last the one after the last
    sound, either of which may be empty. A faint one is a stretch `sounding` took for sound
    all through, with the level at the background's (`rests`). Empty if nothing sounds at all.
    """
    runs = sounding(wave, min_gap_s=min_gap_s, min_run_s=min_run_s, **detector)
    if not runs:
        return []
    quiet = [(a, b, False) for a, b in zip([0.0] + [b for _, b in runs], [a for a, _ in runs] + [wave.shape[0] / SAMPLE_RATE])]
    faint = [(a, b, True) for a, b in rests(wave, min_gap_s=min_gap_s) if not any(a < q1 and q0 < b for q0, q1, _ in quiet)]
    return sorted(quiet + faint)


def _runs(mask: np.ndarray, min_s: float) -> list[tuple[int, int]]:
    """The runs of `mask` that last `min_s` or more, in frames of HOP_S."""
    padded = np.concatenate([[False], mask, [False]])
    turns = np.flatnonzero(padded[1:] != padded[:-1])
    return [(int(a), int(b)) for a, b in zip(turns[::2], turns[1::2]) if (b - a) * HOP_S >= min_s]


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
