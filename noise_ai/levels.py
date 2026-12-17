"""A-weighted levels, averaging of levels, and noise bands."""

from collections.abc import Iterable

import numpy as np

from noise_ai import config


def a_weighting_db(frequency: np.ndarray) -> np.ndarray:
    """IEC 61672 A-weighting gain in dB (0 dB at 1 kHz)."""
    f2 = np.square(np.maximum(frequency, 1e-3))
    gain = (12194.0**2 * f2**2) / (
        (f2 + 20.6**2)
        * np.sqrt((f2 + 107.7**2) * (f2 + 737.9**2))
        * (f2 + 12194.0**2)
    )
    return 20.0 * np.log10(gain) + 2.0


def a_weighted_dbfs(y: np.ndarray) -> float:
    """A-weighted level of audio from `preprocessing.condition`, in dBFS.

    Content above 11 kHz is lost in resampling, so very high-pitched noise is
    underestimated.
    """
    power = np.square(np.abs(np.fft.rfft(y))) / len(y) ** 2
    power[1:] *= 2  # energy of the negative frequencies
    if len(y) % 2 == 0:
        power[-1] /= 2
    frequency = np.fft.rfftfreq(len(y), 1 / config.SAMPLE_RATE)
    mean_square = float(np.sum(power * 10 ** (a_weighting_db(frequency) / 10)))
    return float(10.0 * np.log10(max(mean_square, config.MIN_RMS**2)))


def equivalent_level(levels_db: Iterable[float]) -> float:
    """Energy average (Leq) of levels that cover equal durations."""
    return float(10.0 * np.log10(np.mean(10.0 ** (np.asarray(list(levels_db)) / 10.0))))


def noise_band(level_dba: float) -> str:
    for name, upper in config.NOISE_BANDS:
        if upper is None or level_dba < upper:
            return name
    raise AssertionError("the last noise band must have no upper bound")
