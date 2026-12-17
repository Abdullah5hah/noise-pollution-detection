"""The preprocessing chain shared by training and live inference.

    raw samples --condition()--> mono, 22,050 Hz, high-passed
                --standardise()--> exactly 4 s, peak-normalised

Loudness must be measured between the two steps, because `standardise` erases it.
"""

from functools import lru_cache

import librosa
import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi

from noise_ai import config


def to_mono(samples: np.ndarray) -> np.ndarray:
    """Average channels. Input is (n,) or (n, channels), float in [-1, 1].

    Integer PCM is rejected rather than guessed at: unscaled samples would
    silently give wrong levels.
    """
    samples = np.asarray(samples)
    if not np.issubdtype(samples.dtype, np.floating):
        raise TypeError(f"expected float samples in [-1, 1], got {samples.dtype}")
    if samples.ndim not in (1, 2) or samples.size == 0:
        raise ValueError(
            f"expected non-empty (n,) or (n, channels) audio, got shape {samples.shape}"
        )
    if not np.isfinite(samples).all():
        raise ValueError("audio contains NaN or infinite samples")
    samples = samples.astype(np.float64)
    return samples if samples.ndim == 1 else samples.mean(axis=1)


def resample(y: np.ndarray, sample_rate: int) -> np.ndarray:
    """Resample mono audio to the project sample rate."""
    if sample_rate == config.SAMPLE_RATE:
        return y
    return librosa.resample(
        y,
        orig_sr=sample_rate,
        target_sr=config.SAMPLE_RATE,
        res_type=config.RESAMPLE_TYPE,
    )


@lru_cache(maxsize=1)
def _highpass_sos() -> np.ndarray:
    return butter(
        config.HIGHPASS_ORDER,
        config.HIGHPASS_CUTOFF_HZ,
        btype="highpass",
        fs=config.SAMPLE_RATE,
        output="sos",
    )


def highpass(y: np.ndarray) -> np.ndarray:
    """Remove DC offset and rumble with a causal Butterworth high-pass filter.

    The filter starts in the steady state for the first sample, so a constant
    offset does not produce a thump at the start of the clip.
    """
    sos = _highpass_sos()
    filtered, _ = sosfilt(sos, y, zi=sosfilt_zi(sos) * y[0])
    return filtered


def fix_length(y: np.ndarray) -> np.ndarray:
    """Return exactly CLIP_SAMPLES: zero-pad at the end, or crop the centre."""
    excess = len(y) - config.CLIP_SAMPLES
    if excess > 0:
        start = excess // 2
        return y[start : start + config.CLIP_SAMPLES]
    return np.pad(y, (0, -excess))


def peak_normalise(y: np.ndarray) -> np.ndarray:
    """Scale the largest absolute sample to 1. Near-silence is left unchanged."""
    peak = np.abs(y).max()
    return y if peak < config.SILENCE_PEAK else y / peak


def condition(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """Mono, resampled and high-passed audio with its original loudness."""
    return highpass(resample(to_mono(samples), sample_rate))


def standardise(y: np.ndarray) -> np.ndarray:
    """Fixed-length, peak-normalised float32 clip from `condition` output."""
    return peak_normalise(fix_length(y)).astype(np.float32)


def preprocess(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """The full chain: raw audio to a float32 clip of exactly CLIP_SAMPLES."""
    return standardise(condition(samples, sample_rate))
