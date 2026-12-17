"""The single entry point from raw audio to features.

Feature extraction, and later live inference, must both go through `process_audio`.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from noise_ai.features import level_values, model_inputs
from noise_ai.preprocessing import condition, standardise


@dataclass(frozen=True)
class ClipFeatures:
    rms: float
    dbfs: float
    summary: np.ndarray  # config.SUMMARY_SHAPE
    log_mel: np.ndarray  # config.LOG_MEL_SHAPE


def process_audio(samples: np.ndarray, sample_rate: int) -> ClipFeatures:
    """Compute all features from raw float audio, (n,) or (n, channels).

    The level is measured after filtering, so microphone DC offset does not
    inflate it, and before padding and normalisation, so neither a short
    duration nor the peak scaling changes it.
    """
    conditioned = condition(samples, sample_rate)
    rms, dbfs = level_values(conditioned)
    summary, log_mel = model_inputs(standardise(conditioned))
    return ClipFeatures(rms=rms, dbfs=dbfs, summary=summary, log_mel=log_mel)


def process_file(path: str | Path) -> ClipFeatures:
    """Compute all features from an audio file."""
    samples, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    return process_audio(samples, sample_rate)
