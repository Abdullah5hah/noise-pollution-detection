"""Turns a live audio stream, or a whole file, into readings."""

from dataclasses import dataclass

import numpy as np

from noise_ai import config
from noise_ai.cnn import SoundCNN, predict_proba
from noise_ai.levels import a_weighted_dbfs
from noise_ai.pipeline import process_audio
from noise_ai.preprocessing import condition


@dataclass(frozen=True)
class Classification:
    top: list[tuple[str, float]]  # three most likely classes, best first

    @property
    def confidence(self) -> float:
        return self.top[0][1]

    @property
    def label(self) -> str | None:
        """The best class, or None when the model is not confident enough."""
        name, confidence = self.top[0]
        return name if confidence >= config.MIN_CONFIDENCE else None


@dataclass(frozen=True)
class Reading:
    dbfs_a: float
    classification: Classification | None  # None until a full clip was heard


def classify(
    model: SoundCNN, samples: np.ndarray, sample_rate: int
) -> Classification:
    """Classify raw audio with exactly the preprocessing used in training."""
    log_mel = process_audio(samples, sample_rate).log_mel
    probabilities = predict_proba(model, log_mel[None])[0]
    best = np.argsort(probabilities)[::-1][:3]
    return Classification(
        [(config.CLASS_NAMES[i], float(probabilities[i])) for i in best]
    )


class LiveAnalyser:
    """Produces one reading per second from chunks of any size."""

    def __init__(self, model: SoundCNN, sample_rate: int) -> None:
        low, high = config.MIN_INPUT_SAMPLE_RATE, config.MAX_INPUT_SAMPLE_RATE
        if not low <= sample_rate <= high:
            raise ValueError(f"sample rate must be {low} to {high} Hz")
        self._model = model
        self._sample_rate = sample_rate
        self._interval = int(sample_rate * config.ANALYSIS_INTERVAL_SECONDS)
        self._clip = int(sample_rate * config.CLIP_SECONDS)
        self._history = np.empty(0, dtype=np.float32)
        self._pending = np.empty(0, dtype=np.float32)

    def add(self, samples: np.ndarray) -> list[Reading]:
        """Add mono float samples and return the readings they complete."""
        self._pending = np.concatenate([self._pending, samples])
        readings = []
        while len(self._pending) >= self._interval:
            newest = self._pending[: self._interval]
            self._pending = self._pending[self._interval :]
            self._history = np.concatenate([self._history, newest])[-self._clip :]
            readings.append(self._analyse(newest))
        return readings

    def _analyse(self, newest: np.ndarray) -> Reading:
        classification = None
        if len(self._history) == self._clip:
            classification = classify(self._model, self._history, self._sample_rate)
        return Reading(
            dbfs_a=a_weighted_dbfs(condition(newest, self._sample_rate)),
            classification=classification,
        )
