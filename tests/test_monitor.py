import numpy as np
import pytest

from noise_ai import config
from noise_ai.cnn import SoundCNN, predict_proba
from noise_ai.levels import (
    a_weighted_dbfs,
    a_weighting_db,
    equivalent_level,
    noise_band,
)
from noise_ai.monitor import Classification, LiveAnalyser, classify
from noise_ai.pipeline import process_audio


def sine(frequency, sample_rate, seconds, amplitude=0.5):
    time = np.arange(int(sample_rate * seconds)) / sample_rate
    return (amplitude * np.sin(2 * np.pi * frequency * time)).astype(np.float32)


@pytest.mark.parametrize(
    ("frequency", "gain"),  # IEC 61672 table values
    [(100, -19.1), (500, -3.2), (1000, 0.0), (2000, 1.2), (4000, 1.0), (8000, -1.1)],
)
def test_a_weighting_matches_the_standard(frequency, gain):
    assert a_weighting_db(np.array([frequency]))[0] == pytest.approx(gain, abs=0.1)
    tone = sine(frequency, config.SAMPLE_RATE, 1)
    assert a_weighted_dbfs(tone) == pytest.approx(-9.03 + gain, abs=0.15)


def test_equivalent_level_averages_energy():
    assert equivalent_level([60, 60]) == pytest.approx(60)
    assert equivalent_level([70, 0]) == pytest.approx(66.99, abs=0.01)


def test_noise_bands():
    levels = (30, 55, 69.9, 70, 85, 120)
    assert [noise_band(level) for level in levels] == [
        "Quiet",
        "Moderate",
        "Moderate",
        "Loud",
        "Very loud",
        "Very loud",
    ]


def test_low_confidence_has_no_label():
    assert Classification([("siren", 0.49)]).label is None
    assert Classification([("siren", 0.51)]).label == "siren"


def test_one_reading_per_second_whatever_the_chunk_size():
    audio = np.random.default_rng(0).uniform(-0.3, 0.3, 48_000 * 6).astype(np.float32)
    model = SoundCNN().eval()
    results = []
    for chunk in (4096, 100_000):
        analyser = LiveAnalyser(model, 48_000)
        results.append(
            [r for i in range(0, len(audio), chunk) for r in analyser.add(audio[i : i + chunk])]
        )
    assert results[0] == results[1]
    has_class = [r.classification is not None for r in results[0]]
    assert has_class == [False] * 3 + [True] * 3  # needs a full 4 s clip first


def test_live_path_equals_training_path():
    """The main promise of the project: live features are the training features."""
    audio = np.random.default_rng(0).uniform(-0.3, 0.3, 44_100 * 4).astype(np.float32)
    model = SoundCNN().eval()
    live = LiveAnalyser(model, 44_100).add(audio)[-1].classification
    expected = predict_proba(model, process_audio(audio, 44_100).log_mel[None])[0]
    assert live == classify(model, audio, 44_100)
    assert live.confidence == expected.max()


def test_impossible_sample_rate_is_rejected():
    with pytest.raises(ValueError):
        LiveAnalyser(SoundCNN(), 1)
