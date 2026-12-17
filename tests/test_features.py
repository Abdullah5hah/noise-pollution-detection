import numpy as np
import pytest

from noise_ai import config
from noise_ai.features import (
    frame_features,
    level_values,
    log_mel_spectrogram,
    summary_vector,
)
from noise_ai.pipeline import process_audio
from noise_ai.preprocessing import preprocess

SR = config.SAMPLE_RATE


def sine(amplitude=0.5, seconds=4.0, frequency=1000):
    time = np.arange(int(SR * seconds)) / SR
    return amplitude * np.sin(2 * np.pi * frequency * time)


def test_dbfs_of_half_amplitude_sine():
    assert level_values(sine())[1] == pytest.approx(-9.03, abs=0.1)
    assert process_audio(sine(), SR).dbfs == pytest.approx(-9.03, abs=0.1)


def test_level_is_measured_before_normalisation_and_padding():
    loud, quiet = process_audio(sine(0.5), SR), process_audio(sine(0.05), SR)
    assert loud.dbfs - quiet.dbfs == pytest.approx(20, abs=0.01)
    np.testing.assert_allclose(loud.log_mel, quiet.log_mel, atol=1e-3)
    assert process_audio(sine(seconds=1), SR).dbfs == pytest.approx(-9.03, abs=0.1)


def test_level_of_silence_is_finite():
    assert level_values(np.zeros(100)) == (0.0, pytest.approx(-120))


@pytest.mark.parametrize("seconds", [0.1, 4.0, 6.0])
def test_documented_shapes(seconds):
    clip = preprocess(sine(seconds=seconds), SR)
    assert frame_features(clip).shape == config.FRAME_FEATURES_SHAPE == (31, 173)
    assert summary_vector(clip).shape == config.SUMMARY_SHAPE == (62,)
    assert log_mel_spectrogram(clip).shape == config.LOG_MEL_SHAPE == (64, 173)


def test_summary_is_mean_then_std_in_named_order():
    clip = preprocess(sine(), SR)
    frames, summary = frame_features(clip), summary_vector(clip)
    np.testing.assert_allclose(summary[:31], frames.mean(axis=1), rtol=1e-5)
    np.testing.assert_allclose(summary[31:], frames.std(axis=1), rtol=1e-5)
    named = dict(zip(config.SUMMARY_FEATURE_NAMES, summary))
    assert named["spectral_centroid_mean"] == pytest.approx(1000, rel=0.05)
    assert named["zero_crossing_rate_mean"] == pytest.approx(2000 / SR, rel=0.05)


def test_log_mel_is_scaled_to_unit_range():
    noise = np.random.default_rng(0).uniform(-0.5, 0.5, SR)
    log_mel = log_mel_spectrogram(preprocess(noise, SR))
    assert log_mel.max() == pytest.approx(1)
    assert log_mel.min() == 0  # the zero-padded part
    assert not log_mel_spectrogram(np.zeros(config.CLIP_SAMPLES, np.float32)).any()


def test_features_of_silence_are_finite():
    features = process_audio(np.zeros(SR), SR)
    assert np.isfinite(features.summary).all()
    assert np.isfinite(features.log_mel).all()


def test_pipeline_matches_the_individual_functions():
    samples = np.random.default_rng(1).uniform(-0.2, 0.2, (48_000, 2))
    clip, features = preprocess(samples, 48_000), process_audio(samples, 48_000)
    np.testing.assert_array_equal(features.summary, summary_vector(clip))
    np.testing.assert_array_equal(features.log_mel, log_mel_spectrogram(clip))


def test_unprocessed_audio_is_rejected():
    with pytest.raises(ValueError):
        summary_vector(np.zeros(1000, np.float32))
