import numpy as np
import pytest

from noise_ai import config
from noise_ai.preprocessing import condition, fix_length, highpass, preprocess

SR = config.SAMPLE_RATE


def sine(frequency, seconds=4.0, amplitude=0.5, sample_rate=SR):
    time = np.arange(int(sample_rate * seconds)) / sample_rate
    return amplitude * np.sin(2 * np.pi * frequency * time)


@pytest.mark.parametrize("n_samples", [1, 1_000, 88_199, 88_200, 88_201, 200_000])
def test_output_is_always_88200_samples(n_samples):
    noise = np.random.default_rng(0).uniform(-0.5, 0.5, n_samples)
    clip = preprocess(noise, SR)
    assert clip.shape == (88_200,)
    assert clip.dtype == np.float32
    assert np.isfinite(clip).all()


@pytest.mark.parametrize("sample_rate", [8_000, 16_000, 44_100, 48_000, 96_000])
def test_resampling_keeps_frequency_and_length(sample_rate):
    clip = preprocess(sine(1000, sample_rate=sample_rate), sample_rate)
    assert clip.shape == (88_200,)
    peak_hz = np.abs(np.fft.rfft(clip)).argmax() * SR / len(clip)
    assert peak_hz == pytest.approx(1000, abs=1)


def test_short_clips_are_padded_at_the_end_and_long_ones_centre_cropped():
    padded = fix_length(np.ones(10))
    assert padded[:10].all() and not padded[10:].any()
    cropped = fix_length(np.arange(88_200 + 100))
    assert (cropped[0], cropped[-1]) == (50, 88_249)


def test_highpass_removes_dc_and_rumble_but_keeps_signal():
    assert np.abs(highpass(np.full(SR, 0.3))).max() < 1e-6

    def gain_db(frequency):
        y = sine(frequency)
        settled = slice(SR, None)
        return 20 * np.log10(highpass(y)[settled].std() / y[settled].std())

    assert gain_db(50) == pytest.approx(-3.01, abs=0.1)  # cutoff
    assert gain_db(25) == pytest.approx(-24.1, abs=0.5)  # 4th order: 24 dB/octave
    assert gain_db(1000) == pytest.approx(0, abs=0.01)


def test_peak_is_normalised_but_silence_is_not_amplified():
    assert np.abs(preprocess(sine(440, amplitude=0.01), SR)).max() == pytest.approx(1)
    assert not preprocess(np.zeros(SR), SR).any()


def test_channels_are_averaged():
    stereo = np.column_stack([sine(440, amplitude=0.6), sine(440, amplitude=0.2)])
    np.testing.assert_allclose(
        condition(stereo, SR), condition(sine(440, amplitude=0.4), SR), atol=1e-12
    )


@pytest.mark.parametrize(
    ("samples", "error"),
    [
        (np.zeros(0), ValueError),
        (np.array([0.0, np.nan]), ValueError),
        (np.zeros(10, dtype=np.int16), TypeError),
    ],
)
def test_invalid_audio_is_rejected(samples, error):
    with pytest.raises(error):
        preprocess(samples, SR)
