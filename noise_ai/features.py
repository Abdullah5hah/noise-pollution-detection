"""Level values, frame-level features, summary vector and log-mel spectrogram."""

import librosa
import numpy as np

from noise_ai import config


def level_values(y: np.ndarray) -> tuple[float, float]:
    """Return (RMS, dBFS) where dBFS = 20 * log10(RMS).

    Pass audio that has NOT been peak-normalised. A full-scale sine is -3.01 dBFS
    under this definition. These are digital levels, not calibrated dB SPL.
    """
    rms = float(np.sqrt(np.mean(np.square(y, dtype=np.float64))))
    return rms, float(20.0 * np.log10(max(rms, config.MIN_RMS)))


def _magnitude_spectrogram(clip: np.ndarray) -> np.ndarray:
    if clip.shape != (config.CLIP_SAMPLES,):
        raise ValueError(
            f"expected a preprocessed clip of shape ({config.CLIP_SAMPLES},), "
            f"got {clip.shape}"
        )
    return np.abs(
        librosa.stft(clip, n_fft=config.N_FFT, hop_length=config.HOP_LENGTH)
    )


def _mel_db(magnitude: np.ndarray) -> np.ndarray:
    """Mel power in dB relative to the clip maximum, in [-range, 0].

    Digital silence maps to the bottom of the range everywhere.
    """
    mel = librosa.feature.melspectrogram(
        S=magnitude**2,
        sr=config.SAMPLE_RATE,
        n_mels=config.N_MELS,
        fmin=config.MEL_FMIN_HZ,
        fmax=config.MEL_FMAX_HZ,
    )
    peak = mel.max()
    if peak <= 0:
        return np.full_like(mel, -config.MEL_DYNAMIC_RANGE_DB)
    floor = 10.0 ** (-config.MEL_DYNAMIC_RANGE_DB / 10.0)
    return 10.0 * np.log10(np.maximum(mel / peak, floor))


def _frame_features(
    clip: np.ndarray, magnitude: np.ndarray, mel_db: np.ndarray
) -> np.ndarray:
    sr, n_fft, hop = config.SAMPLE_RATE, config.N_FFT, config.HOP_LENGTH
    mfcc = librosa.feature.mfcc(S=mel_db, n_mfcc=config.N_MFCC)
    return np.vstack(
        [
            librosa.feature.rms(y=clip, frame_length=n_fft, hop_length=hop),
            librosa.feature.zero_crossing_rate(
                clip, frame_length=n_fft, hop_length=hop
            ),
            librosa.feature.spectral_centroid(S=magnitude, sr=sr),
            librosa.feature.spectral_bandwidth(S=magnitude, sr=sr),
            librosa.feature.spectral_rolloff(
                S=magnitude, sr=sr, roll_percent=config.ROLLOFF_PERCENT
            ),
            mfcc,
            librosa.feature.delta(mfcc, width=config.DELTA_WIDTH),
        ]
    ).astype(np.float32)


def _summarise(frames: np.ndarray) -> np.ndarray:
    return np.concatenate([frames.mean(axis=1), frames.std(axis=1)]).astype(np.float32)


def _scale_mel(mel_db: np.ndarray) -> np.ndarray:
    scaled = 1.0 + mel_db / config.MEL_DYNAMIC_RANGE_DB
    return np.clip(scaled, 0.0, 1.0).astype(np.float32)


def frame_features(clip: np.ndarray) -> np.ndarray:
    """Frame-level features, shape (31, 173), rows as FRAME_FEATURE_NAMES."""
    magnitude = _magnitude_spectrogram(clip)
    return _frame_features(clip, magnitude, _mel_db(magnitude))


def summary_vector(clip: np.ndarray) -> np.ndarray:
    """Mean then standard deviation over time of every frame feature, shape (62,)."""
    return _summarise(frame_features(clip))


def log_mel_spectrogram(clip: np.ndarray) -> np.ndarray:
    """Log-mel spectrogram scaled to [0, 1], shape (64, 173) = (mel bands, frames)."""
    return _scale_mel(_mel_db(_magnitude_spectrogram(clip)))


def model_inputs(clip: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(summary_vector, log_mel_spectrogram), computing the STFT only once."""
    magnitude = _magnitude_spectrogram(clip)
    mel_db = _mel_db(magnitude)
    return _summarise(_frame_features(clip, magnitude, mel_db)), _scale_mel(mel_db)
