"""Every numeric parameter and path used by the project.

Training and live inference must compute identical features, so no other module
may hard-code one of these values. Changing a signal parameter invalidates the
feature cache and any trained model; `feature_parameters()` is stored with the
cache so that this is detected.
"""

from pathlib import Path

# --- Paths ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
FRONTEND_DIR = PROJECT_ROOT / "frontend"
DATASET_DIR = DATA_DIR / "UrbanSound8K"
FEATURES_DIR = DATA_DIR / "features"

# --- Dataset ---
DATASET_URL = "https://zenodo.org/record/1203745/files/UrbanSound8K.tar.gz"
DATASET_MD5 = "9aa69802bbf37fb986f71ec1483a196e"
DATASET_CLIP_COUNT = 8732
N_FOLDS = 10
CLASS_NAMES = (  # position = classID
    "air_conditioner",
    "car_horn",
    "children_playing",
    "dog_bark",
    "drilling",
    "engine_idling",
    "gun_shot",
    "jackhammer",
    "siren",
    "street_music",
)

# --- Preprocessing ---
SAMPLE_RATE = 22_050
RESAMPLE_TYPE = "soxr_hq"
HIGHPASS_ORDER = 4
HIGHPASS_CUTOFF_HZ = 50.0
CLIP_SECONDS = 4.0
CLIP_SAMPLES = int(SAMPLE_RATE * CLIP_SECONDS)  # 88,200
SILENCE_PEAK = 1e-5  # quieter clips are not amplified by peak normalisation

# --- Level ---
MIN_RMS = 1e-6  # floor that keeps dBFS finite on silence (-120 dBFS)

# --- Frame-level features ---
N_FFT = 1024
HOP_LENGTH = 512
N_FRAMES = 1 + CLIP_SAMPLES // HOP_LENGTH  # 173, frames are centred
ROLLOFF_PERCENT = 0.85
N_MFCC = 13
DELTA_WIDTH = 9

# --- Log-mel spectrogram ---
N_MELS = 64
MEL_FMIN_HZ = 0.0
MEL_FMAX_HZ = SAMPLE_RATE / 2
MEL_DYNAMIC_RANGE_DB = 80.0  # range below the clip maximum that maps to [0, 1]

# --- Shapes ---
FRAME_FEATURE_NAMES = (
    "rms",
    "zero_crossing_rate",
    "spectral_centroid",
    "spectral_bandwidth",
    "spectral_rolloff",
    *(f"mfcc_{i}" for i in range(1, N_MFCC + 1)),
    *(f"mfcc_delta_{i}" for i in range(1, N_MFCC + 1)),
)
SUMMARY_FEATURE_NAMES = (
    *(f"{name}_mean" for name in FRAME_FEATURE_NAMES),
    *(f"{name}_std" for name in FRAME_FEATURE_NAMES),
)
FRAME_FEATURES_SHAPE = (len(FRAME_FEATURE_NAMES), N_FRAMES)  # (31, 173)
SUMMARY_SHAPE = (len(SUMMARY_FEATURE_NAMES),)  # (62,)
LOG_MEL_SHAPE = (N_MELS, N_FRAMES)  # (64, 173)


def feature_parameters() -> dict:
    """Parameters that determine feature values, in JSON-serialisable form."""
    return {
        "sample_rate": SAMPLE_RATE,
        "resample_type": RESAMPLE_TYPE,
        "highpass_order": HIGHPASS_ORDER,
        "highpass_cutoff_hz": HIGHPASS_CUTOFF_HZ,
        "clip_samples": CLIP_SAMPLES,
        "silence_peak": SILENCE_PEAK,
        "min_rms": MIN_RMS,
        "n_fft": N_FFT,
        "hop_length": HOP_LENGTH,
        "rolloff_percent": ROLLOFF_PERCENT,
        "n_mfcc": N_MFCC,
        "delta_width": DELTA_WIDTH,
        "n_mels": N_MELS,
        "mel_fmin_hz": MEL_FMIN_HZ,
        "mel_fmax_hz": MEL_FMAX_HZ,
        "mel_dynamic_range_db": MEL_DYNAMIC_RANGE_DB,
        "summary_feature_names": list(SUMMARY_FEATURE_NAMES),
    }


# --- Training ---
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
CNN_FILE = MODELS_DIR / "cnn.pt"
SEED = 0

CNN_CHANNELS = (32, 64, 128, 256)
CNN_DROPOUT = 0.3
CNN_EPOCHS = 20
CNN_BATCH_SIZE = 64
CNN_MAX_LEARNING_RATE = 2e-3
CNN_WEIGHT_DECAY = 1e-2
CNN_LABEL_SMOOTHING = 0.1

# Augmentation of scaled log-mel spectrograms (1.0 = MEL_DYNAMIC_RANGE_DB).
AUGMENT_NOISE_FLOOR_PROBABILITY = 0.5
AUGMENT_NOISE_FLOOR_RANGE = (0.1, 0.6)  # i.e. 72 to 32 dB below the clip maximum
NOISE_FLOOR_JITTER = 0.05
AUGMENT_MAX_MEL_MASK = 12
AUGMENT_MAX_TIME_MASK = 30
EVAL_NOISE_FLOOR = 0.5  # 40 dB below the clip maximum

FOREST_TREES = 500
SVM_C = 10.0

# --- Live monitoring ---
DATABASE_FILE = DATA_DIR / "monitor.sqlite3"
ANALYSIS_INTERVAL_SECONDS = 1.0  # one reading per second, over the last clip length
MIN_INPUT_SAMPLE_RATE = 8_000
MAX_INPUT_SAMPLE_RATE = 192_000
MIN_CONFIDENCE = 0.5  # below this the class is reported as uncertain
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_HISTORY_MINUTES = 24 * 60
MAX_CHART_POINTS = 720  # longer histories are averaged into this many points

# Calibration: dB(A) = A-weighted dBFS + offset, where the offset is the mean over
# reference readings taken next to a sound level meter.
CALIBRATION_SECONDS = 5
CALIBRATION_MAX_AGE_SECONDS = 15
REFERENCE_DBA_RANGE = (20.0, 130.0)

# Upper bounds in dB(A). 55 and 70 follow the WHO community noise guidelines (1999):
# serious annoyance outdoors, and hearing risk over 24 h. 85 is the NIOSH limit for
# an 8 h working day. Those limits apply to long averages, so for one-second
# readings the bands are only indicative.
NOISE_BANDS = (("Quiet", 55.0), ("Moderate", 70.0), ("Loud", 85.0), ("Very loud", None))
NOISE_LIMIT_DBA = 70.0
