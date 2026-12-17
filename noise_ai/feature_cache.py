"""On-disk layout of extracted features.

    summary.npy    float32 (clips, 62)
    log_mel.npy    float32 (clips, 64, 173)
    clips.csv      file name, label, fold, RMS and dBFS, in the same row order
    manifest.json  feature parameters; written last, so it marks a complete cache
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from noise_ai import config

SUMMARY_FILE = "summary.npy"
LOG_MEL_FILE = "log_mel.npy"
CLIPS_FILE = "clips.csv"
MANIFEST_FILE = "manifest.json"


@dataclass(frozen=True)
class FeatureCache:
    summary: np.ndarray
    log_mel: np.ndarray  # read-only memory map
    clips: pd.DataFrame

    @property
    def labels(self) -> np.ndarray:
        return self.clips["classID"].to_numpy()

    @property
    def folds(self) -> np.ndarray:
        return self.clips["fold"].to_numpy()

    @property
    def file_names(self) -> np.ndarray:
        return self.clips["slice_file_name"].to_numpy()


def load_features(features_dir: str | Path = config.FEATURES_DIR) -> FeatureCache:
    """Load cached features, refusing incomplete caches or changed parameters."""
    features_dir = Path(features_dir)
    manifest_path = features_dir / MANIFEST_FILE
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"No complete feature cache in {features_dir}. "
            "Run: python -m noise_ai.extract_features"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["parameters"] != config.feature_parameters():
        raise ValueError(
            f"The cache in {features_dir} was made with different parameters. "
            "Run: python -m noise_ai.extract_features"
        )
    return FeatureCache(
        summary=np.load(features_dir / SUMMARY_FILE),
        log_mel=np.load(features_dir / LOG_MEL_FILE, mmap_mode="r"),
        clips=pd.read_csv(features_dir / CLIPS_FILE),
    )
