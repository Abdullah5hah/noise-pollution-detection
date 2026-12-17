"""UrbanSound8K metadata and its official 10-fold cross-validation splits."""

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from noise_ai import config

REQUIRED_COLUMNS = ("slice_file_name", "fsID", "fold", "classID", "class")


@dataclass(frozen=True)
class FoldSplit:
    """One cross-validation run. Index arrays are row positions."""

    test_fold: int
    val_fold: int
    train_folds: tuple[int, ...]
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray


def load_metadata(dataset_dir: str | Path = config.DATASET_DIR) -> pd.DataFrame:
    """Load and validate UrbanSound8K.csv, adding a `path` column per clip."""
    dataset_dir = Path(dataset_dir)
    csv_path = dataset_dir / "metadata" / "UrbanSound8K.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"{csv_path} not found. Run: python scripts/download_dataset.py"
        )
    metadata = pd.read_csv(csv_path)

    missing = [c for c in REQUIRED_COLUMNS if c not in metadata.columns]
    if missing:
        raise ValueError(f"{csv_path} is missing columns: {missing}")
    if not metadata["fold"].isin(range(1, config.N_FOLDS + 1)).all():
        raise ValueError(f"{csv_path} has folds outside 1..{config.N_FOLDS}")
    expected_names = metadata["classID"].map(dict(enumerate(config.CLASS_NAMES)))
    if not (metadata["class"] == expected_names).all():
        raise ValueError(f"{csv_path} has class names that do not match classID")

    metadata["path"] = [
        str(dataset_dir / "audio" / f"fold{fold}" / name)
        for fold, name in zip(metadata["fold"], metadata["slice_file_name"])
    ]
    return metadata


def cross_validation_splits(folds) -> Iterator[FoldSplit]:
    """Yield the ten official splits from the fold number (1-10) of each clip.

    For test fold k, validation is the next fold (1 after 10) and the other
    eight are training. Clips never move between folds: slices of one original
    recording share a fold, so reshuffling would leak test audio into training.
    The official folds have five exceptions (152 clips), where one recording has
    slices of two classes in two folds. They are kept, so results stay comparable
    with published ones.
    """
    folds = np.asarray(folds)
    for test_fold in range(1, config.N_FOLDS + 1):
        val_fold = test_fold % config.N_FOLDS + 1
        train_folds = tuple(
            f for f in range(1, config.N_FOLDS + 1) if f not in (test_fold, val_fold)
        )
        yield FoldSplit(
            test_fold=test_fold,
            val_fold=val_fold,
            train_folds=train_folds,
            train_idx=np.flatnonzero(np.isin(folds, train_folds)),
            val_idx=np.flatnonzero(folds == val_fold),
            test_idx=np.flatnonzero(folds == test_fold),
        )
