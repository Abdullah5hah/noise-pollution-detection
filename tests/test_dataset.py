from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from noise_ai.dataset import cross_validation_splits, load_metadata


def test_every_clip_is_tested_exactly_once():
    folds = np.random.default_rng(0).integers(1, 11, 8732)
    splits = list(cross_validation_splits(folds))
    assert [s.test_fold for s in splits] == list(range(1, 11))
    tested = np.concatenate([s.test_idx for s in splits])
    np.testing.assert_array_equal(np.sort(tested), np.arange(len(folds)))


def test_splits_never_overlap_and_follow_the_fold_rule():
    folds = np.random.default_rng(0).integers(1, 11, 8732)
    for split in cross_validation_splits(folds):
        assert split.val_fold == (1 if split.test_fold == 10 else split.test_fold + 1)
        train, val, test = (
            set(folds[idx]) for idx in (split.train_idx, split.val_idx, split.test_idx)
        )
        assert val == {split.val_fold}
        assert test == {split.test_fold}
        assert train == set(split.train_folds)
        assert len(train) == 8
        assert not (train & val or train & test or val & test)
        used = np.concatenate([split.train_idx, split.val_idx, split.test_idx])
        np.testing.assert_array_equal(np.sort(used), np.arange(len(folds)))


def test_metadata_is_loaded_with_existing_paths(synthetic_dataset):
    metadata = load_metadata(synthetic_dataset)
    assert len(metadata) == 300
    assert all(Path(p).is_file() for p in metadata["path"])


def test_missing_dataset_says_what_to_run(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_dataset.py"):
        load_metadata(tmp_path)


def test_mismatched_class_names_are_rejected(synthetic_dataset, tmp_path):
    metadata = pd.read_csv(synthetic_dataset / "metadata" / "UrbanSound8K.csv")
    metadata.loc[0, "class"] = "siren"
    (tmp_path / "metadata").mkdir()
    metadata.to_csv(tmp_path / "metadata" / "UrbanSound8K.csv", index=False)
    with pytest.raises(ValueError, match="classID"):
        load_metadata(tmp_path)
