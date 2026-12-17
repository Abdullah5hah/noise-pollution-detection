"""End-to-end extraction on synthetic clips: checks that it runs, nothing more."""

import shutil
import subprocess
import sys

import numpy as np
import pytest

from noise_ai import config
from noise_ai.dataset import load_metadata
from noise_ai.extract_features import ExtractionError, extract_features
from noise_ai.feature_cache import load_features
from noise_ai.pipeline import process_file


@pytest.fixture(scope="module")
def features_dir(synthetic_dataset, tmp_path_factory):
    out = tmp_path_factory.mktemp("features")
    subprocess.run(
        [sys.executable, "-m", "noise_ai.extract_features"]
        + ["--dataset-dir", synthetic_dataset, "--features-dir", out, "--jobs", "2"],
        cwd=config.PROJECT_ROOT,
        check=True,
    )
    return out


def test_cache_is_complete_and_in_metadata_order(synthetic_dataset, features_dir):
    metadata = load_metadata(synthetic_dataset)
    cache = load_features(features_dir)
    assert cache.summary.shape == (300, *config.SUMMARY_SHAPE)
    assert cache.log_mel.shape == (300, *config.LOG_MEL_SHAPE)
    assert np.isfinite(cache.summary).all()
    assert cache.log_mel.min() >= 0 and cache.log_mel.max() <= 1
    np.testing.assert_array_equal(cache.labels, metadata["classID"])
    np.testing.assert_array_equal(cache.folds, metadata["fold"])
    np.testing.assert_array_equal(cache.file_names, metadata["slice_file_name"])

    for row in (0, 151, 299):
        expected = process_file(metadata["path"][row])
        np.testing.assert_allclose(cache.summary[row], expected.summary, rtol=1e-5)
        np.testing.assert_allclose(cache.log_mel[row], expected.log_mel, atol=1e-5)
        assert cache.clips["dbfs"][row] == pytest.approx(expected.dbfs)


def test_changed_parameters_invalidate_the_cache(features_dir, monkeypatch):
    monkeypatch.setattr(config, "HIGHPASS_CUTOFF_HZ", 100.0)
    with pytest.raises(ValueError, match="different parameters"):
        load_features(features_dir)


def test_corrupt_clip_is_named_and_leaves_no_usable_cache(synthetic_dataset, tmp_path):
    dataset = tmp_path / "UrbanSound8K"
    shutil.copytree(synthetic_dataset, dataset)
    bad_clip = dataset / "audio" / "fold3" / "3000-0-0-0.wav"
    bad_clip.write_bytes(b"not audio")
    with pytest.raises(ExtractionError, match="3000-0-0-0.wav"):
        extract_features(dataset, tmp_path / "features", n_jobs=2)
    with pytest.raises(FileNotFoundError):
        load_features(tmp_path / "features")
