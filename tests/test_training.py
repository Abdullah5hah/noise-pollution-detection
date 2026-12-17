"""Checks of the training code on tiny artificial inputs, never of accuracy."""

import numpy as np
import pytest
import torch

from noise_ai import config
from noise_ai.cnn import SoundCNN, load_model, predict_proba, save_model
from noise_ai.train import summarise
from noise_ai.training import add_noise_floor, augment, train_cnn


def random_log_mel(n):
    generator = torch.Generator().manual_seed(0)
    return torch.rand(n, *config.LOG_MEL_SHAPE, generator=generator)


def test_probabilities_have_one_column_per_class():
    probabilities = predict_proba(SoundCNN(), random_log_mel(3).numpy())
    assert probabilities.shape == (3, 10)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-5)


def test_saved_model_gives_identical_predictions(tmp_path):
    model, x = SoundCNN(), random_log_mel(4)
    save_model(model, tmp_path / "cnn.pt")
    loaded = load_model(tmp_path / "cnn.pt")
    np.testing.assert_array_equal(predict_proba(model, x), predict_proba(loaded, x))


def test_model_trained_on_other_features_is_rejected(tmp_path, monkeypatch):
    save_model(SoundCNN(), tmp_path / "cnn.pt")
    monkeypatch.setattr(config, "N_FFT", 2048)
    with pytest.raises(ValueError, match="different feature parameters"):
        load_model(tmp_path / "cnn.pt")


def test_augmentation_keeps_shape_and_range_and_does_not_change_its_input():
    x = random_log_mel(16)
    original = x.clone()
    y = augment(x)
    assert y.shape == x.shape
    assert 0 <= y.min() and y.max() <= 1
    assert torch.equal(x, original)


def test_noise_floor_fills_padding_but_keeps_louder_bins():
    x = torch.zeros(1, *config.LOG_MEL_SHAPE)
    x[:, :, :50] = 1.0
    y = add_noise_floor(x, torch.tensor(0.5))
    assert torch.equal(y[:, :, :50], x[:, :, :50])
    assert y[:, :, 50:].mean() == pytest.approx(0.5, abs=0.01)


def test_training_is_repeatable_on_cpu():
    x, labels = random_log_mel(70), torch.arange(70) % 10
    first, second = (train_cnn(x, labels, epochs=1, seed=3) for _ in range(2))
    np.testing.assert_array_equal(predict_proba(first, x), predict_proba(second, x))


def test_summary_averages_folds_and_reports_classes():
    labels = np.array([0, 1, 0, 1])
    folds = np.array([1, 1, 2, 2])
    result = summarise(labels, folds, np.array([0, 1, 0, 0]))
    assert result["per_fold"][1]["accuracy"] == 1.0
    assert result["per_fold"][2]["accuracy"] == 0.5
    assert result["mean"]["accuracy"] == 0.75
    assert result["per_class"]["car_horn"]["recall"] == 0.5
