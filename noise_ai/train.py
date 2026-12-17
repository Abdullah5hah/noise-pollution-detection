"""Cross-validate every model, then train and save the final CNN on all clips.

Run with: python -m noise_ai.train

Writes to results/:
    metrics.json            scores per test fold and their mean and deviation
    predictions.csv         every model's prediction for every clip when tested
    confusion_<model>.csv   true classes in rows, predicted classes in columns
and the final model to models/cnn.pt.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from noise_ai import config
from noise_ai.cnn import predict_proba, save_model
from noise_ai.dataset import FoldSplit, cross_validation_splits
from noise_ai.feature_cache import FeatureCache, load_features
from noise_ai.training import (
    add_noise_floor,
    default_device,
    train_cnn,
    train_random_forest,
    train_svm,
)

CLASS_IDS = list(range(len(config.CLASS_NAMES)))
# "cnn_noise_floor" is the same CNN, tested on clips whose quiet parts and padding
# are raised to a noise floor, as a rough stand-in for live microphone audio.
MODELS = ("random_forest", "svm", "cnn", "cnn_noise_floor")


def _run_fold(
    cache: FeatureCache, log_mel: torch.Tensor, labels: torch.Tensor, split: FoldSplit
) -> dict[str, np.ndarray]:
    """Train on the training folds, return each model's test-fold predictions."""
    train, test = split.train_idx, split.test_idx
    x_train, y_train = cache.summary[train], cache.labels[train]
    x_test = cache.summary[test]
    cnn = train_cnn(log_mel[train], labels[train], seed=config.SEED + split.test_fold)
    level = torch.tensor(config.EVAL_NOISE_FLOOR, device=log_mel.device)
    return {
        "random_forest": train_random_forest(x_train, y_train).predict(x_test),
        "svm": train_svm(x_train, y_train).predict(x_test),
        "cnn": predict_proba(cnn, log_mel[test]).argmax(axis=1),
        "cnn_noise_floor": predict_proba(
            cnn, add_noise_floor(log_mel[test], level)
        ).argmax(axis=1),
    }


def _scores(true: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(true, predicted)),
        "macro_f1": float(
            f1_score(
                true, predicted, labels=CLASS_IDS, average="macro", zero_division=0
            )
        ),
    }


def summarise(labels: np.ndarray, folds: np.ndarray, predicted: np.ndarray) -> dict:
    """Scores per test fold, their mean and deviation, and pooled class scores."""
    per_fold = {
        int(fold): _scores(labels[folds == fold], predicted[folds == fold])
        for fold in np.unique(folds)
    }
    values = pd.DataFrame(per_fold.values())
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, predicted, labels=CLASS_IDS, average=None, zero_division=0
    )
    return {
        "mean": values.mean().to_dict(),
        "std": values.std(ddof=0).to_dict(),
        "per_fold": per_fold,
        "per_class": {
            name: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "clips": int(support[i]),
            }
            for i, name in enumerate(config.CLASS_NAMES)
        },
    }


def cross_validate(cache: FeatureCache, device: str, results_dir: Path) -> dict:
    """Test every clip exactly once with models that never trained on its fold."""
    log_mel = torch.tensor(cache.log_mel[:], device=device)
    labels = torch.tensor(cache.labels, device=device)
    predictions = {m: np.full(len(cache.labels), -1) for m in MODELS}
    for split in cross_validation_splits(cache.folds):
        for model, predicted in _run_fold(cache, log_mel, labels, split).items():
            predictions[model][split.test_idx] = predicted
        true = cache.labels[split.test_idx]
        scores = ", ".join(
            f"{m} {accuracy_score(true, predictions[m][split.test_idx]):.3f}"
            for m in MODELS
        )
        print(f"Fold {split.test_fold} test accuracy: {scores}", flush=True)

    results_dir.mkdir(parents=True, exist_ok=True)
    metrics = {m: summarise(cache.labels, cache.folds, predictions[m]) for m in MODELS}
    (results_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    cache.clips[["slice_file_name", "fold", "classID"]].assign(**predictions).to_csv(
        results_dir / "predictions.csv", index=False
    )
    for model in MODELS:
        matrix = confusion_matrix(cache.labels, predictions[model], labels=CLASS_IDS)
        pd.DataFrame(matrix, config.CLASS_NAMES, config.CLASS_NAMES).to_csv(
            results_dir / f"confusion_{model}.csv", index_label="true"
        )
    return metrics


def train_final_model(cache: FeatureCache, device: str, path: Path) -> None:
    """Train on every clip. Its expected accuracy is the cross-validation score."""
    log_mel = torch.tensor(cache.log_mel[:], device=device)
    labels = torch.tensor(cache.labels, device=device)
    save_model(train_cnn(log_mel, labels), path)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--final-only", action="store_true", help="skip cross-validation"
    )
    args = parser.parse_args()
    try:
        cache = load_features()
    except (FileNotFoundError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    device = default_device()
    print(f"Training on {device}", flush=True)
    if not args.final_only:
        metrics = cross_validate(cache, device, config.RESULTS_DIR)
        print("\nMean over the 10 test folds (standard deviation)")
        for model in MODELS:
            mean, std = metrics[model]["mean"], metrics[model]["std"]
            print(
                f"{model:16s} accuracy {mean['accuracy']:.3f} ({std['accuracy']:.3f})"
                f"  macro-F1 {mean['macro_f1']:.3f} ({std['macro_f1']:.3f})"
            )
    train_final_model(cache, device, config.CNN_FILE)
    print(f"Saved the final CNN to {config.CNN_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
