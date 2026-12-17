"""Write a tiny synthetic dataset in the UrbanSound8K folder layout.

It only checks that the code runs. The clips are generated tones and noise, not
real sounds, so never report an accuracy or any other result obtained from them.

Run with: python scripts/make_synthetic_dataset.py [--out FOLDER]
"""

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from noise_ai import config  # noqa: E402

# Varied like the real dataset: several rates, durations and channel counts.
VARIANTS = (  # (kind, sample rate, seconds, channels)
    ("tone", 44_100, 0.5, 1),
    ("noise", 48_000, 4.0, 2),
    ("tone", 22_050, 2.0, 2),
)


def _generate(
    kind: str, sample_rate: int, seconds: float, class_id: int, rng: np.random.Generator
) -> np.ndarray:
    n_samples = int(sample_rate * seconds)
    if kind == "noise":
        return rng.uniform(-0.3, 0.3, n_samples)
    time = np.arange(n_samples) / sample_rate
    return 0.5 * np.sin(2 * np.pi * 200 * (class_id + 1) * time)


def make_synthetic_dataset(parent_dir: str | Path, seed: int = 0) -> Path:
    """Create parent_dir/UrbanSound8K (300 clips) and return its path."""
    dataset_dir = Path(parent_dir) / "UrbanSound8K"
    (dataset_dir / "metadata").mkdir(parents=True)
    rng = np.random.default_rng(seed)
    rows = []
    for fold in range(1, config.N_FOLDS + 1):
        fold_dir = dataset_dir / "audio" / f"fold{fold}"
        fold_dir.mkdir(parents=True)
        for class_id, class_name in enumerate(config.CLASS_NAMES):
            recording_id = fold * 1000 + class_id  # one recording stays in one fold
            for i, (kind, sample_rate, seconds, channels) in enumerate(VARIANTS):
                name = f"{recording_id}-{class_id}-0-{i}.wav"
                mono = _generate(kind, sample_rate, seconds, class_id, rng)
                samples = np.repeat(mono[:, None], channels, axis=1)
                sf.write(fold_dir / name, samples, sample_rate, subtype="PCM_16")
                rows.append(
                    {
                        "slice_file_name": name,
                        "fsID": recording_id,
                        "start": 0.0,
                        "end": seconds,
                        "salience": 1,
                        "fold": fold,
                        "classID": class_id,
                        "class": class_name,
                    }
                )
    pd.DataFrame(rows).to_csv(
        dataset_dir / "metadata" / "UrbanSound8K.csv", index=False
    )
    return dataset_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="default: a new temporary folder")
    args = parser.parse_args()
    parent_dir = args.out or tempfile.mkdtemp(prefix="noise_ai_synthetic_")
    print(make_synthetic_dataset(parent_dir))


if __name__ == "__main__":
    main()
