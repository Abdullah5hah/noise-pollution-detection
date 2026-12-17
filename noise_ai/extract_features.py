"""Extract and cache the features of every clip.

Run with: python -m noise_ai.extract_features
"""

import argparse
import json
import sys
from pathlib import Path

import librosa
import numpy as np
from joblib import Parallel, delayed
from numpy.lib.format import open_memmap
from tqdm import tqdm

from noise_ai import config
from noise_ai.dataset import load_metadata
from noise_ai.feature_cache import (
    CLIPS_FILE,
    LOG_MEL_FILE,
    MANIFEST_FILE,
    SUMMARY_FILE,
)
from noise_ai.pipeline import ClipFeatures, process_file

CLIP_COLUMNS = ["slice_file_name", "fsID", "fold", "classID", "class"]


class ExtractionError(RuntimeError):
    """One or more clips could not be processed."""


def _process_or_report(path: str) -> ClipFeatures | str:
    """Return the error text on failure, so one bad file does not hide others."""
    try:
        return process_file(path)
    except Exception as error:
        return f"{path}: {type(error).__name__}: {error}"


def extract_features(
    dataset_dir: str | Path = config.DATASET_DIR,
    features_dir: str | Path = config.FEATURES_DIR,
    n_jobs: int = -1,
) -> int:
    """Process every clip in parallel, write the cache, return the clip count."""
    metadata = load_metadata(dataset_dir)
    features_dir = Path(features_dir)
    features_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = features_dir / MANIFEST_FILE
    manifest_path.unlink(missing_ok=True)  # the old cache is no longer valid

    n_clips = len(metadata)
    summary = np.empty((n_clips, *config.SUMMARY_SHAPE), dtype=np.float32)
    log_mel = open_memmap(
        features_dir / LOG_MEL_FILE,
        mode="w+",
        dtype=np.float32,
        shape=(n_clips, *config.LOG_MEL_SHAPE),
    )
    rms = np.empty(n_clips)
    dbfs = np.empty(n_clips)
    failures = []

    # "generator" yields results in input order without holding them all in memory.
    results = Parallel(n_jobs=n_jobs, return_as="generator")(
        delayed(_process_or_report)(path) for path in metadata["path"]
    )
    for i, result in enumerate(tqdm(results, total=n_clips, unit="clip")):
        if isinstance(result, str):
            failures.append(result)
            continue
        summary[i] = result.summary
        log_mel[i] = result.log_mel
        rms[i] = result.rms
        dbfs[i] = result.dbfs
    log_mel.flush()

    if failures:
        raise ExtractionError(
            f"{len(failures)} of {n_clips} clips failed, so no cache was completed:\n"
            + "\n".join(failures[:20])
        )

    np.save(features_dir / SUMMARY_FILE, summary)
    metadata[CLIP_COLUMNS].assign(rms=rms, dbfs=dbfs).to_csv(
        features_dir / CLIPS_FILE, index=False
    )
    manifest = {
        "clip_count": n_clips,
        "librosa_version": librosa.__version__,
        "parameters": config.feature_parameters(),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return n_clips


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=config.DATASET_DIR)
    parser.add_argument("--features-dir", type=Path, default=config.FEATURES_DIR)
    parser.add_argument("--jobs", type=int, default=-1, help="-1 uses every CPU core")
    args = parser.parse_args()
    try:
        n_clips = extract_features(args.dataset_dir, args.features_dir, args.jobs)
    except (FileNotFoundError, ValueError, ExtractionError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    print(f"Cached features of {n_clips} clips in {args.features_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
