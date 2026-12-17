"""Test the complete live system with clips its model has never heard.

Run with: python scripts/evaluate_live.py

For each of the 10 folds, a CNN is trained without that fold and loaded by the real
web server. Clips from the fold are then streamed to it as a browser would: 48 kHz
mono over the WebSocket, with room noise before, during and after the sound.

Each clip is scored on one reading, chosen in advance: the one whose 4 s window starts
half a second before the sound. Writes results/live_test.json and live_test.csv.

The sound is mixed digitally, so microphone, loudspeaker and room effects are not
tested. Those need a test with a real microphone.
"""

import json
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import torch
import uvicorn
from websockets.sync.client import connect

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from noise_ai import config
from noise_ai.cnn import save_model
from noise_ai.dataset import cross_validation_splits
from noise_ai.feature_cache import load_features
from noise_ai.server import create_app
from noise_ai.training import default_device, train_cnn

CLIPS_PER_CLASS_AND_FOLD = 5
BROWSER_RATE = 48_000
LEAD_SECONDS = 4.5  # room noise only, so the first full window has no sound in it
STREAM_SECONDS = 8  # the reading at 4 s is noise only, the one at 8 s is scored
PEAK = 0.5
# Level of the sound's loudest second above the room noise, in dB.
CONDITIONS = {"quiet_room": 30.0, "noisy_room": 10.0}


def pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    """Noise with equal power per octave above 20 Hz, scaled to RMS 1."""
    frequencies = np.fft.rfftfreq(n, 1 / BROWSER_RATE)
    spectrum = np.fft.rfft(rng.standard_normal(n))
    noise = np.fft.irfft(spectrum / np.sqrt(np.maximum(frequencies, 20.0)), n)
    return noise / np.sqrt(np.mean(noise**2))


def loudest_second_rms(clip: np.ndarray) -> float:
    starts = range(0, max(1, len(clip) - BROWSER_RATE + 1), BROWSER_RATE // 10)
    return max(np.sqrt(np.mean(clip[s : s + BROWSER_RATE] ** 2)) for s in starts)


def room_recording(path: Path, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Room noise with the clip played once, starting at LEAD_SECONDS."""
    samples, rate = sf.read(path, dtype="float32", always_2d=True)
    clip = librosa.resample(
        samples.mean(axis=1), orig_sr=rate, target_sr=BROWSER_RATE, res_type="soxr_hq"
    )
    n = STREAM_SECONDS * BROWSER_RATE
    start = int(LEAD_SECONDS * BROWSER_RATE)
    level = max(loudest_second_rms(clip), config.MIN_RMS)
    mix = pink_noise(n, rng) * level * 10 ** (-snr_db / 20)
    clip = clip[: n - start]
    mix[start : start + len(clip)] += clip
    return (PEAK * mix / np.abs(mix).max()).astype("<f4")


@contextmanager
def running_server(model_path: Path, database_path: Path):
    app = create_app(model_path, database_path)
    server = uvicorn.Server(uvicorn.Config(app, port=0, log_level="warning"))
    thread = threading.Thread(target=server.run)
    thread.start()
    try:
        while not server.started:
            if not thread.is_alive():
                raise RuntimeError("The server did not start.")
            time.sleep(0.05)
        yield server.servers[0].sockets[0].getsockname()[1]
    finally:
        server.should_exit = True
        thread.join()


def stream(port: int, audio: np.ndarray) -> list[dict]:
    """Send audio in 0.1 s chunks and return the reading for every second."""
    with connect(f"ws://127.0.0.1:{port}/ws/monitor") as socket:
        socket.send(json.dumps({"device_id": "live-test", "sample_rate": BROWSER_RATE}))
        for chunk in np.split(audio, len(audio) // (BROWSER_RATE // 10)):
            socket.send(chunk.tobytes())
        return [json.loads(socket.recv(timeout=60)) for _ in range(STREAM_SECONDS)]


def test_fold(port: int, clips: pd.DataFrame, rng: np.random.Generator) -> list[dict]:
    rows = []
    for clip in clips.itertuples():
        name = clip.slice_file_name
        path = config.DATASET_DIR / "audio" / f"fold{clip.fold}" / name
        for condition, snr_db in CONDITIONS.items():
            readings = stream(port, room_recording(path, snr_db, rng))
            noise_only = readings[3]["classification"]
            scored = readings[-1]["classification"]
            rows.append(
                {
                    "clip": name,
                    "fold": clip.fold,
                    "condition": condition,
                    "true": config.CLASS_NAMES[clip.classID],
                    "best_guess": scored["top"][0]["label"],
                    "confidence": scored["confidence"],
                    "shown": scored["label"] or "uncertain",
                    "shown_for_noise_only": noise_only["label"] or "uncertain",
                }
            )
    return rows


def summarise(rows: pd.DataFrame) -> dict:
    summary = {}
    for condition, group in rows.groupby("condition", sort=False):
        correct = group["best_guess"] == group["true"]
        named = group["shown"] != "uncertain"
        summary[condition] = {
            "streams": len(group),
            "best_guess_accuracy": float(correct.mean()),
            "named": float(named.mean()),
            "accuracy_when_named": float(correct[named].mean()),
            "noise_only_named": float(
                (group["shown_for_noise_only"] != "uncertain").mean()
            ),
            "recall_per_class": correct.groupby(group["true"]).mean().to_dict(),
        }
    return summary


def main() -> int:
    cache = load_features()
    device = default_device()
    log_mel = torch.tensor(cache.log_mel[:], device=device)
    labels = torch.tensor(cache.labels, device=device)
    rng = np.random.default_rng(config.SEED)
    rows = []
    for split in cross_validation_splits(cache.folds):
        train = split.train_idx
        model = train_cnn(
            log_mel[train], labels[train], seed=config.SEED + split.test_fold
        )
        clips = (
            cache.clips.iloc[split.test_idx]
            .groupby("classID")
            .sample(CLIPS_PER_CLASS_AND_FOLD, random_state=config.SEED)
        )
        with tempfile.TemporaryDirectory() as folder:
            model_path = Path(folder) / "cnn.pt"
            save_model(model, model_path)
            with running_server(model_path, Path(folder) / "test.sqlite3") as port:
                fold_rows = test_fold(port, clips, rng)
        rows += fold_rows
        correct = np.mean([r["best_guess"] == r["true"] for r in fold_rows])
        print(f"Fold {split.test_fold}: best guess correct {correct:.3f}", flush=True)

    table = pd.DataFrame(rows)
    summary = summarise(table)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(config.RESULTS_DIR / "live_test.csv", index=False)
    (config.RESULTS_DIR / "live_test.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
