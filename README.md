# AI-Based Noise Pollution Detection and Sound Classification System

A low-cost web system that listens through a laptop or phone microphone, estimates
the noise level, classifies the sound into one of the ten UrbanSound8K classes and
shows the results on a dashboard.

## Quick start

After the setup below. The trained model, `models/cnn.pt`, is included, so you need the
dataset only to train again:

```powershell
.\.venv\Scripts\python.exe -m noise_ai.server
```

Open http://localhost:8000 and press *Start listening*. On Windows you can also
double-click `start_dashboard.bat`, which opens the browser for you.

## Setup

Requires Python 3.10 or newer. Developed and tested on Windows 11 with Python 3.14.
Run these in PowerShell from the project folder:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
python -m pytest
```

The `torch` line installs the NVIDIA GPU build, a 2 GB download. Leave it out on a
computer without an NVIDIA GPU: the dashboard runs on the CPU, and only training is
much slower there.

If PowerShell blocks the activation script, run
`Set-ExecutionPolicy -Scope Process RemoteSigned` first. On Linux or macOS, use
`python3 -m venv .venv` and `source .venv/bin/activate`, and change the interpreter
path in `.vscode/settings.json` to `.venv/bin/python`.

`requirements-lock.txt` lists the exact versions used in development. To reproduce
that environment on Windows with Python 3.14, install from it instead.

In VS Code, *Terminal > Run Task* offers every command in this file. Create `.venv` first.

## Dataset and features

```powershell
python scripts/download_dataset.py     # 6 GB download, then verify and extract
python -m noise_ai.extract_features    # writes data/features/
```

The download resumes if you stop it and run it again. Allow about 15 GB of free disk
space; the archive can be deleted after extraction.

If you already have a copy from another source, arrange it as
`data/UrbanSound8K/metadata/UrbanSound8K.csv` and
`data/UrbanSound8K/audio/fold1` to `fold10`, and skip the download script.

To try extraction without the real dataset, use generated clips. They only show that
the code runs, so never report a result obtained from them.

```powershell
python scripts/make_synthetic_dataset.py --out data/synthetic
python -m noise_ai.extract_features --dataset-dir data/synthetic/UrbanSound8K --features-dir data/synthetic/features
```

## Training

```powershell
python -m noise_ai.train               # 10-fold evaluation, then the final model
python -m noise_ai.train --final-only  # only the final model
```

Scores, predictions and confusion matrices go to `results/`, the final CNN to
`models/cnn.pt`. A random forest and an SVM on the summary vectors are the baselines.
The final CNN trains on all clips, so its expected accuracy is the cross-validation
score; it cannot be tested on UrbanSound8K itself.

`cnn_noise_floor` in the results is the same CNN tested with quiet parts and padding
raised to a simulated noise floor. Short clips are padded with digital silence, which
never occurs live, so this shows how far the score depends on the padding.

The epoch count and the noise augmentation were chosen on validation folds 2, 6 and 10
of the official splits. Those folds also serve as test folds in other runs, as is
usual with this protocol, so the scores may be slightly optimistic.

## Live system test

```powershell
python scripts/evaluate_live.py        # about 18 minutes with an RTX 3060
```

For each fold, a CNN trained without that fold is loaded by the real server, and 50
unseen clips are streamed to it over the WebSocket with pink noise as room noise.
Results go to `results/live_test.json` and `live_test.csv`:

| | Sound 30 dB above room noise | Sound 10 dB above room noise |
| --- | --- | --- |
| Best guess correct | 79.0 % | 71.4 % |
| Named (confidence of at least 50 %) | 77.6 % | 72.6 % |
| Correct when named | 87.6 % | 81.8 % |

Room noise alone was named *air conditioner* by 8 of the 10 models. The sounds are
mixed digitally, so the microphone and the room itself are not tested.

## Dashboard

- **Level:** A-weighted, once per second. It reads in dBFS until the device is
  calibrated, then in dB(A).
- **Calibration:** hold a sound level meter next to the microphone during a steady
  sound and enter its reading. The offset belongs to one browser on one device.
- **Sound:** the CNN classifies the last 4 seconds, once per second. Below 50 %
  confidence the result is *Uncertain*.
- **Phone:** run `python -m noise_ai.server --lan`, join the same Wi-Fi and open the
  printed address. Browsers only allow the microphone over HTTPS, so a self-signed
  certificate is used and the phone shows a warning to accept. Windows may ask to
  allow Python through the firewall. There is no login, so use it only on a network
  you trust.

Readings are stored in `data/monitor.sqlite3`. Audio is never stored.

### Limits

- The model knows ten classes and has no "other" class. Speech, music or silence may
  be reported as one of the ten.
- Steady background noise without any event is often reported as *air conditioner*,
  with high confidence: the final model does this for pink and brown noise.
- Calibration is one offset per device. Results are estimates, not measurements with a
  certified sound level meter.
- The noise bands follow limits for long averages (WHO 55 and 70 dB, NIOSH 85 dB), so
  for single seconds they are only indicative.

## Code layout

| Module | Purpose |
| --- | --- |
| `noise_ai/config.py` | Every numeric parameter and path |
| `noise_ai/preprocessing.py` | Mono, resample, high-pass, fix length, normalise |
| `noise_ai/features.py` | Level, frame features, summary vector, log-mel |
| `noise_ai/pipeline.py` | `process_audio` and `process_file`: raw audio to all features |
| `noise_ai/dataset.py` | Metadata loading and the official 10-fold splits |
| `noise_ai/extract_features.py` | Parallel extraction of the whole dataset |
| `noise_ai/feature_cache.py` | `load_features`: reads the cache and checks it is valid |
| `noise_ai/cnn.py` | The CNN, prediction, saving and loading |
| `noise_ai/training.py` | Training and augmentation |
| `noise_ai/train.py` | 10-fold evaluation and the final model |
| `noise_ai/levels.py` | A-weighting, averaging and noise bands |
| `noise_ai/monitor.py` | `LiveAnalyser`: audio stream to one reading per second |
| `noise_ai/storage.py` | SQLite storage of readings and calibration |
| `noise_ai/server.py` | FastAPI server |
| `frontend/` | The dashboard web page, see below |

### Editing the dashboard

The files in `frontend/` are plain HTML, CSS and JavaScript, with no build step. Save
a file and press Ctrl+F5 in the browser; the server does not need a restart.

| File | Edit it to change |
| --- | --- |
| `index.html` | Texts, headings and the order of the sections |
| `style.css` | Colours (at the top), sizes, spacing and the phone layout |
| `app.js` | What buttons do, and how readings are shown |
| `chart.js` | The *Level over time* chart |
| `spectrum.js` | The moving bars in the live panel |
| `icons.js` | The icon of each sound |
| `recorder.js` | How microphone audio is passed on; rarely needs a change |
| `fonts/` | The Barlow font and its licence |

Scripts find page elements by their `id`, so keep every `id` in `index.html`.

Training and live inference must both get features from `noise_ai/pipeline.py`, so
that the model sees the same features live as in training.

```python
from noise_ai.dataset import cross_validation_splits
from noise_ai.feature_cache import load_features
from noise_ai.pipeline import process_audio

cache = load_features()
for split in cross_validation_splits(cache.folds):
    x_train, y_train = cache.summary[split.train_idx], cache.labels[split.train_idx]

features = process_audio(samples, sample_rate)  # float samples in [-1, 1]
```

## Feature definitions

| Output | Shape | Content |
| --- | --- | --- |
| Preprocessed clip | (88200,) | 4 s at 22,050 Hz, peak 1 |
| Frame features | (31, 173) | RMS, ZCR, centroid, bandwidth, roll-off, 13 MFCCs, 13 deltas |
| Summary vector | (62,) | 31 means, then 31 standard deviations |
| Log-mel spectrogram | (64, 173) | dB below the clip maximum; -80 to 0 dB maps to 0 to 1 |

- **Level** (RMS, dBFS) is measured after the high-pass filter but before padding and
  normalisation. It is a digital level, not a calibrated sound pressure level in dB.
- **Splits:** for test fold k, fold k+1 is validation (fold 1 after 10) and the other
  eight are training. Never reshuffle clips across folds: clips cut from the same
  recording share a fold, so reshuffling inflates accuracy. Five of the 1,297
  recordings (152 clips) are exceptions: each has clips of two different classes in
  two folds. The folds are used unchanged so results stay comparable.
- **Changing a signal parameter** in `config.py` makes `load_features` reject the old
  cache. Run the extraction again and retrain any model.
