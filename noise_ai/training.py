"""Training of the CNN and of the classical baselines."""

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch import nn

from noise_ai import config
from noise_ai.cnn import SoundCNN


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def add_noise_floor(log_mel: torch.Tensor, level: torch.Tensor) -> torch.Tensor:
    """Raise quiet bins, including zero padding, to a jittered noise floor.

    Live audio always has background noise, while padded clips end in digital
    silence. Without this, a model can use the padding to recognise classes
    whose clips tend to be short. `level` broadcasts against (batch, mel, time).
    """
    floor = level + config.NOISE_FLOOR_JITTER * torch.randn_like(log_mel)
    return torch.maximum(log_mel, floor.clamp(0.0, 1.0))


def _mask(x: torch.Tensor, dim: int, max_width: int) -> torch.Tensor:
    """Zero one random band per clip along mel (dim 1) or time (dim 2)."""
    n, size = len(x), x.shape[dim]
    width = torch.randint(0, max_width + 1, (n, 1), device=x.device)
    start = (torch.rand(n, 1, device=x.device) * (size - width)).long()
    position = torch.arange(size, device=x.device)
    masked = (position >= start) & (position < start + width)
    return x.masked_fill(masked.unsqueeze(3 - dim), 0.0)


def augment(x: torch.Tensor) -> torch.Tensor:
    """Random circular time shift, noise floor, and mel and time masking."""
    n, n_mels, n_frames = x.shape
    shift = torch.randint(0, n_frames, (n, 1), device=x.device)
    index = (torch.arange(n_frames, device=x.device) + shift) % n_frames
    x = x.gather(2, index.unsqueeze(1).expand(n, n_mels, n_frames))

    low, high = config.AUGMENT_NOISE_FLOOR_RANGE
    level = low + (high - low) * torch.rand(n, 1, 1, device=x.device)
    chosen = torch.rand(n, 1, 1, device=x.device)
    chosen = chosen < config.AUGMENT_NOISE_FLOOR_PROBABILITY
    x = torch.where(chosen, add_noise_floor(x, level), x)

    x = _mask(x, 1, config.AUGMENT_MAX_MEL_MASK)
    return _mask(x, 2, config.AUGMENT_MAX_TIME_MASK)


def _class_weights(labels: torch.Tensor) -> torch.Tensor:
    counts = labels.bincount(minlength=len(config.CLASS_NAMES)).clamp(min=1)
    return len(labels) / (len(config.CLASS_NAMES) * counts.float())


def train_cnn(
    log_mel: torch.Tensor,
    labels: torch.Tensor,
    epochs: int = config.CNN_EPOCHS,
    seed: int = config.SEED,
) -> SoundCNN:
    """Train for a fixed number of epochs on the device that holds the data.

    There is no early stopping, so cross-validation measures exactly the
    procedure that also trains the final model, which has no validation data.
    """
    torch.manual_seed(seed)
    device = log_mel.device
    model = SoundCNN().to(device)
    loss_function = nn.CrossEntropyLoss(
        weight=_class_weights(labels), label_smoothing=config.CNN_LABEL_SMOOTHING
    )
    optimiser = torch.optim.AdamW(
        model.parameters(),
        lr=config.CNN_MAX_LEARNING_RATE,
        weight_decay=config.CNN_WEIGHT_DECAY,
    )
    # The last incomplete batch is dropped: batch norm is unreliable on tiny ones.
    batches_per_epoch = max(1, len(labels) // config.CNN_BATCH_SIZE)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimiser,
        max_lr=config.CNN_MAX_LEARNING_RATE,
        total_steps=epochs * batches_per_epoch,
    )
    use_amp = device.type == "cuda"
    model.train()
    for _ in range(epochs):
        order = torch.randperm(len(labels), device=device)
        for batch in order.split(config.CNN_BATCH_SIZE)[:batches_per_epoch]:
            optimiser.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = model(augment(log_mel[batch]))
            loss = loss_function(logits.float(), labels[batch])
            loss.backward()
            optimiser.step()
            schedule.step()
    return model.eval()


def train_random_forest(summary: np.ndarray, labels: np.ndarray):
    return RandomForestClassifier(
        n_estimators=config.FOREST_TREES,
        class_weight="balanced",
        n_jobs=-1,
        random_state=config.SEED,
    ).fit(summary, labels)


def train_svm(summary: np.ndarray, labels: np.ndarray):
    return make_pipeline(
        StandardScaler(), SVC(C=config.SVM_C, class_weight="balanced")
    ).fit(summary, labels)
