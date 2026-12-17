"""The CNN that classifies log-mel spectrograms, and loading of the saved model."""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from noise_ai import config


def _block(channels_in: int, channels_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(channels_in, channels_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(channels_out),
        nn.ReLU(inplace=True),
        nn.Conv2d(channels_out, channels_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(channels_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SoundCNN(nn.Module):
    """Input (batch, 64, 173) scaled log-mel, output (batch, 10) class logits."""

    def __init__(self) -> None:
        super().__init__()
        channels = (1, *config.CNN_CHANNELS)
        self.input_norm = nn.BatchNorm1d(config.N_MELS)
        self.blocks = nn.Sequential(
            *(_block(a, b) for a, b in zip(channels, channels[1:]))
        )
        self.head = nn.Sequential(
            nn.Dropout(config.CNN_DROPOUT),
            nn.Linear(2 * channels[-1], len(config.CLASS_NAMES)),
        )

    def forward(self, log_mel: torch.Tensor) -> torch.Tensor:
        x = self.blocks(self.input_norm(log_mel).unsqueeze(1))
        x = torch.cat([x.mean(dim=(2, 3)), x.amax(dim=(2, 3))], dim=1)
        return self.head(x)


@torch.inference_mode()
def predict_proba(
    model: SoundCNN, log_mel: np.ndarray | torch.Tensor, batch_size: int = 256
) -> np.ndarray:
    """Class probabilities (clips, 10) for log-mel spectrograms (clips, 64, 173)."""
    device = next(model.parameters()).device
    model.eval()
    batches = torch.as_tensor(log_mel).split(batch_size)
    return torch.cat(
        [model(batch.to(device)).softmax(dim=1).cpu() for batch in batches]
    ).numpy()


def save_model(model: SoundCNN, path: str | Path = config.CNN_FILE) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            "class_names": list(config.CLASS_NAMES),
            "feature_parameters": config.feature_parameters(),
        },
        path,
    )


def load_model(path: str | Path = config.CNN_FILE, device: str = "cpu") -> SoundCNN:
    """Load a saved model, refusing one trained on different features."""
    saved = torch.load(path, map_location=device, weights_only=True)
    if saved["feature_parameters"] != config.feature_parameters():
        raise ValueError(
            f"{path} was trained with different feature parameters. "
            "Run: python -m noise_ai.train"
        )
    model = SoundCNN().to(device)
    model.load_state_dict(saved["state_dict"])
    return model.eval()
