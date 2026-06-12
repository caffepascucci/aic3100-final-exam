from __future__ import annotations

from typing import Any

import torch
from torch import nn


class DigitCNN(nn.Module):
    """Configurable CNN for 28x28 grayscale digit images."""

    def __init__(
        self,
        channels: tuple[int, ...] = (32, 64),
        dropout: float = 0.25,
        fc_units: int = 128,
        pool_size: int = 4,
        num_classes: int = 10,
    ) -> None:
        super().__init__()

        blocks: list[nn.Module] = []
        in_channels = 1
        for out_channels in channels:
            blocks.extend(
                [
                    nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(kernel_size=2),
                ]
            )
            if dropout > 0:
                blocks.append(nn.Dropout2d(p=dropout))
            in_channels = out_channels

        self.features = nn.Sequential(*blocks)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((pool_size, pool_size)),
            nn.Flatten(),
            nn.Linear(in_channels * pool_size * pool_size, fc_units),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(fc_units, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def build_model(config: dict[str, Any] | None = None) -> nn.Module:
    config = config or {}
    channels = tuple(int(value) for value in config.get("channels", [32, 64]))
    return DigitCNN(
        channels=channels,
        dropout=float(config.get("dropout", 0.25)),
        fc_units=int(config.get("fc_units", 128)),
        pool_size=int(config.get("pool_size", 4)),
        num_classes=int(config.get("num_classes", 10)),
    )


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
