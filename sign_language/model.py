from __future__ import annotations

import torch
from torch import nn
from torchvision.models import mobilenet_v3_small


class ResidualBlock(nn.Module):
    def __init__(self, input_channels: int, output_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(input_channels, output_channels, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(output_channels, output_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(output_channels),
        )
        self.skip = (
            nn.Identity()
            if input_channels == output_channels and stride == 1
            else nn.Sequential(
                nn.Conv2d(input_channels, output_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(output_channels),
            )
        )
        self.activation = nn.ReLU(inplace=True)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.activation(self.main(inputs) + self.skip(inputs))


class ResidualSignLanguageModel(nn.Module):
    def __init__(self, number_of_classes: int, dropout: float = 0.35) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            ResidualBlock(32, 64, stride=2),
            ResidualBlock(64, 64),
            ResidualBlock(64, 128, stride=2),
            ResidualBlock(128, 128),
            ResidualBlock(128, 256, stride=2),
            ResidualBlock(256, 256),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, number_of_classes),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(inputs))


class MobileSignLanguageModel(nn.Module):
    def __init__(self, number_of_classes: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.network = mobilenet_v3_small(weights=None, dropout=dropout)
        input_features = self.network.classifier[-1].in_features
        self.network.classifier[-1] = nn.Linear(input_features, number_of_classes)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.network(inputs)


def build_model(architecture: str, number_of_classes: int, dropout: float = 0.35) -> nn.Module:
    normalized = architecture.casefold().replace("-", "_")
    if normalized in {"residual", "residual_cnn", "custom", "cnn"}:
        return ResidualSignLanguageModel(number_of_classes, dropout)
    if normalized in {"mobile", "mobilenet", "mobilenet_v3_small"}:
        return MobileSignLanguageModel(number_of_classes, min(dropout, 0.5))
    raise ValueError(f"Unsupported architecture: {architecture}")
