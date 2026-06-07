from __future__ import annotations

import torch.nn as nn

from .config import Step4Config


class BirdCLEFCNN(nn.Module):
    def __init__(self, num_labels: int, dropout: float) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(128, num_labels),
        )

    def forward(self, inputs):
        return self.classifier(self.features(inputs))


def build_cnn_model(num_labels: int, config: Step4Config) -> BirdCLEFCNN:
    return BirdCLEFCNN(num_labels=num_labels, dropout=config.dropout)
