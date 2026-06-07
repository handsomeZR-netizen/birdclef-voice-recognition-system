from __future__ import annotations

import torch
import torch.nn as nn

from .config import Step4Config


class BirdCLEFCRNN(nn.Module):
    def __init__(
        self,
        num_labels: int,
        dropout: float,
        lstm_hidden: int = 64,
        time_steps: int = 32,
    ) -> None:
        super().__init__()
        self.cnn = nn.Sequential(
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
            nn.AdaptiveAvgPool2d((1, time_steps)),
        )
        self.lstm = nn.LSTM(
            input_size=128,
            hidden_size=lstm_hidden,
            batch_first=True,
            bidirectional=True,
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(lstm_hidden * 2, num_labels),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        feat = self.cnn(inputs)
        feat = feat.squeeze(2).transpose(1, 2)
        seq, _ = self.lstm(feat)
        pooled = seq.mean(dim=1)
        return self.classifier(pooled)


def build_crnn_model(num_labels: int, config: Step4Config) -> BirdCLEFCRNN:
    return BirdCLEFCRNN(num_labels=num_labels, dropout=config.dropout)
