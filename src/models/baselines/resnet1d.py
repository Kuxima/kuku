import torch
import torch.nn as nn


class ResBlock1D(nn.Module):
    def __init__(self, channels, kernel_size=7, dropout=0.2):
        super().__init__()
        padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size, padding=padding),
            nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size, padding=padding),
            nn.BatchNorm1d(channels),
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(x + self.block(x))


class ResNet1D(nn.Module):
    """1D ResNet baseline for ECG classification."""

    def __init__(self, n_leads=12, n_classes=5, hidden_dim=128, n_blocks=8, dropout=0.2):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(n_leads, hidden_dim, 15, padding=7),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.res_blocks = nn.Sequential(*[
            ResBlock1D(hidden_dim, kernel_size=7, dropout=dropout)
            for _ in range(n_blocks)
        ])
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_classes),
        )

    def forward(self, x):
        """(B, 12, L) -> (B, n_classes)"""
        x = self.stem(x)
        x = self.res_blocks(x)
        return self.head(x)
