"""WaveResNet: ResNet-1D backbone + wavelet band features.

Uses the exact proven ResNet-1D architecture and adds wavelet band
features after global pooling. Minimal complexity overhead.
"""

import torch
import torch.nn as nn
from src.models.baselines.resnet1d import ResBlock1D


class WaveResNetV2(nn.Module):
    """ResNet-1D backbone with wavelet band feature augmentation."""

    def __init__(self, n_leads=12, n_classes=5, hidden_dim=128, n_blocks=8, dropout=0.2):
        super().__init__()
        self.band_dim = hidden_dim // 4
        # Exact ResNet-1D backbone
        self.stem = nn.Sequential(
            nn.Conv1d(n_leads, hidden_dim, 15, padding=7),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(*[
            ResBlock1D(hidden_dim, kernel_size=7, dropout=dropout)
            for _ in range(n_blocks)
        ])

        # Lightweight wavelet band encoders
        band_dim = self.band_dim
        self.band1 = nn.Sequential(
            nn.Conv1d(n_leads, band_dim, 7, padding=3), nn.BatchNorm1d(band_dim), nn.ReLU(inplace=True),
            nn.Conv1d(band_dim, band_dim, 5, padding=2), nn.BatchNorm1d(band_dim), nn.ReLU(inplace=True),
        )
        self.band2 = nn.Sequential(
            nn.Conv1d(n_leads, band_dim, 7, padding=3), nn.BatchNorm1d(band_dim), nn.ReLU(inplace=True),
            nn.Conv1d(band_dim, band_dim, 5, padding=2), nn.BatchNorm1d(band_dim), nn.ReLU(inplace=True),
        )
        self.band3 = nn.Sequential(
            nn.Conv1d(n_leads, band_dim, 7, padding=3), nn.BatchNorm1d(band_dim), nn.ReLU(inplace=True),
            nn.Conv1d(band_dim, band_dim, 5, padding=2), nn.BatchNorm1d(band_dim), nn.ReLU(inplace=True),
        )

        # Fusion + head
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim + band_dim * 3, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_classes),
        )

    def forward(self, x, wavelet_bands=None):
        """
        Args:
            x: (B, 12, L) raw ECG
            wavelet_bands: dict of {band: (B, 12, L)}
        Returns:
            logits: (B, n_classes)
        """
        # ResNet backbone
        h = self.stem(x)
        h = self.blocks(h)
        raw_feat = h.mean(dim=-1)  # (B, hidden_dim)

        # Wavelet band features
        if wavelet_bands is not None:
            b1 = self.band1(wavelet_bands['band1']).mean(dim=-1)
            b2 = self.band2(wavelet_bands['band2']).mean(dim=-1)
            b3 = self.band3(wavelet_bands['band3']).mean(dim=-1)
            combined = torch.cat([raw_feat, b1, b2, b3], dim=-1)
        else:
            combined = torch.cat([raw_feat, torch.zeros(raw_feat.size(0), self.band_dim * 3, device=raw_feat.device)], dim=-1)

        return self.head(combined)
