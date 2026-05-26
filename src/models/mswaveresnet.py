"""MSWaveResNet: Multi-Scale Wavelet-Enhanced ResNet for ECG Classification.

Key innovations:
1. Inception-style multi-scale stem (parallel convolutions at kernel 3/7/15/31)
2. SE-Attention after every 2 ResBlocks for adaptive channel weighting
3. Wavelet-guided attention gate using band energy as attention signal
4. Lightweight band encoders for explicit frequency-domain features
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class InceptionStem(nn.Module):
    """Multi-scale parallel convolutions to capture features at different frequencies."""

    def __init__(self, in_channels, out_channels, kernel_sizes=(3, 7, 15, 31)):
        super().__init__()
        assert out_channels % len(kernel_sizes) == 0
        branch_ch = out_channels // len(kernel_sizes)

        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(in_channels, branch_ch, k, padding=k // 2, bias=False),
                nn.BatchNorm1d(branch_ch),
                nn.ReLU(inplace=True),
            )
            for k in kernel_sizes
        ])

    def forward(self, x):
        return torch.cat([b(x) for b in self.branches], dim=1)


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention."""

    def __init__(self, channels, reduction=4):
        super().__init__()
        mid = max(channels // reduction, 8)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(channels, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        w = self.fc(x).unsqueeze(-1)  # (B, C, 1)
        return x * w


class ResBlock1D(nn.Module):
    """Residual block with optional SE-Attention."""

    def __init__(self, channels, kernel_size=7, dropout=0.2, use_se=True):
        super().__init__()
        padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size, padding=padding, bias=False),
            nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size, padding=padding, bias=False),
            nn.BatchNorm1d(channels),
        )
        self.se = SEBlock(channels) if use_se else nn.Identity()
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.se(x + self.block(x)))


class BandEncoder(nn.Module):
    """Lightweight CNN encoder for a single wavelet frequency band."""

    def __init__(self, n_leads, hidden_dim, n_blocks=2, dropout=0.2):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(n_leads, hidden_dim, 7, padding=3, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            *[ResBlock1D(hidden_dim, kernel_size=5, dropout=dropout, use_se=True)
              for _ in range(n_blocks)],
        )

    def forward(self, x):
        """(B, 12, L) -> (B, hidden_dim)"""
        x = self.encoder(x)  # (B, D, L)
        return x.mean(dim=-1)  # global average pool


class WaveletGateAttention(nn.Module):
    """Wavelet-guided attention: use band energy to generate channel gates.

    Computes per-band energy, then learns a mapping from energy pattern
    to channel-wise attention weights. This lets the model dynamically
    emphasize different frequency channels based on the signal's
    frequency composition.
    """

    def __init__(self, n_bands, channels, reduction=8):
        super().__init__()
        mid = max(channels // reduction, 16)
        self.energy_proj = nn.Sequential(
            nn.Linear(n_bands, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, features, wavelet_bands):
        """
        Args:
            features: (B, C, L) backbone features
            wavelet_bands: dict of {band_name: (B, 12, L)} tensors
        Returns:
            (B, C, L) attention-weighted features
        """
        band_energy = torch.stack([
            bands.abs().mean(dim=(1, 2))  # (B,)
            for bands in [wavelet_bands['band1'], wavelet_bands['band2'], wavelet_bands['band3']]
        ], dim=-1)  # (B, 3)

        gate = self.energy_proj(band_energy)  # (B, C)
        return features * gate.unsqueeze(-1)


class MSWaveResNet(nn.Module):
    """Multi-Scale Wavelet-Enhanced ResNet for ECG multi-label classification."""

    def __init__(
        self,
        n_leads=12,
        n_classes=5,
        hidden_dim=128,
        n_blocks=6,
        band_dim=32,
        band_blocks=2,
        dropout=0.2,
        use_se=True,
        use_wavelet_gate=True,
        use_band_encoder=True,
    ):
        super().__init__()
        self.use_wavelet_gate = use_wavelet_gate
        self.use_band_encoder = use_band_encoder

        # 1. Multi-scale inception stem
        self.stem = InceptionStem(n_leads, hidden_dim)

        # 2. ResNet backbone with SE-Attention
        self.blocks = nn.Sequential(*[
            ResBlock1D(hidden_dim, kernel_size=7, dropout=dropout, use_se=use_se)
            for _ in range(n_blocks)
        ])

        # 3. Wavelet-guided attention gate
        if use_wavelet_gate:
            self.wavelet_gate = WaveletGateAttention(
                n_bands=3, channels=hidden_dim,
            )

        # 4. Lightweight band encoders
        if use_band_encoder:
            self.band_encoders = nn.ModuleList([
                BandEncoder(n_leads, band_dim, n_blocks=band_blocks, dropout=dropout)
                for _ in range(3)
            ])
            self.band_proj = nn.Linear(band_dim * 3, hidden_dim)
            self.band_norm = nn.LayerNorm(hidden_dim)

        # 5. Classification head
        head_input = hidden_dim * 2 if use_band_encoder else hidden_dim
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(head_input, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_classes),
        )

    def forward(self, x, wavelet_bands=None):
        """
        Args:
            x: (B, 12, L) raw ECG signal
            wavelet_bands: dict of {band: (B, 12, L)} precomputed wavelet bands
        Returns:
            logits: (B, n_classes)
        """
        # Backbone
        h = self.stem(x)        # (B, D, L)
        h = self.blocks(h)      # (B, D, L)

        # Wavelet-guided channel attention
        if self.use_wavelet_gate and wavelet_bands is not None:
            h = self.wavelet_gate(h, wavelet_bands)

        raw_feat = h.mean(dim=-1)  # (B, D)

        # Band features
        if self.use_band_encoder and wavelet_bands is not None:
            band_feats = []
            for i, name in enumerate(['band1', 'band2', 'band3']):
                feat = self.band_encoders[i](wavelet_bands[name])  # (B, band_dim)
                band_feats.append(feat)
            band_cat = torch.cat(band_feats, dim=-1)  # (B, band_dim*3)
            band_feat = self.band_proj(band_cat)       # (B, D)
            band_feat = self.band_norm(band_feat)
            combined = torch.cat([raw_feat, band_feat], dim=-1)  # (B, 2*D)
        elif self.use_band_encoder:
            combined = torch.cat([raw_feat, torch.zeros_like(raw_feat)], dim=-1)
        else:
            combined = raw_feat

        return self.head(combined)
