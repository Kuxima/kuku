"""WaveResFreq: Band-Adaptive Multi-Scale ResNet for ECG Classification.

3 frequency-specific ResNet branches (adaptive kernel/dilation) +
progressive cross-frequency attention injection into time-domain backbone.
"""

import torch
import torch.nn as nn


class DilatedResBlock1D(nn.Module):
    def __init__(self, channels, kernel_size=3, dilation=1, dropout=0.2):
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2
        self.block = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size, padding=padding,
                      dilation=dilation, bias=False),
            nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size, padding=padding,
                      dilation=dilation, bias=False),
            nn.BatchNorm1d(channels),
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(x + self.block(x))


class ResBlock1D(nn.Module):
    def __init__(self, channels, kernel_size=7, dropout=0.2):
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
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(x + self.block(x))


class CrossFreqInjection(nn.Module):
    """Use concatenated band features to generate attention for backbone features."""

    def __init__(self, band_channels, backbone_channels):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv1d(band_channels, backbone_channels, 1, bias=False),
            nn.BatchNorm1d(backbone_channels),
        )
        self.gate = nn.Sequential(
            nn.Conv1d(backbone_channels, backbone_channels, 1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, backbone_feat, band_feat):
        proj = self.proj(band_feat)
        attn = self.gate(proj)
        return backbone_feat * (1 + attn)


# Band configs: (kernel_size, dilation) matched to frequency characteristics
BAND_CONFIGS = [
    (3, 1),   # Band1 — QRS (12-50Hz): small kernel, no dilation
    (5, 2),   # Band2 — P/ST (5-12Hz): medium kernel, mild dilation
    (7, 4),   # Band3 — T/rhythm (0-5Hz): large kernel, strong dilation
]


class WaveResFreq(nn.Module):
    def __init__(self, n_leads=12, n_classes=5, hidden_dim=128, n_blocks=6,
                 band_dim=48, band_blocks=4, dropout=0.2,
                 use_bands=True, use_injection=True, progressive=True,
                 adaptive_kernels=True):
        super().__init__()
        self.band_dim = band_dim
        self.use_bands = use_bands
        self.use_injection = use_injection and use_bands
        self.progressive = progressive and self.use_injection

        # Time-domain backbone
        self.stem = nn.Sequential(
            nn.Conv1d(n_leads, hidden_dim, 15, padding=7, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.backbone_blocks = nn.ModuleList([
            ResBlock1D(hidden_dim, kernel_size=7, dropout=dropout)
            for _ in range(n_blocks)
        ])

        # Band-specific branches
        configs = BAND_CONFIGS if adaptive_kernels else [(3, 1)] * 3
        self.band_stems = nn.ModuleList()
        self.band_blocks = nn.ModuleList()
        if use_bands:
            for k, d in configs:
                p = (k - 1) * d // 2
                self.band_stems.append(nn.Sequential(
                    nn.Conv1d(n_leads, band_dim, k, padding=p, dilation=d, bias=False),
                    nn.BatchNorm1d(band_dim),
                    nn.ReLU(inplace=True),
                ))
                self.band_blocks.append(nn.Sequential(*[
                    DilatedResBlock1D(band_dim, kernel_size=k, dilation=d, dropout=dropout)
                    for _ in range(band_blocks)
                ]))

        # Cross-frequency attention injection
        self.n_injections = n_blocks // 2 if self.progressive else (1 if self.use_injection else 0)
        if self.use_injection:
            self.injections = nn.ModuleList([
                CrossFreqInjection(band_dim * 3, hidden_dim)
                for _ in range(self.n_injections)
            ])

        # Head
        head_in = hidden_dim + (band_dim * 3 if use_bands else 0)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(head_in, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_classes),
        )

    def forward(self, x, wavelet_bands=None):
        h = self.stem(x)

        # Process band branches
        band_feats = []
        if self.use_bands and wavelet_bands is not None:
            for i, name in enumerate(['band1', 'band2', 'band3']):
                bf = self.band_stems[i](wavelet_bands[name])
                bf = self.band_blocks[i](bf)
                band_feats.append(bf)

        # Backbone with injection
        if self.use_injection and band_feats:
            band_cat = torch.cat(band_feats, dim=1)
            if self.progressive:
                injection_idx = 0
                for i, block in enumerate(self.backbone_blocks):
                    h = block(h)
                    if (i + 1) % 2 == 0 and injection_idx < self.n_injections:
                        h = self.injections[injection_idx](h, band_cat)
                        injection_idx += 1
            else:
                for block in self.backbone_blocks:
                    h = block(h)
                h = self.injections[0](h, band_cat)
        else:
            for block in self.backbone_blocks:
                h = block(h)

        # Final fusion
        raw_feat = h.mean(dim=-1)
        if band_feats:
            band_pooled = [bf.mean(dim=-1) for bf in band_feats]
            combined = torch.cat([raw_feat] + band_pooled, dim=-1)
        elif self.use_bands:
            combined = torch.cat([
                raw_feat,
                torch.zeros(raw_feat.size(0), self.band_dim * 3, device=raw_feat.device),
            ], dim=-1)
        else:
            combined = raw_feat

        return self.head(combined)
