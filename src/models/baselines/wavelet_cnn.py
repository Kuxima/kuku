import torch
import torch.nn as nn


class WaveletCNN(nn.Module):
    """Ablation: Wavelet decomposition + CNN fusion (no Mamba)."""

    def __init__(self, n_leads=12, n_classes=5, hidden_dim=96, dropout=0.2):
        super().__init__()
        # Per-band CNN encoders
        self.band_convs = nn.ModuleDict({
            'band1': nn.Sequential(
                nn.Conv1d(n_leads, hidden_dim // 2, 7, padding=3),
                nn.BatchNorm1d(hidden_dim // 2),
                nn.GELU(),
                nn.AdaptiveAvgPool1d(1),
            ),
            'band2': nn.Sequential(
                nn.Conv1d(n_leads, hidden_dim // 2, 7, padding=3),
                nn.BatchNorm1d(hidden_dim // 2),
                nn.GELU(),
                nn.AdaptiveAvgPool1d(1),
            ),
            'band3': nn.Sequential(
                nn.Conv1d(n_leads, hidden_dim // 2, 7, padding=3),
                nn.BatchNorm1d(hidden_dim // 2),
                nn.GELU(),
                nn.AdaptiveAvgPool1d(1),
            ),
        })
        self.band_projs = nn.ModuleDict({
            'band1': nn.Linear(hidden_dim // 2, hidden_dim),
            'band2': nn.Linear(hidden_dim // 2, hidden_dim),
            'band3': nn.Linear(hidden_dim // 2, hidden_dim),
        })
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head = nn.Linear(hidden_dim, n_classes)

    def forward(self, x, wavelet_bands=None):
        """(B, 12, L) -> (B, n_classes). Uses wavelet_bands if provided, else x."""
        band_features = []
        for name in ['band1', 'band2', 'band3']:
            inp = wavelet_bands[name] if wavelet_bands else x
            feat = self.band_convs[name](inp).squeeze(-1)  # (B, D)
            feat = self.band_projs[name](feat)
            band_features.append(feat)

        fused = self.fusion(torch.cat(band_features, dim=-1))
        return self.head(fused)
