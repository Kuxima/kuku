import math
import torch
import torch.nn as nn


class TransformerECG(nn.Module):
    """Transformer encoder baseline for ECG classification."""

    def __init__(self, n_leads=12, n_classes=5, d_model=128, n_heads=4, n_layers=4, dropout=0.2):
        super().__init__()
        self.proj = nn.Linear(n_leads, d_model)
        self.pos_enc = nn.Parameter(torch.randn(1, 1000, d_model) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout, activation='gelu',
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, n_classes),
        )

    def forward(self, x):
        """(B, 12, L) -> (B, n_classes)"""
        x = x.transpose(1, 2)  # (B, L, 12)
        x = self.proj(x) + self.pos_enc[:, :x.size(1)]
        x = self.encoder(x)
        x = x.mean(dim=1)
        return self.head(x)
