import torch
import torch.nn as nn


class BiLSTMECG(nn.Module):
    """Bidirectional LSTM baseline for ECG classification."""

    def __init__(self, n_leads=12, n_classes=5, hidden_dim=128, n_layers=3, dropout=0.2):
        super().__init__()
        self.proj = nn.Linear(n_leads, hidden_dim)
        self.lstm = nn.LSTM(
            hidden_dim, hidden_dim,
            num_layers=n_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if n_layers > 1 else 0,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_classes),
        )

    def forward(self, x):
        """(B, 12, L) -> (B, n_classes)"""
        x = x.transpose(1, 2)  # (B, L, 12)
        x = self.proj(x)
        x, _ = self.lstm(x)
        x = x.mean(dim=1)  # global average pooling over time
        return self.head(x)
