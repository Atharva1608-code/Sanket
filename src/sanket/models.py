"""PyTorch sequence models for Sanket word recognition.

Kept free of MediaPipe and OpenCV imports so this module runs on training clusters.
"""

import torch
from torch import nn

from sanket.config import FEATURE_DIM


class WordGRU(nn.Module):
    """Bidirectional GRU classifier over normalized landmark sequences.

    Architecture:
        LayerNorm(input_dim) -> Linear(input_dim, hidden_dim) + ReLU
        -> Bidirectional GRU(hidden_dim) -> mean over time
        -> Dropout(dropout) -> Linear(2 * hidden_dim, n_classes)
    """

    def __init__(
        self,
        input_dim: int = FEATURE_DIM,
        hidden_dim: int = 96,
        n_classes: int = 13,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.input_norm = nn.LayerNorm(input_dim)
        self.proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
        )
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            batch_first=True,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim * 2, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute class logits for a batch of shape `(B, T, F)`."""
        h = self.proj(self.input_norm(x))
        out, _ = self.gru(h)
        pooled = out.mean(dim=1)
        return self.head(self.dropout(pooled))
