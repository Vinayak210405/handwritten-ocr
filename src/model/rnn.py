# src/model/rnn.py
import torch
import torch.nn as nn
from src.utils.charset import NUM_CLASSES


class BidirectionalLSTM(nn.Module):
    def __init__(self, input_size: int = 256, hidden_size: int = 256, num_layers: int = 2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=False,
            bidirectional=True,
            dropout=0.2,
        )
        self.linear = nn.Linear(hidden_size * 2, NUM_CLASSES)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [SeqLen, B, 256]
        Returns:
            [SeqLen, B, NUM_CLASSES]
        """
        out, _ = self.lstm(x)       # [SeqLen, B, 512]
        out = self.linear(out)      # [SeqLen, B, NUM_CLASSES]
        return out