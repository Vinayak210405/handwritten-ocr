# src/model/pipeline.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.model.cnn import CNNBackbone
from src.model.rnn import BidirectionalLSTM


class OCRPipeline(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = CNNBackbone()
        self.rnn = BidirectionalLSTM(input_size=256, hidden_size=256, num_layers=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, 1, 32, W]
        Returns:
            [SeqLen, B, NUM_CLASSES]
        """
        # --- CNN ---
        features = self.cnn(x)              # [B, 256, 1, W//4]

        # --- Reshape: grid -> sequence ---
        B, C, H, W = features.shape
        features = features.squeeze(2)      # [B, 256, W//4]
        features = features.permute(2, 0, 1)  # [SeqLen, B, 256]

        # --- BiLSTM ---
        out = self.rnn(features)            # [SeqLen, B, NUM_CLASSES]

        # --- log_softmax for CTCLoss ---
        out = F.log_softmax(out, dim=2)

        return out

    def seq_lengths(self, img_widths: torch.Tensor) -> torch.Tensor:
        """Returns sequence length for each image given its pixel width."""
        return img_widths // 4