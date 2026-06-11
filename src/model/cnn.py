# src/model/cnn.py
# Step 3 — CNN Backbone
# 3 conv blocks: each is Conv -> BN -> ReLU -> MaxPool
# Input:  [B, 1, 32, W]
# Output: [B, 256, 1, W//4]  (height collapses to 1 after 3 height-pooling steps... wait:
#          we pool height only twice so it stays manageable; final H=4, then pipeline squeezes it)
#
# Exact spatial flow:
#   Block 1: H=32 -> pool(2,2) -> H=16   W -> W//2
#   Block 2: H=16 -> pool(2,2) -> H=8    W//2 -> W//4
#   Block 3: H=8  -> pool(1,2) -> H=8    W//4 -> W//8  ... actually keep H for features
#
# We follow the guide: condense to 1 x (W/4) feature grid.
# Strategy: pool height aggressively (stride 2) in first two blocks,
# then use a final adaptive pool to force H=1.

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Conv2d -> BatchNorm -> ReLU -> MaxPool"""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        pool_kernel: tuple[int, int],
        pool_stride: tuple[int, int],
    ):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=pool_kernel, stride=pool_stride),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CNNBackbone(nn.Module):
    """
    Input:  [B, 1, 32, W]
    Output: [B, 256, 1, W//4]

    Three ConvBlocks:
      Block 1: 1  -> 64  channels, pool (2,2) => H: 32->16, W: W->W//2
      Block 2: 64 -> 128 channels, pool (2,2) => H: 16->8,  W: W//2->W//4
      Block 3: 128-> 256 channels, pool (2,1) => H: 8->4,   W unchanged
    Then AdaptiveAvgPool to force H=1.
    """

    def __init__(self):
        super().__init__()
        self.block1 = ConvBlock(1,   64,  pool_kernel=(2, 2), pool_stride=(2, 2))
        self.block2 = ConvBlock(64,  128, pool_kernel=(2, 2), pool_stride=(2, 2))
        self.block3 = ConvBlock(128, 256, pool_kernel=(2, 1), pool_stride=(2, 1))

        # Squeeze H to exactly 1 regardless of input width
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, None))  # H=1, W=dynamic

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, 1, 32, W]
        Returns:
            [B, 256, 1, W//4]
        """
        x = self.block1(x)          # [B, 64,  16, W//2]
        x = self.block2(x)          # [B, 128,  8, W//4]
        x = self.block3(x)          # [B, 256,  4, W//4]
        x = self.adaptive_pool(x)   # [B, 256,  1, W//4]
        return x


if __name__ == "__main__":
    model = CNNBackbone()
    dummy = torch.randn(4, 1, 32, 128)   # batch=4, grayscale, H=32, W=128
    out = model(dummy)
    print(f"Input  shape: {dummy.shape}")   # [4, 1, 32, 128]
    print(f"Output shape: {out.shape}")    # [4, 256, 1, 32]
    print(f"Params: {sum(p.numel() for p in model.parameters()):,}")
