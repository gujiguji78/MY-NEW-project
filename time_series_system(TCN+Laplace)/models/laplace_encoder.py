# models/laplace_encoder.py
from __future__ import annotations

import torch
import torch.nn as nn


class LaplaceEncoder(nn.Module):
    """
    轻量“谱/拉普拉斯”替代编码器（工程版）：
    - 输入:  x (B, T, C)
    - 截取最近 window 步拼接 -> MLP -> hidden_dim
    - 输出:  z (B, T, hidden_dim)  (按时间复制，作为 ctx 特征)

    兼容性：
    - 支持 dropout 参数（你现在 ensemble_model 需要）
    - 支持老版本只传 input_dim, hidden_dim, window 的用法
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 32,
        window: int = 16,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.window = int(window)

        self.encoder = nn.Sequential(
            nn.Linear(self.input_dim * self.window, 128),
            nn.ReLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(128, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C)
        if x.dim() != 3:
            raise ValueError(f"LaplaceEncoder expects (B,T,C), got {tuple(x.shape)}")

        b, t, c = x.shape
        if c != self.input_dim:
            # 给出更易懂的报错（如果后续你改 TCN 通道就能第一时间定位）
            raise ValueError(
                f"LaplaceEncoder input_dim mismatch: init input_dim={self.input_dim}, "
                f"but got C={c}. You may need to rebuild LaplaceEncoder or call _ensure_laplace()."
            )

        w = min(self.window, t)
        recent = x[:, -w:, :].reshape(b, w * c)

        # 如果 t < window，左侧补零
        if w < self.window:
            pad = torch.zeros(b, (self.window - w) * c, device=x.device, dtype=x.dtype)
            recent = torch.cat([pad, recent], dim=1)

        z = self.encoder(recent)                 # (B, hidden_dim)
        z = z.unsqueeze(1).expand(-1, t, -1)     # (B, T, hidden_dim)
        return z
