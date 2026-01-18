# models/prenet_fusion.py
import torch
import torch.nn as nn


class PreNetFusion(nn.Module):
    def __init__(self, input_dim, lap_dim, dropout=0.1):
        """
        参数说明:
        input_dim: 原始变量维度 (n_vars)，同时也是 TCN 输出维度
        lap_dim: Laplace 编码器的输出维度
        """
        super().__init__()

        # 我们要融合三部分信息：
        # 1. x (原始数据): input_dim
        # 2. tcn_out (时域特征): input_dim
        # 3. lap_out (频域特征): lap_dim
        self.concat_dim = input_dim + input_dim + lap_dim

        # 融合投影层：将拼接后的特征映射回 input_dim
        # 这样做的好处是：输出维度保持为 n_vars，方便直接喂给 fast_head 或者 LLM
        self.projection = nn.Sequential(
            nn.Linear(self.concat_dim, input_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # 层归一化，用于稳定训练
        self.norm = nn.LayerNorm(input_dim)

    def forward(self, x, tcn_out, lap_out):
        """
        x: (Batch, Time, n_vars)
        tcn_out: (Batch, Time, n_vars)
        lap_out: (Batch, Time, lap_dim)
        """
        # 1. 拼接所有特征
        # 在特征维度 (dim=-1) 上拼接
        combined = torch.cat([x, tcn_out, lap_out], dim=-1)

        # 2. 投影融合
        out = self.projection(combined)

        # 3. 残差连接 + 归一化 (ResNet风格)
        # 将融合后的特征与原始输入 x 相加，保留原始信息梯度
        out = self.norm(out + x)

        return out