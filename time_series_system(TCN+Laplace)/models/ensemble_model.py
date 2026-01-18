# models/ensemble_model.py
from __future__ import annotations
import os
import torch
import torch.nn as nn
from .tcn_model import TCNModel
from .laplace_encoder import LaplaceEncoder
from .prenet_fusion import PreNetFusion
from .timellm_forecaster import TimeLLMForecaster


class BackendToolkit(nn.Module):
    def __init__(self, cfg: dict, device: str = "cuda"):
        super().__init__()
        self.cfg = cfg
        # 统一处理设备标识符
        self.device_str = device
        # 将 "cuda" 字符串转换为整数索引 0，以适配某些底层 int() 转换要求
        self.gpu_id = 0 if "cuda" in device else None

        # 1. 提取基础维度参数
        self.n_vars = cfg["model"]["input_dim"]
        self.pred_len = cfg["task"]["horizon"]
        self.seq_len = cfg["model"].get("seq_len", 96)

        # 2. 初始化子计算模块
        self.tcn = TCNModel(self.n_vars, self.n_vars, kernel_size=3, dropout=0.1)
        self.laplace = LaplaceEncoder(self.n_vars, hidden_dim=32)
        self.fusion = PreNetFusion(self.n_vars, self.laplace.hidden_dim)

        # 3. 初始化快速预测头
        self.fast_head = nn.Linear(self.n_vars, self.n_vars * self.pred_len)

        # 4. 初始化大语言模型预测头 (TimeLLM)
        self.llm_forecaster = None
        if cfg.get("llm", {}).get("enabled", False):
            # --- 【核心修复位置】 ---
            # 从字典中提取真正的字符串路径
            real_model_path = cfg['llm']['model_path']

            print(f"[Backend] Initializing LLM from path: {real_model_path}")

            # 这里的参数必须是字符串路径和整数ID
            self.llm_forecaster = TimeLLMForecaster(
                real_model_path,  # 传入路径字符串，不再传整个 cfg 字典
                self.gpu_id,  # 传入整数 ID，解决 int() 转换报错
                seq_len=self.seq_len,
                pred_len=self.pred_len
            )

    def forward(self, x: torch.Tensor, strategy: dict | None = None):
        """
        物理层执行：动态计算路由
        """
        strategy = strategy or {}
        params = strategy.get("params", {})

        # 指令解析
        tcn_depth = int(params.get("tcn_depth", 1))
        use_laplace = params.get("use_laplace", True)
        use_llm = params.get("use_llm", False)

        # 学习率映射到残差权重
        lr = float(params.get("learning_rate", 0.0005))
        alpha = lr * 200

        # Stage 1: TCN 递归加深
        feat = self.tcn(x)
        if tcn_depth > 1:
            for _ in range(tcn_depth - 1):
                feat = feat + alpha * self.tcn(feat)
        tcn_out = feat

        # Stage 2: Laplace 开关
        if use_laplace:
            lap_out = self.laplace(tcn_out)
        else:
            lap_out = torch.zeros(tcn_out.shape[0], tcn_out.shape[1], 32).to(x.device)

        # 融合
        x_prenet = self.fusion(x, tcn_out, lap_out)

        # Stage 3: 推理路径路由
        if use_llm and self.llm_forecaster is not None:
            return self.llm_forecaster(x_prenet, strategy=strategy)
        else:
            last = x_prenet[:, -1, :]
            y = self.fast_head(last).view(x.size(0), self.pred_len, self.n_vars)
            return y

    def forward_prenet_only(self, x):
        """兼容训练脚本接口"""
        return self.forward(x, strategy={"params": {"tcn_depth": 1, "use_laplace": True}})

    def load_frozen_weights(self, path: str, freeze: bool = True):
        """加载预训练权重"""
        if not os.path.exists(path): return
        try:
            ckpt = torch.load(path, map_location=self.device_str)
            self.load_state_dict(ckpt, strict=False)
        except Exception as e:
            print(f"Weight load error: {e}")
        if freeze:
            for p in self.parameters(): p.requires_grad = False