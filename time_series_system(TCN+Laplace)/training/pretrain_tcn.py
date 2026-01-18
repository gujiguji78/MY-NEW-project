# training/pretrain_tcn.py
from __future__ import annotations

import os
import math
import yaml
import torch
import torch.nn as nn
from torch.optim import AdamW
from tqdm import tqdm

from models.ensemble_model import BackendToolkit
from training.data_loader import create_loaders


def load_config(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def pretrain_stage1(config_path: str = "config.yaml"):
    cfg = load_config(config_path)

    device = torch.device("cuda" if torch.cuda.is_available() and cfg.get("device", {}).get("prefer_cuda", True) else "cpu")
    print("=" * 60)
    print("开始训练 Stage1：PreNet (fast_head) —— 不跑 LLM")
    print("=" * 60)
    print(f"使用设备: {device}")
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    # Stage1 强制不加载 LLM
    cfg.setdefault("llm", {})
    cfg["llm"]["enabled"] = False

    # loaders + n_vars
    train_loader, val_loader, _, _, n_vars = create_loaders(cfg)

    # 写入 input_dim
    cfg.setdefault("model", {})
    cfg["model"]["input_dim"] = int(n_vars)
    print(f"[Auto] 从真实数据推断 input_dim={n_vars}，写入 cfg['model']['input_dim']")

    model = BackendToolkit(cfg, device=str(device)).to(device)
    model.train()

    tr = cfg.get("training", {}) or {}
    lr = float(tr.get("learning_rate", 1e-3))
    wd = float(tr.get("weight_decay", 1e-4))
    epochs = int(tr.get("epochs", 10))
    grad_clip = float(tr.get("grad_clip", 1.0))

    ckpt_path = cfg.get("runtime", {}).get("ckpt_path", "checkpoints/pretrained_model.pth")
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)

    optim = AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=wd)
    mse_loss = nn.MSELoss()

    best_val = math.inf

    for ep in range(1, epochs + 1):
        model.train()
        pbar = tqdm(train_loader, desc=f"Epoch {ep}/{epochs}")
        losses = []

        for x, y in pbar:
            x = x.to(device)  # (B,seq,N)
            y = y.to(device)  # (B,hor,N)

            pred = model.forward_prenet_only(x)
            loss = mse_loss(pred, y)

            optim.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optim.step()

            losses.append(float(loss.item()))
            pbar.set_postfix(train_mse=float(loss.item()))

        # val
        model.eval()
        val_losses = []
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device)
                y = y.to(device)
                pred = model.forward_prenet_only(x)
                val_losses.append(float(mse_loss(pred, y).item()))
        val_mse = sum(val_losses) / max(1, len(val_losses))
        train_mse = sum(losses) / max(1, len(losses))

        print(f"\n[Epoch {ep}] TrainMSE={train_mse:.6f} | ValMSE={val_mse:.6f}")

        if val_mse < best_val:
            best_val = val_mse
            torch.save({"model_state_dict": model.state_dict(), "config": cfg}, ckpt_path)
            print(f"✓ 保存最佳模型: {ckpt_path} (best ValMSE={best_val:.6f})")

    print("Stage1 训练结束。")
