# training/evaluate_test.py
from __future__ import annotations

import yaml
import torch
import numpy as np

from models.ensemble_model import BackendToolkit
from training.data_loader import create_loaders


def load_config(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def mse(a, b):
    return float(np.mean((a - b) ** 2))


def mae(a, b):
    return float(np.mean(np.abs(a - b)))


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def evaluate_test(config_path="config.yaml"):
    cfg = load_config(config_path)

    device = torch.device("cuda" if torch.cuda.is_available() and cfg.get("device", {}).get("prefer_cuda", True) else "cpu")
    print("=" * 60)
    print("开始 TEST 评估（Normalized space）")
    print("=" * 60)
    print(f"使用设备: {device}")
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    # loaders
    _, _, test_loader, _, n_vars = create_loaders(cfg)
    cfg.setdefault("model", {})
    cfg["model"]["input_dim"] = int(n_vars)

    model = BackendToolkit(cfg, device=str(device)).to(device)

    # 加载 Stage1 ckpt
    ckpt_path = cfg.get("runtime", {}).get("ckpt_path", "checkpoints/pretrained_model.pth")
    model.load_frozen_weights(ckpt_path, freeze=True)

    # 用 fast 模式评估（更稳、不会 OOM）
    preds_all, trues_all = [], []
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            out = model(x, strategy={"mode": "fast"})
            preds_all.append(out.detach().cpu().numpy())
            trues_all.append(y.numpy())

    pred = np.concatenate(preds_all, axis=0)
    true = np.concatenate(trues_all, axis=0)

    print(f"MSE={mse(true, pred):.6f} | MAE={mae(true, pred):.6f} | RMSE={rmse(true, pred):.6f}")
