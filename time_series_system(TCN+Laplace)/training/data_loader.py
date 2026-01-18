# training/data_loader.py
from __future__ import annotations

import glob
import os
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader


def _glob_csvs(pattern_or_list) -> List[str]:
    if pattern_or_list is None:
        return []
    if isinstance(pattern_or_list, (list, tuple)):
        files = []
        for p in pattern_or_list:
            files += glob.glob(str(p))
        return sorted(list(set(files)))
    p = str(pattern_or_list)
    if any(ch in p for ch in ["*", "?", "[", "]"]):
        return sorted(glob.glob(p))
    return [p] if os.path.exists(p) else []


def _read_one_csv_all_numeric(
    path: str,
    time_col: Optional[str],
    dropna: bool = True,
) -> np.ndarray:
    df = pd.read_csv(path)

    if time_col and time_col in df.columns:
        df = df.drop(columns=[time_col])

    if dropna:
        df = df.dropna()

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if not numeric_cols:
        raise ValueError(f"CSV 无数值列: {path}")

    X = df[numeric_cols].astype("float32").to_numpy()  # (T,N)
    return X


@dataclass
class Scaler:
    mode: str = "zscore"
    eps: float = 1e-8
    mean: Optional[np.ndarray] = None
    std: Optional[np.ndarray] = None
    x_min: Optional[np.ndarray] = None
    x_max: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray):
        if self.mode == "zscore":
            self.mean = X.mean(axis=0)
            self.std = X.std(axis=0) + self.eps
        elif self.mode == "minmax":
            self.x_min = X.min(axis=0)
            self.x_max = X.max(axis=0)
        else:
            raise ValueError("normalize must be zscore or minmax")

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mode == "zscore":
            return ((X - self.mean) / self.std).astype("float32")
        else:
            return ((X - self.x_min) / (self.x_max - self.x_min + self.eps)).astype("float32")

    def inverse(self, Xn: np.ndarray) -> np.ndarray:
        Xn = np.asarray(Xn, dtype=np.float32)
        if self.mode == "zscore":
            return Xn * self.std + self.mean
        else:
            return Xn * (self.x_max - self.x_min + self.eps) + self.x_min


class TimeSeriesWindowDataset(Dataset):
    """
    多变量多目标：
    x = X[t:t+seq_len, :]
    y = X[t+seq_len:t+seq_len+horizon, :]
    """
    def __init__(self, X: np.ndarray, seq_len: int, horizon: int):
        self.X = torch.from_numpy(X)  # (T,N)
        self.seq_len = int(seq_len)
        self.horizon = int(horizon)
        self.max_start = len(self.X) - self.seq_len - self.horizon + 1
        if self.max_start <= 0:
            raise ValueError("数据长度不足以切窗口")

    def __len__(self):
        return self.max_start

    def __getitem__(self, idx: int):
        x = self.X[idx: idx + self.seq_len]  # (seq_len,N)
        y = self.X[idx + self.seq_len: idx + self.seq_len + self.horizon]  # (horizon,N)
        return x, y


def create_loaders(cfg) -> Tuple[DataLoader, DataLoader, DataLoader, Scaler, int]:
    data_cfg = cfg.get("data", {}) or {}
    task_cfg = cfg.get("task", {}) or {}
    train_cfg = cfg.get("training", {}) or {}

    train_csvs = _glob_csvs(data_cfg.get("train_glob"))
    val_csvs = _glob_csvs(data_cfg.get("val_glob"))
    test_csvs = _glob_csvs(data_cfg.get("test_glob"))

    time_col = data_cfg.get("time_col", None)
    dropna = bool(data_cfg.get("dropna", True))
    normalize = data_cfg.get("normalize", "zscore")

    seq_len = int(task_cfg.get("seq_len", 96))
    horizon = int(task_cfg.get("horizon", 96))

    batch_size = int(train_cfg.get("batch_size", 32))
    num_workers = int(train_cfg.get("num_workers", 0))
    pin_memory = bool(train_cfg.get("pin_memory", True))

    # 读取并拼接
    def concat(csvs):
        Xs = [_read_one_csv_all_numeric(p, time_col=time_col, dropna=dropna) for p in csvs]
        return np.concatenate(Xs, axis=0)

    X_train = concat(train_csvs)

    if val_csvs:
        X_val = concat(val_csvs)
    else:
        n = len(X_train)
        val_size = max(int(0.1 * n), seq_len + horizon + 1)
        val_size = min(val_size, n // 3)
        split = n - val_size
        X_val = X_train[split:]
        X_train = X_train[:split]

    X_test = concat(test_csvs) if test_csvs else X_val.copy()

    # scaler（只对 X）
    scaler = Scaler(mode=normalize)
    scaler.fit(X_train)
    X_train = scaler.transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    n_vars = X_train.shape[1]

    ds_train = TimeSeriesWindowDataset(X_train, seq_len=seq_len, horizon=horizon)
    ds_val = TimeSeriesWindowDataset(X_val, seq_len=seq_len, horizon=horizon)
    ds_test = TimeSeriesWindowDataset(X_test, seq_len=seq_len, horizon=horizon)

    train_loader = DataLoader(ds_train, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=pin_memory, drop_last=True)
    val_loader = DataLoader(ds_val, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=pin_memory, drop_last=False)
    test_loader = DataLoader(ds_test, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=pin_memory, drop_last=False)

    return train_loader, val_loader, test_loader, scaler, n_vars
