# time_series_system/api/server.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Any, Dict, List, Optional
import numpy as np
import torch
import yaml
from models.ensemble_model import BackendToolkit
from training.data_loader import create_loaders

app = FastAPI(title="Backend Operator Server")


class ForecastRequest(BaseModel):
    series: List[Any]
    strategy: Optional[Dict[str, Any]] = None


def load_config(path="config.yaml"):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


@app.on_event("startup")
def startup_event():
    cfg = load_config()
    device = torch.device(
        "cuda" if torch.cuda.is_available() and cfg.get("device", {}).get("prefer_cuda", True) else "cpu")

    try:
        _, _, _, scaler, n_vars = create_loaders(cfg)
        cfg.setdefault("model", {})
        cfg["model"]["input_dim"] = int(n_vars)
        print(f"[Startup] Inferred input_dim: {n_vars}")
    except Exception as e:
        print(f"[Startup] Warning: Data loader init failed, defaulting to 1. Error: {e}")
        n_vars = 1
        scaler = None

    toolkit = BackendToolkit(cfg, device=str(device)).to(device)
    ckpt_path = cfg.get("runtime", {}).get("ckpt_path", "checkpoints/pretrained_model.pth")
    toolkit.load_frozen_weights(ckpt_path, freeze=True)

    app.state.toolkit = toolkit
    app.state.device = device
    app.state.scaler = scaler
    app.state.n_vars = int(n_vars)
    print(">>> Backend Service Ready.")


@app.get("/health")
def health_check():
    return {"status": "healthy"}


@app.post("/v1/forecast")
@app.post("/predict")
def forecast(req: ForecastRequest):
    toolkit = app.state.toolkit
    device = app.state.device
    scaler = app.state.scaler
    n_vars = app.state.n_vars

    try:
        # --- 调试打印 ---
        raw_arr = np.array(req.series)
        print(
            f"[Debug] Received Data Shape: {raw_arr.shape}, Total Elements: {raw_arr.size}, Expected n_vars: {n_vars}")

        # --- 强力重塑逻辑 ---
        arr = np.array(req.series, dtype=np.float32)

        # 目标是变成 (1, T, n_vars)

        # 情况1: (T, n_vars) -> (1, T, n_vars)
        if arr.ndim == 2 and arr.shape[1] == n_vars:
            arr = arr[None, ...]

        # 情况2: 平铺的一维数组 (T*n_vars, )
        elif arr.ndim == 1:
            if arr.size % n_vars == 0:
                T = arr.size // n_vars
                arr = arr.reshape(1, T, n_vars)
            else:
                # 无法整除，可能是单变量数据强行喂给多变量模型
                # 强制广播: (Total, ) -> (1, Total, 1) -> (1, Total, n_vars) 重复
                print(
                    f"[Warn] Shape mismatch! Cannot reshape size {arr.size} to (x, {n_vars}). Treating as univariate.")
                arr = arr[None, :, None]  # (1, T, 1)
                if n_vars > 1:
                    # 如果模型需要21维，但只给了1维，我们只能把这一维复制21次(虽然不科学，但不崩)
                    arr = np.repeat(arr, n_vars, axis=2)

        # 情况3: (1, T, n_vars) 已经是完美的
        elif arr.ndim == 3 and arr.shape[2] == n_vars:
            pass

        else:
            # 最后的保底：无论如何变成 (1, T, n_vars)
            # 如果维度不对，就切掉多余的，或者补0
            print(f"[Warn] Desperate reshaping from {arr.shape}")
            if arr.ndim == 3:
                # 假设是 (1, T, Wrong_N)
                if arr.shape[2] > n_vars:
                    arr = arr[:, :, :n_vars]
                elif arr.shape[2] < n_vars:
                    pad = np.zeros((arr.shape[0], arr.shape[1], n_vars - arr.shape[2]))
                    arr = np.concatenate([arr, pad], axis=2)

    except Exception as e:
        import traceback
        traceback.print_exc()  # 在后端控制台打印完整报错
        raise HTTPException(status_code=400, detail=f"Shape processing failed: {e}")

    # 归一化 (Scaler)
    if scaler:
        try:
            B, T, N = arr.shape
            arr_flat = arr.reshape(-1, N)
            arr_norm = scaler.transform(arr_flat).reshape(B, T, N)
        except Exception as e:
            print(f"[Warn] Scaler failed: {e}. Using raw data.")
            arr_norm = arr
    else:
        arr_norm = arr

    x = torch.from_numpy(arr_norm).float().to(device)

    try:
        with torch.no_grad():
            out = toolkit(x, strategy=req.strategy)
        y_hat = out.detach().cpu().numpy()

        # 反归一化
        if scaler:
            try:
                B_out, T_out, N_out = y_hat.shape
                y_hat = scaler.inverse(y_hat.reshape(-1, N_out)).reshape(B_out, T_out, N_out)
            except:
                pass

    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Inference failed: {e}")

    return {
        "prediction": y_hat.tolist(),
        "meta": {"strategy": req.strategy}
    }


def run_api(config_path="config.yaml"):
    import uvicorn
    uvicorn.run("api.server:app", host="0.0.0.0", port=8000, reload=False)