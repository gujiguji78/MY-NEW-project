# api/model_loader.py
import yaml
import torch

from models.ensemble_model import TimeSeriesEnsemble


def load_config(path: str = "config.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _choose_device(cfg: dict) -> str:
    prefer_cuda = bool(cfg.get("device", {}).get("prefer_cuda", True))
    if prefer_cuda and torch.cuda.is_available():
        return "cuda"
    return "cpu"


def load_model(cfg: dict, ckpt_path: str | None = None, device: str | None = None):
    if device is None:
        device = _choose_device(cfg)

    model = TimeSeriesEnsemble(cfg, device=device).to(device)

    if ckpt_path:
        try:
            state = torch.load(ckpt_path, map_location=device)
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            missing, unexpected = model.load_state_dict(state, strict=False)
            print(f"[model_loader] loaded ckpt: {ckpt_path}")
            print(f"[model_loader] missing={len(missing)}, unexpected={len(unexpected)}")
        except FileNotFoundError:
            print(f"[model_loader] ckpt not found, skip: {ckpt_path}")
        except Exception as e:
            # 不要因为 ckpt 不兼容导致服务起不来
            print(f"[model_loader] ckpt load failed, skip. err={e}")

    model.eval()
    return model, device
