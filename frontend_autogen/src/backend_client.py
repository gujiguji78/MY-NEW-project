# src/backend_client.py
import os
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from typing import Dict, Any


class BackendClient:
    def __init__(self, base_url: str, model_name: str, timeout_sec: int = 60):
        self.base_url = base_url.rstrip('/')
        self.model_name = model_name
        self.timeout_sec = timeout_sec

        self.session = requests.Session()
        retries = Retry(
            total=3,
            backoff_factor=0.5,
            status_forcelist=[500, 502, 503, 504],
            allowed_methods=["POST", "GET"]
        )
        self.session.mount('http://', HTTPAdapter(max_retries=retries))

    def send_strategy_to_backend(self, strategy: Dict[str, Any], series_data: Any) -> Dict[str, Any]:
        url = f"{self.base_url}/predict"
        headers = {"Content-Type": "application/json"}

        # 提取 safe_mode，防止后续 KeyError
        safe_mode = strategy.get("mode", "fast") if strategy else "fast"

        payload = {
            "model_name": self.model_name,
            "strategy": strategy,
            "series": series_data
        }

        try:
            response = self.session.post(url, json=payload, headers=headers, timeout=self.timeout_sec)
            response.raise_for_status()
            return response.json()
        except Exception as e:
            print(f"[Backend Error] Failed to connect to {url}: {e}")
            # [关键] 返回一个包含 'mode' 的字典，假装它是一个合法的（但很差的）结果
            return {
                "status": "error",
                "prediction": [],
                "mse": 999.0,  # 给一个巨大的误差，确保这个策略被淘汰
                "mode": safe_mode,  # 填补 main.py 需要的字段
                "error_details": str(e)
            }

    def get_backend_status(self) -> Dict[str, Any]:
        url = f"{self.base_url}/health"
        try:
            response = self.session.get(url, timeout=5)
            return response.json()
        except Exception:
            return {"status": "unhealthy"}