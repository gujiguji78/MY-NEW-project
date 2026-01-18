# models/timellm_forecaster.py
from __future__ import annotations

import torch
import torch.nn as nn
from transformers import AutoModel, AutoConfig


class TimeLLMForecaster(nn.Module):
    def __init__(
        self,
        llm_name: str,
        n_vars: int,
        seq_len: int,
        pred_len: int,
        d_model: int = 32,
        device: str = "cuda",
        enabled: bool = True,
        local_files_only: bool = True,
        trust_remote_code: bool = True,
        use_amp: bool = True,
        amp_dtype: str = "fp16",
        max_llm_tokens: int | None = None,
    ):
        super().__init__()
        self.n_vars = int(n_vars)
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.d_model = int(d_model)
        self.device_name = device

        self.enabled = bool(enabled)
        self.local_files_only = bool(local_files_only)
        self.trust_remote_code = bool(trust_remote_code)

        self.use_amp = bool(use_amp)
        self.amp_dtype = str(amp_dtype)
        self.max_llm_tokens = max_llm_tokens

        self.embed = nn.Linear(self.n_vars, self.d_model)

        self.llm_config = None
        self.llm = None

        if self.enabled:
            print(f"[TimeLLMForecaster] Loading frozen LLM from: {llm_name}")
            self.llm_config = AutoConfig.from_pretrained(
                llm_name,
                local_files_only=self.local_files_only,
                trust_remote_code=self.trust_remote_code,
            )
            self.llm_config.output_hidden_states = False
            self.llm_config.output_attentions = False

            self.llm = AutoModel.from_pretrained(
                llm_name,
                config=self.llm_config,
                local_files_only=self.local_files_only,
                trust_remote_code=self.trust_remote_code,
            )
            for p in self.llm.parameters():
                p.requires_grad = False
            self.llm.eval()

            llm_hidden = getattr(self.llm_config, "hidden_size", self.d_model)
        else:
            print("[TimeLLMForecaster] LLM disabled. Using lightweight Transformer fallback.")
            self.llm = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(d_model=self.d_model, nhead=2, batch_first=True),
                num_layers=2,
            )
            llm_hidden = self.d_model

        self.output_proj = nn.Linear(llm_hidden, self.n_vars)

    def _autocast_ctx(self, device: torch.device):
        if (not self.use_amp) or (device.type != "cuda"):
            return torch.autocast(device_type=device.type, enabled=False)
        dtype = torch.bfloat16 if self.amp_dtype.lower() == "bf16" else torch.float16
        return torch.autocast(device_type="cuda", dtype=dtype, enabled=True)

    def forward(self, x: torch.Tensor, strategy: dict | None = None) -> torch.Tensor:
        """
        x: (B,T,N) -> y_hat: (B,pred_len,N)
        """
        B, T, N = x.shape
        if N != self.n_vars:
            raise ValueError(f"n_vars mismatch: got {N}, expected {self.n_vars}")

        if self.max_llm_tokens is not None:
            T2 = int(self.max_llm_tokens)
            if T2 > 0 and T > T2:
                x = x[:, -T2:, :]
                T = x.shape[1]

        x_emb = self.embed(x)

        device = x.device
        with self._autocast_ctx(device):
            if self.enabled:
                with torch.no_grad():
                    out = self.llm(inputs_embeds=x_emb).last_hidden_state
            else:
                out = self.llm(x_emb)

        if T >= self.pred_len:
            out_seq = out[:, -self.pred_len:, :]
        else:
            pad_len = self.pred_len - T
            pad = torch.zeros(B, pad_len, out.shape[-1], device=out.device, dtype=out.dtype)
            out_seq = torch.cat([pad, out], dim=1)

        return self.output_proj(out_seq)
