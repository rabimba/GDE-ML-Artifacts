"""Exact Gemma-4 decode attention reference (GQA Q=1, K=512, D=512, scaling=1.0, BF16).

Targets the #1 decode bottleneck observed in Phase 2 XProf on `google/gemma-4-E2B-it` (`tpu7x`):
`sdpa_attention.py:159` lowers short-Q decode (`Q=1`) to Mosaic `flash_forward` with 128x zero-padding
(`bf16[8,8,128,512]`), consuming 35.42% of active TPU decode time (`47–49 us/call`).

This standalone PyTorch module captures the exact GQA decode computation for `B=8, H_q=8, H_kv=1,
Q=1, K=512, D=512` (full-attention layers) with `scaling=1.0` and additive causal/valid mask.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    """Exact Gemma-4 single-step GQA decode attention (`scaling=1.0`, FP32 softmax)."""

    def __init__(self, scaling: float = 1.0) -> None:
        super().__init__()
        self.scaling = float(scaling)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        # query: [B, H_q, Q=1, D], key/value: [B, H_kv, K, D], attention_mask: [B, 1, Q=1, K]
        n_q = query.shape[1]
        n_kv = key.shape[1]
        if n_q != n_kv:
            rep = n_q // n_kv
            key = key.repeat_interleave(rep, dim=1)
            value = value.repeat_interleave(rep, dim=1)
        scores = torch.matmul(query, key.transpose(-1, -2)) * self.scaling + attention_mask
        probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
        return torch.matmul(probs, value)


def get_inputs() -> list[torch.Tensor]:
    torch.manual_seed(0)
    b, h_q, h_kv, q_len, kv_len, head_dim = 8, 8, 1, 1, 512, 512
    q = torch.randn(b, h_q, q_len, head_dim, dtype=torch.bfloat16)
    k = torch.randn(b, h_kv, kv_len, head_dim, dtype=torch.bfloat16)
    v = torch.randn(b, h_kv, kv_len, head_dim, dtype=torch.bfloat16)
    mask = torch.zeros(b, 1, q_len, kv_len, dtype=torch.bfloat16)
    return [q, k, v, mask]


def get_init_inputs() -> list[float]:
    return [1.0]


if __name__ == "__main__":
    m = Model(*get_init_inputs())
    inps = get_inputs()
    out = m(*inps)
    print("Gemma4DecodeAttn output:", out.shape, out.dtype, float(out.float().std()))
