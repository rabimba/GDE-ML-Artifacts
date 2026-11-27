"""Standalone PyTorch reference for Gemma4RMSNorm (transformers 5.17.0) on TPU v7x.

Matches exact math in `transformers.models.gemma4.modeling_gemma4.Gemma4RMSNorm`:
  - Upcasts hidden_states to float32
  - mean_squared = hidden_states.pow(2).mean(-1, keepdim=True) + eps
  - normed = hidden_states * torch.pow(mean_squared, -0.5)
  - Scales in float32 by weight.float() and casts back to bfloat16

Primary hot call shape from Gemma-4-E2B XProf profile on tpu7x:
  - Prefill (B=4, S=512, H=1536) -> (2048, 1536) bfloat16 (227 scaled instances / step)
"""

import torch
import torch.nn as nn


class Gemma4RMSNorm(nn.Module):
    def __init__(self, dim: int = 1536, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.bfloat16))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        x_f32 = hidden_states.float()
        mean_squared = x_f32.pow(2).mean(-1, keepdim=True) + self.eps
        normed = x_f32 * torch.pow(mean_squared, -0.5)
        normed = normed * self.weight.float()
        return normed.type_as(hidden_states)


def get_inputs():
    torch.manual_seed(0)
    x = torch.randn(4, 512, 1536, dtype=torch.bfloat16)
    return [x]


def get_init_inputs():
    return [1536, 1e-6]


def run_reference(hidden_states: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    x_f32 = hidden_states.float()
    mean_squared = x_f32.pow(2).mean(-1, keepdim=True) + eps
    normed = x_f32 * torch.pow(mean_squared, -0.5)
    normed = normed * weight.float()
    return normed.type_as(hidden_states)
