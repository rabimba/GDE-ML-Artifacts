"""In-place Hugging Face `nn.Module` surgery (`patch_hf`, `unpatch_hf`), decode attention bypass, and fused wrappers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn

from .ops import (
    _get_or_register_jax_scan_linear_ce,
    _get_or_register_pallas_geglu,
    _get_or_register_pallas_rmsnorm,
    _get_or_register_pallas_rmsnorm_unscaled,
    _get_or_register_pallas_swiglu,
    fused_geglu,
    fused_linear_cross_entropy,
    fused_rmsnorm,
    fused_swiglu,
    unpadded_decode_attention,
)

_DECODE_ATTN_NAME = "autokernel_tpu"
_DECODE_ATTN_REGISTERED = False


def _has_tpu_jax_op() -> bool:
    return hasattr(torch, "tpu") and hasattr(torch.tpu, "pallas") and hasattr(torch.tpu.pallas, "jax_op")


@dataclass(frozen=True)
class PatchReport:
    """Summary of Hugging Face submodules hot-swapped in memory by `patch_hf`."""

    rmsnorm_patched: int
    swiglu_patched: int
    patched_paths: list[str] = field(default_factory=list)
    unscaled_rmsnorm_patched: int = 0
    geglu_patched: int = 0
    decode_attn_patched: bool = False
    ple_frozen: bool = False

    @property
    def total_patched(self) -> int:
        return self.rmsnorm_patched + self.swiglu_patched + self.geglu_patched


class PallasRMSNorm(nn.Module):
    """Drop-in Pallas VMEM replacement for HF RMSNorm layers (`Gemma4RMSNorm` scaled & unscaled, `Qwen3RMSNorm`, `Qwen2RMSNorm`, `LlamaRMSNorm`)."""

    def __init__(self, orig_norm: nn.Module, max_tile: int = 512, prewarm_tpu: bool | None = None) -> None:
        super().__init__()
        object.__setattr__(self, "_orig_module", orig_norm)
        has_weight = hasattr(orig_norm, "weight") and isinstance(getattr(orig_norm, "weight"), torch.Tensor)
        self.with_scale: bool = bool(getattr(orig_norm, "with_scale", has_weight)) and has_weight
        if self.with_scale:
            self.weight: nn.Parameter | None = orig_norm.weight
        else:
            self.register_parameter("weight", None)
        self.variance_epsilon: float = float(
            getattr(orig_norm, "variance_epsilon", getattr(orig_norm, "eps", 1e-6))
        )
        self.fp32_weight_scale: bool = "gemma4" in orig_norm.__class__.__name__.lower()
        self.max_tile: int = int(max_tile)
        if prewarm_tpu is None:
            prewarm_tpu = self.weight is not None and self.weight.device.type == "tpu"
        if prewarm_tpu and _has_tpu_jax_op():
            if self.with_scale:
                _get_or_register_pallas_rmsnorm(
                    eps=self.variance_epsilon,
                    fp32_weight_scale=self.fp32_weight_scale,
                    max_tile=self.max_tile,
                )
            else:
                _get_or_register_pallas_rmsnorm_unscaled(
                    eps=self.variance_epsilon,
                    max_tile=self.max_tile,
                )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return fused_rmsnorm(
            hidden_states,
            self.weight if self.with_scale else None,
            eps=self.variance_epsilon,
            fp32_weight_scale=self.fp32_weight_scale,
            max_tile=self.max_tile,
        )


class PallasSwiGLUMLP(nn.Module):
    """Drop-in Pallas VMEM replacement for Hugging Face SwiGLU MLP blocks (`Qwen2MLP`, `Qwen3MLP`, `LlamaMLP`)."""

    def __init__(self, orig_mlp: nn.Module, prewarm_tpu: bool | None = None) -> None:
        super().__init__()
        object.__setattr__(self, "_orig_module", orig_mlp)
        self.gate_proj = orig_mlp.gate_proj
        self.up_proj = orig_mlp.up_proj
        self.down_proj = orig_mlp.down_proj
        if prewarm_tpu is None:
            w = getattr(self.gate_proj, "weight", None)
            prewarm_tpu = isinstance(w, torch.Tensor) and w.device.type == "tpu"
        if prewarm_tpu and _has_tpu_jax_op():
            _get_or_register_pallas_swiglu()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        activated = fused_swiglu(gate, up)
        return self.down_proj(activated)


class PallasGeGLUMLP(nn.Module):
    """Drop-in Pallas VMEM replacement for Gemma-4 GeGLU (`GELUTanh`) MLP blocks (`Gemma4TextMLP`)."""

    def __init__(self, orig_mlp: nn.Module, prewarm_tpu: bool | None = None) -> None:
        super().__init__()
        object.__setattr__(self, "_orig_module", orig_mlp)
        self.gate_proj = orig_mlp.gate_proj
        self.up_proj = orig_mlp.up_proj
        self.down_proj = orig_mlp.down_proj
        if prewarm_tpu is None:
            w = getattr(self.gate_proj, "weight", None)
            prewarm_tpu = isinstance(w, torch.Tensor) and w.device.type == "tpu"
        if prewarm_tpu and _has_tpu_jax_op():
            _get_or_register_pallas_geglu()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        activated = fused_geglu(gate, up)
        return self.down_proj(activated)


class PallasFusedLMHeadCE(nn.Module):
    """Drop-in wrapper for HF `lm_head` fusing Linear + optional Softcap + CrossEntropy without full `[N, V]` logits."""

    def __init__(
        self,
        lm_head: nn.Linear,
        ignore_index: int = -100,
        chunk_tokens: int = 128,
        backend: str = "auto",
        softcap: float | None = None,
    ) -> None:
        super().__init__()
        object.__setattr__(self, "_orig_module", lm_head)
        self.weight = lm_head.weight
        self.ignore_index = ignore_index
        self.chunk_tokens = chunk_tokens
        self.backend = backend
        self.softcap = float(softcap) if softcap is not None else None
        if (
            self.weight.device.type == "tpu"
            and self.backend in ("auto", "jax_scan")
            and _has_tpu_jax_op()
        ):
            _get_or_register_jax_scan_linear_ce(
                ignore_index=self.ignore_index,
                chunk_tokens=self.chunk_tokens,
                softcap=self.softcap,
                reduction="mean",
                compute_dw=bool(self.weight.requires_grad),
            )

    def forward(
        self,
        hidden_states: torch.Tensor,
        labels: torch.Tensor | None = None,
        shift_labels: bool = False,
        logits_to_keep: int = 0,
    ) -> torch.Tensor:
        if labels is None:
            if logits_to_keep > 0 and hidden_states.ndim >= 2:
                hidden_states = hidden_states[..., -logits_to_keep:, :]
            logits = hidden_states @ self.weight.t()
            if self.softcap is not None:
                logits = torch.tanh(logits / self.softcap) * self.softcap
            return logits
        if shift_labels:
            hidden_states = hidden_states[..., :-1, :].contiguous()
            labels = labels[..., 1:].contiguous()
        return fused_linear_cross_entropy(
            hidden_states,
            self.weight,
            labels,
            ignore_index=self.ignore_index,
            chunk_tokens=self.chunk_tokens,
            backend=self.backend,
            softcap=self.softcap,
        )


def register_unpadded_decode_attention(decode_q_threshold: int = 128) -> str:
    """Register `"autokernel_tpu"` in HF `ALL_ATTENTION_FUNCTIONS` to bypass `128x` Mosaic decode padding.

    - For `q_length >= decode_q_threshold` (prefill & training): delegates to native `sdpa_attention_forward`.
    - For `q_length < decode_q_threshold` (decode `S=1` or short speculative steps): executes GQA-grouped
      `unpadded_decode_attention` without `128x` Q-padding or `repeat_kv` HBM broadcasts.
    """
    global _DECODE_ATTN_REGISTERED
    try:
        from transformers.integrations.sdpa_attention import sdpa_attention_forward
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    except Exception:
        return _DECODE_ATTN_NAME

    def _autokernel_tpu_attention_forward(
        module: nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: torch.Tensor | None,
        dropout: float = 0.0,
        scaling: float | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, None]:
        q_length = query.shape[2]
        if q_length < decode_q_threshold and dropout == 0.0:
            out = unpadded_decode_attention(
                query,
                key,
                value,
                attention_mask=attention_mask,
                scaling=scaling,
            )
            return out, None
        return sdpa_attention_forward(
            module,
            query,
            key,
            value,
            attention_mask,
            dropout=dropout,
            scaling=scaling,
            **kwargs,
        )

    ALL_ATTENTION_FUNCTIONS[_DECODE_ATTN_NAME] = _autokernel_tpu_attention_forward
    _DECODE_ATTN_REGISTERED = True
    return _DECODE_ATTN_NAME


def _is_rmsnorm_candidate(mod: nn.Module) -> bool:
    if isinstance(mod, PallasRMSNorm):
        return False
    cls_name = mod.__class__.__name__.lower()
    has_weight = hasattr(mod, "weight") and isinstance(getattr(mod, "weight"), torch.Tensor)
    has_eps = hasattr(mod, "variance_epsilon") or hasattr(mod, "eps")
    if "rmsnorm" in cls_name and (has_weight or getattr(mod, "with_scale", True) is False):
        return True
    return has_weight and has_eps and not hasattr(mod, "bias")


def _is_geglu_mlp_candidate(mod: nn.Module) -> bool:
    if isinstance(mod, (PallasSwiGLUMLP, PallasGeGLUMLP)):
        return False
    if not (hasattr(mod, "gate_proj") and hasattr(mod, "up_proj") and hasattr(mod, "down_proj")):
        return False
    act_fn = getattr(mod, "act_fn", None)
    act_name = act_fn.__class__.__name__.lower() if act_fn is not None else ""
    cls_name = mod.__class__.__name__.lower()
    return ("gelu" in act_name) or ("gemma" in cls_name)


def _is_swiglu_mlp_candidate(mod: nn.Module) -> bool:
    if isinstance(mod, (PallasSwiGLUMLP, PallasGeGLUMLP)):
        return False
    if _is_geglu_mlp_candidate(mod):
        return False
    return (
        hasattr(mod, "gate_proj")
        and hasattr(mod, "up_proj")
        and hasattr(mod, "down_proj")
    )


def _set_attn_impl(model: nn.Module, impl: str, save_orig: bool = False) -> bool:
    cfg = getattr(model, "config", None)
    if cfg is None:
        return False
    targets = [cfg]
    text_cfg = getattr(cfg, "text_config", None)
    if text_cfg is not None:
        targets.append(text_cfg)
    for c in targets:
        if save_orig and not hasattr(c, "_autokernel_orig_attn_impl"):
            setattr(c, "_autokernel_orig_attn_impl", getattr(c, "_attn_implementation", "sdpa"))
        setattr(c, "_attn_implementation", impl)
    return True


def _restore_attn_impl(model: nn.Module) -> bool:
    cfg = getattr(model, "config", None)
    if cfg is None:
        return False
    restored = False
    targets = [cfg]
    text_cfg = getattr(cfg, "text_config", None)
    if text_cfg is not None:
        targets.append(text_cfg)
    for c in targets:
        orig = getattr(c, "_autokernel_orig_attn_impl", None)
        if orig is not None:
            setattr(c, "_attn_implementation", orig)
            delattr(c, "_autokernel_orig_attn_impl")
            restored = True
    return restored


def _find_ple_embedding(model: nn.Module) -> nn.Module | None:
    for _, mod in model.named_modules():
        ple = getattr(mod, "embed_tokens_per_layer", None)
        if isinstance(ple, nn.Module):
            return ple
    return None


def patch_hf(
    model: nn.Module,
    patch_rmsnorm: bool = True,
    patch_swiglu: bool = True,
    patch_geglu: bool = False,
    patch_decode_attn: bool = False,
    freeze_ple: bool = False,
    rmsnorm_max_tile: int = 512,
    decode_q_threshold: int = 128,
) -> PatchReport:
    """Walk a Hugging Face `nn.Module` tree and hot-swap targeted submodules in-place.

    Preserves all existing `nn.Parameter` references without copying or reloading model weights.
    """
    rmsnorm_count = 0
    unscaled_count = 0
    swiglu_count = 0
    geglu_count = 0
    patched_paths: list[str] = []

    on_tpu = any(p.device.type == "tpu" for p in model.parameters())

    def _walk(parent: nn.Module, prefix: str = "") -> None:
        nonlocal rmsnorm_count, unscaled_count, swiglu_count, geglu_count
        for name, child in list(parent.named_children()):
            path = f"{prefix}.{name}" if prefix else name
            if patch_rmsnorm and _is_rmsnorm_candidate(child):
                wrapped = PallasRMSNorm(child, max_tile=rmsnorm_max_tile, prewarm_tpu=on_tpu)
                setattr(parent, name, wrapped)
                rmsnorm_count += 1
                if not wrapped.with_scale:
                    unscaled_count += 1
                patched_paths.append(path)
            elif patch_geglu and _is_geglu_mlp_candidate(child):
                setattr(parent, name, PallasGeGLUMLP(child, prewarm_tpu=on_tpu))
                geglu_count += 1
                patched_paths.append(path)
            elif patch_swiglu and _is_swiglu_mlp_candidate(child):
                setattr(parent, name, PallasSwiGLUMLP(child, prewarm_tpu=on_tpu))
                swiglu_count += 1
                patched_paths.append(path)
            else:
                _walk(child, path)

    _walk(model)

    decode_attn_patched = False
    if patch_decode_attn:
        impl_name = register_unpadded_decode_attention(decode_q_threshold=decode_q_threshold)
        decode_attn_patched = _set_attn_impl(model, impl_name, save_orig=True)
        if decode_attn_patched:
            patched_paths.append("config._attn_implementation=autokernel_tpu")

    ple_frozen = False
    if freeze_ple:
        ple = _find_ple_embedding(model)
        if ple is not None:
            orig_states = {n: p.requires_grad for n, p in ple.named_parameters()}
            object.__setattr__(ple, "_autokernel_orig_requires_grad", orig_states)
            for p in ple.parameters():
                p.requires_grad_(False)
            ple_frozen = True
            patched_paths.append("embed_tokens_per_layer[frozen]")

    return PatchReport(
        rmsnorm_patched=rmsnorm_count,
        swiglu_patched=swiglu_count,
        patched_paths=patched_paths,
        unscaled_rmsnorm_patched=unscaled_count,
        geglu_patched=geglu_count,
        decode_attn_patched=decode_attn_patched,
        ple_frozen=ple_frozen,
    )


def unpatch_hf(
    model: nn.Module,
    unpatch_rmsnorm: bool = True,
    unpatch_swiglu: bool = True,
    unpatch_geglu: bool = True,
    unpatch_decode_attn: bool = True,
    unfreeze_ple: bool = True,
) -> int:
    """Restore patched submodules, attention implementation, and PLE `requires_grad` flags to their originals."""
    restored = 0

    def _walk(parent: nn.Module) -> None:
        nonlocal restored
        for name, child in list(parent.named_children()):
            if unpatch_rmsnorm and isinstance(child, PallasRMSNorm):
                orig = getattr(child, "_orig_module", None)
                if orig is not None:
                    setattr(parent, name, orig)
                    restored += 1
            elif unpatch_swiglu and isinstance(child, PallasSwiGLUMLP):
                orig = getattr(child, "_orig_module", None)
                if orig is not None:
                    setattr(parent, name, orig)
                    restored += 1
            elif unpatch_geglu and isinstance(child, PallasGeGLUMLP):
                orig = getattr(child, "_orig_module", None)
                if orig is not None:
                    setattr(parent, name, orig)
                    restored += 1
            else:
                _walk(child)

    _walk(model)

    if unpatch_decode_attn and _restore_attn_impl(model):
        restored += 1

    if unfreeze_ple:
        ple = _find_ple_embedding(model)
        if ple is not None and hasattr(ple, "_autokernel_orig_requires_grad"):
            orig_states: dict[str, bool] = getattr(ple, "_autokernel_orig_requires_grad")
            for n, p in ple.named_parameters():
                if n in orig_states:
                    p.requires_grad_(orig_states[n])
            delattr(ple, "_autokernel_orig_requires_grad")
            restored += 1

    return restored
