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
    embedding_boundary_patched: int = 0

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

    if hasattr(ALL_ATTENTION_FUNCTIONS, "register"):
        ALL_ATTENTION_FUNCTIONS.register(_DECODE_ATTN_NAME, _autokernel_tpu_attention_forward)
    else:
        ALL_ATTENTION_FUNCTIONS[_DECODE_ATTN_NAME] = _autokernel_tpu_attention_forward
    try:
        from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS

        if "sdpa" in ALL_MASK_ATTENTION_FUNCTIONS:
            sdpa_mask_fn = ALL_MASK_ATTENTION_FUNCTIONS["sdpa"]
            if hasattr(ALL_MASK_ATTENTION_FUNCTIONS, "register"):
                ALL_MASK_ATTENTION_FUNCTIONS.register(_DECODE_ATTN_NAME, sdpa_mask_fn)
            else:
                ALL_MASK_ATTENTION_FUNCTIONS[_DECODE_ATTN_NAME] = sdpa_mask_fn
    except Exception:
        pass
    _DECODE_ATTN_REGISTERED = True
    return _DECODE_ATTN_NAME


def patch_static_cache_for_compile(cache: Any) -> int:
    """Eliminate per-step Python-int Dynamo guards in hybrid sliding-window `StaticCache` layers.

    In Hugging Face `transformers`, `StaticSlidingWindowLayer` mutates a Python `int`
    (`self.cumulative_length_int += 1`) on every decode step and feeds it into
    `get_mask_sizes()`. Under `torch.compile(backend="tpu")`, Dynamo guards on that changing
    Python `int`, recompiling on every decode step until hitting `cache_size_limit` (8) and
    permanently falling back to thousands of eager `tt_jit_*` dispatches per step.

    Calling `patch_static_cache_for_compile(cache)` after prefill replaces the Python-int
    counter with an on-device 0-D `torch.Tensor` (`self.cumulative_length`, matching
    `StaticLayer`), enabling `fullgraph=True`, 0-recompile single-graph decode with exact
    bit-for-bit numerical equivalence (`max_abs = 0.0`).

    Parameters
    ----------
    cache:
        A Hugging Face `StaticCache` (or compatible cache with `.layers`).

    Returns
    -------
    int
        Number of sliding-window layers patched.
    """
    layers = getattr(cache, "layers", None)
    if not layers:
        return 0

    patched = 0
    for layer in layers:
        if not (getattr(layer, "is_sliding", False) and hasattr(layer, "cumulative_length_int")):
            continue
        if getattr(layer, "_ak_compile_patched", False):
            cur_len = int(getattr(layer, "cumulative_length_int", 0))
            dev = getattr(layer, "device", None)
            layer.cumulative_length = (
                torch.tensor(cur_len, dtype=torch.long, device=dev)
                if (getattr(layer, "is_initialized", False) and dev is not None)
                else torch.tensor(cur_len, dtype=torch.long)
            )
            patched += 1
            continue

        orig_get_seq_length = layer.get_seq_length
        orig_get_mask_sizes = layer.get_mask_sizes
        orig_update = layer.update
        layer._ak_orig_methods = (orig_get_seq_length, orig_get_mask_sizes, orig_update)

        cur_len = int(getattr(layer, "cumulative_length_int", 0))
        dev = getattr(layer, "device", None)
        if getattr(layer, "is_initialized", False) and dev is not None:
            layer.cumulative_length = torch.tensor(cur_len, dtype=torch.long, device=dev)
        else:
            layer.cumulative_length = torch.tensor(cur_len, dtype=torch.long)

        def _get_seq_length(self=layer):
            return self.cumulative_length if getattr(self, "is_initialized", False) else 0

        def _get_mask_sizes(query_length: int, self=layer):
            sliding_window = self.max_cache_len
            kv_offset = torch.clamp(self.cumulative_length - sliding_window + 1, min=0)
            if query_length == 1:
                return sliding_window, kv_offset
            is_full = (
                int(getattr(self, "cumulative_length_int", 0)) >= sliding_window
                if torch.compiler.is_compiling()
                else bool((self.cumulative_length >= sliding_window).item())
            )
            kv_length = (sliding_window + query_length - 1) if is_full else sliding_window
            return kv_length, kv_offset

        def _update(
            key_states: torch.Tensor,
            value_states: torch.Tensor,
            *args: Any,
            self=layer,
            _orig_update=orig_update,
            **kwargs: Any,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            if not getattr(self, "is_initialized", False):
                self.lazy_initialization(key_states, value_states)
                self.cumulative_length = self.cumulative_length.to(self.device)
            kv_length = key_states.shape[-2]
            if kv_length == 1:
                sw = self.max_cache_len
                is_full_t = self.cumulative_length >= sw
                base_k = torch.where(is_full_t, self.keys.roll(-1, dims=-2), self.keys)
                base_v = torch.where(is_full_t, self.values.roll(-1, dims=-2), self.values)
                target_idx = torch.clamp(self.cumulative_length, max=sw - 1)
                pos_mask = (torch.arange(sw, device=self.device) == target_idx).view(1, 1, sw, 1)
                self.keys.copy_(torch.where(pos_mask, key_states, base_k))
                self.values.copy_(torch.where(pos_mask, value_states, base_v))
                self.cumulative_length.add_(1)
                return self.keys, self.values
            # Multi-token prefill fallback: delegate to original update and re-sync tensor counter
            out_k, out_v = _orig_update(key_states, value_states, *args, **kwargs)
            cur = int(getattr(self, "cumulative_length_int", 0))
            self.cumulative_length = torch.tensor(cur, dtype=torch.long, device=self.device)
            return out_k, out_v

        layer.get_seq_length = _get_seq_length
        layer.get_mask_sizes = _get_mask_sizes
        layer.update = _update
        layer._ak_compile_patched = True
        patched += 1

    return patched


def unpatch_static_cache_for_compile(cache: Any) -> int:
    """Restore original `StaticSlidingWindowLayer` methods and sync `cumulative_length_int`."""
    layers = getattr(cache, "layers", None)
    if not layers:
        return 0
    restored = 0
    for layer in layers:
        if not getattr(layer, "_ak_compile_patched", False):
            continue
        orig = getattr(layer, "_ak_orig_methods", None)
        if orig is not None:
            layer.get_seq_length, layer.get_mask_sizes, layer.update = orig
            delattr(layer, "_ak_orig_methods")
        cum = getattr(layer, "cumulative_length", None)
        if isinstance(cum, torch.Tensor):
            layer.cumulative_length_int = int(cum.detach().cpu().item())
        delattr(layer, "_ak_compile_patched")
        restored += 1
    return restored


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


def _iter_input_embeddings(model: nn.Module) -> list[nn.Embedding]:
    found: list[nn.Embedding] = []
    seen_ids: set[int] = set()
    get_emb = getattr(model, "get_input_embeddings", None)
    if callable(get_emb):
        try:
            emb = get_emb()
        except Exception:
            emb = None
        if isinstance(emb, nn.Embedding):
            found.append(emb)
            seen_ids.add(id(emb))
    for full_name, mod in model.named_modules():
        leaf = full_name.rsplit(".", 1)[-1]
        if (
            isinstance(mod, nn.Embedding)
            and leaf in ("embed_tokens", "wte", "word_embeddings")
            and id(mod) not in seen_ids
        ):
            found.append(mod)
            seen_ids.add(id(mod))
    return found


def patch_embedding_pallas_boundary(model: nn.Module) -> int:
    """Attach a zero-graph-break 0-D buffer scale (`1.0`) to unscaled input `nn.Embedding` modules.

    Prevents XLA `hlo.gather` + Pallas Mosaic `custom_call` buffer-aliasing corruption at `B*S = 1024`
    on `tpu7x` while preserving `fullgraph=True` single-graph compilation and `state_dict` keys.
    Models that already scale embeddings via a device buffer (e.g., `Gemma4TextScaledWordEmbedding`)
    are left untouched.
    """
    patched = 0
    for emb in _iter_input_embeddings(model):
        if hasattr(emb, "embed_scale"):
            continue
        if getattr(emb, "_ak_emb_boundary_patched", False):
            patched += 1
            continue
        emb.register_buffer(
            "_ak_pallas_scale",
            torch.ones((), dtype=emb.weight.dtype, device=emb.weight.device),
            persistent=False,
        )
        orig_forward = emb.forward

        def _scaled_emb_forward(
            input_ids: torch.Tensor,
            *args: Any,
            _emb: nn.Embedding = emb,
            _orig: Any = orig_forward,
            **kwargs: Any,
        ) -> torch.Tensor:
            return _orig(input_ids, *args, **kwargs) * _emb._ak_pallas_scale

        object.__setattr__(emb, "_ak_orig_forward", orig_forward)
        emb.forward = _scaled_emb_forward  # type: ignore[method-assign]
        object.__setattr__(emb, "_ak_emb_boundary_patched", True)
        patched += 1
    return patched


def unpatch_embedding_pallas_boundary(model: nn.Module) -> int:
    """Restore original `nn.Embedding.forward` and remove non-persistent `_ak_pallas_scale` buffers."""
    restored = 0
    for emb in _iter_input_embeddings(model):
        if not getattr(emb, "_ak_emb_boundary_patched", False):
            continue
        if "forward" in emb.__dict__:
            del emb.__dict__["forward"]
        elif hasattr(emb, "_ak_orig_forward"):
            emb.forward = getattr(emb, "_ak_orig_forward")
        if hasattr(emb, "_ak_orig_forward"):
            delattr(emb, "_ak_orig_forward")
        emb._buffers.pop("_ak_pallas_scale", None)
        delattr(emb, "_ak_emb_boundary_patched")
        restored += 1
    return restored


def patch_hf(
    model: nn.Module,
    patch_rmsnorm: bool = True,
    patch_swiglu: bool | None = None,
    patch_geglu: bool | None = None,
    patch_decode_attn: bool = False,
    freeze_ple: bool = False,
    rmsnorm_max_tile: int = 512,
    decode_q_threshold: int = 128,
    mode: str = "defer",
) -> PatchReport:
    """Walk a Hugging Face `nn.Module` tree and hot-swap targeted submodules in-place.

    In `mode="compile"`, gated MLP replacements (`patch_swiglu` / `patch_geglu`) default to `False`
    to preserve XLA's `kOutput` MXU epilogue fusions unless explicitly set `True`.
    Preserves all existing `nn.Parameter` references without copying or reloading model weights.
    """
    if mode not in ("defer", "compile", "eager"):
        raise ValueError(f"Unsupported mode={mode!r}; expected 'defer', 'compile', or 'eager'")
    do_swiglu = (mode != "compile") if patch_swiglu is None else bool(patch_swiglu)
    do_geglu = False if patch_geglu is None else bool(patch_geglu)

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
            elif do_geglu and _is_geglu_mlp_candidate(child):
                setattr(parent, name, PallasGeGLUMLP(child, prewarm_tpu=on_tpu))
                geglu_count += 1
                patched_paths.append(path)
            elif do_swiglu and _is_swiglu_mlp_candidate(child):
                setattr(parent, name, PallasSwiGLUMLP(child, prewarm_tpu=on_tpu))
                swiglu_count += 1
                patched_paths.append(path)
            else:
                _walk(child, path)

    _walk(model)

    emb_boundary_count = 0
    if (rmsnorm_count + swiglu_count + geglu_count) > 0:
        emb_boundary_count = patch_embedding_pallas_boundary(model)
        if emb_boundary_count > 0:
            patched_paths.append(f"embed_tokens[_ak_pallas_scale x{emb_boundary_count}]")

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
        embedding_boundary_patched=emb_boundary_count,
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

    has_remaining_pallas = any(
        isinstance(m, (PallasRMSNorm, PallasSwiGLUMLP, PallasGeGLUMLP)) for m in model.modules()
    )
    if not has_remaining_pallas:
        unpatch_embedding_pallas_boundary(model)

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
