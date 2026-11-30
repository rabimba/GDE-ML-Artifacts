"""Phase 4B evaluation helpers: exact LoRA adapters, B5 forward-only Pallas wrapper, and paired statistics."""

from __future__ import annotations

import math
import os
import random
import statistics
import sys
from typing import Any, Callable

import torch
import torch.nn as nn

_B5_OP_CACHE: dict[str, Callable[..., Any]] = {}

DEFAULT_LORA_SUFFIXES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


class LoRALinear(nn.Module):
    """Exact Hu et al. (ICLR 2022) low-rank adapter wrapping a frozen `nn.Linear`."""

    def __init__(
        self,
        base_layer: nn.Linear,
        rank: int = 16,
        alpha: float = 32.0,
        generator: torch.Generator | None = None,
    ) -> None:
        super().__init__()
        self.base_layer = base_layer
        for p in self.base_layer.parameters():
            p.requires_grad_(False)
        in_features = int(base_layer.in_features)
        out_features = int(base_layer.out_features)
        dev = base_layer.weight.device
        dt = base_layer.weight.dtype
        self.rank = int(rank)
        self.scaling = float(alpha) / float(rank)

        a_cpu = torch.empty((self.rank, in_features), dtype=torch.float32)
        nn.init.kaiming_uniform_(a_cpu, a=math.sqrt(5.0), generator=generator)
        b_cpu = torch.zeros((out_features, self.rank), dtype=torch.float32)

        self.lora_A = nn.Parameter(a_cpu.to(device=dev, dtype=dt))
        self.lora_B = nn.Parameter(b_cpu.to(device=dev, dtype=dt))

    @property
    def weight(self) -> torch.Tensor:
        return self.base_layer.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        lora_out = torch.matmul(torch.matmul(x, self.lora_A.t()), self.lora_B.t()) * self.scaling
        return base_out + lora_out


def inject_lora(
    model: nn.Module,
    rank: int = 16,
    alpha: float = 32.0,
    target_suffixes: tuple[str, ...] = DEFAULT_LORA_SUFFIXES,
    seed: int = 101,
) -> tuple[list[nn.Parameter], int]:
    """Freeze all base weights and wrap target `nn.Linear` projections with `LoRALinear`."""
    for p in model.parameters():
        p.requires_grad_(False)

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))

    targets: list[tuple[nn.Module, str, nn.Linear]] = []
    for full_name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and any(
            full_name == suf or full_name.endswith(f".{suf}") for suf in target_suffixes
        ):
            parts = full_name.split(".")
            parent = model
            for part in parts[:-1]:
                parent = getattr(parent, part)
            targets.append((parent, parts[-1], mod))

    lora_params: list[nn.Parameter] = []
    for parent, attr, lin in targets:
        wrapped = LoRALinear(lin, rank=rank, alpha=alpha, generator=gen)
        setattr(parent, attr, wrapped)
        lora_params.append(wrapped.lora_A)
        lora_params.append(wrapped.lora_B)

    return lora_params, len(targets)


def _pytorch_rmsnorm_bwd(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
    fp32_weight_scale: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    orig_dtype = x.dtype
    dy_f32 = grad_out.to(torch.float32)
    x_f32 = x.to(torch.float32)
    rstd = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
    normed = x_f32 * rstd
    if weight is not None:
        w_f32 = weight.to(torch.float32)
        dy_w = dy_f32 * w_f32
        mean_dot = (dy_w * normed).mean(dim=-1, keepdim=True)
        dx = (rstd * (dy_w - normed * mean_dot)).to(orig_dtype)
        reduce_dims = tuple(range(normed.ndim - 1))
        if fp32_weight_scale:
            dw = (dy_f32 * normed).sum(dim=reduce_dims).to(weight.dtype)
        else:
            dw = (dy_f32 * normed.to(orig_dtype).to(torch.float32)).sum(dim=reduce_dims).to(weight.dtype)
        return dx, dw
    mean_dot = (dy_f32 * normed).mean(dim=-1, keepdim=True)
    dx = (rstd * (dy_f32 - normed * mean_dot)).to(orig_dtype)
    return dx, None


def _has_tpu_jax_op() -> bool:
    return hasattr(torch, "tpu") and hasattr(torch.tpu, "pallas") and hasattr(torch.tpu.pallas, "jax_op")


def _get_or_register_b5_rmsnorm_tpu(
    eps: float = 1e-6,
    fp32_weight_scale: bool = False,
    max_tile: int = 512,
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Register Pallas Mosaic forward RMSNorm (`jax_op`) paired with native PyTorch/XLA backward (`B5`)."""
    key = f"b5_rmsnorm_{eps:.1e}_fp32w{int(fp32_weight_scale)}_t{max_tile}"
    if key not in _B5_OP_CACHE:
        import functools
        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from autokernel.runtime import solve_tile_size

        try:
            from jax.experimental.pallas import tpu as pltpu
        except Exception:
            pltpu = None

        globals()["jax"] = jax
        use_tpu_vreg_kernel = pltpu is not None and hasattr(pl, "ds") and hasattr(pl, "Buffered")

        def _b5_kernel_basic(x_ref, w_ref, out_ref):
            x_f32 = x_ref[...].astype(jnp.float32)
            sq_mean = jnp.mean(x_f32 * x_f32, axis=-1, keepdims=True)
            normed_f32 = x_f32 * jax.lax.rsqrt(sq_mean + eps)
            w_f32 = w_ref[...].astype(jnp.float32)[None, :]
            out_ref[...] = (normed_f32 * w_f32).astype(out_ref.dtype)

        def _b5_kernel_vreg(
            x_ref,
            w_ref,
            out_ref,
            w_f32_ref,
            *,
            block_m: int,
            hidden_dim: int,
            sub_m: int,
            h_chunk: int,
        ):
            num_slices = block_m // sub_m
            inv_h = 1.0 / float(hidden_dim)
            eps_f32 = float(eps)
            w_f32_ref[...] = w_ref[...].astype(jnp.float32)
            for idx in range(num_slices):
                row_start = idx * sub_m
                x_f32 = x_ref[pl.ds(row_start, sub_m), :].astype(jnp.float32)
                if hidden_dim % 128 == 0 and hidden_dim >= 256:
                    c0 = x_f32[:, 0:128]
                    c1 = x_f32[:, 128:256]
                    acc0 = c0 * c0
                    acc1 = c1 * c1
                    for c in range(256, hidden_dim, 256):
                        ck0 = x_f32[:, c : c + 128]
                        acc0 = acc0 + ck0 * ck0
                        if c + 128 < hidden_dim:
                            ck1 = x_f32[:, c + 128 : c + 256]
                            acc1 = acc1 + ck1 * ck1
                    sum_sq = jnp.sum(acc0 + acc1, axis=-1, keepdims=True)
                else:
                    sum_sq = jnp.sum(x_f32 * x_f32, axis=-1, keepdims=True)
                inv_rms = jax.lax.rsqrt(sum_sq * inv_h + eps_f32)
                if hidden_dim % 128 == 0 and h_chunk < hidden_dim:
                    for c in range(0, hidden_dim, h_chunk):
                        x_c = x_f32[:, c : c + h_chunk]
                        w_c = w_f32_ref[pl.ds(c, h_chunk)][None, :]
                        out_c = ((x_c * inv_rms) * w_c).astype(out_ref.dtype)
                        out_ref[pl.ds(row_start, sub_m), pl.ds(c, h_chunk)] = out_c
                else:
                    w_f32 = w_f32_ref[...][None, :]
                    out_val = ((x_f32 * inv_rms) * w_f32).astype(out_ref.dtype)
                    out_ref[pl.ds(row_start, sub_m), :] = out_val

        def _b5_rmsnorm_jax(x: jax.Array, w: jax.Array) -> jax.Array:
            rows_x = x.reshape(-1, x.shape[-1])
            n, d = rows_x.shape
            tile = solve_tile_size(n, max_tile=max_tile)
            if use_tpu_vreg_kernel and tile >= 8 and d % 128 == 0:
                if tile < 16:
                    sub_m = tile
                else:
                    sub_m = min(64, tile)
                    sub_m = max(16, (sub_m // 16) * 16)
                    while tile % sub_m != 0:
                        sub_m = max(8, sub_m - 8)
                h_chunk = min(256, d)
                h_chunk = max(128, (h_chunk // 128) * 128)
                while d % h_chunk != 0:
                    h_chunk -= 128
                grid_n = n // tile
                p_mode = pl.Buffered(buffer_count=2) if grid_n >= 2 else None
                out = pl.pallas_call(
                    functools.partial(
                        _b5_kernel_vreg,
                        block_m=tile,
                        hidden_dim=d,
                        sub_m=sub_m,
                        h_chunk=h_chunk,
                    ),
                    grid=(grid_n,),
                    in_specs=[
                        pl.BlockSpec((tile, d), lambda i: (i, 0), memory_space=pltpu.VMEM, pipeline_mode=p_mode),
                        pl.BlockSpec((d,), lambda i: (0,), memory_space=pltpu.VMEM),
                    ],
                    out_specs=pl.BlockSpec((tile, d), lambda i: (i, 0), memory_space=pltpu.VMEM, pipeline_mode=p_mode),
                    scratch_shapes=[pltpu.VMEM((d,), jnp.float32)],
                    out_shape=jax.ShapeDtypeStruct(rows_x.shape, rows_x.dtype),
                    compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
                )(rows_x, w)
                return out.reshape(x.shape)
            out = pl.pallas_call(
                _b5_kernel_basic,
                grid=(n // tile,),
                in_specs=[pl.BlockSpec((tile, d), lambda i: (i, 0)), pl.BlockSpec((d,), lambda i: (0,))],
                out_specs=pl.BlockSpec((tile, d), lambda i: (i, 0)),
                out_shape=jax.ShapeDtypeStruct(rows_x.shape, rows_x.dtype),
            )(rows_x, w)
            return out.reshape(x.shape)

        _b5_rmsnorm_jax.__annotations__ = {"x": jax.Array, "w": jax.Array, "return": jax.Array}
        idx = len(_B5_OP_CACHE)
        fwd_op = torch.tpu.pallas.jax_op(f"pallas::autokernel_b5_rmsnorm_{idx}", _b5_rmsnorm_jax)
        if hasattr(fwd_op, "register_autograd"):

            def _setup_ctx(ctx, inputs, output):
                x_in, w_in = inputs
                ctx.save_for_backward(x_in, w_in)

            def _bwd(ctx, grad_out):
                x_in, w_in = ctx.saved_tensors
                dx, dw = _pytorch_rmsnorm_bwd(
                    grad_out, x_in, w_in, eps=eps, fp32_weight_scale=fp32_weight_scale
                )
                return dx, dw

            fwd_op.register_autograd(_bwd, setup_context=_setup_ctx)

        _B5_OP_CACHE[key] = fwd_op
    return _B5_OP_CACHE[key]


def _get_or_register_b5_rmsnorm_unscaled_tpu(
    eps: float = 1e-6,
    max_tile: int = 512,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Register unscaled Pallas Mosaic forward RMSNorm (`jax_op`) paired with PyTorch/XLA backward (`B5`)."""
    key = f"b5_rmsnorm_unscaled_{eps:.1e}_t{max_tile}"
    if key not in _B5_OP_CACHE:
        import functools
        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from autokernel.runtime import solve_tile_size

        try:
            from jax.experimental.pallas import tpu as pltpu
        except Exception:
            pltpu = None

        globals()["jax"] = jax
        use_tpu_vreg_kernel = pltpu is not None and hasattr(pl, "ds") and hasattr(pl, "Buffered")

        def _b5_unscaled_basic(x_ref, out_ref):
            x_f32 = x_ref[...].astype(jnp.float32)
            sq_mean = jnp.mean(x_f32 * x_f32, axis=-1, keepdims=True)
            out_ref[...] = (x_f32 * jax.lax.rsqrt(sq_mean + eps)).astype(out_ref.dtype)

        def _b5_unscaled_vreg(x_ref, out_ref, *, block_m: int, hidden_dim: int, sub_m: int):
            num_slices = block_m // sub_m
            inv_h = 1.0 / float(hidden_dim)
            eps_f32 = float(eps)
            for idx in range(num_slices):
                row_start = idx * sub_m
                x_f32 = x_ref[pl.ds(row_start, sub_m), :].astype(jnp.float32)
                if hidden_dim % 128 == 0 and hidden_dim >= 256:
                    c0 = x_f32[:, 0:128]
                    c1 = x_f32[:, 128:256]
                    acc0 = c0 * c0
                    acc1 = c1 * c1
                    for c in range(256, hidden_dim, 256):
                        ck0 = x_f32[:, c : c + 128]
                        acc0 = acc0 + ck0 * ck0
                        if c + 128 < hidden_dim:
                            ck1 = x_f32[:, c + 128 : c + 256]
                            acc1 = acc1 + ck1 * ck1
                    sum_sq = jnp.sum(acc0 + acc1, axis=-1, keepdims=True)
                else:
                    sum_sq = jnp.sum(x_f32 * x_f32, axis=-1, keepdims=True)
                inv_rms = jax.lax.rsqrt(sum_sq * inv_h + eps_f32)
                out_ref[pl.ds(row_start, sub_m), :] = (x_f32 * inv_rms).astype(out_ref.dtype)

        def _b5_unscaled_jax(x: jax.Array) -> jax.Array:
            rows_x = x.reshape(-1, x.shape[-1])
            n, d = rows_x.shape
            tile = solve_tile_size(n, max_tile=max_tile)
            if use_tpu_vreg_kernel and tile >= 8 and d % 128 == 0:
                sub_m = tile if tile < 16 else min(64, tile)
                if tile >= 16:
                    sub_m = max(16, (sub_m // 16) * 16)
                    while tile % sub_m != 0:
                        sub_m = max(8, sub_m - 8)
                grid_n = n // tile
                p_mode = pl.Buffered(buffer_count=2) if grid_n >= 2 else None
                out = pl.pallas_call(
                    functools.partial(_b5_unscaled_vreg, block_m=tile, hidden_dim=d, sub_m=sub_m),
                    grid=(grid_n,),
                    in_specs=[pl.BlockSpec((tile, d), lambda i: (i, 0), memory_space=pltpu.VMEM, pipeline_mode=p_mode)],
                    out_specs=pl.BlockSpec((tile, d), lambda i: (i, 0), memory_space=pltpu.VMEM, pipeline_mode=p_mode),
                    out_shape=jax.ShapeDtypeStruct(rows_x.shape, rows_x.dtype),
                    compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
                )(rows_x)
                return out.reshape(x.shape)
            out = pl.pallas_call(
                _b5_unscaled_basic,
                grid=(n // tile,),
                in_specs=[pl.BlockSpec((tile, d), lambda i: (i, 0))],
                out_specs=pl.BlockSpec((tile, d), lambda i: (i, 0)),
                out_shape=jax.ShapeDtypeStruct(rows_x.shape, rows_x.dtype),
            )(rows_x)
            return out.reshape(x.shape)

        _b5_unscaled_jax.__annotations__ = {"x": jax.Array, "return": jax.Array}
        idx = len(_B5_OP_CACHE)
        fwd_op = torch.tpu.pallas.jax_op(f"pallas::autokernel_b5_rmsnorm_unscaled_{idx}", _b5_unscaled_jax)
        if hasattr(fwd_op, "register_autograd"):

            def _setup_ctx(ctx, inputs, output):
                (x_in,) = inputs
                ctx.save_for_backward(x_in)

            def _bwd(ctx, grad_out):
                (x_in,) = ctx.saved_tensors
                dx, _ = _pytorch_rmsnorm_bwd(grad_out, x_in, None, eps=eps, fp32_weight_scale=False)
                return dx

            fwd_op.register_autograd(_bwd, setup_context=_setup_ctx)

        _B5_OP_CACHE[key] = fwd_op
    return _B5_OP_CACHE[key]


class _CpuFwdOnlyRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor | None, eps: float, fp32_weight_scale: bool):
        ctx.save_for_backward(x, weight)
        ctx.eps = eps
        ctx.fp32_weight_scale = fp32_weight_scale
        x_f32 = x.to(torch.float32)
        normed = x_f32 * torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
        if weight is None:
            return normed.to(x.dtype)
        if fp32_weight_scale:
            return (normed * weight.to(torch.float32)).to(x.dtype)
        return normed.to(x.dtype) * weight

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, weight = ctx.saved_tensors
        dx, dw = _pytorch_rmsnorm_bwd(grad_out, x, weight, eps=ctx.eps, fp32_weight_scale=ctx.fp32_weight_scale)
        return dx, dw, None, None


class FwdOnlyRMSNorm(nn.Module):
    """`B5` ablation norm: Pallas Mosaic forward on TPU + PyTorch/XLA autograd backward."""

    def __init__(self, orig_norm: nn.Module, max_tile: int = 512, prewarm_tpu: bool | None = None) -> None:
        super().__init__()
        object.__setattr__(self, "_orig_module", orig_norm)
        has_weight = hasattr(orig_norm, "weight") and isinstance(getattr(orig_norm, "weight"), torch.Tensor)
        self.with_scale = bool(getattr(orig_norm, "with_scale", has_weight)) and has_weight
        if self.with_scale:
            self.weight: nn.Parameter | None = orig_norm.weight
        else:
            self.register_parameter("weight", None)
        self.variance_epsilon = float(getattr(orig_norm, "variance_epsilon", getattr(orig_norm, "eps", 1e-6)))
        self.fp32_weight_scale = "gemma4" in orig_norm.__class__.__name__.lower()
        self.max_tile = int(max_tile)
        if prewarm_tpu is None:
            w_t = getattr(orig_norm, "weight", None)
            prewarm_tpu = isinstance(w_t, torch.Tensor) and w_t.device.type == "tpu"
            if not prewarm_tpu:
                prewarm_tpu = "torch_tpu" in sys.modules and _has_tpu_jax_op()
        if prewarm_tpu and _has_tpu_jax_op():
            if self.with_scale:
                _get_or_register_b5_rmsnorm_tpu(
                    eps=self.variance_epsilon,
                    fp32_weight_scale=self.fp32_weight_scale,
                    max_tile=self.max_tile,
                )
            else:
                _get_or_register_b5_rmsnorm_unscaled_tpu(
                    eps=self.variance_epsilon,
                    max_tile=self.max_tile,
                )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        d = hidden_states.shape[-1]
        if hidden_states.device.type == "tpu" and _has_tpu_jax_op() and d % 128 == 0:
            from autokernel.runtime import pad_rows_to_multiple

            orig_shape = hidden_states.shape
            rows = hidden_states.reshape(-1, d)
            rows_pad, orig_rows = pad_rows_to_multiple(rows, multiple=8)
            if self.with_scale and self.weight is not None:
                op = _get_or_register_b5_rmsnorm_tpu(
                    eps=self.variance_epsilon,
                    fp32_weight_scale=self.fp32_weight_scale,
                    max_tile=self.max_tile,
                )
                out_pad = op(rows_pad, self.weight)
            else:
                op = _get_or_register_b5_rmsnorm_unscaled_tpu(
                    eps=self.variance_epsilon,
                    max_tile=self.max_tile,
                )
                out_pad = op(rows_pad)
            return out_pad[:orig_rows].reshape(orig_shape)
        return _CpuFwdOnlyRMSNormFn.apply(
            hidden_states,
            self.weight if self.with_scale else None,
            self.variance_epsilon,
            self.fp32_weight_scale,
        )


def patch_rmsnorm_b5_fwd_only(model: nn.Module, max_tile: int = 512) -> int:
    """Replace candidate RMSNorm submodules with `FwdOnlyRMSNorm` (`B5` ablation)."""
    from autokernel.patcher import _is_rmsnorm_candidate, patch_embedding_pallas_boundary

    targets: list[tuple[nn.Module, str, nn.Module]] = []
    for full_name, mod in model.named_modules():
        if _is_rmsnorm_candidate(mod):
            parts = full_name.split(".")
            parent = model
            for part in parts[:-1]:
                parent = getattr(parent, part)
            targets.append((parent, parts[-1], mod))

    for parent, attr, mod in targets:
        setattr(parent, attr, FwdOnlyRMSNorm(mod, max_tile=max_tile))
    if targets:
        patch_embedding_pallas_boundary(model)
    return len(targets)


def _percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * p
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    return sorted_vals[f] + (k - f) * (sorted_vals[c] - sorted_vals[f])


def compute_paired_stats(
    b1_trials_ms: list[float],
    ak_trials_ms: list[float],
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute paired median/geomean speedup, 95% bootstrap CI, exact Wilcoxon & paired t-test p-values."""
    if len(b1_trials_ms) != len(ak_trials_ms) or not b1_trials_ms:
        raise ValueError("b1_trials_ms and ak_trials_ms must be non-empty and equal length")

    from scipy import stats as sp_stats

    n = len(b1_trials_ms)
    b1_sorted = sorted(float(x) for x in b1_trials_ms)
    ak_sorted = sorted(float(x) for x in ak_trials_ms)
    ratios = [float(b) / float(a) for b, a in zip(b1_trials_ms, ak_trials_ms)]
    diffs = [float(b) - float(a) for b, a in zip(b1_trials_ms, ak_trials_ms)]

    b1_med = float(statistics.median(b1_sorted))
    ak_med = float(statistics.median(ak_sorted))
    b1_iqr = _percentile(b1_sorted, 0.75) - _percentile(b1_sorted, 0.25)
    ak_iqr = _percentile(ak_sorted, 0.75) - _percentile(ak_sorted, 0.25)
    b1_cv = (100.0 * statistics.stdev(b1_sorted) / statistics.mean(b1_sorted)) if n > 1 else 0.0
    ak_cv = (100.0 * statistics.stdev(ak_sorted) / statistics.mean(ak_sorted)) if n > 1 else 0.0

    speedup_med = float(statistics.median(sorted(ratios)))
    speedup_geomean = math.exp(sum(math.log(r) for r in ratios) / n)

    rng = random.Random(seed)
    boot_geomeans: list[float] = []
    for _ in range(n_boot):
        sample = [ratios[rng.randrange(n)] for _ in range(n)]
        boot_geomeans.append(math.exp(sum(math.log(r) for r in sample) / n))
    boot_geomeans.sort()
    ci_low = _percentile(boot_geomeans, 0.025)
    ci_high = _percentile(boot_geomeans, 0.975)

    if all(abs(d) < 1e-12 for d in diffs):
        w_two, w_one, t_two = 1.0, 1.0, 1.0
    else:
        w_two = float(sp_stats.wilcoxon(b1_trials_ms, ak_trials_ms, alternative="two-sided", mode="exact").pvalue)
        alt_one = "greater" if speedup_geomean >= 1.0 else "less"
        w_one = float(sp_stats.wilcoxon(b1_trials_ms, ak_trials_ms, alternative=alt_one, mode="exact").pvalue)
        t_two = float(sp_stats.ttest_rel(b1_trials_ms, ak_trials_ms).pvalue)

    return {
        "n_trials": n,
        "b1_trials_ms": [round(float(x), 4) for x in b1_trials_ms],
        "ak_trials_ms": [round(float(x), 4) for x in ak_trials_ms],
        "pair_speedups": [round(r, 4) for r in ratios],
        "b1_median_ms": round(b1_med, 4),
        "b1_iqr_ms": round(b1_iqr, 4),
        "b1_cv_pct": round(b1_cv, 3),
        "ak_median_ms": round(ak_med, 4),
        "ak_iqr_ms": round(ak_iqr, 4),
        "ak_cv_pct": round(ak_cv, 3),
        "speedup_median": round(speedup_med, 4),
        "speedup_geomean": round(speedup_geomean, 4),
        "ci95_speedup_low": round(ci_low, 4),
        "ci95_speedup_high": round(ci_high, 4),
        "wilcoxon_two_sided_p": round(w_two, 6),
        "wilcoxon_one_sided_p": round(w_one, 6),
        "ttest_two_sided_p": float(f"{t_two:.4e}"),
    }


def compute_logit_parity_metrics(
    logits_ref: torch.Tensor,
    logits_cand: torch.Tensor,
) -> dict[str, float]:
    """Compute max/mean abs diff, exact KL(P_ref || P_cand) in fp32, and top-1 agreement."""
    ref_f32 = logits_ref.detach().to(dtype=torch.float32, device="cpu").reshape(-1, logits_ref.shape[-1])
    cand_f32 = logits_cand.detach().to(dtype=torch.float32, device="cpu").reshape(-1, logits_cand.shape[-1])

    diff = (ref_f32 - cand_f32).abs()
    max_abs = float(diff.max().item())
    mean_abs = float(diff.mean().item())

    log_p = torch.log_softmax(ref_f32, dim=-1)
    log_q = torch.log_softmax(cand_f32, dim=-1)
    p = log_p.exp()
    kl_per_tok = (p * (log_p - log_q)).sum(dim=-1).clamp_min(0.0)
    mean_kl = float(kl_per_tok.mean().item())
    max_kl = float(kl_per_tok.max().item())

    top1_agree = float((ref_f32.argmax(dim=-1) == cand_f32.argmax(dim=-1)).to(torch.float32).mean().item())
    return {
        "max_abs_diff": round(max_abs, 6),
        "mean_abs_diff": round(mean_abs, 6),
        "mean_kl_div": float(f"{mean_kl:.6e}"),
        "max_kl_div": float(f"{max_kl:.6e}"),
        "top1_agreement": round(top1_agree, 6),
    }


def resolve_pack_bos_token_id(tok: Any) -> int | None:
    """Return `bos_token_id` when a tokenizer defines one but omits it from `encode(..., add_special_tokens=True)` (e.g., Gemma-4)."""
    bos_id = getattr(tok, "bos_token_id", None)
    if bos_id is None:
        return None
    bos_int = int(bos_id)
    encode_fn = getattr(tok, "encode", None)
    if callable(encode_fn):
        sample = encode_fn("Hello", add_special_tokens=True)
        if sample and int(sample[0]) == bos_int:
            return None
    return bos_int


def pack_token_ids_into_batches(
    token_lists: list[list[int]],
    batch_size: int,
    seq_len: int,
    max_batches: int,
    bos_token_id: int | None = None,
) -> list[torch.Tensor]:
    """Deterministically concatenate token ID lists and slice into `(batch_size, seq_len)` LongTensors.

    When `bos_token_id` is provided (and `seq_len >= 2`), prepends `bos_token_id` at column 0 of every
    packed sequence row while consuming `seq_len - 1` contiguous stream tokens per row without dropping tokens.
    """
    use_bos = bos_token_id is not None and seq_len >= 2
    row_tokens = (seq_len - 1) if use_bos else seq_len
    flat: list[int] = []
    need = batch_size * row_tokens * max_batches
    while len(flat) < need:
        for seq in token_lists:
            flat.extend(int(t) for t in seq)
            if len(flat) >= need:
                break
        if not token_lists:
            raise ValueError("token_lists must be non-empty")

    batches: list[torch.Tensor] = []
    chunk = batch_size * row_tokens
    for b_idx in range(max_batches):
        seg = flat[b_idx * chunk : (b_idx + 1) * chunk]
        body = torch.tensor(seg, dtype=torch.long).reshape(batch_size, row_tokens)
        if use_bos:
            bos_col = torch.full((batch_size, 1), int(bos_token_id), dtype=torch.long)
            batches.append(torch.cat([bos_col, body], dim=1))
        else:
            batches.append(body)
    return batches


def build_lora_adamw(
    params: list[nn.Parameter],
    lr: float = 2e-4,
    weight_decay: float = 0.01,
    capturable: bool | None = None,
) -> torch.optim.AdamW:
    """Construct `torch.optim.AdamW` with `capturable=True` on accelerators (`tpu`) for `torch.compile`."""
    use_capturable = (bool(params) and params[0].device.type != "cpu") if capturable is None else bool(capturable)
    return torch.optim.AdamW(
        params,
        lr=float(lr),
        weight_decay=float(weight_decay),
        capturable=use_capturable,
        foreach=True,
    )


def run_isolated_tpu_subprocess(cmd: list[str], check: bool = True) -> tuple[int, str, str]:
    """Run one TPU worker command in a dedicated OS session with `TORCH_DEVICE_BACKEND_AUTOLOAD` cleared."""
    import signal
    import subprocess

    child_env = dict(os.environ)
    child_env.pop("TORCH_DEVICE_BACKEND_AUTOLOAD", None)
    proc = subprocess.Popen(
        cmd,
        env=child_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        out, err = proc.communicate()
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    if check and proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, cmd, output=out, stderr=err)
    return proc.returncode, out, err


def exit_cleanly(code: int = 0) -> int:
    """Flush stdio and bypass `torch_tpu` PJRT C++ destructor hangs when `torch_tpu` is loaded."""
    sys.stdout.flush()
    sys.stderr.flush()
    if "torch_tpu" in sys.modules:
        os._exit(int(code))
    return int(code)


def run_entrypoint(main_fn: Callable[[], int]) -> int:
    """Execute `main_fn()` and guarantee clean `os._exit` teardown when `torch_tpu` is loaded, even on error."""
    import traceback

    try:
        rc = int(main_fn() or 0)
    except SystemExit as exc:
        rc = int(exc.code) if isinstance(exc.code, int) else (1 if exc.code else 0)
    except BaseException:
        traceback.print_exc()
        rc = 1
    return exit_cleanly(rc)




