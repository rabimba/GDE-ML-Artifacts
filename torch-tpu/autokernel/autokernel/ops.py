"""Pallas TPU forward + backward (`register_autograd`) operators, compile-clean chunked softcapped CE, and unpadded decode attention."""

from __future__ import annotations

import math
from typing import Any, Callable

import torch
import torch.nn.functional as F

from .runtime import _has_tpu_pallas, pad_rows_to_multiple, solve_tile_size

_PALLAS_OP_CACHE: dict[str, Callable[..., Any]] = {}
_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
_GELU_TANH_COEF = 0.044715


def _get_or_register_pallas_rmsnorm(
    eps: float = 1e-6,
    fp32_weight_scale: bool = False,
    max_tile: int = 512,
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    key = f"rmsnorm_{eps:.1e}_fp32w{int(fp32_weight_scale)}_t{max_tile}"
    if key not in _PALLAS_OP_CACHE:
        import functools
        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl

        try:
            from jax.experimental.pallas import tpu as pltpu
        except Exception:
            pltpu = None

        globals()["jax"] = jax
        use_tpu_vreg_kernel = pltpu is not None and hasattr(pl, "ds") and hasattr(pl, "Buffered")

        def _rmsnorm_kernel_basic(x_ref, w_ref, out_ref):
            x_f32 = x_ref[...].astype(jnp.float32)
            sq_mean = jnp.mean(x_f32 * x_f32, axis=-1, keepdims=True)
            normed_f32 = x_f32 * jax.lax.rsqrt(sq_mean + eps)
            if fp32_weight_scale:
                out_ref[...] = (normed_f32 * w_ref[...].astype(jnp.float32)[None, :]).astype(out_ref.dtype)
            else:
                out_ref[...] = normed_f32.astype(out_ref.dtype) * w_ref[...][None, :]

        def _rmsnorm_kernel_vreg(
            x_ref,
            w_ref,
            out_ref,
            *scratch_refs,
            block_m: int,
            hidden_dim: int,
            sub_m: int,
            h_chunk: int,
        ):
            """TPU-7x tuned VREG-budgeted 2-way 128-lane pre-reduction RMSNorm (slot k01 iter 3, 1D w_ref)."""
            num_slices = block_m // sub_m
            inv_h = 1.0 / float(hidden_dim)
            eps_f32 = float(eps)
            w_f32_ref = scratch_refs[0] if fp32_weight_scale else None
            if fp32_weight_scale and w_f32_ref is not None:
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
                        if fp32_weight_scale and w_f32_ref is not None:
                            w_c = w_f32_ref[pl.ds(c, h_chunk)][None, :]
                            out_c = ((x_c * inv_rms) * w_c).astype(out_ref.dtype)
                        else:
                            w_c = w_ref[pl.ds(c, h_chunk)][None, :]
                            out_c = (x_c * inv_rms).astype(out_ref.dtype) * w_c
                        out_ref[pl.ds(row_start, sub_m), pl.ds(c, h_chunk)] = out_c
                else:
                    if fp32_weight_scale and w_f32_ref is not None:
                        out_val = ((x_f32 * inv_rms) * w_f32_ref[...][None, :]).astype(out_ref.dtype)
                    else:
                        out_val = (x_f32 * inv_rms).astype(out_ref.dtype) * w_ref[...][None, :]
                    out_ref[pl.ds(row_start, sub_m), :] = out_val

        def _rmsnorm_jax(x: jax.Array, w: jax.Array) -> jax.Array:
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
                in_specs = [
                    pl.BlockSpec(
                        block_shape=(tile, d),
                        index_map=lambda i: (i, 0),
                        memory_space=pltpu.VMEM,
                        pipeline_mode=p_mode,
                    ),
                    pl.BlockSpec(
                        block_shape=(d,),
                        index_map=lambda i: (0,),
                        memory_space=pltpu.VMEM,
                    ),
                ]
                out_specs = pl.BlockSpec(
                    block_shape=(tile, d),
                    index_map=lambda i: (i, 0),
                    memory_space=pltpu.VMEM,
                    pipeline_mode=p_mode,
                )
                pallas_kw: dict[str, Any] = {
                    "grid": (grid_n,),
                    "in_specs": in_specs,
                    "out_specs": out_specs,
                    "out_shape": jax.ShapeDtypeStruct(rows_x.shape, rows_x.dtype),
                    "compiler_params": pltpu.CompilerParams(dimension_semantics=("parallel",)),
                }
                if fp32_weight_scale:
                    pallas_kw["scratch_shapes"] = [pltpu.VMEM((d,), jnp.float32)]
                out = pl.pallas_call(
                    functools.partial(
                        _rmsnorm_kernel_vreg,
                        block_m=tile,
                        hidden_dim=d,
                        sub_m=sub_m,
                        h_chunk=h_chunk,
                    ),
                    **pallas_kw,
                )(rows_x, w)
            else:
                out = pl.pallas_call(
                    _rmsnorm_kernel_basic,
                    grid=(n // tile,),
                    in_specs=[
                        pl.BlockSpec((tile, d), lambda i: (i, 0)),
                        pl.BlockSpec((d,), lambda i: (0,)),
                    ],
                    out_specs=pl.BlockSpec((tile, d), lambda i: (i, 0)),
                    out_shape=jax.ShapeDtypeStruct(rows_x.shape, rows_x.dtype),
                )(rows_x, w)
            return out.reshape(x.shape)

        def _rmsnorm_bwd_kernel_basic(dy_ref, x_ref, w_ref, dx_ref, dw_rows_ref):
            dy_f32 = dy_ref[...].astype(jnp.float32)
            x_f32 = x_ref[...].astype(jnp.float32)
            w_f32 = w_ref[...].astype(jnp.float32)[None, :]
            rstd = jax.lax.rsqrt(jnp.mean(x_f32 * x_f32, axis=-1, keepdims=True) + eps)
            normed = x_f32 * rstd
            dy_w = dy_f32 * w_f32
            mean_dot = jnp.mean(dy_w * normed, axis=-1, keepdims=True)
            dx_f32 = rstd * (dy_w - normed * mean_dot)
            dx_ref[...] = dx_f32.astype(dx_ref.dtype)
            dw_rows_ref[...] = dy_f32 * normed

        def _rmsnorm_bwd_kernel_vreg(
            dy_ref, x_ref, w_ref, dx_ref, dw_tile_ref, w_f32_ref, *, block_m: int, hidden_dim: int, sub_m: int
        ):
            """TPU-7x VREG-budgeted RMSNorm backward with (8, D) in-VMEM partial dW reduction (1D w_ref)."""
            num_slices = block_m // sub_m
            inv_h = 1.0 / float(hidden_dim)
            eps_f32 = float(eps)
            w_f32_ref[...] = w_ref[...].astype(jnp.float32)
            w_f32 = w_f32_ref[...][None, :]
            dw_acc = jnp.zeros((8, hidden_dim), dtype=jnp.float32)

            for idx in range(num_slices):
                row_start = idx * sub_m
                dy_f32 = dy_ref[pl.ds(row_start, sub_m), :].astype(jnp.float32)
                x_f32 = x_ref[pl.ds(row_start, sub_m), :].astype(jnp.float32)
                sum_sq = jnp.sum(x_f32 * x_f32, axis=-1, keepdims=True)
                rstd = jax.lax.rsqrt(sum_sq * inv_h + eps_f32)
                normed = x_f32 * rstd
                dy_w = dy_f32 * w_f32
                mean_dot = jnp.sum(dy_w * normed, axis=-1, keepdims=True) * inv_h
                dx_f32 = rstd * (dy_w - normed * mean_dot)
                dx_ref[pl.ds(row_start, sub_m), :] = dx_f32.astype(dx_ref.dtype)
                # Reduce (sub_m, H) -> (8, H) in VMEM via pure sublane-aligned VPU adds
                prod = dy_f32 * normed
                for r8 in range(0, sub_m, 8):
                    dw_acc = dw_acc + prod[r8 : r8 + 8, :]

            dw_tile_ref[...] = dw_acc

        def _rmsnorm_bwd_jax(dy: jax.Array, x: jax.Array, w: jax.Array) -> tuple[jax.Array, jax.Array]:
            rows_dy = dy.reshape(-1, dy.shape[-1])
            rows_x = x.reshape(-1, x.shape[-1])
            n, d = rows_x.shape
            tile = solve_tile_size(n, max_tile=max_tile)
            if use_tpu_vreg_kernel and tile >= 8 and d % 128 == 0:
                if tile < 16:
                    sub_m = tile
                else:
                    sub_m = min(32, tile)
                    sub_m = max(16, (sub_m // 16) * 16)
                    while tile % sub_m != 0:
                        sub_m = max(8, sub_m - 8)
                grid_n = n // tile
                p_mode = pl.Buffered(buffer_count=2) if grid_n >= 2 else None
                dx_rows, dw_tiles = pl.pallas_call(
                    functools.partial(_rmsnorm_bwd_kernel_vreg, block_m=tile, hidden_dim=d, sub_m=sub_m),
                    grid=(grid_n,),
                    in_specs=[
                        pl.BlockSpec((tile, d), lambda i: (i, 0), memory_space=pltpu.VMEM, pipeline_mode=p_mode),
                        pl.BlockSpec((tile, d), lambda i: (i, 0), memory_space=pltpu.VMEM, pipeline_mode=p_mode),
                        pl.BlockSpec((d,), lambda i: (0,), memory_space=pltpu.VMEM),
                    ],
                    out_specs=[
                        pl.BlockSpec((tile, d), lambda i: (i, 0), memory_space=pltpu.VMEM, pipeline_mode=p_mode),
                        pl.BlockSpec((8, d), lambda i: (i, 0), memory_space=pltpu.VMEM, pipeline_mode=p_mode),
                    ],
                    scratch_shapes=[pltpu.VMEM((d,), jnp.float32)],
                    out_shape=[
                        jax.ShapeDtypeStruct(rows_x.shape, rows_x.dtype),
                        jax.ShapeDtypeStruct((grid_n * 8, d), jnp.float32),
                    ],
                    compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
                )(rows_dy, rows_x, w)
                dw = jnp.sum(dw_tiles, axis=0).astype(w.dtype)
                return dx_rows.reshape(x.shape), dw

            dx_rows, dw_rows = pl.pallas_call(
                _rmsnorm_bwd_kernel_basic,
                grid=(n // tile,),
                in_specs=[
                    pl.BlockSpec((tile, d), lambda i: (i, 0)),
                    pl.BlockSpec((tile, d), lambda i: (i, 0)),
                    pl.BlockSpec((d,), lambda i: (0,)),
                ],
                out_specs=[
                    pl.BlockSpec((tile, d), lambda i: (i, 0)),
                    pl.BlockSpec((tile, d), lambda i: (i, 0)),
                ],
                out_shape=[
                    jax.ShapeDtypeStruct(rows_x.shape, rows_x.dtype),
                    jax.ShapeDtypeStruct(rows_x.shape, jnp.float32),
                ],
            )(rows_dy, rows_x, w)
            dw = jnp.sum(dw_rows, axis=0).astype(w.dtype)
            return dx_rows.reshape(x.shape), dw

        _rmsnorm_jax.__annotations__ = {"x": jax.Array, "w": jax.Array, "return": jax.Array}
        _rmsnorm_bwd_jax.__annotations__ = {
            "dy": jax.Array,
            "x": jax.Array,
            "w": jax.Array,
            "return": tuple[jax.Array, jax.Array],
        }
        idx = len(_PALLAS_OP_CACHE)
        fwd_op = torch.tpu.pallas.jax_op(f"pallas::autokernel_rmsnorm_{idx}", _rmsnorm_jax)
        if hasattr(fwd_op, "register_autograd"):
            bwd_op = torch.tpu.pallas.jax_op(f"pallas::autokernel_rmsnorm_bwd_{idx}", _rmsnorm_bwd_jax)

            def _setup_ctx(ctx, inputs, output):
                x_in, w_in = inputs
                ctx.save_for_backward(x_in, w_in)

            def _bwd(ctx, grad_out):
                x_in, w_in = ctx.saved_tensors
                dx, dw = bwd_op(grad_out.contiguous(), x_in, w_in)
                return dx, dw

            fwd_op.register_autograd(_bwd, setup_context=_setup_ctx)

        _PALLAS_OP_CACHE[key] = fwd_op
    return _PALLAS_OP_CACHE[key]


def _get_or_register_pallas_rmsnorm_unscaled(
    eps: float = 1e-6,
    max_tile: int = 512,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Paired fwd+bwd Pallas kernel for unscaled RMSNorm (`Gemma4RMSNorm(with_scale=False)`, e.g. `v_norm`)."""
    key = f"rmsnorm_unscaled_{eps:.1e}_t{max_tile}"
    if key not in _PALLAS_OP_CACHE:
        import functools
        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl

        try:
            from jax.experimental.pallas import tpu as pltpu
        except Exception:
            pltpu = None

        globals()["jax"] = jax
        use_tpu_vreg_kernel = pltpu is not None and hasattr(pl, "ds") and hasattr(pl, "Buffered")

        def _unscaled_kernel(x_ref, out_ref):
            x_f32 = x_ref[...].astype(jnp.float32)
            sq_mean = jnp.mean(x_f32 * x_f32, axis=-1, keepdims=True)
            out_ref[...] = (x_f32 * jax.lax.rsqrt(sq_mean + eps)).astype(out_ref.dtype)

        def _unscaled_kernel_vreg(x_ref, out_ref, *, block_m: int, hidden_dim: int, sub_m: int):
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

        def _unscaled_jax(x: jax.Array) -> jax.Array:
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
                    functools.partial(_unscaled_kernel_vreg, block_m=tile, hidden_dim=d, sub_m=sub_m),
                    grid=(grid_n,),
                    in_specs=[pl.BlockSpec((tile, d), lambda i: (i, 0), memory_space=pltpu.VMEM, pipeline_mode=p_mode)],
                    out_specs=pl.BlockSpec((tile, d), lambda i: (i, 0), memory_space=pltpu.VMEM, pipeline_mode=p_mode),
                    out_shape=jax.ShapeDtypeStruct(rows_x.shape, rows_x.dtype),
                    compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
                )(rows_x)
                return out.reshape(x.shape)
            out = pl.pallas_call(
                _unscaled_kernel,
                grid=(n // tile,),
                in_specs=[pl.BlockSpec((tile, d), lambda i: (i, 0))],
                out_specs=pl.BlockSpec((tile, d), lambda i: (i, 0)),
                out_shape=jax.ShapeDtypeStruct(rows_x.shape, rows_x.dtype),
            )(rows_x)
            return out.reshape(x.shape)

        def _unscaled_bwd_kernel(dy_ref, x_ref, dx_ref):
            dy_f32 = dy_ref[...].astype(jnp.float32)
            x_f32 = x_ref[...].astype(jnp.float32)
            rstd = jax.lax.rsqrt(jnp.mean(x_f32 * x_f32, axis=-1, keepdims=True) + eps)
            normed = x_f32 * rstd
            mean_dot = jnp.mean(dy_f32 * normed, axis=-1, keepdims=True)
            dx_ref[...] = (rstd * (dy_f32 - normed * mean_dot)).astype(dx_ref.dtype)

        def _unscaled_bwd_kernel_vreg(dy_ref, x_ref, dx_ref, *, block_m: int, hidden_dim: int, sub_m: int):
            num_slices = block_m // sub_m
            inv_h = 1.0 / float(hidden_dim)
            eps_f32 = float(eps)
            for idx in range(num_slices):
                row_start = idx * sub_m
                dy_f32 = dy_ref[pl.ds(row_start, sub_m), :].astype(jnp.float32)
                x_f32 = x_ref[pl.ds(row_start, sub_m), :].astype(jnp.float32)
                sum_sq = jnp.sum(x_f32 * x_f32, axis=-1, keepdims=True)
                rstd = jax.lax.rsqrt(sum_sq * inv_h + eps_f32)
                normed = x_f32 * rstd
                mean_dot = jnp.sum(dy_f32 * normed, axis=-1, keepdims=True) * inv_h
                dx_ref[pl.ds(row_start, sub_m), :] = (rstd * (dy_f32 - normed * mean_dot)).astype(dx_ref.dtype)

        def _unscaled_bwd_jax(dy: jax.Array, x: jax.Array) -> jax.Array:
            rows_dy = dy.reshape(-1, dy.shape[-1])
            rows_x = x.reshape(-1, x.shape[-1])
            n, d = rows_x.shape
            tile = solve_tile_size(n, max_tile=max_tile)
            if use_tpu_vreg_kernel and tile >= 8 and d % 128 == 0:
                sub_m = tile if tile < 16 else min(32, tile)
                if tile >= 16:
                    sub_m = max(16, (sub_m // 16) * 16)
                    while tile % sub_m != 0:
                        sub_m = max(8, sub_m - 8)
                grid_n = n // tile
                p_mode = pl.Buffered(buffer_count=2) if grid_n >= 2 else None
                dx_rows = pl.pallas_call(
                    functools.partial(_unscaled_bwd_kernel_vreg, block_m=tile, hidden_dim=d, sub_m=sub_m),
                    grid=(grid_n,),
                    in_specs=[
                        pl.BlockSpec((tile, d), lambda i: (i, 0), memory_space=pltpu.VMEM, pipeline_mode=p_mode),
                        pl.BlockSpec((tile, d), lambda i: (i, 0), memory_space=pltpu.VMEM, pipeline_mode=p_mode),
                    ],
                    out_specs=pl.BlockSpec((tile, d), lambda i: (i, 0), memory_space=pltpu.VMEM, pipeline_mode=p_mode),
                    out_shape=jax.ShapeDtypeStruct(rows_x.shape, rows_x.dtype),
                    compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
                )(rows_dy, rows_x)
                return dx_rows.reshape(x.shape)
            dx_rows = pl.pallas_call(
                _unscaled_bwd_kernel,
                grid=(n // tile,),
                in_specs=[
                    pl.BlockSpec((tile, d), lambda i: (i, 0)),
                    pl.BlockSpec((tile, d), lambda i: (i, 0)),
                ],
                out_specs=pl.BlockSpec((tile, d), lambda i: (i, 0)),
                out_shape=jax.ShapeDtypeStruct(rows_x.shape, rows_x.dtype),
            )(rows_dy, rows_x)
            return dx_rows.reshape(x.shape)

        _unscaled_jax.__annotations__ = {"x": jax.Array, "return": jax.Array}
        _unscaled_bwd_jax.__annotations__ = {"dy": jax.Array, "x": jax.Array, "return": jax.Array}
        idx = len(_PALLAS_OP_CACHE)
        fwd_op = torch.tpu.pallas.jax_op(f"pallas::autokernel_rmsnorm_unscaled_{idx}", _unscaled_jax)
        if hasattr(fwd_op, "register_autograd"):
            bwd_op = torch.tpu.pallas.jax_op(f"pallas::autokernel_rmsnorm_unscaled_bwd_{idx}", _unscaled_bwd_jax)

            def _setup_ctx(ctx, inputs, output):
                (x_in,) = inputs
                ctx.save_for_backward(x_in)

            def _bwd(ctx, grad_out):
                (x_in,) = ctx.saved_tensors
                return bwd_op(grad_out.contiguous(), x_in)

            fwd_op.register_autograd(_bwd, setup_context=_setup_ctx)

        _PALLAS_OP_CACHE[key] = fwd_op
    return _PALLAS_OP_CACHE[key]


def _get_or_register_pallas_res_rmsnorm(
    eps: float = 1e-6,
) -> Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]:
    key = f"res_rmsnorm_{eps:.1e}"
    if key not in _PALLAS_OP_CACHE:
        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl

        globals()["jax"] = jax

        def _res_rmsnorm_kernel(x_ref, res_ref, w_ref, out_ref):
            h_f32 = (x_ref[...] + res_ref[...]).astype(jnp.float32)
            sq_mean = jnp.mean(h_f32 * h_f32, axis=-1, keepdims=True)
            normed = (h_f32 * jax.lax.rsqrt(sq_mean + eps)).astype(out_ref.dtype)
            out_ref[...] = normed * w_ref[...][None, :]

        def _res_rmsnorm_jax(x: jax.Array, res: jax.Array, w: jax.Array) -> jax.Array:
            rows_x = x.reshape(-1, x.shape[-1])
            rows_r = res.reshape(-1, res.shape[-1])
            n, d = rows_x.shape
            tile = solve_tile_size(n, max_tile=512)
            out = pl.pallas_call(
                _res_rmsnorm_kernel,
                grid=(n // tile,),
                in_specs=[
                    pl.BlockSpec((tile, d), lambda i: (i, 0)),
                    pl.BlockSpec((tile, d), lambda i: (i, 0)),
                    pl.BlockSpec((d,), lambda i: (0,)),
                ],
                out_specs=pl.BlockSpec((tile, d), lambda i: (i, 0)),
                out_shape=jax.ShapeDtypeStruct(rows_x.shape, rows_x.dtype),
            )(rows_x, rows_r, w)
            return out.reshape(x.shape)

        def _res_rmsnorm_bwd_kernel(dy_ref, x_ref, res_ref, w_ref, dx_ref, dw_rows_ref):
            dy_f32 = dy_ref[...].astype(jnp.float32)
            h_f32 = (x_ref[...] + res_ref[...]).astype(jnp.float32)
            w_f32 = w_ref[...].astype(jnp.float32)[None, :]
            rstd = jax.lax.rsqrt(jnp.mean(h_f32 * h_f32, axis=-1, keepdims=True) + eps)
            normed = h_f32 * rstd
            dy_w = dy_f32 * w_f32
            mean_dot = jnp.mean(dy_w * normed, axis=-1, keepdims=True)
            dx_f32 = rstd * (dy_w - normed * mean_dot)
            dx_ref[...] = dx_f32.astype(dx_ref.dtype)
            dw_rows_ref[...] = dy_f32 * normed

        def _res_rmsnorm_bwd_jax(
            dy: jax.Array, x: jax.Array, res: jax.Array, w: jax.Array
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            rows_dy = dy.reshape(-1, dy.shape[-1])
            rows_x = x.reshape(-1, x.shape[-1])
            rows_r = res.reshape(-1, res.shape[-1])
            n, d = rows_x.shape
            tile = solve_tile_size(n, max_tile=512)
            dx_rows, dw_rows = pl.pallas_call(
                _res_rmsnorm_bwd_kernel,
                grid=(n // tile,),
                in_specs=[
                    pl.BlockSpec((tile, d), lambda i: (i, 0)),
                    pl.BlockSpec((tile, d), lambda i: (i, 0)),
                    pl.BlockSpec((tile, d), lambda i: (i, 0)),
                    pl.BlockSpec((d,), lambda i: (0,)),
                ],
                out_specs=[
                    pl.BlockSpec((tile, d), lambda i: (i, 0)),
                    pl.BlockSpec((tile, d), lambda i: (i, 0)),
                ],
                out_shape=[
                    jax.ShapeDtypeStruct(rows_x.shape, rows_x.dtype),
                    jax.ShapeDtypeStruct(rows_x.shape, jnp.float32),
                ],
            )(rows_dy, rows_x, rows_r, w)
            dw = jnp.sum(dw_rows, axis=0).astype(w.dtype)
            dx_shaped = dx_rows.reshape(x.shape)
            return dx_shaped, dx_shaped, dw

        _res_rmsnorm_jax.__annotations__ = {
            "x": jax.Array,
            "res": jax.Array,
            "w": jax.Array,
            "return": jax.Array,
        }
        _res_rmsnorm_bwd_jax.__annotations__ = {
            "dy": jax.Array,
            "x": jax.Array,
            "res": jax.Array,
            "w": jax.Array,
            "return": tuple[jax.Array, jax.Array, jax.Array],
        }
        idx = len(_PALLAS_OP_CACHE)
        fwd_op = torch.tpu.pallas.jax_op(f"pallas::autokernel_res_rmsnorm_{idx}", _res_rmsnorm_jax)
        if hasattr(fwd_op, "register_autograd"):
            bwd_op = torch.tpu.pallas.jax_op(f"pallas::autokernel_res_rmsnorm_bwd_{idx}", _res_rmsnorm_bwd_jax)

            def _setup_ctx(ctx, inputs, output):
                x_in, res_in, w_in = inputs
                ctx.save_for_backward(x_in, res_in, w_in)

            def _bwd(ctx, grad_out):
                x_in, res_in, w_in = ctx.saved_tensors
                dx, dres, dw = bwd_op(grad_out.contiguous(), x_in, res_in, w_in)
                return dx, dres, dw

            fwd_op.register_autograd(_bwd, setup_context=_setup_ctx)

        _PALLAS_OP_CACHE[key] = fwd_op
    return _PALLAS_OP_CACHE[key]


def _solve_col_tile(d: int, max_col: int = 2048) -> int:
    """Choose a 128-lane-aligned column tile `<= max_col` that evenly divides `d` to prevent VMEM OOM on wide MLPs."""
    if d <= max_col:
        return d
    start_128 = (min(d, max_col) // 128) * 128
    for c in range(start_128, 127, -128):
        if d % c == 0:
            return c
    for c in range(min(d, max_col), 0, -1):
        if d % c == 0:
            return c
    return d


def _get_or_register_pallas_swiglu() -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    key = "swiglu"
    if key not in _PALLAS_OP_CACHE:
        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl

        globals()["jax"] = jax

        def _swiglu_kernel(gate_ref, up_ref, out_ref):
            g_f32 = gate_ref[...].astype(jnp.float32)
            silu_g = (g_f32 * jax.lax.logistic(g_f32)).astype(out_ref.dtype)
            out_ref[...] = silu_g * up_ref[...]

        def _swiglu_jax(gate: jax.Array, up: jax.Array) -> jax.Array:
            rows_g = gate.reshape(-1, gate.shape[-1])
            rows_u = up.reshape(-1, up.shape[-1])
            n, d = rows_g.shape
            tile = solve_tile_size(n, max_tile=256)
            col_tile = _solve_col_tile(d, max_col=2048)
            if col_tile < d:
                grid = (n // tile, d // col_tile)
                spec = pl.BlockSpec((tile, col_tile), lambda i, j: (i, j))
            else:
                grid = (n // tile,)
                spec = pl.BlockSpec((tile, d), lambda i: (i, 0))
            out = pl.pallas_call(
                _swiglu_kernel,
                grid=grid,
                in_specs=[spec, spec],
                out_specs=spec,
                out_shape=jax.ShapeDtypeStruct(rows_g.shape, rows_g.dtype),
            )(rows_g, rows_u)
            return out.reshape(gate.shape)

        def _swiglu_bwd_kernel(dy_ref, gate_ref, up_ref, dgate_ref, dup_ref):
            dy_f32 = dy_ref[...].astype(jnp.float32)
            g_f32 = gate_ref[...].astype(jnp.float32)
            u_f32 = up_ref[...].astype(jnp.float32)
            sig = jax.lax.logistic(g_f32)
            silu_g = g_f32 * sig
            dsilu = sig * (1.0 + g_f32 * (1.0 - sig))
            dup_ref[...] = (dy_f32 * silu_g).astype(dup_ref.dtype)
            dgate_ref[...] = (dy_f32 * u_f32 * dsilu).astype(dgate_ref.dtype)

        def _swiglu_bwd_jax(dy: jax.Array, gate: jax.Array, up: jax.Array) -> tuple[jax.Array, jax.Array]:
            rows_dy = dy.reshape(-1, dy.shape[-1])
            rows_g = gate.reshape(-1, gate.shape[-1])
            rows_u = up.reshape(-1, up.shape[-1])
            n, d = rows_g.shape
            tile = solve_tile_size(n, max_tile=256)
            col_tile = _solve_col_tile(d, max_col=2048)
            if col_tile < d:
                grid = (n // tile, d // col_tile)
                spec = pl.BlockSpec((tile, col_tile), lambda i, j: (i, j))
            else:
                grid = (n // tile,)
                spec = pl.BlockSpec((tile, d), lambda i: (i, 0))
            dgate_rows, dup_rows = pl.pallas_call(
                _swiglu_bwd_kernel,
                grid=grid,
                in_specs=[spec, spec, spec],
                out_specs=[spec, spec],
                out_shape=[
                    jax.ShapeDtypeStruct(rows_g.shape, rows_g.dtype),
                    jax.ShapeDtypeStruct(rows_u.shape, rows_u.dtype),
                ],
            )(rows_dy, rows_g, rows_u)
            return dgate_rows.reshape(gate.shape), dup_rows.reshape(up.shape)

        _swiglu_jax.__annotations__ = {"gate": jax.Array, "up": jax.Array, "return": jax.Array}
        _swiglu_bwd_jax.__annotations__ = {
            "dy": jax.Array,
            "gate": jax.Array,
            "up": jax.Array,
            "return": tuple[jax.Array, jax.Array],
        }
        fwd_op = torch.tpu.pallas.jax_op("pallas::autokernel_swiglu", _swiglu_jax)
        if hasattr(fwd_op, "register_autograd"):
            bwd_op = torch.tpu.pallas.jax_op("pallas::autokernel_swiglu_bwd", _swiglu_bwd_jax)

            def _setup_ctx(ctx, inputs, output):
                gate_in, up_in = inputs
                ctx.save_for_backward(gate_in, up_in)

            def _bwd(ctx, grad_out):
                gate_in, up_in = ctx.saved_tensors
                dgate, dup = bwd_op(grad_out.contiguous(), gate_in, up_in)
                return dgate, dup

            fwd_op.register_autograd(_bwd, setup_context=_setup_ctx)

        _PALLAS_OP_CACHE[key] = fwd_op
    return _PALLAS_OP_CACHE[key]


def _get_or_register_pallas_geglu() -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Paired fwd+bwd Pallas kernel for GeGLU (`gelu_pytorch_tanh(gate) * up`, Gemma-4 MLP)."""
    key = "geglu"
    if key not in _PALLAS_OP_CACHE:
        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl

        globals()["jax"] = jax

        def _geglu_kernel(gate_ref, up_ref, out_ref):
            g = gate_ref[...].astype(jnp.float32)
            inner = _SQRT_2_OVER_PI * (g + _GELU_TANH_COEF * g * g * g)
            gelu_g = 0.5 * g * (1.0 + jnp.tanh(inner))
            out_ref[...] = gelu_g.astype(out_ref.dtype) * up_ref[...]

        def _geglu_jax(gate: jax.Array, up: jax.Array) -> jax.Array:
            rows_g = gate.reshape(-1, gate.shape[-1])
            rows_u = up.reshape(-1, up.shape[-1])
            n, d = rows_g.shape
            tile = solve_tile_size(n, max_tile=256)
            col_tile = _solve_col_tile(d, max_col=2048)
            if col_tile < d:
                grid = (n // tile, d // col_tile)
                spec = pl.BlockSpec((tile, col_tile), lambda i, j: (i, j))
            else:
                grid = (n // tile,)
                spec = pl.BlockSpec((tile, d), lambda i: (i, 0))
            out = pl.pallas_call(
                _geglu_kernel,
                grid=grid,
                in_specs=[spec, spec],
                out_specs=spec,
                out_shape=jax.ShapeDtypeStruct(rows_g.shape, rows_g.dtype),
            )(rows_g, rows_u)
            return out.reshape(gate.shape)

        def _geglu_bwd_kernel(dy_ref, gate_ref, up_ref, dgate_ref, dup_ref):
            dy = dy_ref[...].astype(jnp.float32)
            g = gate_ref[...].astype(jnp.float32)
            u = up_ref[...].astype(jnp.float32)
            g2 = g * g
            inner = _SQRT_2_OVER_PI * (g + _GELU_TANH_COEF * g * g2)
            t = jnp.tanh(inner)
            gelu_g = 0.5 * g * (1.0 + t)
            dgelu = 0.5 * (1.0 + t) + 0.5 * g * (1.0 - t * t) * _SQRT_2_OVER_PI * (
                1.0 + 3.0 * _GELU_TANH_COEF * g2
            )
            dup_ref[...] = (dy * gelu_g).astype(dup_ref.dtype)
            dgate_ref[...] = (dy * u * dgelu).astype(dgate_ref.dtype)

        def _geglu_bwd_jax(dy: jax.Array, gate: jax.Array, up: jax.Array) -> tuple[jax.Array, jax.Array]:
            rows_dy = dy.reshape(-1, dy.shape[-1])
            rows_g = gate.reshape(-1, gate.shape[-1])
            rows_u = up.reshape(-1, up.shape[-1])
            n, d = rows_g.shape
            tile = solve_tile_size(n, max_tile=256)
            col_tile = _solve_col_tile(d, max_col=2048)
            if col_tile < d:
                grid = (n // tile, d // col_tile)
                spec = pl.BlockSpec((tile, col_tile), lambda i, j: (i, j))
            else:
                grid = (n // tile,)
                spec = pl.BlockSpec((tile, d), lambda i: (i, 0))
            dgate_rows, dup_rows = pl.pallas_call(
                _geglu_bwd_kernel,
                grid=grid,
                in_specs=[spec, spec, spec],
                out_specs=[spec, spec],
                out_shape=[
                    jax.ShapeDtypeStruct(rows_g.shape, rows_g.dtype),
                    jax.ShapeDtypeStruct(rows_u.shape, rows_u.dtype),
                ],
            )(rows_dy, rows_g, rows_u)
            return dgate_rows.reshape(gate.shape), dup_rows.reshape(up.shape)

        _geglu_jax.__annotations__ = {"gate": jax.Array, "up": jax.Array, "return": jax.Array}
        _geglu_bwd_jax.__annotations__ = {
            "dy": jax.Array,
            "gate": jax.Array,
            "up": jax.Array,
            "return": tuple[jax.Array, jax.Array],
        }
        fwd_op = torch.tpu.pallas.jax_op("pallas::autokernel_geglu", _geglu_jax)
        if hasattr(fwd_op, "register_autograd"):
            bwd_op = torch.tpu.pallas.jax_op("pallas::autokernel_geglu_bwd", _geglu_bwd_jax)

            def _setup_ctx(ctx, inputs, output):
                gate_in, up_in = inputs
                ctx.save_for_backward(gate_in, up_in)

            def _bwd(ctx, grad_out):
                gate_in, up_in = ctx.saved_tensors
                dgate, dup = bwd_op(grad_out.contiguous(), gate_in, up_in)
                return dgate, dup

            fwd_op.register_autograd(_bwd, setup_context=_setup_ctx)

        _PALLAS_OP_CACHE[key] = fwd_op
    return _PALLAS_OP_CACHE[key]


def _choose_vocab_chunks(vocab_size: int, max_vocab_chunk: int = 32768) -> int:
    """Pick an exact divisor chunk count for zero-copy vocab-chunked online-LSE scan."""
    if vocab_size <= max_vocab_chunk:
        return 1
    target = (vocab_size + max_vocab_chunk - 1) // max_vocab_chunk
    best = None
    for c in (2, 4, 8, 16, 32):
        if vocab_size % c == 0 and c >= target and (vocab_size // c) >= 128:
            best = c
            break
    if best is not None:
        return best
    for c in (16, 8, 4, 2):
        if vocab_size % c == 0:
            return c
    return 1


def _get_or_register_jax_scan_linear_ce(
    ignore_index: int = -100,
    chunk_tokens: int = 128,
    softcap: float | None = None,
    reduction: str = "mean",
    vocab_chunk_size: int = 32768,
    compute_dw: bool = True,
) -> Callable[[torch.Tensor, torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """Compile-clean vocab-chunked online-LSE `jax.lax.scan` softcapped Linear+CE with exact `register_autograd`.

    Why vocab-chunked instead of token-chunked on TPU:
    When `V * H >> N * H` (e.g. `262144 * 1536 = 805 MiB` vs `1024 * 1536 = 3 MiB`), token-chunking reloads `W`
    and carries a `1.61 GiB` FP32 `dW` accumulator across every scan step (`~45 GB` HBM traffic). Vocab-chunked
    online-LSE reads each `W_v` slice once, emits `dW_v` once as scan output (or skips `dW` entirely when `W` is
    frozen as in LoRA), carries only the `6 MiB` VMEM-resident `dH` accumulator, and reuses the saved `4 KiB`
    `lse` vector for a single-pass backward without full `[N, V]` logits.
    """
    cap_tag = "none" if softcap is None else f"{float(softcap):.4f}".replace(".", "p")
    key = f"scan_vlce_ign{ignore_index}_vc{vocab_chunk_size}_cap{cap_tag}_{reduction}_dw{int(compute_dw)}"
    if key not in _PALLAS_OP_CACHE:
        import jax
        import jax.numpy as jnp

        globals()["jax"] = jax
        cap_val = float(softcap) if softcap is not None else None
        max_vc = max(128, int(vocab_chunk_size))
        want_dw = bool(compute_dw)

        def _fwd_jax(
            hidden: jax.Array,
            weight: jax.Array,
            labels: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            n_rows, h_dim = hidden.shape
            v_dim = weight.shape[0]
            n_chunks = _choose_vocab_chunks(v_dim, max_vc)
            v_chunk = v_dim // n_chunks
            w_chunks = weight.reshape(n_chunks, v_chunk, h_dim)
            chunk_ids = jnp.arange(n_chunks, dtype=jnp.int32)
            valid = labels != ignore_index

            def _scan_fwd(carry, xs):
                m_acc, l_acc, tgt_acc = carry
                w_c, k = xs
                v_start = k * v_chunk
                z = jnp.dot(hidden, w_c.T, preferred_element_type=jnp.float32)
                logits = jnp.tanh(z / cap_val) * cap_val if cap_val is not None else z
                m_c = jnp.max(logits, axis=-1)
                m_new = jnp.maximum(m_acc, m_c)
                l_new = l_acc * jnp.exp(m_acc - m_new) + jnp.sum(
                    jnp.exp(logits - m_new[:, None]), axis=-1
                )
                local_y = labels - v_start
                in_chunk = valid & (local_y >= 0) & (local_y < v_chunk)
                safe_y = jnp.where(in_chunk, local_y, 0)
                picked = jnp.take_along_axis(logits, safe_y[:, None], axis=-1).squeeze(-1)
                tgt_new = jnp.where(in_chunk, picked, tgt_acc)
                return (m_new, l_new, tgt_new), None

            init_carry = (
                jnp.full((n_rows,), -jnp.inf, dtype=jnp.float32),
                jnp.zeros((n_rows,), dtype=jnp.float32),
                jnp.zeros((n_rows,), dtype=jnp.float32),
            )
            (m_final, l_final, target_logit), _ = jax.lax.scan(
                _scan_fwd, init_carry, (w_chunks, chunk_ids)
            )
            lse = m_final + jnp.log(l_final)
            total_loss = jnp.sum(jnp.where(valid, lse - target_logit, 0.0))
            total_valid = jnp.sum(valid.astype(jnp.float32))
            val = total_loss / jnp.maximum(total_valid, 1.0) if reduction == "mean" else total_loss
            return jnp.reshape(val, (1,)), lse

        def _bwd_jax_with_dw(
            grad_out: jax.Array,
            hidden: jax.Array,
            weight: jax.Array,
            labels: jax.Array,
            lse: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            n_rows, h_dim = hidden.shape
            v_dim = weight.shape[0]
            n_chunks = _choose_vocab_chunks(v_dim, max_vc)
            v_chunk = v_dim // n_chunks
            w_chunks = weight.reshape(n_chunks, v_chunk, h_dim)
            chunk_ids = jnp.arange(n_chunks, dtype=jnp.int32)
            valid = labels != ignore_index
            valid_total = jnp.sum(valid.astype(jnp.float32))
            scale = jnp.reshape(grad_out, (1,))[0].astype(jnp.float32)
            if reduction == "mean":
                scale = scale / jnp.maximum(valid_total, 1.0)
            tok_scale = (valid.astype(jnp.float32) * scale)[:, None]
            col_idx = jnp.arange(v_chunk, dtype=jnp.int32)[None, :]
            valid_col = valid[:, None]

            def _scan_bwd(dh_acc, xs):
                w_c, k = xs
                v_start = k * v_chunk
                z = jnp.dot(hidden, w_c.T, preferred_element_type=jnp.float32)
                if cap_val is not None:
                    u = jnp.tanh(z / cap_val)
                    logits = u * cap_val
                else:
                    u = None
                    logits = z
                probs = jnp.exp(logits - lse[:, None])
                local_y = (labels - v_start)[:, None]
                is_tgt = (col_idx == local_y) & valid_col
                dlogits = (probs - is_tgt.astype(jnp.float32)) * tok_scale
                dz = dlogits * (1.0 - u * u) if cap_val is not None else dlogits
                dz_cast = dz.astype(hidden.dtype)
                dh_c = jnp.dot(dz_cast, w_c, preferred_element_type=jnp.float32)
                dw_c = jnp.dot(dz_cast.T, hidden, preferred_element_type=jnp.float32).astype(weight.dtype)
                return dh_acc + dh_c, dw_c

            dh_f32, dw_chunks = jax.lax.scan(
                _scan_bwd,
                jnp.zeros((n_rows, h_dim), dtype=jnp.float32),
                (w_chunks, chunk_ids),
            )
            return dh_f32.astype(hidden.dtype), dw_chunks.reshape(weight.shape)

        def _bwd_jax_dh_only(
            grad_out: jax.Array,
            hidden: jax.Array,
            weight: jax.Array,
            labels: jax.Array,
            lse: jax.Array,
        ) -> jax.Array:
            n_rows, h_dim = hidden.shape
            v_dim = weight.shape[0]
            n_chunks = _choose_vocab_chunks(v_dim, max_vc)
            v_chunk = v_dim // n_chunks
            w_chunks = weight.reshape(n_chunks, v_chunk, h_dim)
            chunk_ids = jnp.arange(n_chunks, dtype=jnp.int32)
            valid = labels != ignore_index
            valid_total = jnp.sum(valid.astype(jnp.float32))
            scale = jnp.reshape(grad_out, (1,))[0].astype(jnp.float32)
            if reduction == "mean":
                scale = scale / jnp.maximum(valid_total, 1.0)
            tok_scale = (valid.astype(jnp.float32) * scale)[:, None]
            col_idx = jnp.arange(v_chunk, dtype=jnp.int32)[None, :]
            valid_col = valid[:, None]

            def _scan_bwd(dh_acc, xs):
                w_c, k = xs
                v_start = k * v_chunk
                z = jnp.dot(hidden, w_c.T, preferred_element_type=jnp.float32)
                if cap_val is not None:
                    u = jnp.tanh(z / cap_val)
                    logits = u * cap_val
                else:
                    u = None
                    logits = z
                probs = jnp.exp(logits - lse[:, None])
                local_y = (labels - v_start)[:, None]
                is_tgt = (col_idx == local_y) & valid_col
                dlogits = (probs - is_tgt.astype(jnp.float32)) * tok_scale
                dz = dlogits * (1.0 - u * u) if cap_val is not None else dlogits
                dz_cast = dz.astype(hidden.dtype)
                dh_c = jnp.dot(dz_cast, w_c, preferred_element_type=jnp.float32)
                return dh_acc + dh_c, None

            dh_f32, _ = jax.lax.scan(
                _scan_bwd,
                jnp.zeros((n_rows, h_dim), dtype=jnp.float32),
                (w_chunks, chunk_ids),
            )
            return dh_f32.astype(hidden.dtype)

        _fwd_jax.__annotations__ = {
            "hidden": jax.Array,
            "weight": jax.Array,
            "labels": jax.Array,
            "return": tuple[jax.Array, jax.Array],
        }
        idx = len(_PALLAS_OP_CACHE)
        fwd_op = torch.tpu.pallas.jax_op(f"pallas::autokernel_scan_lce_{idx}", _fwd_jax)
        if hasattr(fwd_op, "register_autograd"):
            if want_dw:
                _bwd_jax_with_dw.__annotations__ = {
                    "grad_out": jax.Array,
                    "hidden": jax.Array,
                    "weight": jax.Array,
                    "labels": jax.Array,
                    "lse": jax.Array,
                    "return": tuple[jax.Array, jax.Array],
                }
                bwd_op = torch.tpu.pallas.jax_op(f"pallas::autokernel_scan_lce_bwd_{idx}", _bwd_jax_with_dw)

                def _setup_ctx(ctx, inputs, output):
                    h_in, w_in, y_in = inputs
                    _, lse_out = output
                    ctx.save_for_backward(h_in, w_in, y_in, lse_out)

                def _bwd(ctx, grad_loss, _grad_lse):
                    h_in, w_in, y_in, lse_saved = ctx.saved_tensors
                    dh, dw = bwd_op(grad_loss, h_in, w_in, y_in, lse_saved)
                    return dh, dw, None

                fwd_op.register_autograd(_bwd, setup_context=_setup_ctx)
            else:
                _bwd_jax_dh_only.__annotations__ = {
                    "grad_out": jax.Array,
                    "hidden": jax.Array,
                    "weight": jax.Array,
                    "labels": jax.Array,
                    "lse": jax.Array,
                    "return": jax.Array,
                }
                bwd_op = torch.tpu.pallas.jax_op(f"pallas::autokernel_scan_lce_bwd_{idx}", _bwd_jax_dh_only)

                def _setup_ctx(ctx, inputs, output):
                    h_in, w_in, y_in = inputs
                    _, lse_out = output
                    ctx.save_for_backward(h_in, w_in, y_in, lse_out)

                def _bwd(ctx, grad_loss, _grad_lse):
                    h_in, w_in, y_in, lse_saved = ctx.saved_tensors
                    dh = bwd_op(grad_loss, h_in, w_in, y_in, lse_saved)
                    return dh, None, None

                fwd_op.register_autograd(_bwd, setup_context=_setup_ctx)

        _PALLAS_OP_CACHE[key] = fwd_op
    return _PALLAS_OP_CACHE[key]


def fused_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor | None = None,
    eps: float = 1e-6,
    fp32_weight_scale: bool = False,
    max_tile: int = 512,
) -> torch.Tensor:
    """Compute RMSNorm in on-chip VMEM via Pallas on TPU (supports scaled and unscaled `v_norm` + autograd)."""
    d = x.shape[-1]
    if _has_tpu_pallas(x) and d % 128 == 0:
        orig_shape = x.shape
        x_2d = x.reshape(-1, d)
        padded_x, orig_rows = pad_rows_to_multiple(x_2d, multiple=8)
        if weight is None:
            op = _get_or_register_pallas_rmsnorm_unscaled(eps=eps, max_tile=max_tile)
            padded_out = op(padded_x)
        else:
            op = _get_or_register_pallas_rmsnorm(
                eps=eps,
                fp32_weight_scale=fp32_weight_scale,
                max_tile=max_tile,
            )
            padded_out = op(padded_x, weight)
        return padded_out[:orig_rows].reshape(orig_shape)
    orig_dtype = x.dtype
    x_f32 = x.to(torch.float32)
    var = x_f32.pow(2).mean(-1, keepdim=True)
    normed = x_f32 * torch.rsqrt(var + eps)
    if weight is None:
        return normed.to(orig_dtype)
    if fp32_weight_scale:
        return (normed * weight.to(torch.float32)).to(orig_dtype)
    return weight * normed.to(orig_dtype)


def fused_res_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute fused Residual Add + RMSNorm in on-chip VMEM via Pallas on TPU."""
    d = x.shape[-1]
    if _has_tpu_pallas(x) and d % 128 == 0:
        orig_shape = x.shape
        x_2d = x.reshape(-1, d)
        r_2d = residual.reshape(-1, d)
        padded_x, orig_rows = pad_rows_to_multiple(x_2d, multiple=8)
        padded_r, _ = pad_rows_to_multiple(r_2d, multiple=8)
        op = _get_or_register_pallas_res_rmsnorm(eps=eps)
        padded_out = op(padded_x, padded_r, weight)
        return padded_out[:orig_rows].reshape(orig_shape)
    h = x + residual
    orig_dtype = h.dtype
    h_f32 = h.to(torch.float32)
    var = h_f32.pow(2).mean(-1, keepdim=True)
    normed = h_f32 * torch.rsqrt(var + eps)
    return weight * normed.to(orig_dtype)


def fused_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Compute fused SwiGLU (`silu(gate) * up`) in on-chip VMEM via Pallas on TPU."""
    d = gate.shape[-1]
    if _has_tpu_pallas(gate) and d % 128 == 0:
        orig_shape = gate.shape
        g_2d = gate.reshape(-1, d)
        u_2d = up.reshape(-1, d)
        padded_g, orig_rows = pad_rows_to_multiple(g_2d, multiple=8)
        padded_u, _ = pad_rows_to_multiple(u_2d, multiple=8)
        op = _get_or_register_pallas_swiglu()
        padded_out = op(padded_g, padded_u)
        return padded_out[:orig_rows].reshape(orig_shape)
    orig_dtype = gate.dtype
    g_f32 = gate.to(torch.float32)
    silu_g = F.silu(g_f32).to(orig_dtype)
    return silu_g * up


def fused_geglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Compute fused GeGLU (`gelu_pytorch_tanh(gate) * up`) in on-chip VMEM via Pallas on TPU."""
    d = gate.shape[-1]
    if _has_tpu_pallas(gate) and d % 128 == 0:
        orig_shape = gate.shape
        g_2d = gate.reshape(-1, d)
        u_2d = up.reshape(-1, d)
        padded_g, orig_rows = pad_rows_to_multiple(g_2d, multiple=8)
        padded_u, _ = pad_rows_to_multiple(u_2d, multiple=8)
        op = _get_or_register_pallas_geglu()
        padded_out = op(padded_g, padded_u)
        return padded_out[:orig_rows].reshape(orig_shape)
    orig_dtype = gate.dtype
    g_f32 = gate.to(torch.float32)
    gelu_g = F.gelu(g_f32, approximate="tanh").to(orig_dtype)
    return gelu_g * up


def unpadded_decode_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    scaling: float | None = None,
) -> torch.Tensor:
    """GQA-grouped unpadded decode attention bypassing `128x` Mosaic FlashAttention padding on short `Q < 128`.

    Parameters
    ----------
    query:
        `[B, H_q, Q, D]`
    key:
        `[B, H_kv, K, D]`
    value:
        `[B, H_kv, K, D]`
    attention_mask:
        Optional additive float mask `[B, 1, Q, K]` or broadcastable boolean/float mask.
    scaling:
        Scale factor applied to `Q @ K^T` (defaults to `1 / sqrt(D)`).

    Returns
    -------
    torch.Tensor
        Attention output in `[B, Q, H_q, D]` layout matching Hugging Face `sdpa_attention_forward`.
    """
    bsz, n_q_heads, q_len, head_dim = query.shape
    n_kv_heads = key.shape[1]
    kv_len = key.shape[2]
    scale = (1.0 / math.sqrt(head_dim)) if scaling is None else float(scaling)

    if n_q_heads != n_kv_heads and n_q_heads % n_kv_heads == 0:
        n_groups = n_q_heads // n_kv_heads
        q_grouped = query.reshape(bsz, n_kv_heads, n_groups, q_len, head_dim)
        # Zero-copy GQA einsum: avoids materializing 4x repeat_kv copies in HBM
        scores = torch.einsum("bhgqd,bhkd->bhgqk", q_grouped, key) * scale
        if attention_mask is not None:
            mask = attention_mask[:, :, :, :kv_len]
            if mask.ndim == 4:
                mask = mask.unsqueeze(2)
            if mask.dtype == torch.bool:
                scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
            else:
                scores = scores + mask
        probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
        out = torch.einsum("bhgqk,bhkd->bhgqd", probs, value)
        return out.reshape(bsz, n_q_heads, q_len, head_dim).transpose(1, 2).contiguous()

    scores = torch.matmul(query, key.transpose(-1, -2)) * scale
    if attention_mask is not None:
        mask = attention_mask[:, :, :, :kv_len]
        if mask.dtype == torch.bool:
            scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        else:
            scores = scores + mask
    probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
    out = torch.matmul(probs, value)
    return out.transpose(1, 2).contiguous()


class _ChunkedFusedLinearCEFn(torch.autograd.Function):
    """Memory-efficient vocabulary-chunked Linear + optional Softcap + CrossEntropy (CPU & eager fallback)."""

    @staticmethod
    def forward(
        ctx: Any,
        hidden_2d: torch.Tensor,
        weight: torch.Tensor,
        labels_1d: torch.Tensor,
        ignore_index: int,
        chunk_tokens: int,
        reduction: str,
        softcap: float | None,
    ) -> torch.Tensor:
        valid_mask = labels_1d != ignore_index
        n_valid_tensor = valid_mask.sum()
        n_valid = int(n_valid_tensor.item())

        ctx.save_for_backward(hidden_2d, weight, labels_1d)
        ctx.ignore_index = ignore_index
        ctx.chunk_tokens = max(1, int(chunk_tokens))
        ctx.reduction = reduction
        ctx.softcap = float(softcap) if softcap is not None else None
        ctx.n_valid = n_valid

        if n_valid == 0:
            return hidden_2d.sum() * 0.0

        total_loss = torch.zeros((), dtype=torch.float32, device=hidden_2d.device)
        n_rows = hidden_2d.shape[0]
        w_f32_t = weight.to(torch.float32).t()
        cap = ctx.softcap

        for start in range(0, n_rows, ctx.chunk_tokens):
            end = min(start + ctx.chunk_tokens, n_rows)
            lbl_c = labels_1d[start:end]
            if not (lbl_c != ignore_index).any():
                continue
            h_c = hidden_2d[start:end].to(torch.float32)
            logits_c = h_c @ w_f32_t
            if cap is not None:
                logits_c = torch.tanh(logits_c / cap) * cap
            loss_c = F.cross_entropy(logits_c, lbl_c, ignore_index=ignore_index, reduction="sum")
            total_loss = total_loss + loss_c

        if reduction == "mean":
            total_loss = total_loss / float(n_valid)
        return total_loss

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        hidden_2d, weight, labels_1d = ctx.saved_tensors
        n_valid = ctx.n_valid
        if n_valid == 0:
            return (
                torch.zeros_like(hidden_2d),
                torch.zeros_like(weight),
                None,
                None,
                None,
                None,
                None,
            )

        ignore_index = ctx.ignore_index
        chunk_tokens = ctx.chunk_tokens
        cap = ctx.softcap
        scale = float(grad_output.to(torch.float32).item())
        if ctx.reduction == "mean":
            scale = scale / float(n_valid)

        n_rows, h_dim = hidden_2d.shape
        vocab_size = weight.shape[0]
        grad_h_f32 = torch.zeros((n_rows, h_dim), dtype=torch.float32, device=hidden_2d.device)
        grad_w_f32 = torch.zeros((vocab_size, h_dim), dtype=torch.float32, device=weight.device)
        w_f32 = weight.to(torch.float32)
        w_f32_t = w_f32.t()

        for start in range(0, n_rows, chunk_tokens):
            end = min(start + chunk_tokens, n_rows)
            lbl_c = labels_1d[start:end]
            valid_c = lbl_c != ignore_index
            if not valid_c.any():
                continue
            h_c = hidden_2d[start:end].to(torch.float32)
            z_c = h_c @ w_f32_t
            if cap is not None:
                u_c = torch.tanh(z_c / cap)
                logits_c = u_c * cap
            else:
                u_c = None
                logits_c = z_c
            probs_c = F.softmax(logits_c, dim=-1)
            safe_lbl = torch.where(valid_c, lbl_c, torch.zeros_like(lbl_c))
            probs_c.scatter_add_(
                1,
                safe_lbl.unsqueeze(1),
                (-valid_c.to(torch.float32)).unsqueeze(1),
            )
            dlogits_c = probs_c * valid_c.to(torch.float32).unsqueeze(1) * scale
            if cap is not None:
                dz_c = dlogits_c * (1.0 - u_c * u_c)
            else:
                dz_c = dlogits_c
            grad_h_f32[start:end] = dz_c @ w_f32
            grad_w_f32.addmm_(dz_c.t(), h_c)

        return (
            grad_h_f32.to(hidden_2d.dtype),
            grad_w_f32.to(weight.dtype),
            None,
            None,
            None,
            None,
            None,
        )


def _try_tokamax_linear_ce(
    hidden_2d: torch.Tensor,
    weight: torch.Tensor,
    labels_1d: torch.Tensor,
    ignore_index: int,
    reduction: str,
) -> torch.Tensor | None:
    """Attempt OpenXLA Tokamax PallasMosaicTpuLinearSoftmaxCrossEntropyLoss singleton on TPU (no softcap)."""
    if hidden_2d.device.type != "tpu":
        return None
    h_dim = hidden_2d.shape[-1]
    vocab_size = weight.shape[0]
    if h_dim % 128 != 0 or vocab_size % 128 != 0:
        return None
    try:
        from tokamax.experimental.torch_tpu.ops.linear_softmax_cross_entropy.torch_pallas_mosaic_tpu import (
            PallasMosaicTpuLinearSoftmaxCrossEntropyLoss,
        )
    except Exception:
        return None

    valid_mask = labels_1d != ignore_index
    n_valid = int(valid_mask.sum().item())
    if n_valid == 0:
        return hidden_2d.sum() * 0.0

    padded_h, orig_rows = pad_rows_to_multiple(hidden_2d, multiple=1024)
    total_rows = padded_h.shape[0]
    safe_labels = torch.where(valid_mask, labels_1d, torch.zeros_like(labels_1d))
    if total_rows > orig_rows:
        pad_lbl = torch.zeros(total_rows - orig_rows, dtype=labels_1d.dtype, device=labels_1d.device)
        safe_labels = torch.cat([safe_labels, pad_lbl], dim=0)

    try:
        raw_out = PallasMosaicTpuLinearSoftmaxCrossEntropyLoss(
            padded_h,
            safe_labels,
            weight.t().contiguous(),
            reduction="none",
        )
        losses = raw_out[0] if isinstance(raw_out, tuple) else raw_out
        valid_losses = losses[:orig_rows] * valid_mask.to(losses.dtype)
        loss_sum = valid_losses.sum()
        return loss_sum / float(n_valid) if reduction == "mean" else loss_sum
    except Exception:
        return None


def fused_linear_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int = -100,
    chunk_tokens: int = 128,
    backend: str = "auto",
    reduction: str = "mean",
    softcap: float | None = None,
) -> torch.Tensor:
    """Compute fused Linear (`hidden @ weight.T`) + optional Softcap + Cross-Entropy without full `[N, V]` logits.

    Parameters
    ----------
    hidden:
        Hidden states of shape `[B, S, H]` or `[N, H]`.
    weight:
        Hugging Face LM head projection matrix of shape `[V, H]`.
    labels:
        Target token IDs of shape `[B, S]` or `[N]`, with ignored positions set to `ignore_index` (`-100`).
    backend:
        `"auto"` (uses compile-clean `"jax_scan"` on TPU, or `"tokamax"` when requested without softcap),
        `"jax_scan"`, `"tokamax"`, or `"pallas_chunked"`.
    softcap:
        Optional Gemma-style logit softcapping value (`tanh(logits / softcap) * softcap`, e.g. `30.0`).
    """
    if reduction not in ("mean", "sum"):
        raise ValueError(f"Unsupported reduction={reduction!r}; expected 'mean' or 'sum'")
    hidden_2d = hidden.reshape(-1, hidden.shape[-1])
    labels_1d = labels.reshape(-1)

    if backend == "tokamax" and softcap is None:
        tk_out = _try_tokamax_linear_ce(hidden_2d, weight, labels_1d, ignore_index=ignore_index, reduction=reduction)
        if tk_out is not None:
            return tk_out

    if backend in ("auto", "jax_scan") and _has_tpu_pallas(hidden_2d):
        op = _get_or_register_jax_scan_linear_ce(
            ignore_index=ignore_index,
            chunk_tokens=chunk_tokens,
            softcap=softcap,
            reduction=reduction,
            compute_dw=bool(weight.requires_grad),
        )
        loss_1d, _lse = op(hidden_2d.contiguous(), weight, labels_1d.to(torch.int32).contiguous())
        return loss_1d.squeeze(0)

    return _ChunkedFusedLinearCEFn.apply(
        hidden_2d,
        weight,
        labels_1d,
        ignore_index,
        chunk_tokens,
        reduction,
        softcap,
    )
