"""Pallas Mosaic TPU kernel for Gemma4RMSNorm / Qwen3RMSNorm (autokernel v0.3.1+ 1D-w_ref refinement).

Refines `pallas_gemma4_rmsnorm_tpu7x.py` (slot k01 Iteration 3) for end-to-end `torch_tpu` integration:
1. Uses a 1D `w_ref` VMEM BlockSpec `block_shape=(H,), index_map=lambda i: (0,)`, eliminating the
   `jnp.reshape(weight, (1, H))` HBM `T(1,128) -> T(8,128)` pad+copy overhead across 242/145 norms per step.
2. Supports `block_m >= 8` (`sub_m = 8` when `block_m == 8`) so `B=8, S=1` decode shapes execute the VREG-budgeted
   VMEM kernel directly instead of falling back to an unpipelined kernel.
3. Allocates the `(H,) float32` VMEM scratch buffer only when `fp32_weight_scale=True` (Gemma-4), skipping
   scratch allocation and upcast stores when `fp32_weight_scale=False` (Llama/Qwen3).
"""

from __future__ import annotations

import functools
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


BLOCK_M = 512
SUB_M = 64
H_CHUNK = 256
BUFFER_COUNT = 2


def kernel_1d_wref(
    x_ref,
    w_ref,
    out_ref,
    *scratch_refs,
    eps: float,
    fp32_weight_scale: bool,
    block_m: int,
    hidden_dim: int,
    sub_m: int,
    h_chunk: int,
):
    """Single-pass VMEM-resident RMSNorm kernel with 1D `w_ref` and optional FP32 weight scratch."""
    num_slices = block_m // sub_m
    inv_h = jnp.float32(1.0 / hidden_dim)
    eps_f32 = jnp.float32(eps)
    w_f32_ref = scratch_refs[0] if fp32_weight_scale else None
    if fp32_weight_scale and w_f32_ref is not None:
        w_f32_ref[...] = w_ref[...].astype(jnp.float32)

    for idx in range(num_slices):
        row_start = idx * sub_m
        x_f32 = x_ref[pl.ds(row_start, sub_m), :].astype(jnp.float32)

        # Pass 1: 2-way 128-lane vector pre-reduction keeps live VREGs <= 28 (<= 32 budget on TPU 7x)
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

        # Pass 2: Chunked 1D weight slice load, scaling, downcast, and VMEM store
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


def computation(
    hidden_states: jax.Array,
    weight: jax.Array,
    eps: float = 1e-6,
    fp32_weight_scale: bool = True,
) -> jax.Array:
    """Invoke the 1D-`w_ref` Pallas Mosaic TPU RMSNorm kernel on arbitrary leading dimensions."""
    orig_shape = hidden_states.shape
    hidden_dim = orig_shape[-1]
    num_rows = hidden_states.size // hidden_dim
    x_2d = jnp.reshape(hidden_states, (num_rows, hidden_dim))

    block_m = min(BLOCK_M, num_rows)
    if num_rows >= 16:
        block_m = max(16, (block_m // 16) * 16)
    elif num_rows >= 8:
        block_m = 8
    else:
        block_m = 8

    pad_m = (-num_rows) % block_m
    if pad_m > 0:
        x_2d = jnp.pad(x_2d, ((0, pad_m), (0, 0)))
    m_padded = num_rows + pad_m

    if block_m < 16:
        sub_m = block_m
    else:
        sub_m = min(SUB_M, block_m)
        sub_m = max(16, (sub_m // 16) * 16)
        while block_m % sub_m != 0:
            sub_m = max(8, sub_m - 8)

    if hidden_dim % 128 == 0:
        h_chunk = min(H_CHUNK, hidden_dim)
        h_chunk = max(128, (h_chunk // 128) * 128)
        while hidden_dim % h_chunk != 0:
            h_chunk -= 128
    else:
        h_chunk = hidden_dim

    grid_n = m_padded // block_m
    p_mode = pl.Buffered(buffer_count=BUFFER_COUNT) if grid_n >= 2 else None

    in_specs = [
        pl.BlockSpec(
            block_shape=(block_m, hidden_dim),
            index_map=lambda i: (i, 0),
            memory_space=pltpu.VMEM,
            pipeline_mode=p_mode,
        ),
        pl.BlockSpec(
            block_shape=(hidden_dim,),
            index_map=lambda i: (0,),
            memory_space=pltpu.VMEM,
        ),
    ]
    out_specs = pl.BlockSpec(
        block_shape=(block_m, hidden_dim),
        index_map=lambda i: (i, 0),
        memory_space=pltpu.VMEM,
        pipeline_mode=p_mode,
    )

    pallas_kw = {
        "out_shape": jax.ShapeDtypeStruct((m_padded, hidden_dim), hidden_states.dtype),
        "grid": (grid_n,),
        "in_specs": in_specs,
        "out_specs": out_specs,
        "compiler_params": pltpu.CompilerParams(dimension_semantics=("parallel",)),
    }
    if fp32_weight_scale:
        pallas_kw["scratch_shapes"] = [pltpu.VMEM((hidden_dim,), jnp.float32)]

    out_2d = pl.pallas_call(
        functools.partial(
            kernel_1d_wref,
            eps=eps,
            fp32_weight_scale=fp32_weight_scale,
            block_m=block_m,
            hidden_dim=hidden_dim,
            sub_m=sub_m,
            h_chunk=h_chunk,
        ),
        **pallas_kw,
    )(x_2d, weight)

    if pad_m > 0:
        out_2d = out_2d[:num_rows, :]
    return jnp.reshape(out_2d, orig_shape)
