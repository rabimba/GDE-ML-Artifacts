"""Pallas Mosaic TPU kernel for Gemma4RMSNorm (Iteration 3).

loaded: [kernel-optimization-index, hw-tpu-7x, pallas-kernel, briefs, kernel-streaming-reduction, pallas-tpu-reference, attention-pallas-data-management, v6e-measured-pallas-kernel-internals, v6e-measured-pallas-compile-and-buffers, grid_blockspec.md, matmul.md, pipelining.md]
"""

import functools
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


# Tunable tiling & pipelining parameters sized for TPU 7x (63.9375 MiB scoped VMEM, 32 VREGs)
BLOCK_M = 512
SUB_M = 64
H_CHUNK = 256
BUFFER_COUNT = 2
USE_FORI_LOOP = False
USE_ALIAS = False


def kernel(
    x_ref,
    w_ref,
    out_ref,
    w_f32_ref,
    *,
    eps,
    sub_m,
    h_chunk,
    use_fori_loop,
):
    """Single-pass VMEM-resident Gemma4RMSNorm kernel with hardware inner loop and chunked Pass 2.

    Args:
        x_ref: Input hidden_states tile    # Shape: (block_m, H), Memory: VMEM
        w_ref: Pinned bf16 scale weight    # Shape: (1, H), Memory: VMEM
        out_ref: Output normalized tile    # Shape: (block_m, H), Memory: VMEM
        w_f32_ref: Scratch fp32 weight     # Shape: (1, H), Memory: VMEM
        eps: Positive float epsilon scalar
        sub_m: Rows processed per inner slice (multiple of 16 for bf16 (8,128)(2,1) alignment)
        h_chunk: Lane chunk width for Pass-2 weight load/scaling/store (multiple of 128)
        use_fori_loop: Use hardware jax.lax.fori_loop (True) vs unrolled Python loop (False)
    """
    block_m, hidden_dim = x_ref.shape
    num_slices = block_m // sub_m
    inv_h = jnp.float32(1.0 / hidden_dim)  # Shape: (), Memory: Registers
    eps_f32 = jnp.float32(eps)             # Shape: (), Memory: Registers

    # Upcast tiny weight vector (1, H) once per tile into VMEM scratch (6 KiB)
    # Load: VMEM -> Registers, Upcast bf16 -> fp32, Store: Registers -> VMEM
    w_f32_ref[...] = w_ref[...].astype(jnp.float32)  # Shape: (1, H), Memory: VMEM

    def _process_slice(row_start):
        # Load bf16 slice from VMEM to Registers
        # Load: VMEM -> Registers
        x_bf16 = x_ref[pl.ds(row_start, sub_m), :]  # Shape: (sub_m, H), Memory: Registers
        # Upcast to fp32 in Registers
        x_f32 = x_bf16.astype(jnp.float32)          # Shape: (sub_m, H), Memory: Registers

        # Pass 1: 2-way 128-lane vector pre-reduction keeps live VREGs <= 28 (24 + 4 <= 32)
        if hidden_dim % 128 == 0 and hidden_dim >= 256:
            c0 = x_f32[:, 0:128]      # Shape: (sub_m, 128), Memory: Registers
            c1 = x_f32[:, 128:256]    # Shape: (sub_m, 128), Memory: Registers
            acc0 = c0 * c0            # Shape: (sub_m, 128), Memory: Registers
            acc1 = c1 * c1            # Shape: (sub_m, 128), Memory: Registers
            for c in range(256, hidden_dim, 256):
                ck0 = x_f32[:, c : c + 128]  # Shape: (sub_m, 128), Memory: Registers
                acc0 = acc0 + ck0 * ck0      # Shape: (sub_m, 128), Memory: Registers
                if c + 128 < hidden_dim:
                    ck1 = x_f32[:, c + 128 : c + 256]  # Shape: (sub_m, 128), Memory: Registers
                    acc1 = acc1 + ck1 * ck1            # Shape: (sub_m, 128), Memory: Registers
            acc = acc0 + acc1  # Shape: (sub_m, 128), Memory: Registers
            # Single cross-lane XLU reduction across 128 lanes -> (sub_m, 1)
            sum_sq = jnp.sum(acc, axis=-1, keepdims=True)  # Shape: (sub_m, 1), Memory: Registers
        else:
            sum_sq = jnp.sum(x_f32 * x_f32, axis=-1, keepdims=True)  # Shape: (sub_m, 1), Memory: Registers

        # Compute mean squared + eps and inverse RMS via native TPU EUP rsqrt
        mean_sq = sum_sq * inv_h + eps_f32  # Shape: (sub_m, 1), Memory: Registers
        inv_rms = jax.lax.rsqrt(mean_sq)    # Shape: (sub_m, 1), Memory: Registers

        # Pass 2: Chunked fp32 weight load, scaling, downcast, and store to VMEM
        if hidden_dim % 128 == 0 and h_chunk < hidden_dim:
            for c in range(0, hidden_dim, h_chunk):
                # Load: VMEM -> Registers
                w_c = w_f32_ref[:, pl.ds(c, h_chunk)]  # Shape: (1, h_chunk), Memory: Registers
                x_c = x_f32[:, c : c + h_chunk]        # Shape: (sub_m, h_chunk), Memory: Registers
                out_c = ((x_c * inv_rms) * w_c).astype(x_ref.dtype)  # Shape: (sub_m, h_chunk), Memory: Registers
                # Store: Registers -> VMEM
                out_ref[pl.ds(row_start, sub_m), pl.ds(c, h_chunk)] = out_c  # Shape: (sub_m, h_chunk), Memory: VMEM
        else:
            # Load: VMEM -> Registers
            w_f32 = w_f32_ref[...]  # Shape: (1, H), Memory: Registers
            out_val = ((x_f32 * inv_rms) * w_f32).astype(x_ref.dtype)  # Shape: (sub_m, H), Memory: Registers
            # Store: Registers -> VMEM
            out_ref[pl.ds(row_start, sub_m), :] = out_val  # Shape: (sub_m, H), Memory: VMEM

    if use_fori_loop and num_slices > 1:
        def _loop_body(idx, _):
            _process_slice(idx * sub_m)
            return None

        jax.lax.fori_loop(0, num_slices, _loop_body, None)
    else:
        for idx in range(num_slices):
            _process_slice(idx * sub_m)


def computation(hidden_states, weight, eps=1e-6):
    """Sets up tiling, memory spaces, and invokes the Pallas TPU RMSNorm kernel.

    Args:
        hidden_states: Input tensor  # Shape: (*leading, H), Memory: HBM, dtype: bf16
        weight: Scale parameter      # Shape: (H,), Memory: HBM, dtype: bf16
        eps: Static epsilon scalar   # float, default 1e-6

    Returns:
        Normalized tensor            # Shape: (*leading, H), Memory: HBM, dtype: hidden_states.dtype
    """
    orig_shape = hidden_states.shape
    hidden_dim = orig_shape[-1]
    num_rows = hidden_states.size // hidden_dim

    # Zero-copy layout-preserving view from (4, 512, 1536) -> (2048, 1536) in HBM
    x_2d = jnp.reshape(hidden_states, (num_rows, hidden_dim))  # Shape: (M, H), Memory: HBM
    w_2d = jnp.reshape(weight, (1, hidden_dim))                # Shape: (1, H), Memory: HBM

    # Choose effective block_m aligned to multiples of 16 (bf16 (8,128)(2,1)) or 8 when small
    block_m = min(BLOCK_M, num_rows)
    if num_rows >= 16:
        block_m = max(16, (block_m // 16) * 16)
    elif num_rows >= 8:
        block_m = max(8, (block_m // 8) * 8)

    pad_m = (-num_rows) % block_m
    if pad_m > 0:
        x_2d = jnp.pad(x_2d, ((0, pad_m), (0, 0)))  # Shape: (M_padded, H), Memory: HBM
    m_padded = num_rows + pad_m

    # Ensure sub_m divides block_m and aligns to 16 rows whenever block_m >= 16
    sub_m = min(SUB_M, block_m)
    align_step = 16 if block_m >= 16 else (8 if block_m >= 8 else 1)
    if sub_m >= align_step:
        sub_m = max(align_step, (sub_m // align_step) * align_step)
    while block_m % sub_m != 0:
        sub_m = max(1, sub_m - align_step) if sub_m > align_step else sub_m - 1

    # Ensure h_chunk is a multiple of 128 dividing hidden_dim (else full hidden_dim)
    if hidden_dim % 128 == 0:
        h_chunk = min(H_CHUNK, hidden_dim)
        h_chunk = max(128, (h_chunk // 128) * 128)
        while hidden_dim % h_chunk != 0:
            h_chunk -= 128
    else:
        h_chunk = hidden_dim

    grid = (m_padded // block_m,)  # 1D parallel grid over row tiles

    # Transfer: HBM -> VMEM (double-buffered for x_2d, pinned single-fetch for w_2d)
    in_specs = [
        pl.BlockSpec(
            block_shape=(block_m, hidden_dim),
            index_map=lambda i: (i, 0),
            memory_space=pltpu.VMEM,
            pipeline_mode=pl.Buffered(buffer_count=BUFFER_COUNT),
        ),
        pl.BlockSpec(
            block_shape=(1, hidden_dim),
            index_map=lambda i: (0, 0),
            memory_space=pltpu.VMEM,
        ),
    ]

    # Write back: VMEM -> HBM (double-buffered)
    out_specs = pl.BlockSpec(
        block_shape=(block_m, hidden_dim),
        index_map=lambda i: (i, 0),
        memory_space=pltpu.VMEM,
        pipeline_mode=pl.Buffered(buffer_count=BUFFER_COUNT),
    )

    # Scratch VMEM for tile-local fp32 weight (1, H) = 6 KiB
    scratch_shapes = [pltpu.VMEM((1, hidden_dim), jnp.float32)]

    # Alias input 0 to output 0 in HBM (S(0)) when unpadded so XLA MSA keeps operand 0 in HBM
    aliases = {0: 0} if (USE_ALIAS and pad_m == 0) else {}

    out_2d = pl.pallas_call(
        functools.partial(
            kernel,
            eps=eps,
            sub_m=sub_m,
            h_chunk=h_chunk,
            use_fori_loop=USE_FORI_LOOP,
        ),
        out_shape=jax.ShapeDtypeStruct((m_padded, hidden_dim), hidden_states.dtype),
        grid=grid,
        in_specs=in_specs,
        out_specs=out_specs,
        scratch_shapes=scratch_shapes,
        input_output_aliases=aliases,
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        debug=False,
    )(x_2d, w_2d)  # Shape: (M_padded, H), Memory: HBM

    if pad_m > 0:
        out_2d = out_2d[:num_rows, :]  # Shape: (M, H), Memory: HBM

    return jnp.reshape(out_2d, orig_shape)  # Shape: (*leading, H), Memory: HBM
