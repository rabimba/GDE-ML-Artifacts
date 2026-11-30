#!/usr/bin/env python3
"""Phase 4B Baseline B3 (`openxla/tokamax`) Linear+Softmax+CE Evaluation on Cloud TPU.

Benchmarks `tokamax`'s `PallasMosaicTpuLinearSoftmaxCrossEntropyLoss` kernel
(`pallas_mosaic_tpu_kernel.py`: `get_heuristic_fwd_config` / `get_heuristic_bwd_config`)
directly against native materialized XLA (`B1`) and `autokernel` `K2` (`jax.lax.scan`
chunked softcapped CE) across `google/gemma-4-E2B-it` (`V=262,144`, `softcap=30.0`),
`Qwen/Qwen3-4B` (`V=151,936 = 128 x 1187`), and `unsloth/Llama-3.2-3B-Instruct`
(`V=128,256`) at `B*S = 2,048` tokens on `tpu7x`.
"""

from __future__ import annotations

import json
import statistics
import sys
import time
import types
from pathlib import Path

import jax
import jax.numpy as jnp

try:
    import jaxtyping  # noqa: F401
except ImportError:
    jt = types.ModuleType("jaxtyping")

    class _Stub:
        def __class_getitem__(cls, item):
            return object

    jt.Array = jax.Array  # type: ignore[attr-defined]
    jt.Integer = _Stub  # type: ignore[attr-defined]
    jt.Real = _Stub  # type: ignore[attr-defined]
    jt.Scalar = _Stub  # type: ignore[attr-defined]
    sys.modules["jaxtyping"] = jt

import pallas_mosaic_tpu_kernel as tk_ce  # type: ignore[import-not-found]


def make_autokernel_k2(chunk_tokens: int, softcap: float | None):
    def _loss_fn(hidden_2d, weight, labels_1d):
        n_tok = hidden_2d.shape[0]
        n_chunks = n_tok // chunk_tokens
        h_chunks = hidden_2d.reshape(n_chunks, chunk_tokens, hidden_2d.shape[1])
        y_chunks = labels_1d.reshape(n_chunks, chunk_tokens)
        w_t = jnp.swapaxes(weight, 0, 1)

        def _body(carry, xs):
            loss_acc, valid_acc = carry
            h_c, y_c = xs
            logits = jnp.matmul(h_c, w_t, preferred_element_type=jnp.float32)
            if softcap is not None and softcap > 0.0:
                logits = jnp.tanh(logits / softcap) * softcap
            valid = y_c != -100
            safe_y = jnp.where(valid, y_c, 0)
            lse = jax.nn.logsumexp(logits, axis=-1)
            target_logit = jnp.take_along_axis(logits, safe_y[:, None], axis=-1).squeeze(-1)
            nll = jnp.where(valid, lse - target_logit, 0.0)
            return (loss_acc + jnp.sum(nll), valid_acc + jnp.sum(valid.astype(jnp.int32))), None

        (total_loss, total_valid), _ = jax.lax.scan(
            _body,
            (jnp.array(0.0, dtype=jnp.float32), jnp.array(0, dtype=jnp.int32)),
            (h_chunks, y_chunks),
        )
        return total_loss / jnp.maximum(total_valid.astype(jnp.float32), 1.0)

    return jax.jit(jax.value_and_grad(_loss_fn, argnums=(0, 1)))


def make_materialized_b1(softcap: float | None):
    def _loss_fn(hidden_2d, weight, labels_1d):
        logits = jnp.matmul(hidden_2d, jnp.swapaxes(weight, 0, 1), preferred_element_type=jnp.float32)
        if softcap is not None and softcap > 0.0:
            logits = jnp.tanh(logits / softcap) * softcap
        valid = labels_1d != -100
        safe_y = jnp.where(valid, labels_1d, 0)
        lse = jax.nn.logsumexp(logits, axis=-1)
        target_logit = jnp.take_along_axis(logits, safe_y[:, None], axis=-1).squeeze(-1)
        nll = jnp.where(valid, lse - target_logit, 0.0)
        return jnp.sum(nll) / jnp.maximum(jnp.sum(valid.astype(jnp.float32)), 1.0)

    return jax.jit(jax.value_and_grad(_loss_fn, argnums=(0, 1)))


def bench(fn, *args, warmup: int = 4, iters: int = 15):
    for _ in range(warmup):
        out = fn(*args)
        jax.block_until_ready(out)
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = fn(*args)
        jax.block_until_ready(out)
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    return out, round(float(statistics.median(times)), 4), [round(t, 4) for t in times]


def main() -> int:
    shapes = [
        ("gemma4_e2b", 2048, 1536, 262144, 30.0),
        ("qwen3_4b", 2048, 2560, 151936, None),
        ("llama3_2_3b", 2048, 3072, 128256, None),
    ]

    res = {
        "jax_version": jax.__version__,
        "tokamax_has_sep_buf": tk_ce._HAS_SEPARATE_INPUT_OUTPUT_BUFFERING,
        "tokamax_ops_audit": {
            "rms_norm_mosaic_tpu": False,
            "swiglu_geglu_mosaic_tpu": False,
            "decode_gqa_torch_tpu": False,
            "linear_softmax_ce_mosaic_tpu": True,
        },
        "models": {},
    }

    for mkey, b_tok, h_dim, v_dim, softcap in shapes:
        x = jax.random.normal(jax.random.PRNGKey(10), (b_tok, h_dim), dtype=jnp.bfloat16) * 1.0
        w_vh = jax.random.normal(jax.random.PRNGKey(11), (v_dim, h_dim), dtype=jnp.bfloat16) * (8.0 / (h_dim**0.5))
        w_hv = jnp.swapaxes(w_vh, 0, 1)
        labels_clean = jax.random.randint(jax.random.PRNGKey(12), (b_tok,), 0, v_dim, dtype=jnp.int32)
        labels_masked = labels_clean.at[:512].set(-100)

        b1_fn = make_materialized_b1(softcap)
        k2_fn = make_autokernel_k2(chunk_tokens=512, softcap=softcap)
        fwd_cfg = tk_ce.get_heuristic_fwd_config(b_tok, h_dim, v_dim, dtype=jnp.bfloat16)
        bwd_cfg = tk_ce.get_heuristic_bwd_config(b_tok, h_dim, v_dim, dtype=jnp.bfloat16)

        @jax.jit
        def tk_fn(x_in, w_hv_in, y_in):
            loss, lse = tk_ce.linear_softmax_cross_entropy_loss_fwd_pallas_mosaic_tpu(
                x_in,
                y_in,
                w_hv_in,
                b_block_size=fwd_cfg.b_block_size,
                h_block_size=fwd_cfg.h_block_size,
                v_block_size=fwd_cfg.v_block_size,
                reduction="mean",
            )
            dout = jnp.array(1.0, dtype=jnp.float32)
            dx, dw_hv = tk_ce.linear_softmax_cross_entropy_loss_bwd_pallas_mosaic_tpu(
                dout,
                lse,
                x_in,
                y_in,
                w_hv_in,
                b_block_size=bwd_cfg.b_block_size,
                h_block_size=bwd_cfg.h_block_size,
                v_block_size=bwd_cfg.v_block_size,
                reduction="mean",
                buffer_count=bwd_cfg.buffer_count,
            )
            return loss, (dx, jnp.swapaxes(dw_hv, 0, 1))

        (l_b1_u, _), ms_b1, _ = bench(b1_fn, x, w_vh, labels_clean)
        (l_k2_u, _), ms_k2, _ = bench(k2_fn, x, w_vh, labels_clean)
        (l_tk_u, _), ms_tk, _ = bench(tk_fn, x, w_hv, labels_clean)

        l_b1_m, _ = b1_fn(x, w_vh, labels_masked)
        l_k2_m, _ = k2_fn(x, w_vh, labels_masked)
        l_tk_m, _ = tk_fn(x, w_hv, labels_masked)

        materialized_logits_mib = round((b_tok * v_dim * 4 * 2) / (1024**2), 2)
        k2_chunk_logits_mib = round((512 * v_dim * 4 * 2) / (1024**2), 2)
        tk_tile_logits_mib = round((fwd_cfg.b_block_size * fwd_cfg.v_block_size * 4) / (1024**2), 2)

        res["models"][mkey] = {
            "shape": {"b_tok": b_tok, "h": h_dim, "v": v_dim, "softcap": softcap},
            "tokamax_fwd_cfg": {"b": fwd_cfg.b_block_size, "h": fwd_cfg.h_block_size, "v": fwd_cfg.v_block_size},
            "tokamax_bwd_cfg": {
                "b": bwd_cfg.b_block_size,
                "h": bwd_cfg.h_block_size,
                "v": bwd_cfg.v_block_size,
                "buf": bwd_cfg.buffer_count,
            },
            "latency_fwd_bwd_ms": {
                "B1_materialized_xla": ms_b1,
                "B3_tokamax_pallas_mosaic": ms_tk,
                "AK_K2_jax_scan_c512": ms_k2,
            },
            "loss_unmasked": {
                "B1_ref": round(float(l_b1_u), 6),
                "B3_tokamax": round(float(l_tk_u), 6),
                "AK_K2": round(float(l_k2_u), 6),
                "B3_abs_err": round(abs(float(l_tk_u) - float(l_b1_u)), 6),
                "AK_K2_abs_err": round(abs(float(l_k2_u) - float(l_b1_u)), 6),
            },
            "loss_masked_ignore_neg100": {
                "B1_ref": round(float(l_b1_m), 6),
                "B3_tokamax": round(float(l_tk_m), 6),
                "AK_K2": round(float(l_k2_m), 6),
                "B3_abs_err": round(abs(float(l_tk_m) - float(l_b1_m)), 6),
                "AK_K2_abs_err": round(abs(float(l_k2_m) - float(l_b1_m)), 6),
            },
            "working_logit_footprint_mib": {
                "B1_materialized": materialized_logits_mib,
                "B3_tokamax_vmem_tile": tk_tile_logits_mib,
                "AK_K2_hbm_chunk": k2_chunk_logits_mib,
            },
        }

    Path("b3_tokamax_benchmark.json").write_text(json.dumps(res, indent=2))
    print("B3_BENCH_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
