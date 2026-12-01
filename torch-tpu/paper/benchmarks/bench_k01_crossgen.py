#!/usr/bin/env python3
"""Benchmark k01 Pallas RMSNorm zero-shot transfer on TPU v6e ([4, 512, 1536] bf16)."""

from __future__ import annotations

import importlib.metadata as importlib_meta
import importlib.util
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * p
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    return sorted_vals[f] + (k - f) * (sorted_vals[c] - sorted_vals[f])


def _pkg_ver(pkg: str) -> str | None:
    try:
        return importlib_meta.version(pkg)
    except Exception:
        return None


def main() -> int:
    bench_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/workspace/bench")
    out_json = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/workspace/results/k01_v6e.json")

    devs = jax.devices()
    dev0 = devs[0]
    mem_stats = dev0.memory_stats() if hasattr(dev0, "memory_stats") else {}

    k01_dir = bench_dir / "k01"
    variants = [
        ("base", k01_dir / "base.py"),
        ("iter1", k01_dir / "iter1" / "optimized.py"),
        ("iter3", k01_dir / "iter3" / "optimized.py"),
        ("iter4", k01_dir / "iter4" / "optimized.py"),
    ]

    key_x, key_w = jax.random.split(jax.random.PRNGKey(42))
    x = jax.random.normal(key_x, (4, 512, 1536), dtype=jnp.bfloat16)
    w = (1.0 + 0.1 * jax.random.normal(key_w, (1536,), dtype=jnp.float32)).astype(jnp.bfloat16)
    jax.block_until_ready(x)
    jax.block_until_ready(w)

    compiled_fns: dict[str, Any] = {}
    outputs: dict[str, jax.Array] = {}
    compile_ms: dict[str, float] = {}

    for name, path in variants:
        mod = _load_module(f"k01_{name}", path)
        fn = jax.jit(lambda hs, wt, _m=mod: _m.computation(hs, wt, eps=1e-6))
        t0 = time.perf_counter()
        out = fn(x, w)
        jax.block_until_ready(out)
        compile_ms[name] = round((time.perf_counter() - t0) * 1000.0, 3)
        compiled_fns[name] = fn
        outputs[name] = out

    ref_f32 = outputs["base"].astype(jnp.float32)
    ref_bf16 = outputs["base"]

    warmup_iters = 20
    timed_iters = 100

    # Warmup all compiled kernels
    for name, _ in variants:
        fn = compiled_fns[name]
        for _ in range(warmup_iters):
            y = fn(x, w)
            jax.block_until_ready(y)

    # Sequential 100-iter block per variant + paired interleaved 100-iter check
    seq_us: dict[str, list[float]] = {name: [] for name, _ in variants}
    for name, _ in variants:
        fn = compiled_fns[name]
        for _ in range(timed_iters):
            t0 = time.perf_counter()
            y = fn(x, w)
            jax.block_until_ready(y)
            seq_us[name].append((time.perf_counter() - t0) * 1e6)

    paired_us: dict[str, list[float]] = {name: [] for name, _ in variants}
    for _ in range(timed_iters):
        for name, _ in variants:
            fn = compiled_fns[name]
            t0 = time.perf_counter()
            y = fn(x, w)
            jax.block_until_ready(y)
            paired_us[name].append((time.perf_counter() - t0) * 1e6)

    base_seq_med = float(statistics.median(seq_us["base"]))
    base_pair_med = float(statistics.median(paired_us["base"]))

    # Effective HBM traffic for [4, 512, 1536] bf16 read + write + weight [1536] bf16:
    bytes_io = (4 * 512 * 1536 * 2) * 2 + (1536 * 2)

    results_by_variant: dict[str, Any] = {}
    for name, _ in variants:
        cand_f32 = outputs[name].astype(jnp.float32)
        diff = jnp.abs(ref_f32 - cand_f32)
        max_abs = float(jnp.max(diff))
        mean_abs = float(jnp.mean(diff))
        exact_match = float(jnp.mean((ref_bf16 == outputs[name]).astype(jnp.float32)))

        s_sorted = sorted(seq_us[name])
        p_sorted = sorted(paired_us[name])
        s_med = float(statistics.median(s_sorted))
        p_med = float(statistics.median(p_sorted))
        s_iqr = _percentile(s_sorted, 0.75) - _percentile(s_sorted, 0.25)
        p_iqr = _percentile(p_sorted, 0.75) - _percentile(p_sorted, 0.25)

        pair_ratios = [b / c for b, c in zip(paired_us["base"], paired_us[name])]
        pair_geomean = math.exp(sum(math.log(r) for r in pair_ratios) / len(pair_ratios))
        pair_med_ratio = float(statistics.median(sorted(pair_ratios)))

        eff_gbps = (bytes_io / (s_med * 1e-6)) / 1e9

        results_by_variant[name] = {
            "compile_and_first_call_ms": compile_ms[name],
            "max_abs_diff_vs_base": round(max_abs, 7),
            "mean_abs_diff_vs_base": round(mean_abs, 8),
            "exact_bf16_match_fraction": round(exact_match, 6),
            "sequential_100": {
                "median_us": round(s_med, 3),
                "iqr_us": round(s_iqr, 3),
                "mean_us": round(float(statistics.mean(s_sorted)), 3),
                "p95_us": round(_percentile(s_sorted, 0.95), 3),
                "min_us": round(s_sorted[0], 3),
                "speedup_vs_base_median": round(base_seq_med / s_med, 4),
                "effective_hbm_bw_gbps": round(eff_gbps, 2),
            },
            "interleaved_paired_100": {
                "median_us": round(p_med, 3),
                "iqr_us": round(p_iqr, 3),
                "mean_us": round(float(statistics.mean(p_sorted)), 3),
                "p95_us": round(_percentile(p_sorted, 0.95), 3),
                "speedup_vs_base_median": round(base_pair_med / p_med, 4),
                "paired_ratio_median": round(pair_med_ratio, 4),
                "paired_ratio_geomean": round(pair_geomean, 4),
            },
        }

    payload = {
        "status": "ok",
        "shape": [4, 512, 1536],
        "dtype": "bfloat16",
        "warmup_iters": warmup_iters,
        "timed_iters": timed_iters,
        "bytes_io_minimal": bytes_io,
        "hardware": {
            "jax_device_count": len(devs),
            "device_kind": getattr(dev0, "device_kind", str(dev0)),
            "platform": getattr(dev0, "platform", "tpu"),
            "memory_stats": {k: int(v) for k, v in (mem_stats or {}).items() if isinstance(v, (int, float))},
            "hbm_bytes_limit": int(mem_stats["bytes_limit"]) if mem_stats and "bytes_limit" in mem_stats else None,
            "hbm_gib_limit": round(float(mem_stats["bytes_limit"]) / (1024.0**3), 4)
            if mem_stats and "bytes_limit" in mem_stats
            else None,
        },
        "software": {
            "python": sys.version.split()[0],
            "jax": _pkg_ver("jax"),
            "jaxlib": _pkg_ver("jaxlib"),
            "libtpu": _pkg_ver("libtpu") or _pkg_ver("libtpu-nightly"),
            "torch": _pkg_ver("torch"),
            "torch_tpu": _pkg_ver("torch_tpu") or _pkg_ver("torch-tpu"),
            "transformers": _pkg_ver("transformers"),
        },
        "variants": results_by_variant,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
