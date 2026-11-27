#!/usr/bin/env python3
"""Phase 2 single-configuration worker for TPU baseline + XProf trace capture.

Measures one (model, mode, regime, vmem_limit_kib) configuration in a clean process
so TORCH_TPU_DEFER_AND_FUSE, LIBTPU_INIT_ARGS, and JAX_COMPILATION_CACHE_DIR are
strictly isolated. Uses native `torch_tpu` (`torch.device("tpu")`) only.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import sys
import tempfile
import time
import traceback
from collections import Counter
from pathlib import Path


def _configure_env_before_imports(args: argparse.Namespace) -> None:
    ca = os.environ.get("CUSTOM_CA_BUNDLE", "")
    if ca and os.path.exists(ca):
        os.environ.setdefault("SSL_CERT_FILE", ca)
        os.environ.setdefault("REQUESTS_CA_BUNDLE", ca)
        os.environ.setdefault("CURL_CA_BUNDLE", ca)

    # Fresh compilation cache per worker to isolate cold-compile vs steady-state
    if args.fresh_compile_cache:
        cache_dir = tempfile.mkdtemp(prefix="phase2_jax_cache_")
        os.environ["JAX_COMPILATION_CACHE_DIR"] = cache_dir

    if args.mode == "defer":
        os.environ["TORCH_TPU_DEFER_AND_FUSE"] = "1"
    else:
        os.environ.pop("TORCH_TPU_DEFER_AND_FUSE", None)

    if args.vmem_limit_kib is not None:
        existing = os.environ.get("LIBTPU_INIT_ARGS", "").strip()
        flag = f"--xla_tpu_scoped_vmem_limit_kib={args.vmem_limit_kib}"
        os.environ["LIBTPU_INIT_ARGS"] = f"{existing} {flag}".strip()


def _percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * p
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    return sorted_vals[f] + (k - f) * (sorted_vals[c] - sorted_vals[f])


def _module_census(model) -> dict:
    counts = Counter()
    rmsnorm_scaled = 0
    rmsnorm_unscaled = 0
    mlp_std = 0
    mlp_double_wide = 0
    ple_blocks = 0
    for _, mod in model.named_modules():
        cls = mod.__class__.__name__
        counts[cls] += 1
        if "rmsnorm" in cls.lower():
            if getattr(mod, "with_scale", hasattr(mod, "weight")):
                rmsnorm_scaled += 1
            else:
                rmsnorm_unscaled += 1
        if cls == "Gemma4TextMLP":
            inter = getattr(mod, "intermediate_size", 0)
            base_inter = getattr(getattr(mod, "config", None), "intermediate_size", inter)
            if inter > base_inter:
                mlp_double_wide += 1
            else:
                mlp_std += 1
        if hasattr(mod, "per_layer_input_gate") and getattr(mod, "hidden_size_per_layer_input", 0):
            ple_blocks += 1
    total_params = sum(p.numel() for p in model.parameters())
    return {
        "total_params": total_params,
        "rmsnorm_scaled": rmsnorm_scaled,
        "rmsnorm_unscaled": rmsnorm_unscaled,
        "rmsnorm_total": rmsnorm_scaled + rmsnorm_unscaled,
        "gemma4_mlp_standard": mlp_std,
        "gemma4_mlp_double_wide": mlp_double_wide,
        "ple_blocks": ple_blocks,
        "top_module_classes": dict(counts.most_common(15)),
    }


def _build_model(model_key: str, device):
    import torch
    from transformers import AutoConfig, Gemma4ForCausalLM, Qwen3ForCausalLM

    if model_key == "gemma4_e2b":
        full_cfg = AutoConfig.from_pretrained("google/gemma-4-E2B-it")
        text_cfg = getattr(full_cfg, "text_config", full_cfg)
        text_cfg.use_cache = False
        # Build directly in bf16 to minimize CPU init footprint and match TPU target dtype
        prev_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            model = Gemma4ForCausalLM(text_cfg)
        finally:
            torch.set_default_dtype(prev_dtype)
        meta = {
            "hf_id": "google/gemma-4-E2B-it",
            "num_hidden_layers": text_cfg.num_hidden_layers,
            "hidden_size": text_cfg.hidden_size,
            "intermediate_size": text_cfg.intermediate_size,
            "vocab_size": text_cfg.vocab_size,
            "hidden_size_per_layer_input": getattr(text_cfg, "hidden_size_per_layer_input", None),
            "final_logit_softcapping": getattr(text_cfg, "final_logit_softcapping", None),
            "use_double_wide_mlp": getattr(text_cfg, "use_double_wide_mlp", None),
            "num_kv_shared_layers": getattr(text_cfg, "num_kv_shared_layers", None),
        }
    elif model_key == "qwen3_4b":
        cfg = AutoConfig.from_pretrained("Qwen/Qwen3-4B")
        cfg.use_cache = False
        prev_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            model = Qwen3ForCausalLM(cfg)
        finally:
            torch.set_default_dtype(prev_dtype)
        meta = {
            "hf_id": "Qwen/Qwen3-4B",
            "num_hidden_layers": cfg.num_hidden_layers,
            "hidden_size": cfg.hidden_size,
            "intermediate_size": cfg.intermediate_size,
            "vocab_size": cfg.vocab_size,
        }
    else:
        raise ValueError(f"Unknown model key: {model_key}")

    census = _module_census(model)
    model = model.to(device=device, dtype=torch.bfloat16)
    return model, meta, census


def run_benchmark(args: argparse.Namespace) -> dict:
    import torch
    import torch_tpu  # noqa: F401
    from torch.profiler import ProfilerActivity, profile, tensorboard_trace_handler
    from torch.tpu.profiler import TpuProfilerConfig

    device = torch.device("tpu")
    torch.manual_seed(42)

    model, model_meta, census = _build_model(args.model, device)
    vocab_size = int(model_meta["vocab_size"])

    input_ids = torch.randint(10, min(vocab_size, 32000), (args.batch, args.seq), device=device, dtype=torch.long)
    labels = None
    if args.regime == "train":
        model.train()
        labels = input_ids.clone()
        # Realistic SFT prompt masking: mask first 25% of tokens with -100
        mask_len = max(1, args.seq // 4)
        labels[:, :mask_len] = -100
    else:
        model.eval()

    def _forward_only(ids: torch.Tensor) -> torch.Tensor:
        out = model(input_ids=ids, use_cache=False)
        return out.logits

    def _train_step(ids: torch.Tensor, lbls: torch.Tensor) -> torch.Tensor:
        out = model(input_ids=ids, labels=lbls, use_cache=False)
        loss = out.loss
        loss.backward()
        return loss

    runner = _train_step if args.regime == "train" else _forward_only
    if args.mode == "compile":
        if args.regime == "train":
            compiled_model = torch.compile(model, backend="tpu")

            def runner(ids: torch.Tensor, lbls: torch.Tensor) -> torch.Tensor:
                out = compiled_model(input_ids=ids, labels=lbls, use_cache=False)
                loss = out.loss
                loss.backward()
                return loss
        else:
            compiled_model = torch.compile(model, backend="tpu")

            def runner(ids: torch.Tensor) -> torch.Tensor:
                out = compiled_model(input_ids=ids, use_cache=False)
                return out.logits

    def _exec_one() -> float:
        if args.regime == "train":
            model.zero_grad(set_to_none=True)
            t0 = time.perf_counter()
            loss = runner(input_ids, labels)
            torch.accelerator.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            _ = loss
            return dt_ms
        with torch.no_grad():
            t0 = time.perf_counter()
            logits = runner(input_ids)
            torch.accelerator.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            _ = logits
            return dt_ms

    # Cold step (includes compilation)
    first_step_ms = _exec_one()

    # Warmup steps
    for _ in range(args.warmup):
        _exec_one()

    # Measured steady-state iterations
    latencies_ms: list[float] = []
    for _ in range(args.iters):
        latencies_ms.append(_exec_one())

    # Optional XProf trace capture (steady state, 3 steps)
    trace_saved = None
    if args.trace_dir:
        trace_path = Path(args.trace_dir)
        trace_path.mkdir(parents=True, exist_ok=True)
        with profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.TPU],
            experimental_config=TpuProfilerConfig(run_dir=str(trace_path)),
            on_trace_ready=tensorboard_trace_handler(str(trace_path)),
        ) as prof:
            for _ in range(args.trace_steps):
                _exec_one()
                prof.step()
        trace_saved = str(trace_path)

    sorted_ms = sorted(latencies_ms)
    median_ms = float(statistics.median(sorted_ms))
    q25 = _percentile(sorted_ms, 0.25)
    q75 = _percentile(sorted_ms, 0.75)
    p95 = _percentile(sorted_ms, 0.95)
    tokens_per_step = args.batch * args.seq
    tok_per_s = (tokens_per_step / (median_ms / 1000.0)) if median_ms > 0 else 0.0

    # Grab final loss value for training sanity check
    final_loss = None
    if args.regime == "train":
        model.zero_grad(set_to_none=True)
        out = model(input_ids=input_ids, labels=labels, use_cache=False)
        torch.accelerator.synchronize()
        final_loss = float(out.loss.detach().float().cpu().item())

    result = {
        "status": "OK",
        "config": {
            "model": args.model,
            "mode": args.mode,
            "regime": args.regime,
            "batch": args.batch,
            "seq": args.seq,
            "vmem_limit_kib": args.vmem_limit_kib,
            "warmup": args.warmup,
            "iters": args.iters,
            "libtpu_init_args": os.environ.get("LIBTPU_INIT_ARGS", ""),
            "defer_and_fuse": os.environ.get("TORCH_TPU_DEFER_AND_FUSE", "0"),
        },
        "model_meta": model_meta,
        "module_census": census,
        "metrics": {
            "first_step_ms": round(first_step_ms, 3),
            "median_ms": round(median_ms, 3),
            "iqr_ms": round(q75 - q25, 3),
            "q25_ms": round(q25, 3),
            "q75_ms": round(q75, 3),
            "p95_ms": round(p95, 3),
            "min_ms": round(sorted_ms[0], 3),
            "max_ms": round(sorted_ms[-1], 3),
            "tokens_per_step": tokens_per_step,
            "tokens_per_sec": round(tok_per_s, 1),
            "sanity_loss": round(final_loss, 4) if final_loss is not None else None,
        },
        "trace_dir": trace_saved,
    }
    gc.collect()
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["gemma4_e2b", "qwen3_4b"], required=True)
    parser.add_argument("--mode", choices=["defer", "compile"], required=True)
    parser.add_argument("--regime", choices=["prefill", "decode", "train"], required=True)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--seq", type=int, required=True)
    parser.add_argument("--vmem-limit-kib", type=int, default=None)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--trace-dir", type=str, default=None)
    parser.add_argument("--trace-steps", type=int, default=3)
    parser.add_argument("--fresh-compile-cache", action="store_true", default=True)
    parser.add_argument("--output-json", type=str, required=True)
    args = parser.parse_args()

    _configure_env_before_imports(args)

    try:
        res = run_benchmark(args)
    except Exception as exc:
        res = {
            "status": "ERROR",
            "config": vars(args),
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc()[-2000:],
        }

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2))
    print(json.dumps({
        "status": res["status"],
        "model": args.model,
        "mode": args.mode,
        "regime": args.regime,
        "batch": args.batch,
        "seq": args.seq,
        "vmem_limit_kib": args.vmem_limit_kib,
        "metrics": res.get("metrics"),
        "error": res.get("error"),
    }))


if __name__ == "__main__":
    main()
