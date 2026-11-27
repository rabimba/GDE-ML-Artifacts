#!/usr/bin/env python3
"""Phase 3 isolated single-configuration worker for `autokernel v0.3` evaluation on Cloud TPU.

Evaluates one `(model, regime, variant)` in a clean process with fresh `JAX_COMPILATION_CACHE_DIR`,
verifies numerical parity against the unpatched `B1_compile` reference (same seed & weights),
measures steady-state latency (median, IQR, p95, throughput) and peak HBM, and optionally captures
an XProf trace (`*.xplane.pb`) for post-optimization attribution.

Uses native `torch_tpu` (`torch.device("tpu")`) only.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import tempfile
import time
import traceback
from pathlib import Path


def _configure_env_before_imports(args: argparse.Namespace) -> None:
    ca = os.environ.get("CUSTOM_CA_BUNDLE", "")
    if ca and os.path.exists(ca):
        os.environ.setdefault("SSL_CERT_FILE", ca)
        os.environ.setdefault("REQUESTS_CA_BUNDLE", ca)
        os.environ.setdefault("CURL_CA_BUNDLE", ca)

    if args.fresh_compile_cache:
        cache_dir = tempfile.mkdtemp(prefix="phase3_jax_cache_")
        os.environ["JAX_COMPILATION_CACHE_DIR"] = cache_dir

    if args.mode == "defer":
        os.environ["TORCH_TPU_DEFER_AND_FUSE"] = "1"
    else:
        os.environ.pop("TORCH_TPU_DEFER_AND_FUSE", None)

    if getattr(args, "vmem_kib", None):
        flag = f"--xla_tpu_scoped_vmem_limit_kib={int(args.vmem_kib)}"
        cur = os.environ.get("LIBTPU_INIT_ARGS", "").strip()
        os.environ["LIBTPU_INIT_ARGS"] = f"{cur} {flag}".strip() if cur else flag

    if args.autokernel_path:
        ak_p = Path(args.autokernel_path)
        if ak_p.is_file() and (ak_p.name.endswith(".tar.gz") or ak_p.name.endswith(".tgz")):
            import tarfile

            extract_dir = Path(tempfile.mkdtemp(prefix="autokernel_pkg_"))
            with tarfile.open(ak_p, "r:gz") as tf:
                tf.extractall(extract_dir)
            ak_path = str(extract_dir)
        else:
            ak_path = str(ak_p.resolve())
        if ak_path not in sys.path:
            sys.path.insert(0, ak_path)


def _percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * p
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    return sorted_vals[f] + (k - f) * (sorted_vals[c] - sorted_vals[f])


def _get_peak_hbm_gib() -> float | None:
    try:
        import jax

        devs = jax.devices()
        if devs:
            stats = devs[0].memory_stats()
            if isinstance(stats, dict) and "peak_bytes_in_use" in stats:
                return round(float(stats["peak_bytes_in_use"]) / (1024.0 ** 3), 4)
    except Exception:
        pass
    return None


def _build_model(model_key: str, device, seed: int = 42):
    import torch
    from transformers import AutoConfig, Gemma4ForCausalLM, Qwen3ForCausalLM

    torch.manual_seed(seed)
    if model_key == "gemma4_e2b":
        full_cfg = AutoConfig.from_pretrained("google/gemma-4-E2B-it")
        text_cfg = getattr(full_cfg, "text_config", full_cfg)
        text_cfg.use_cache = False
        prev_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            model = Gemma4ForCausalLM(text_cfg)
        finally:
            torch.set_default_dtype(prev_dtype)
        meta = {
            "hf_id": "google/gemma-4-E2B-it",
            "vocab_size": int(text_cfg.vocab_size),
            "softcap": getattr(text_cfg, "final_logit_softcapping", 30.0),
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
            "vocab_size": int(cfg.vocab_size),
            "softcap": None,
        }
    else:
        raise ValueError(f"Unknown model key: {model_key}")

    model = model.to(device=device, dtype=torch.bfloat16)
    return model, meta


def _apply_variant(model, model_key: str, regime: str, variant: str, meta: dict, args: argparse.Namespace):
    from autokernel import PallasFusedLMHeadCE, patch_hf

    patch_rep = None
    fused_lm_head = None
    softcap = meta.get("softcap")
    use_k2 = False

    if getattr(args, "freeze_lm_head", False) or variant in ("AK_v03_full_lora", "AK_v03_gated_lora"):
        lm_head_mod = getattr(model, "lm_head", None)
        if lm_head_mod is not None and hasattr(lm_head_mod, "weight"):
            lm_head_mod.weight.requires_grad_(False)
        emb_mod = getattr(getattr(model, "model", None), "embed_tokens", None)
        if emb_mod is not None and hasattr(emb_mod, "weight"):
            emb_mod.weight.requires_grad_(False)

    if variant == "B1_compile":
        pass
    elif variant == "K1_rmsnorm":
        patch_rep = patch_hf(
            model,
            patch_rmsnorm=True,
            patch_swiglu=False,
            patch_geglu=False,
            patch_decode_attn=False,
            freeze_ple=False,
            rmsnorm_max_tile=args.rmsnorm_max_tile,
        )
    elif variant == "K2_scan_ce":
        fused_lm_head = PallasFusedLMHeadCE(
            model.lm_head,
            ignore_index=-100,
            chunk_tokens=args.chunk_tokens,
            backend="jax_scan",
            softcap=softcap,
        )
        use_k2 = True
    elif variant == "K3_decode_attn":
        patch_rep = patch_hf(
            model,
            patch_rmsnorm=False,
            patch_swiglu=False,
            patch_geglu=False,
            patch_decode_attn=True,
            freeze_ple=False,
        )
    elif variant == "K4_freeze_ple":
        patch_rep = patch_hf(
            model,
            patch_rmsnorm=False,
            patch_swiglu=False,
            patch_geglu=False,
            patch_decode_attn=False,
            freeze_ple=True,
        )
    elif variant == "NEG_mlp":
        is_gemma = model_key == "gemma4_e2b"
        patch_rep = patch_hf(
            model,
            patch_rmsnorm=False,
            patch_swiglu=not is_gemma,
            patch_geglu=is_gemma,
            patch_decode_attn=False,
            freeze_ple=False,
        )
    elif variant in ("AK_v03_full", "AK_v03_full_lora", "AK_v03_gated", "AK_v03_gated_lora"):
        is_decode = regime.startswith("decode")
        is_train = regime == "train"
        is_gated = variant.startswith("AK_v03_gated")
        patch_rep = patch_hf(
            model,
            patch_rmsnorm=(is_decode if is_gated else True),
            patch_swiglu=False,
            patch_geglu=False,
            patch_decode_attn=is_decode,
            freeze_ple=(variant in ("AK_v03_full_lora", "AK_v03_gated_lora") and model_key == "gemma4_e2b" and is_train),
            rmsnorm_max_tile=args.rmsnorm_max_tile,
        )
        if is_train:
            fused_lm_head = PallasFusedLMHeadCE(
                model.lm_head,
                ignore_index=-100,
                chunk_tokens=args.chunk_tokens,
                backend="jax_scan",
                softcap=softcap,
            )
            use_k2 = True
    else:
        raise ValueError(f"Unknown variant: {variant}")

    return patch_rep, fused_lm_head, use_k2


def run_benchmark(args: argparse.Namespace) -> dict:
    import torch
    import torch_tpu  # noqa: F401
    from torch.profiler import ProfilerActivity, profile, tensorboard_trace_handler
    from torch.tpu.profiler import TpuProfilerConfig

    device = torch.device("tpu")
    model, meta = _build_model(args.model, device, seed=42)
    vocab_size = int(meta["vocab_size"])

    torch.manual_seed(123)
    input_ids = torch.randint(10, min(vocab_size, 32000), (args.batch, args.seq), device=device, dtype=torch.long)
    labels = None
    if args.regime == "train":
        model.train()
        labels = input_ids.clone()
        labels[:, : max(1, args.seq // 4)] = -100
    else:
        model.eval()

    # Optional pre-patch eager reference snapshot for numerical parity verification
    ref_tensor = None
    if args.check_parity and args.variant != "B1_compile" and args.regime != "decode_kv":
        if args.regime == "train":
            model.zero_grad(set_to_none=True)
            ref_loss = model(input_ids=input_ids, labels=labels, use_cache=False).loss
            torch.accelerator.synchronize()
            ref_tensor = ref_loss.detach().to(torch.float32).cpu()
            model.zero_grad(set_to_none=True)
        else:
            with torch.no_grad():
                if args.logits_to_keep > 0:
                    ref_out = model(input_ids=input_ids, use_cache=False, logits_to_keep=args.logits_to_keep).logits
                else:
                    ref_out = model(input_ids=input_ids, use_cache=False).logits
                torch.accelerator.synchronize()
                ref_tensor = ref_out.detach().to(torch.float32).cpu()

    patch_rep, fused_lm_head, use_k2 = _apply_variant(model, args.model, args.regime, args.variant, meta, args)

    # Build step function
    if args.regime == "train":
        if use_k2 and fused_lm_head is not None:
            def _step(ids: torch.Tensor, lbls: torch.Tensor) -> torch.Tensor:
                hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state
                loss = fused_lm_head(hidden, labels=lbls, shift_labels=True)
                loss.backward()
                return loss
        else:
            def _step(ids: torch.Tensor, lbls: torch.Tensor) -> torch.Tensor:
                loss = model(input_ids=ids, labels=lbls, use_cache=False).loss
                loss.backward()
                return loss

        runner = torch.compile(_step, backend="tpu", dynamic=False) if args.mode == "compile" else _step

        def _exec_one():
            model.zero_grad(set_to_none=True)
            t0 = time.perf_counter()
            loss = runner(input_ids, labels)
            torch.accelerator.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return dt_ms, loss

    elif args.regime == "decode_kv":
        # KV-cached decode benchmark: prefill `kv_len` prompt into StaticCache, then measure `q=1` step
        from transformers.cache_utils import StaticCache

        kv_len = int(args.kv_len)
        max_cache_len = kv_len + 16
        prompt_ids = torch.randint(10, min(vocab_size, 32000), (args.batch, kv_len), device=device, dtype=torch.long)
        decode_ids = torch.randint(10, min(vocab_size, 32000), (args.batch, 1), device=device, dtype=torch.long)
        cache_pos = torch.tensor([kv_len], device=device, dtype=torch.long)
        static_cache = StaticCache(config=model.config, max_cache_len=max_cache_len)

        with torch.no_grad():
            _ = model(input_ids=prompt_ids, past_key_values=static_cache, use_cache=True)
            torch.accelerator.synchronize()

        static_cache_patched_layers = 0
        if getattr(args, "patch_static_cache", False):
            from autokernel import patch_static_cache_for_compile

            static_cache_patched_layers = patch_static_cache_for_compile(static_cache)

        def _kv_step(ids: torch.Tensor, cpos: torch.Tensor) -> torch.Tensor:
            return model(
                input_ids=ids,
                past_key_values=static_cache,
                cache_position=cpos,
                use_cache=True,
                logits_to_keep=1,
            ).logits

        runner = torch.compile(_kv_step, backend="tpu", dynamic=False) if args.mode == "compile" else _kv_step

        def _exec_one():
            with torch.no_grad():
                t0 = time.perf_counter()
                out = runner(decode_ids, cache_pos)
                torch.accelerator.synchronize()
                dt_ms = (time.perf_counter() - t0) * 1000.0
                return dt_ms, out

    else:
        # prefill / decode_b1 / decode_b8 (stateless)
        if use_k2 and fused_lm_head is not None and args.logits_to_keep > 0:
            def _fwd(ids: torch.Tensor) -> torch.Tensor:
                hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state
                return fused_lm_head(hidden, labels=None, logits_to_keep=args.logits_to_keep)
        elif args.logits_to_keep > 0:
            def _fwd(ids: torch.Tensor) -> torch.Tensor:
                return model(input_ids=ids, use_cache=False, logits_to_keep=args.logits_to_keep).logits
        else:
            def _fwd(ids: torch.Tensor) -> torch.Tensor:
                return model(input_ids=ids, use_cache=False).logits

        runner = torch.compile(_fwd, backend="tpu", dynamic=False) if args.mode == "compile" else _fwd

        def _exec_one():
            with torch.no_grad():
                t0 = time.perf_counter()
                out = runner(input_ids)
                torch.accelerator.synchronize()
                dt_ms = (time.perf_counter() - t0) * 1000.0
                return dt_ms, out

    # Cold step (includes compilation)
    first_step_ms, first_out = _exec_one()

    # Parity check against unpatched eager reference
    parity_info: dict[str, float | bool | None] = {
        "checked": False,
        "max_abs_diff": None,
        "top1_agreement": None,
        "loss_abs_diff": None,
    }
    if ref_tensor is not None:
        cand_cpu = first_out.detach().to(torch.float32).cpu()
        parity_info["checked"] = True
        if args.regime == "train":
            parity_info["loss_abs_diff"] = round(float((cand_cpu - ref_tensor).abs().item()), 6)
            parity_info["max_abs_diff"] = parity_info["loss_abs_diff"]
        else:
            parity_info["max_abs_diff"] = round(float((cand_cpu - ref_tensor).abs().max().item()), 6)
            parity_info["top1_agreement"] = round(
                float((cand_cpu.argmax(dim=-1) == ref_tensor.argmax(dim=-1)).to(torch.float32).mean().item()),
                6,
            )

    # Warmup
    for _ in range(args.warmup):
        _exec_one()

    # Timed steady-state iterations
    latencies_ms: list[float] = []
    last_out = None
    for _ in range(args.iters):
        dt, last_out = _exec_one()
        latencies_ms.append(dt)

    # Optional XProf trace capture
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
        if args.trace_tar:
            import tarfile

            xplanes = list(trace_path.rglob("*.xplane.pb"))
            with tarfile.open(args.trace_tar, "w:gz") as tf:
                for xp in xplanes:
                    tf.add(xp, arcname=str(xp.relative_to(trace_path)))
            trace_saved = f"{args.trace_tar} ({len(xplanes)} xplane.pb files)"

    sorted_ms = sorted(latencies_ms)
    median_ms = float(statistics.median(sorted_ms))
    q25 = _percentile(sorted_ms, 0.25)
    q75 = _percentile(sorted_ms, 0.75)
    p95 = _percentile(sorted_ms, 0.95)
    tokens_per_step = args.batch * (1 if args.regime == "decode_kv" else args.seq)
    tok_per_s = (tokens_per_step / (median_ms / 1000.0)) if median_ms > 0 else 0.0

    final_loss = None
    if args.regime == "train" and last_out is not None:
        final_loss = round(float(last_out.detach().to(torch.float32).cpu().item()), 6)

    patch_summary = None
    if patch_rep is not None:
        patch_summary = {
            "rmsnorm_patched": patch_rep.rmsnorm_patched,
            "unscaled_rmsnorm_patched": patch_rep.unscaled_rmsnorm_patched,
            "swiglu_patched": patch_rep.swiglu_patched,
            "geglu_patched": patch_rep.geglu_patched,
            "decode_attn_patched": patch_rep.decode_attn_patched,
            "ple_frozen": patch_rep.ple_frozen,
        }

    return {
        "status": "ok",
        "model": args.model,
        "hf_id": meta["hf_id"],
        "mode": args.mode,
        "regime": args.regime,
        "variant": args.variant,
        "batch": args.batch,
        "seq": args.seq,
        "kv_len": args.kv_len if args.regime == "decode_kv" else None,
        "logits_to_keep": args.logits_to_keep,
        "chunk_tokens": args.chunk_tokens if use_k2 else None,
        "rmsnorm_max_tile": args.rmsnorm_max_tile,
        "vmem_kib": args.vmem_kib,
        "freeze_lm_head": bool(args.freeze_lm_head or args.variant in ("AK_v03_full_lora", "AK_v03_gated_lora")),
        "first_step_ms": round(first_step_ms, 3),
        "median_ms": round(median_ms, 3),
        "iqr_ms": round(q75 - q25, 3),
        "q25_ms": round(q25, 3),
        "q75_ms": round(q75, 3),
        "p95_ms": round(p95, 3),
        "min_ms": round(sorted_ms[0], 3),
        "max_ms": round(sorted_ms[-1], 3),
        "tokens_per_step": tokens_per_step,
        "tok_per_s": round(tok_per_s, 1),
        "peak_hbm_gib": _get_peak_hbm_gib(),
        "final_loss": final_loss,
        "parity": parity_info,
        "patch_summary": patch_summary,
        "static_cache_patched_layers": locals().get("static_cache_patched_layers", 0),
        "trace_dir": trace_saved,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 3 autokernel v0.3 TPU benchmark worker")
    parser.add_argument("--model", required=True, choices=["gemma4_e2b", "qwen3_4b"])
    parser.add_argument("--mode", default="compile", choices=["compile", "defer", "eager"])
    parser.add_argument("--regime", required=True, choices=["prefill", "decode_b1", "decode_b8", "decode_kv", "train"])
    parser.add_argument(
        "--variant",
        required=True,
        choices=[
            "B1_compile",
            "K1_rmsnorm",
            "K2_scan_ce",
            "K3_decode_attn",
            "K4_freeze_ple",
            "NEG_mlp",
            "AK_v03_full",
            "AK_v03_full_lora",
            "AK_v03_gated",
            "AK_v03_gated_lora",
        ],
    )
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--seq", type=int, required=True)
    parser.add_argument("--kv-len", type=int, default=512)
    parser.add_argument("--logits-to-keep", type=int, default=0)
    parser.add_argument("--chunk-tokens", type=int, default=128)
    parser.add_argument("--rmsnorm-max-tile", type=int, default=512)
    parser.add_argument("--vmem-kib", type=int, default=None)
    parser.add_argument("--freeze-lm-head", action="store_true")
    parser.add_argument("--patch-static-cache", action="store_true")
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--iters", type=int, default=25)
    parser.add_argument("--check-parity", action="store_true")
    parser.add_argument("--fresh-compile-cache", action="store_true")
    parser.add_argument("--autokernel-path", type=str, default="autokernel_pkg")
    parser.add_argument("--trace-dir", type=str, default=None)
    parser.add_argument("--trace-tar", type=str, default=None)
    parser.add_argument("--trace-steps", type=int, default=3)
    parser.add_argument("--out-json", type=str, required=True)
    args = parser.parse_args()

    _configure_env_before_imports(args)

    try:
        result = run_benchmark(args)
    except Exception as exc:
        result = {
            "status": "error",
            "model": args.model,
            "mode": args.mode,
            "regime": args.regime,
            "variant": args.variant,
            "error": repr(exc),
            "traceback": traceback.format_exc(),
        }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)
    return 0 if result.get("status") == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
