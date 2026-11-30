#!/usr/bin/env python3
"""Phase 4B isolated single-trial benchmark worker on Cloud TPU (`torch_tpu`).

Supports:
- Pretrained checkpoints (`google/gemma-4-E2B-it`, `Qwen/Qwen3-4B`, `unsloth/Llama-3.2-3B-Instruct`)
- Real WikiText-2 token batches (`--corpus-path`)
- Realistic LoRA (`r=16, alpha=32`) + `torch.optim.AdamW.step()` inside the timed training step
- `NEG_tiled` (2D VMEM-tiled `PallasGeGLU` / `PallasSwiGLU` with `col_tile <= 2048`)
- `B5_fwd_only_rmsnorm` (Pallas Mosaic forward + PyTorch/XLA autograd backward)
- Clean XProf trace capture (`--trace-dir` / `--trace-tar`)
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
from pathlib import Path
from typing import Any


def resolve_variant_flags(model_key: str, regime: str, variant: str) -> dict[str, bool]:
    """Deterministically map `(model_key, regime, variant)` to concrete patcher/ablation flags."""
    is_gemma = model_key == "gemma4_e2b"
    is_decode = regime.startswith("decode")
    is_train = regime.startswith("train")

    flags = {
        "patch_rmsnorm": False,
        "use_b5_fwd_only_rmsnorm": False,
        "patch_swiglu": False,
        "patch_geglu": False,
        "patch_decode_attn": False,
        "freeze_ple": False,
        "use_k2": False,
    }

    if variant == "B1_compile":
        return flags
    if variant == "K1_rmsnorm":
        flags["patch_rmsnorm"] = True
        return flags
    if variant == "B5_fwd_only_rmsnorm":
        flags["use_b5_fwd_only_rmsnorm"] = True
        return flags
    if variant == "K2_scan_ce":
        flags["use_k2"] = True
        return flags
    if variant == "K3_decode_attn":
        flags["patch_decode_attn"] = True
        return flags
    if variant == "NEG_tiled":
        flags["patch_geglu"] = is_gemma
        flags["patch_swiglu"] = not is_gemma
        return flags
    if variant == "AK_full":
        flags["patch_rmsnorm"] = True
        flags["patch_decode_attn"] = is_decode
        flags["freeze_ple"] = is_gemma and is_train
        flags["use_k2"] = is_train
        return flags
    if variant == "AK_gated":
        flags["patch_rmsnorm"] = is_decode
        flags["patch_decode_attn"] = is_decode
        flags["freeze_ple"] = is_gemma and is_train
        flags["use_k2"] = is_train
        return flags
    raise ValueError(f"Unknown variant: {variant}")


_CLEANUP_DIRS: list[Path] = []


def _configure_env_before_imports(args: argparse.Namespace) -> None:
    ca = os.environ.get("CUSTOM_CA_BUNDLE", "")
    if ca and os.path.exists(ca):
        os.environ.setdefault("SSL_CERT_FILE", ca)
        os.environ.setdefault("REQUESTS_CA_BUNDLE", ca)
        os.environ.setdefault("CURL_CA_BUNDLE", ca)

    default_hf_hub = Path.home() / ".cache" / "huggingface" / "hub"
    workspace_dir = Path("/workspace")
    if (
        "HF_HOME" not in os.environ
        and not default_hf_hub.is_dir()
        and workspace_dir.is_dir()
        and os.access(workspace_dir, os.W_OK)
    ):
        ws_hf = workspace_dir / ".cache" / "huggingface"
        ws_hf.mkdir(parents=True, exist_ok=True)
        os.environ["HF_HOME"] = str(ws_hf)

    tmp_base = str(workspace_dir / ".tmp") if (workspace_dir.is_dir() and os.access(workspace_dir, os.W_OK)) else None
    if tmp_base is not None:
        Path(tmp_base).mkdir(parents=True, exist_ok=True)

    if args.fresh_compile_cache:
        cache_dir = Path(tempfile.mkdtemp(prefix="phase4b_jax_cache_", dir=tmp_base))
        _CLEANUP_DIRS.append(cache_dir)
        os.environ["JAX_COMPILATION_CACHE_DIR"] = str(cache_dir)

    if args.autokernel_path:
        ak_p = Path(args.autokernel_path)
        if ak_p.is_file() and (ak_p.name.endswith(".tar.gz") or ak_p.name.endswith(".tgz")):
            import tarfile

            extract_dir = Path(tempfile.mkdtemp(prefix="autokernel_pkg_", dir=tmp_base))
            _CLEANUP_DIRS.append(extract_dir)
            with tarfile.open(ak_p, "r:gz") as tf:
                tf.extractall(extract_dir, filter="data")
            ak_path = str(extract_dir)
        else:
            ak_path = str(ak_p.resolve())
        if ak_path not in sys.path:
            sys.path.insert(0, ak_path)

    bench_dir = str(Path(__file__).resolve().parent)
    if bench_dir not in sys.path:
        sys.path.insert(0, bench_dir)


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
                return round(float(stats["peak_bytes_in_use"]) / (1024.0**3), 4)
    except Exception:
        pass
    return None


def load_pretrained_causal_lm(model_key: str, device, local_files_only: bool = True):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, Gemma4ForCausalLM, Gemma4ForConditionalGeneration

    if model_key == "gemma4_e2b":
        hf_id = "google/gemma-4-E2B-it"
        tok = AutoTokenizer.from_pretrained(hf_id, local_files_only=local_files_only)
        cond = Gemma4ForConditionalGeneration.from_pretrained(
            hf_id, dtype=torch.bfloat16, local_files_only=local_files_only
        )
        text_cfg = cond.config.text_config
        text_cfg.use_cache = False
        with torch.device("meta"):
            model = Gemma4ForCausalLM(text_cfg)
        model.model = cond.model.language_model.to(device=device, dtype=torch.bfloat16)
        model.lm_head = cond.lm_head.to(device=device, dtype=torch.bfloat16)
        del cond
        gc.collect()
        meta = {
            "hf_id": hf_id,
            "vocab_size": int(text_cfg.vocab_size),
            "softcap": getattr(text_cfg, "final_logit_softcapping", 30.0),
        }
        return model, tok, meta

    if model_key == "qwen3_4b":
        hf_id = "Qwen/Qwen3-4B"
    elif model_key == "llama3_2_3b":
        hf_id = "unsloth/Llama-3.2-3B-Instruct"
    else:
        raise ValueError(f"Unknown model_key: {model_key}")

    tok = AutoTokenizer.from_pretrained(hf_id, local_files_only=local_files_only)
    model = AutoModelForCausalLM.from_pretrained(
        hf_id, dtype=torch.bfloat16, local_files_only=local_files_only
    )
    model.config.use_cache = False
    model = model.to(device=device, dtype=torch.bfloat16)
    meta = {
        "hf_id": hf_id,
        "vocab_size": int(model.config.vocab_size),
        "softcap": getattr(model.config, "final_logit_softcapping", None),
    }
    return model, tok, meta


def _build_corpus_ids(tok, corpus_path: str | None, batch: int, seq: int, split: str, device, vocab_size: int):
    import torch
    from phase4b_lib import pack_token_ids_into_batches, resolve_pack_bos_token_id

    if corpus_path and os.path.exists(corpus_path):
        corpus = json.loads(Path(corpus_path).read_text())
        key = "train_passages" if split == "train" else "test_passages"
        texts = corpus[key]
        tok_lists = [tok.encode(t, add_special_tokens=True) for t in texts[:64]]
        bos_id = resolve_pack_bos_token_id(tok)
        return pack_token_ids_into_batches(
            tok_lists, batch_size=batch, seq_len=seq, max_batches=1, bos_token_id=bos_id
        )[0].to(device)
    torch.manual_seed(123)
    return torch.randint(10, min(vocab_size, 32000), (batch, seq), device=device, dtype=torch.long)


def apply_variant_to_model(
    model,
    model_key: str,
    regime: str,
    variant: str,
    softcap: float | None,
    rmsnorm_max_tile: int = 512,
    chunk_tokens: int = 512,
):
    from autokernel import PallasFusedLMHeadCE, patch_hf
    from phase4b_lib import patch_rmsnorm_b5_fwd_only

    flags = resolve_variant_flags(model_key, regime, variant)
    b5_patched = 0
    if flags["use_b5_fwd_only_rmsnorm"]:
        b5_patched = patch_rmsnorm_b5_fwd_only(model, max_tile=rmsnorm_max_tile)

    patch_rep = patch_hf(
        model,
        patch_rmsnorm=flags["patch_rmsnorm"],
        patch_swiglu=flags["patch_swiglu"],
        patch_geglu=flags["patch_geglu"],
        patch_decode_attn=flags["patch_decode_attn"],
        freeze_ple=flags["freeze_ple"],
        rmsnorm_max_tile=rmsnorm_max_tile,
        mode="compile",
    )

    fused_lm_head = None
    if flags["use_k2"]:
        fused_lm_head = PallasFusedLMHeadCE(
            model.lm_head,
            ignore_index=-100,
            chunk_tokens=chunk_tokens,
            backend="jax_scan",
            softcap=softcap,
        )
    return patch_rep, b5_patched, fused_lm_head


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    import torch_tpu  # noqa: F401
    from autokernel import init_tpu, patch_static_cache_for_compile
    from phase4b_lib import inject_lora
    from torch.profiler import ProfilerActivity, profile, tensorboard_trace_handler
    from torch.tpu.profiler import TpuProfilerConfig

    init_tpu(chip=0, defer_and_fuse=False, wait_for_vfio_s=15.0)
    device = torch.device("tpu")
    t_load0 = time.perf_counter()
    try:
        model, tok, meta = load_pretrained_causal_lm(args.model, device=device, local_files_only=True)
    except OSError:
        model, tok, meta = load_pretrained_causal_lm(args.model, device=device, local_files_only=False)
    load_s = round(time.perf_counter() - t_load0, 3)

    is_train = args.regime == "train_lora"
    flags = resolve_variant_flags(args.model, args.regime, args.variant)

    lora_params: list[torch.nn.Parameter] = []
    lora_wrapped_count = 0
    if is_train:
        lora_params, lora_wrapped_count = inject_lora(
            model,
            rank=args.lora_rank,
            alpha=args.lora_alpha,
            seed=101,
        )
        model.train()
    else:
        model.eval()

    input_ids = _build_corpus_ids(
        tok,
        args.corpus_path,
        batch=args.batch,
        seq=args.seq,
        split=("train" if is_train else "test"),
        device=device,
        vocab_size=meta["vocab_size"],
    )
    labels = input_ids.clone() if is_train else None

    patch_rep, b5_patched, fused_lm_head = apply_variant_to_model(
        model,
        model_key=args.model,
        regime=args.regime,
        variant=args.variant,
        softcap=meta["softcap"],
        rmsnorm_max_tile=args.rmsnorm_max_tile,
        chunk_tokens=args.chunk_tokens,
    )

    static_cache_patched_layers = 0
    if is_train:
        from phase4b_lib import build_lora_adamw

        optimizer = build_lora_adamw(lora_params, lr=args.lr)

        if flags["use_k2"] and fused_lm_head is not None:
            def _fwd_bwd(ids: torch.Tensor, lbls: torch.Tensor) -> torch.Tensor:
                hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state
                loss = fused_lm_head(hidden, labels=lbls, shift_labels=True)
                loss.backward()
                return loss
        else:
            def _fwd_bwd(ids: torch.Tensor, lbls: torch.Tensor) -> torch.Tensor:
                loss = model(input_ids=ids, labels=lbls, use_cache=False).loss
                loss.backward()
                return loss

        compiled_fwd_bwd = torch.compile(_fwd_bwd, backend="tpu", dynamic=False)
        compiled_opt_step = (
            torch.compile(optimizer.step, backend="tpu", dynamic=False)
            if args.compile_optimizer
            else optimizer.step
        )

        def _exec_one():
            t0 = time.perf_counter()
            optimizer.zero_grad(set_to_none=False)
            loss = compiled_fwd_bwd(input_ids, labels)
            compiled_opt_step()
            torch.accelerator.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return dt_ms, loss

    elif args.regime == "decode_kv":
        from transformers.cache_utils import StaticCache

        kv_len = int(args.kv_len)
        max_cache_len = kv_len + 16
        prompt_ids = _build_corpus_ids(
            tok, args.corpus_path, batch=args.batch, seq=kv_len, split="test", device=device, vocab_size=meta["vocab_size"]
        )
        decode_ids = prompt_ids[:, -1:].contiguous()
        cache_pos = torch.tensor([kv_len], device=device, dtype=torch.long)
        static_cache = StaticCache(config=model.config, max_cache_len=max_cache_len)

        with torch.no_grad():
            _ = model(input_ids=prompt_ids, past_key_values=static_cache, use_cache=True)
            torch.accelerator.synchronize()

        if args.patch_static_cache:
            static_cache_patched_layers = patch_static_cache_for_compile(static_cache)

        def _kv_step(ids: torch.Tensor, cpos: torch.Tensor) -> torch.Tensor:
            return model(
                input_ids=ids,
                past_key_values=static_cache,
                cache_position=cpos,
                use_cache=True,
                logits_to_keep=1,
            ).logits

        runner = torch.compile(_kv_step, backend="tpu", dynamic=False)

        def _exec_one():
            with torch.no_grad():
                t0 = time.perf_counter()
                out = runner(decode_ids, cache_pos)
                torch.accelerator.synchronize()
                dt_ms = (time.perf_counter() - t0) * 1000.0
                return dt_ms, out

    else:
        # prefill or decode_b8
        def _fwd(ids: torch.Tensor) -> torch.Tensor:
            if args.logits_to_keep > 0:
                return model(input_ids=ids, use_cache=False, logits_to_keep=args.logits_to_keep).logits
            return model(input_ids=ids, use_cache=False).logits

        runner = torch.compile(_fwd, backend="tpu", dynamic=False)

        def _exec_one():
            with torch.no_grad():
                t0 = time.perf_counter()
                out = runner(input_ids)
                torch.accelerator.synchronize()
                dt_ms = (time.perf_counter() - t0) * 1000.0
                return dt_ms, out

    first_step_ms, first_out = _exec_one()
    initial_loss = round(float(first_out.detach().to(torch.float32).cpu().item()), 6) if is_train else None

    for _ in range(args.warmup):
        _exec_one()

    latencies_ms: list[float] = []
    last_out = None
    for _ in range(args.iters):
        dt, last_out = _exec_one()
        latencies_ms.append(dt)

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
    final_loss = round(float(last_out.detach().to(torch.float32).cpu().item()), 6) if (is_train and last_out is not None) else None

    return {
        "status": "ok",
        "model": args.model,
        "hf_id": meta["hf_id"],
        "regime": args.regime,
        "variant": args.variant,
        "batch": args.batch,
        "seq": args.seq,
        "kv_len": args.kv_len if args.regime == "decode_kv" else None,
        "lora_wrapped_modules": lora_wrapped_count,
        "lora_trainable_params": sum(p.numel() for p in lora_params),
        "compile_optimizer": bool(args.compile_optimizer) if is_train else None,
        "load_s": load_s,
        "first_step_ms": round(first_step_ms, 3),
        "median_ms": round(median_ms, 4),
        "iqr_ms": round(q75 - q25, 4),
        "p95_ms": round(p95, 4),
        "raw_iters_ms": [round(x, 4) for x in latencies_ms],
        "tokens_per_step": tokens_per_step,
        "tok_per_s": round(tok_per_s, 1),
        "peak_hbm_gib": _get_peak_hbm_gib(),
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "b5_patched": b5_patched,
        "patch_summary": {
            "rmsnorm_patched": patch_rep.rmsnorm_patched,
            "unscaled_rmsnorm_patched": patch_rep.unscaled_rmsnorm_patched,
            "swiglu_patched": patch_rep.swiglu_patched,
            "geglu_patched": patch_rep.geglu_patched,
            "decode_attn_patched": patch_rep.decode_attn_patched,
            "ple_frozen": patch_rep.ple_frozen,
            "embedding_boundary_patched": patch_rep.embedding_boundary_patched,
        },
        "static_cache_patched_layers": static_cache_patched_layers,
        "trace_dir": trace_saved,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 4B TPU evaluation worker")
    parser.add_argument("--model", required=True, choices=["gemma4_e2b", "qwen3_4b", "llama3_2_3b"])
    parser.add_argument("--regime", required=True, choices=["prefill", "decode_b8", "decode_kv", "train_lora"])
    parser.add_argument(
        "--variant",
        required=True,
        choices=[
            "B1_compile",
            "K1_rmsnorm",
            "B5_fwd_only_rmsnorm",
            "K2_scan_ce",
            "K3_decode_attn",
            "NEG_tiled",
            "AK_full",
            "AK_gated",
        ],
    )
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--seq", type=int, default=512)
    parser.add_argument("--kv-len", type=int, default=512)
    parser.add_argument("--logits-to-keep", type=int, default=0)
    parser.add_argument("--chunk-tokens", type=int, default=512)
    parser.add_argument("--rmsnorm-max-tile", type=int, default=512)
    parser.add_argument("--glu-col-tile", type=int, default=2048)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=float, default=32.0)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--compile-optimizer", action="store_true", default=True)
    parser.add_argument("--no-compile-optimizer", dest="compile_optimizer", action="store_false")
    parser.add_argument("--patch-static-cache", action="store_true", default=False)
    parser.add_argument("--corpus-path", default="")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--fresh-compile-cache", action="store_true", default=True)
    parser.add_argument("--autokernel-path", default="")
    parser.add_argument("--trace-dir", default="")
    parser.add_argument("--trace-tar", default="")
    parser.add_argument("--trace-steps", type=int, default=3)
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    _configure_env_before_imports(args)
    try:
        res = run_benchmark(args)
    except Exception as exc:
        res = {
            "status": "error",
            "model": args.model,
            "regime": args.regime,
            "variant": args.variant,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(res, indent=2))
    print(f"PHASE4B_CELL_DONE status={res['status']} model={args.model} regime={args.regime} variant={args.variant}", flush=True)
    import shutil

    for d in _CLEANUP_DIRS:
        shutil.rmtree(d, ignore_errors=True)
    from phase4b_lib import exit_cleanly

    return exit_cleanly(0)


if __name__ == "__main__":
    os.environ["JAX_COMPILATION_CACHE_DIR"] = tempfile.mkdtemp(prefix="phase4b_jax_cache_")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from phase4b_lib import run_entrypoint

    raise SystemExit(run_entrypoint(main))
