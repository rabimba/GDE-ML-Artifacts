#!/usr/bin/env python3
"""Phase 4B Pretrained 128-Prompt Parity & 100-Step Real WikiText-2 LoRA Convergence Suite.

Executes every `(model, mode, variant)` in an isolated clean OS subprocess with a fresh
`JAX_COMPILATION_CACHE_DIR`, evaluating:
1. 128-passage pretrained WikiText-2 prefill parity (`32 x B=4, S=256 = 32,768` tokens) +
   128-step `StaticCache` KV decode parity (`32 steps x B=4` at `kv_len=512..543`), reporting
   exact fp32 KL(P_B1 || P_cand), max/mean |logit diff|, top-1 agreement, and WikiText-2 PPL.
2. 100-step real WikiText-2 LoRA (`r=16, alpha=32`) + compiled `AdamW.step()` training
   convergence (`204,800` tokens), reporting full 100-step loss curves and pre/post validation PPL.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any


def summarize_convergence_comparison(
    ref_curve: list[float],
    cand_curve: list[float],
    ref_val_nll_before: float,
    cand_val_nll_before: float,
    ref_val_nll_after: float,
    cand_val_nll_after: float,
) -> dict[str, float | int]:
    """Compare candidate 100-step training curve and pre/post validation NLL/PPL against reference."""
    if len(ref_curve) != len(cand_curve) or not ref_curve:
        raise ValueError("ref_curve and cand_curve must have identical non-zero length")

    diffs = [abs(float(a) - float(b)) for a, b in zip(ref_curve, cand_curve)]
    mae = sum(diffs) / len(diffs)
    max_diff = max(diffs)

    ref_ppl_before = math.exp(min(float(ref_val_nll_before), 20.0))
    cand_ppl_before = math.exp(min(float(cand_val_nll_before), 20.0))
    ref_ppl_after = math.exp(min(float(ref_val_nll_after), 20.0))
    cand_ppl_after = math.exp(min(float(cand_val_nll_after), 20.0))
    rel_ppl_pct = abs(cand_ppl_after - ref_ppl_after) / max(ref_ppl_after, 1e-9) * 100.0

    return {
        "steps": len(ref_curve),
        "ref_train_loss_start": round(float(ref_curve[0]), 6),
        "ref_train_loss_end": round(float(ref_curve[-1]), 6),
        "cand_train_loss_start": round(float(cand_curve[0]), 6),
        "cand_train_loss_end": round(float(cand_curve[-1]), 6),
        "trajectory_mae": round(mae, 6),
        "trajectory_max_abs_diff": round(max_diff, 6),
        "ref_val_nll_before": round(float(ref_val_nll_before), 6),
        "cand_val_nll_before": round(float(cand_val_nll_before), 6),
        "ref_val_nll_after": round(float(ref_val_nll_after), 6),
        "cand_val_nll_after": round(float(cand_val_nll_after), 6),
        "ref_val_ppl_before": round(ref_ppl_before, 4),
        "cand_val_ppl_before": round(cand_ppl_before, 4),
        "ref_val_ppl_after": round(ref_ppl_after, 4),
        "cand_val_ppl_after": round(cand_ppl_after, 4),
        "val_ppl_rel_diff_pct": round(rel_ppl_pct, 4),
    }


def _setup_worker_paths(autokernel_path: str) -> None:
    os.environ["JAX_COMPILATION_CACHE_DIR"] = tempfile.mkdtemp(prefix="p4b_par_cache_")
    if autokernel_path:
        ak_p = Path(autokernel_path)
        if ak_p.is_file() and (ak_p.name.endswith(".tar.gz") or ak_p.name.endswith(".tgz")):
            import tarfile

            extract_dir = Path(tempfile.mkdtemp(prefix="autokernel_pkg_"))
            with tarfile.open(ak_p, "r:gz") as tf:
                tf.extractall(extract_dir, filter="data")
            sys.path.insert(0, str(extract_dir))
        else:
            sys.path.insert(0, str(ak_p.resolve()))
    bench_dir = str(Path(__file__).resolve().parent)
    if bench_dir not in sys.path:
        sys.path.insert(0, bench_dir)


def _run_eval_parity_worker(args: argparse.Namespace) -> int:
    _setup_worker_paths(args.autokernel_path)
    import torch
    import torch.nn.functional as F
    import torch_tpu  # noqa: F401
    from autokernel import init_tpu, patch_static_cache_for_compile
    from phase4b_eval_worker import apply_variant_to_model, load_pretrained_causal_lm
    from phase4b_lib import pack_token_ids_into_batches, resolve_pack_bos_token_id
    from transformers.cache_utils import StaticCache

    init_tpu(chip=0, defer_and_fuse=False, wait_for_vfio_s=15.0)
    device = torch.device("tpu")
    model, tok, meta = load_pretrained_causal_lm(args.model, device=device, local_files_only=True)
    model.eval()
    bos_id = resolve_pack_bos_token_id(tok)

    corpus = json.loads(Path(args.corpus_path).read_text())
    test_toks = [tok.encode(t, add_special_tokens=True) for t in corpus["test_passages"][:128]]
    # 32 batches x (B=4, S=256) = 128 prompts (32,768 tokens)
    prefill_batches = pack_token_ids_into_batches(
        test_toks, batch_size=4, seq_len=256, max_batches=32, bos_token_id=bos_id
    )

    # Phase 1: Prefill parity (variant applied for prefill regime)
    apply_variant_to_model(
        model,
        model_key=args.model,
        regime="prefill",
        variant=args.variant,
        softcap=meta["softcap"],
        rmsnorm_max_tile=512,
    )

    def _prefill_fwd(ids: torch.Tensor) -> torch.Tensor:
        return model(input_ids=ids, use_cache=False).logits

    compiled_prefill = torch.compile(_prefill_fwd, backend="tpu", dynamic=False)

    total_nll = 0.0
    total_toks = 0
    top1_list: list[torch.Tensor] = []
    last_logits_list: list[torch.Tensor] = []

    with torch.no_grad():
        for b_cpu in prefill_batches:
            b_tpu = b_cpu.to(device)
            logits = compiled_prefill(b_tpu)
            torch.accelerator.synchronize()
            logits_cpu = logits.detach().to(torch.float32).cpu()
            shift_logits = logits_cpu[:, :-1, :].reshape(-1, logits_cpu.shape[-1])
            shift_labels = b_cpu[:, 1:].reshape(-1)
            nll_sum = float(F.cross_entropy(shift_logits, shift_labels, reduction="sum").item())
            total_nll += nll_sum
            total_toks += int(shift_labels.numel())
            top1_list.append(logits_cpu.argmax(dim=-1).to(torch.int32))
            last_logits_list.append(logits_cpu[:, -1, :].to(torch.bfloat16))

    del compiled_prefill
    # Reload clean model for decode_kv parity with decode_kv regime flags
    del model
    import gc

    gc.collect()
    torch._dynamo.reset()
    model_dec, _, _ = load_pretrained_causal_lm(args.model, device=device, local_files_only=True)
    model_dec.eval()
    apply_variant_to_model(
        model_dec,
        model_key=args.model,
        regime="decode_kv",
        variant=args.variant,
        softcap=meta["softcap"],
        rmsnorm_max_tile=512,
    )

    decode_pack = pack_token_ids_into_batches(
        test_toks, batch_size=4, seq_len=545, max_batches=1, bos_token_id=bos_id
    )[0].to(device)
    prompt_512 = decode_pack[:, :512].contiguous()
    continuation_32 = decode_pack[:, 512:544].contiguous()
    static_cache = StaticCache(config=model_dec.config, max_cache_len=560)

    with torch.no_grad():
        _ = model_dec(input_ids=prompt_512, past_key_values=static_cache, use_cache=True)
        torch.accelerator.synchronize()

    patch_static_cache_for_compile(static_cache)

    def _dec_step(ids: torch.Tensor, cpos: torch.Tensor) -> torch.Tensor:
        return model_dec(
            input_ids=ids,
            past_key_values=static_cache,
            cache_position=cpos,
            use_cache=True,
            logits_to_keep=1,
        ).logits

    compiled_dec = torch.compile(_dec_step, backend="tpu", dynamic=False)
    dec_logits_list: list[torch.Tensor] = []
    with torch.no_grad():
        for step_i in range(32):
            cur_ids = continuation_32[:, step_i : step_i + 1].contiguous()
            cpos = torch.tensor([512 + step_i], device=device, dtype=torch.long)
            out_l = compiled_dec(cur_ids, cpos)
            torch.accelerator.synchronize()
            dec_logits_list.append(out_l.detach().squeeze(1).to(device="cpu", dtype=torch.bfloat16))

    mean_nll = total_nll / max(total_toks, 1)
    payload = {
        "model": args.model,
        "variant": args.variant,
        "val_nll": mean_nll,
        "val_ppl": math.exp(min(mean_nll, 20.0)),
        "eval_tokens": total_toks,
        "top1_ids": torch.cat(top1_list, dim=0),  # (128, 256)
        "prefill_last_logits": torch.cat(last_logits_list, dim=0),  # (128, V) bf16
        "decode_kv_logits": torch.cat(dec_logits_list, dim=0),  # (128, V) bf16
    }
    torch.save(payload, args.worker_out)
    return 0


def _run_train_convergence_worker(args: argparse.Namespace) -> int:
    _setup_worker_paths(args.autokernel_path)
    import torch
    import torch.nn.functional as F
    import torch_tpu  # noqa: F401
    from autokernel import init_tpu
    from phase4b_eval_worker import apply_variant_to_model, load_pretrained_causal_lm, resolve_variant_flags
    from phase4b_lib import build_lora_adamw, inject_lora, pack_token_ids_into_batches, resolve_pack_bos_token_id

    init_tpu(chip=0, defer_and_fuse=False, wait_for_vfio_s=15.0)
    device = torch.device("tpu")
    model, tok, meta = load_pretrained_causal_lm(args.model, device=device, local_files_only=True)
    bos_id = resolve_pack_bos_token_id(tok)
    lora_params, lora_wrapped = inject_lora(model, rank=16, alpha=32.0, seed=101)
    flags = resolve_variant_flags(args.model, "train_lora", args.variant)
    _, _, fused_lm_head = apply_variant_to_model(
        model,
        model_key=args.model,
        regime="train_lora",
        variant=args.variant,
        softcap=meta["softcap"],
        rmsnorm_max_tile=512,
        chunk_tokens=512,
    )

    corpus = json.loads(Path(args.corpus_path).read_text())
    train_toks = [tok.encode(t, add_special_tokens=True) for t in corpus["train_passages"]]
    test_toks = [tok.encode(t, add_special_tokens=True) for t in corpus["test_passages"][:64]]

    train_batches_cpu = pack_token_ids_into_batches(
        train_toks, batch_size=4, seq_len=512, max_batches=args.steps, bos_token_id=bos_id
    )
    val_batches_cpu = pack_token_ids_into_batches(
        test_toks, batch_size=4, seq_len=256, max_batches=16, bos_token_id=bos_id
    )

    def _eval_val_fn(ids: torch.Tensor) -> torch.Tensor:
        return model(input_ids=ids, use_cache=False).logits

    compiled_val = torch.compile(_eval_val_fn, backend="tpu", dynamic=False)

    def _measure_val_nll() -> float:
        model.eval()
        nll_sum = 0.0
        tok_cnt = 0
        with torch.no_grad():
            for vb in val_batches_cpu:
                vb_tpu = vb.to(device)
                logits = compiled_val(vb_tpu)
                torch.accelerator.synchronize()
                l_cpu = logits.detach().to(torch.float32).cpu()
                sl = l_cpu[:, :-1, :].reshape(-1, l_cpu.shape[-1])
                sy = vb[:, 1:].reshape(-1)
                nll_sum += float(F.cross_entropy(sl, sy, reduction="sum").item())
                tok_cnt += int(sy.numel())
        return nll_sum / max(tok_cnt, 1)

    val_nll_before = _measure_val_nll()

    model.train()
    optimizer = build_lora_adamw(lora_params, lr=2e-4)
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

    compiled_train = torch.compile(_fwd_bwd, backend="tpu", dynamic=False)
    compiled_opt = torch.compile(optimizer.step, backend="tpu", dynamic=False)

    loss_curve: list[float] = []
    step_ms_list: list[float] = []
    for step_idx, tb_cpu in enumerate(train_batches_cpu):
        tb_tpu = tb_cpu.to(device)
        t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=False)
        loss = compiled_train(tb_tpu, tb_tpu)
        compiled_opt()
        torch.accelerator.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        loss_val = float(loss.detach().to(torch.float32).cpu().item())
        loss_curve.append(round(loss_val, 6))
        if step_idx >= 3:
            step_ms_list.append(dt_ms)

    val_nll_after = _measure_val_nll()
    out = {
        "model": args.model,
        "variant": args.variant,
        "steps": args.steps,
        "lora_wrapped_modules": lora_wrapped,
        "lora_trainable_params": sum(p.numel() for p in lora_params),
        "val_nll_before": round(val_nll_before, 6),
        "val_ppl_before": round(math.exp(min(val_nll_before, 20.0)), 4),
        "val_nll_after": round(val_nll_after, 6),
        "val_ppl_after": round(math.exp(min(val_nll_after, 20.0)), 4),
        "median_step_ms": round(float(statistics.median(step_ms_list)), 4) if step_ms_list else None,
        "loss_curve": loss_curve,
    }
    Path(args.worker_out).write_text(json.dumps(out, indent=2))
    return 0


def run_suite(args: argparse.Namespace) -> dict[str, Any]:
    bench_dir = str(Path(__file__).resolve().parent)
    if bench_dir not in sys.path:
        sys.path.insert(0, bench_dir)
    import torch
    from phase4b_lib import compute_logit_parity_metrics, run_isolated_tpu_subprocess

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    results: dict[str, Any] = {"models": {}}
    tmp_dir = Path(tempfile.mkdtemp(prefix="p4b_parity_suite_"))

    try:
        for mkey in models:
            print(f"[ParitySuite] Starting model={mkey}", flush=True)
            m_res: dict[str, Any] = {"parity_128_prompts": {}, "lora_100_step_convergence": {}}

            # 1. Pretrained 128-prompt prefill + 128-step decode_kv parity (B1_compile vs AK_gated vs AK_full)
            pt_files: dict[str, Path] = {}
            for var in ("B1_compile", "AK_gated", "AK_full"):
                pt_out = tmp_dir / f"par_{mkey}_{var}.pt"
                cmd = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--worker-mode",
                    "eval_parity",
                    "--model",
                    mkey,
                    "--variant",
                    var,
                    "--corpus-path",
                    args.corpus_path,
                    "--autokernel-path",
                    args.autokernel_path,
                    "--worker-out",
                    str(pt_out),
                ]
                run_isolated_tpu_subprocess(cmd, check=True)
                pt_files[var] = pt_out

            ref_pt = torch.load(pt_files["B1_compile"], weights_only=False)
            m_res["parity_128_prompts"]["B1_compile_baseline"] = {
                "val_nll": round(float(ref_pt["val_nll"]), 6),
                "val_ppl": round(float(ref_pt["val_ppl"]), 4),
                "eval_tokens": int(ref_pt["eval_tokens"]),
            }
            for cand_var in ("AK_gated", "AK_full"):
                cand_pt = torch.load(pt_files[cand_var], weights_only=False)
                prefill_metrics = compute_logit_parity_metrics(
                    ref_pt["prefill_last_logits"], cand_pt["prefill_last_logits"]
                )
                decode_metrics = compute_logit_parity_metrics(
                    ref_pt["decode_kv_logits"], cand_pt["decode_kv_logits"]
                )
                all_tok_top1 = float(
                    (ref_pt["top1_ids"] == cand_pt["top1_ids"]).to(torch.float32).mean().item()
                )
                m_res["parity_128_prompts"][cand_var] = {
                    "val_nll": round(float(cand_pt["val_nll"]), 6),
                    "val_ppl": round(float(cand_pt["val_ppl"]), 4),
                    "val_ppl_abs_diff": round(abs(float(cand_pt["val_ppl"]) - float(ref_pt["val_ppl"])), 6),
                    "all_32768_tokens_top1_agreement": round(all_tok_top1, 6),
                    "prefill_128_prompts_final_logits": prefill_metrics,
                    "decode_kv_128_steps_logits": decode_metrics,
                }
            for p in pt_files.values():
                p.unlink(missing_ok=True)

            # 2. 100-step real WikiText-2 LoRA + AdamW convergence (B1_compile vs AK_gated vs AK_full)
            conv_raw: dict[str, dict[str, Any]] = {}
            for var in ("B1_compile", "AK_gated", "AK_full"):
                j_out = tmp_dir / f"conv_{mkey}_{var}.json"
                cmd = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--worker-mode",
                    "train_convergence",
                    "--model",
                    mkey,
                    "--variant",
                    var,
                    "--steps",
                    str(args.steps),
                    "--corpus-path",
                    args.corpus_path,
                    "--autokernel-path",
                    args.autokernel_path,
                    "--worker-out",
                    str(j_out),
                ]
                run_isolated_tpu_subprocess(cmd, check=True)
                conv_raw[var] = json.loads(j_out.read_text())
                j_out.unlink(missing_ok=True)

            m_res["lora_100_step_convergence"]["runs"] = conv_raw
            m_res["lora_100_step_convergence"]["comparisons_vs_B1"] = {
                cand_var: summarize_convergence_comparison(
                    ref_curve=conv_raw["B1_compile"]["loss_curve"],
                    cand_curve=conv_raw[cand_var]["loss_curve"],
                    ref_val_nll_before=conv_raw["B1_compile"]["val_nll_before"],
                    cand_val_nll_before=conv_raw[cand_var]["val_nll_before"],
                    ref_val_nll_after=conv_raw["B1_compile"]["val_nll_after"],
                    cand_val_nll_after=conv_raw[cand_var]["val_nll_after"],
                )
                for cand_var in ("AK_gated", "AK_full")
            }
            results["models"][mkey] = m_res
            print(f"[ParitySuite] Completed model={mkey}", flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 4B Parity + LoRA Convergence Suite")
    parser.add_argument("--worker-mode", choices=["", "eval_parity", "train_convergence"], default="")
    parser.add_argument("--model", default="llama3_2_3b")
    parser.add_argument("--models", default="gemma4_e2b,qwen3_4b,llama3_2_3b")
    parser.add_argument("--variant", default="B1_compile")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--corpus-path", default="wikitext2_corpus.json")
    parser.add_argument("--autokernel-path", default="")
    parser.add_argument("--worker-out", default="")
    parser.add_argument("--out-json", default="phase4b_parity_convergence.json")
    args = parser.parse_args()

    from phase4b_lib import exit_cleanly

    if args.worker_mode == "eval_parity":
        return exit_cleanly(_run_eval_parity_worker(args))
    if args.worker_mode == "train_convergence":
        return exit_cleanly(_run_train_convergence_worker(args))

    res = run_suite(args)
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(res, indent=2))
    print("PHASE4B_PARITY_CONVERGENCE_DONE", flush=True)
    return exit_cleanly(0)


if __name__ == "__main__":
    if "--worker-mode" not in sys.argv:
        os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from phase4b_lib import run_entrypoint

    raise SystemExit(run_entrypoint(main))
