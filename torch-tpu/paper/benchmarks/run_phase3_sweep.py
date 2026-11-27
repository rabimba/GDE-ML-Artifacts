#!/usr/bin/env python3
"""Resumable Phase 3 isolated tpu7x benchmark sweep driver.

Runs each (model, regime, variant) cell in a fresh TPU process via `runtime.py compute run`,
writes per-cell JSON into `paper/benchmarks/phase3_results/`, and writes optional XProf trace
tarballs outside the repo (`/tmp` / session temp dir) to preserve repo hygiene.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

RUNTIME = Path.home() / ".tpu-agent-suite/packages/tpu-agent-suite@0.7.0/framework/runtime.py"
WORKER = Path("paper/benchmarks/phase3_eval_worker.py")
PKG_TAR = Path("/private/var/folders/6v/d2458d5j3r78w9tm_hqcl05h0000gp/T/opencode/autokernel_pkg.tar.gz")
RESULTS_DIR = Path("paper/benchmarks/phase3_results")
TRACES_DIR = Path("/private/var/folders/6v/d2458d5j3r78w9tm_hqcl05h0000gp/T/opencode/phase3_traces")


CELLS: dict[str, list[dict]] = {
    "gemma4_infer": [
        # Prefill (B=4, S=512, logits_to_keep=1)
        {"id": "gemma4_prefill_B1", "model": "gemma4_e2b", "regime": "prefill", "variant": "B1_compile", "batch": 4, "seq": 512, "logits_to_keep": 1},
        {"id": "gemma4_prefill_K1", "model": "gemma4_e2b", "regime": "prefill", "variant": "K1_rmsnorm", "batch": 4, "seq": 512, "logits_to_keep": 1, "trace": True},
        {"id": "gemma4_prefill_NEG", "model": "gemma4_e2b", "regime": "prefill", "variant": "NEG_mlp", "batch": 4, "seq": 512, "logits_to_keep": 1},
        # Decode stateless B=1 (B=1, S=1)
        {"id": "gemma4_dec1_B1", "model": "gemma4_e2b", "regime": "decode_b1", "variant": "B1_compile", "batch": 1, "seq": 1},
        {"id": "gemma4_dec1_K3", "model": "gemma4_e2b", "regime": "decode_b1", "variant": "K3_decode_attn", "batch": 1, "seq": 1},
        {"id": "gemma4_dec1_AK", "model": "gemma4_e2b", "regime": "decode_b1", "variant": "AK_v03_full", "batch": 1, "seq": 1},
        # Decode stateless B=8 (B=8, S=1)
        {"id": "gemma4_dec8_B1", "model": "gemma4_e2b", "regime": "decode_b8", "variant": "B1_compile", "batch": 8, "seq": 1},
        {"id": "gemma4_dec8_K1", "model": "gemma4_e2b", "regime": "decode_b8", "variant": "K1_rmsnorm", "batch": 8, "seq": 1},
        {"id": "gemma4_dec8_K3", "model": "gemma4_e2b", "regime": "decode_b8", "variant": "K3_decode_attn", "batch": 8, "seq": 1, "trace": True},
        {"id": "gemma4_dec8_AK", "model": "gemma4_e2b", "regime": "decode_b8", "variant": "AK_v03_full", "batch": 8, "seq": 1, "trace": True},
        # Decode with StaticCache KV-cache (B=8, kv_len=512, q=1)
        {"id": "gemma4_deckv_B1", "model": "gemma4_e2b", "regime": "decode_kv", "variant": "B1_compile", "batch": 8, "seq": 1, "kv_len": 512, "trace": True},
        {"id": "gemma4_deckv_K3", "model": "gemma4_e2b", "regime": "decode_kv", "variant": "K3_decode_attn", "batch": 8, "seq": 1, "kv_len": 512},
        {"id": "gemma4_deckv_AK", "model": "gemma4_e2b", "regime": "decode_kv", "variant": "AK_v03_full", "batch": 8, "seq": 1, "kv_len": 512, "trace": True},
    ],
    "gemma4_train": [
        # Full-param training (B=2, S=512)
        {"id": "gemma4_train_B1", "model": "gemma4_e2b", "regime": "train", "variant": "B1_compile", "batch": 2, "seq": 512, "warmup": 5, "iters": 15},
        {"id": "gemma4_train_K1", "model": "gemma4_e2b", "regime": "train", "variant": "K1_rmsnorm", "batch": 2, "seq": 512, "warmup": 5, "iters": 15},
        {"id": "gemma4_train_K2", "model": "gemma4_e2b", "regime": "train", "variant": "K2_scan_ce", "batch": 2, "seq": 512, "warmup": 5, "iters": 15},
        {"id": "gemma4_train_K4", "model": "gemma4_e2b", "regime": "train", "variant": "K4_freeze_ple", "batch": 2, "seq": 512, "warmup": 5, "iters": 15},
        {"id": "gemma4_train_NEG", "model": "gemma4_e2b", "regime": "train", "variant": "NEG_mlp", "batch": 2, "seq": 512, "warmup": 5, "iters": 15},
        {"id": "gemma4_train_AK", "model": "gemma4_e2b", "regime": "train", "variant": "AK_v03_full", "batch": 2, "seq": 512, "warmup": 5, "iters": 15},
        {"id": "gemma4_train_AK_vmem", "model": "gemma4_e2b", "regime": "train", "variant": "AK_v03_full", "batch": 2, "seq": 512, "warmup": 5, "iters": 15, "vmem_kib": 61440},
        # Larger microbatch HBM scaling (B=8, S=512 = 4096 tok/step)
        {"id": "gemma4_train_b8_B1", "model": "gemma4_e2b", "regime": "train", "variant": "B1_compile", "batch": 8, "seq": 512, "warmup": 4, "iters": 10},
        {"id": "gemma4_train_b8_K2", "model": "gemma4_e2b", "regime": "train", "variant": "K2_scan_ce", "batch": 8, "seq": 512, "warmup": 4, "iters": 10},
        # LoRA / frozen-LM-head training (B=2, S=512)
        {"id": "gemma4_train_lora_B1", "model": "gemma4_e2b", "regime": "train", "variant": "B1_compile", "batch": 2, "seq": 512, "warmup": 5, "iters": 15, "freeze_lm_head": True},
        {"id": "gemma4_train_lora_K2", "model": "gemma4_e2b", "regime": "train", "variant": "K2_scan_ce", "batch": 2, "seq": 512, "warmup": 5, "iters": 15, "freeze_lm_head": True},
        {"id": "gemma4_train_lora_AK", "model": "gemma4_e2b", "regime": "train", "variant": "AK_v03_full_lora", "batch": 2, "seq": 512, "warmup": 5, "iters": 15, "trace": True},
        {"id": "gemma4_train_lora_AK_vmem", "model": "gemma4_e2b", "regime": "train", "variant": "AK_v03_full_lora", "batch": 2, "seq": 512, "warmup": 5, "iters": 15, "vmem_kib": 61440},
    ],
    "qwen3_all": [
        # Prefill (B=4, S=512, logits_to_keep=1)
        {"id": "qwen3_prefill_B1", "model": "qwen3_4b", "regime": "prefill", "variant": "B1_compile", "batch": 4, "seq": 512, "logits_to_keep": 1},
        {"id": "qwen3_prefill_K1", "model": "qwen3_4b", "regime": "prefill", "variant": "K1_rmsnorm", "batch": 4, "seq": 512, "logits_to_keep": 1, "trace": True},
        {"id": "qwen3_prefill_NEG", "model": "qwen3_4b", "regime": "prefill", "variant": "NEG_mlp", "batch": 4, "seq": 512, "logits_to_keep": 1},
        # Decode stateless B=8 (B=8, S=1)
        {"id": "qwen3_dec8_B1", "model": "qwen3_4b", "regime": "decode_b8", "variant": "B1_compile", "batch": 8, "seq": 1},
        {"id": "qwen3_dec8_K3", "model": "qwen3_4b", "regime": "decode_b8", "variant": "K3_decode_attn", "batch": 8, "seq": 1},
        {"id": "qwen3_dec8_AK", "model": "qwen3_4b", "regime": "decode_b8", "variant": "AK_v03_full", "batch": 8, "seq": 1},
        # Decode with StaticCache KV-cache (B=8, kv_len=512, q=1)
        {"id": "qwen3_deckv_B1", "model": "qwen3_4b", "regime": "decode_kv", "variant": "B1_compile", "batch": 8, "seq": 1, "kv_len": 512},
        {"id": "qwen3_deckv_AK", "model": "qwen3_4b", "regime": "decode_kv", "variant": "AK_v03_full", "batch": 8, "seq": 1, "kv_len": 512, "trace": True},
        # Training (B=2, S=512)
        {"id": "qwen3_train_B1", "model": "qwen3_4b", "regime": "train", "variant": "B1_compile", "batch": 2, "seq": 512, "warmup": 5, "iters": 15},
        {"id": "qwen3_train_K1", "model": "qwen3_4b", "regime": "train", "variant": "K1_rmsnorm", "batch": 2, "seq": 512, "warmup": 5, "iters": 15},
        {"id": "qwen3_train_K2", "model": "qwen3_4b", "regime": "train", "variant": "K2_scan_ce", "batch": 2, "seq": 512, "warmup": 5, "iters": 15},
        {"id": "qwen3_train_NEG", "model": "qwen3_4b", "regime": "train", "variant": "NEG_mlp", "batch": 2, "seq": 512, "warmup": 5, "iters": 15},
        {"id": "qwen3_train_AK", "model": "qwen3_4b", "regime": "train", "variant": "AK_v03_full", "batch": 2, "seq": 512, "warmup": 5, "iters": 15},
        {"id": "qwen3_train_lora_B1", "model": "qwen3_4b", "regime": "train", "variant": "B1_compile", "batch": 2, "seq": 512, "warmup": 5, "iters": 15, "freeze_lm_head": True},
        {"id": "qwen3_train_lora_AK", "model": "qwen3_4b", "regime": "train", "variant": "AK_v03_full_lora", "batch": 2, "seq": 512, "warmup": 5, "iters": 15},
    ],
}


def run_cell(cell: dict, force: bool = False) -> dict:
    cid = cell["id"]
    out_json = RESULTS_DIR / f"{cid}.json"
    if out_json.exists() and not force:
        try:
            existing = json.loads(out_json.read_text())
            if existing.get("status") == "ok":
                print(
                    f"[SKIP] {cid:26s} median={existing['median_ms']:8.3f} ms  "
                    f"tok/s={existing['tok_per_s']:9.1f}  hbm={existing['peak_hbm_gib']} GiB",
                    flush=True,
                )
                return existing
        except Exception:
            pass

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    TRACES_DIR.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        str(RUNTIME),
        "compute",
        "--package",
        "tpu-agent-suite@0.7.0",
        "run",
        "--name",
        f"p3-{cid.replace('_', '-')}",
        "--timeout",
        "600",
        "--code",
        str(WORKER),
        "--input",
        f"{PKG_TAR}:autokernel_pkg.tar.gz",
        "--output",
        f"res.json:{out_json.resolve()}",
    ]
    want_trace = bool(cell.get("trace", False))
    trace_local = TRACES_DIR / f"{cid}.tar.gz"
    if want_trace:
        cmd.extend(["--output", f"trace.tar.gz:{trace_local.resolve()}"])

    cmd.extend([
        "--",
        "--model",
        cell["model"],
        "--mode",
        cell.get("mode", "compile"),
        "--regime",
        cell["regime"],
        "--variant",
        cell["variant"],
        "--batch",
        str(cell["batch"]),
        "--seq",
        str(cell["seq"]),
        "--warmup",
        str(cell.get("warmup", 8)),
        "--iters",
        str(cell.get("iters", 25)),
        "--fresh-compile-cache",
        "--autokernel-path",
        "autokernel_pkg.tar.gz",
        "--out-json",
        "res.json",
    ])
    if cell.get("logits_to_keep", 0):
        cmd.extend(["--logits-to-keep", str(cell["logits_to_keep"])])
    if cell.get("kv_len"):
        cmd.extend(["--kv-len", str(cell["kv_len"])])
    if cell.get("vmem_kib"):
        cmd.extend(["--vmem-kib", str(cell["vmem_kib"])])
    if cell.get("freeze_lm_head"):
        cmd.append("--freeze-lm-head")
    if want_trace:
        cmd.extend(["--trace-dir", "xprof_trace", "--trace-tar", "trace.tar.gz", "--trace-steps", "3"])

    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.time() - t0
    if out_json.exists():
        data = json.loads(out_json.read_text())
        if data.get("status") == "ok":
            print(
                f"[ OK ] {cid:26s} median={data['median_ms']:8.3f} ms  iqr={data['iqr_ms']:6.3f}  "
                f"tok/s={data['tok_per_s']:9.1f}  hbm={data['peak_hbm_gib']} GiB  ({dt:.0f}s)",
                flush=True,
            )
            return data
        print(f"[ERR ] {cid:26s} worker error: {data.get('error')} ({dt:.0f}s)", flush=True)
        return data

    print(f"[FAIL] {cid:26s} rc={proc.returncode} ({dt:.0f}s)\n{proc.stderr[-600:]}", flush=True)
    return {"status": "failed", "id": cid, "rc": proc.returncode}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True, choices=["gemma4_infer", "gemma4_train", "qwen3_all", "all"])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    groups = ["gemma4_infer", "gemma4_train", "qwen3_all"] if args.group == "all" else [args.group]
    results = []
    for g in groups:
        print(f"=== Running group: {g} ({len(CELLS[g])} cells) ===", flush=True)
        for cell in CELLS[g]:
            results.append(run_cell(cell, force=args.force))

    ok_n = sum(1 for r in results if r.get("status") == "ok")
    print(f"=== Completed {ok_n}/{len(results)} cells successfully ===", flush=True)
    return 0 if ok_n == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
