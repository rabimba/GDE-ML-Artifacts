#!/usr/bin/env python3
"""Phase 2 suite orchestrator executed on Cloud TPU (`tpu7x`).

Launches isolated worker subprocesses per (model, mode, regime, vmem_limit_kib),
aggregates results into `phase2_baseline_summary.json`, and archives XProf traces
into `phase2_xprof_traces.tar.gz` for `tpu-diagnostics` analysis.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path


EXPERIMENTS = [
    # --- Model 1: google/gemma-4-E2B-it (Primary novel target) ---
    # Prefill B=4, S=512: B0 (Defer), B1 (Compile default), B2 (VMEM-tuned XLA)
    dict(tag="gemma4_prefill_defer", model="gemma4_e2b", mode="defer", regime="prefill", batch=4, seq=512, vmem=None, trace=False),
    dict(tag="gemma4_prefill_compile_default", model="gemma4_e2b", mode="compile", regime="prefill", batch=4, seq=512, vmem=None, trace=True),
    dict(tag="gemma4_prefill_compile_vmem61440", model="gemma4_e2b", mode="compile", regime="prefill", batch=4, seq=512, vmem=61440, trace=False),
    dict(tag="gemma4_prefill_compile_vmem49152", model="gemma4_e2b", mode="compile", regime="prefill", batch=4, seq=512, vmem=49152, trace=False),
    # Decode S=1 (B=1 unaligned & B=8 VPU-aligned)
    dict(tag="gemma4_decode_b1_compile", model="gemma4_e2b", mode="compile", regime="decode", batch=1, seq=1, vmem=None, trace=False),
    dict(tag="gemma4_decode_b8_defer", model="gemma4_e2b", mode="defer", regime="decode", batch=8, seq=1, vmem=None, trace=False),
    dict(tag="gemma4_decode_b8_compile", model="gemma4_e2b", mode="compile", regime="decode", batch=8, seq=1, vmem=None, trace=True),
    # Training Fwd+Bwd (B=2, S=512 with -100 masking & 262k softcapped CE)
    dict(tag="gemma4_train_defer", model="gemma4_e2b", mode="defer", regime="train", batch=2, seq=512, vmem=None, trace=False),
    dict(tag="gemma4_train_compile_default", model="gemma4_e2b", mode="compile", regime="train", batch=2, seq=512, vmem=None, trace=True),
    dict(tag="gemma4_train_compile_vmem61440", model="gemma4_e2b", mode="compile", regime="train", batch=2, seq=512, vmem=61440, trace=False),

    # --- Model 2: Qwen/Qwen3-4B (Mid-scale dense control) ---
    dict(tag="qwen3_4b_prefill_defer", model="qwen3_4b", mode="defer", regime="prefill", batch=4, seq=512, vmem=None, trace=False),
    dict(tag="qwen3_4b_prefill_compile", model="qwen3_4b", mode="compile", regime="prefill", batch=4, seq=512, vmem=None, trace=True),
    dict(tag="qwen3_4b_decode_b8_compile", model="qwen3_4b", mode="compile", regime="decode", batch=8, seq=1, vmem=None, trace=False),
    dict(tag="qwen3_4b_train_defer", model="qwen3_4b", mode="defer", regime="train", batch=2, seq=512, vmem=None, trace=False),
    dict(tag="qwen3_4b_train_compile", model="qwen3_4b", mode="compile", regime="train", batch=2, seq=512, vmem=None, trace=True),
    dict(tag="qwen3_4b_train_compile_vmem61440", model="qwen3_4b", mode="compile", regime="train", batch=2, seq=512, vmem=61440, trace=False),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only-model", choices=["gemma4_e2b", "qwen3_4b"], default=None)
    parser.add_argument("--summary-name", default="phase2_baseline_summary.json")
    parser.add_argument("--traces-name", default="phase2_xprof_traces.tar.gz")
    args = parser.parse_args()

    work_dir = Path(".").resolve()
    worker = work_dir / "phase2_baseline_worker.py"
    results_dir = work_dir / "worker_jsons"
    traces_root = work_dir / "xprof_traces"
    results_dir.mkdir(exist_ok=True)
    traces_root.mkdir(exist_ok=True)

    exps = [e for e in EXPERIMENTS if args.only_model is None or e["model"] == args.only_model]

    summary = {
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": sys.executable,
        "only_model": args.only_model,
        "experiments": {},
    }

    for exp in exps:
        tag = exp["tag"]
        out_json = results_dir / f"{tag}.json"
        cmd = [
            sys.executable,
            str(worker),
            "--model", exp["model"],
            "--mode", exp["mode"],
            "--regime", exp["regime"],
            "--batch", str(exp["batch"]),
            "--seq", str(exp["seq"]),
            "--warmup", "5",
            "--iters", "15",
            "--output-json", str(out_json),
        ]
        if exp["vmem"] is not None:
            cmd += ["--vmem-limit-kib", str(exp["vmem"])]
        if exp["trace"]:
            cmd += ["--trace-dir", str(traces_root / tag), "--trace-steps", "3"]

        print(f"\n=== [{tag}] launching ===", flush=True)
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=420)
        elapsed_s = round(time.perf_counter() - t0, 1)

        if out_json.exists():
            data = json.loads(out_json.read_text())
        else:
            data = {
                "status": "CRASH",
                "returncode": proc.returncode,
                "stdout_tail": proc.stdout[-1000:],
                "stderr_tail": proc.stderr[-1500:],
            }
        data["wall_seconds"] = elapsed_s
        summary["experiments"][tag] = data
        print(f"=== [{tag}] {data.get('status')} ({elapsed_s}s) metrics={data.get('metrics')} err={data.get('error')} ===", flush=True)

    summary["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    Path(args.summary_name).write_text(json.dumps(summary, indent=2))

    # Pack only *.xplane.pb files (skip huge .pt.trace.json) for fast, reliable retrieval
    with tarfile.open(args.traces_name, "w:gz") as tar:
        for pb in sorted(traces_root.rglob("*.xplane.pb")):
            tar.add(pb, arcname=str(Path("xprof_traces") / pb.relative_to(traces_root)))

    print(f"\nDONE: wrote {args.summary_name} and {args.traces_name}", flush=True)


if __name__ == "__main__":
    main()
