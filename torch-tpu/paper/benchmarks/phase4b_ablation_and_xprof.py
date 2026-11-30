#!/usr/bin/env python3
"""Phase 4B Ablation Matrix + XProf Capture Orchestrator.

Runs each cell in an isolated clean OS subprocess (`phase4b_eval_worker.py`) with a fresh
`JAX_COMPILATION_CACHE_DIR` across `google/gemma-4-E2B-it`, `Qwen/Qwen3-4B`, and held-out
`unsloth/Llama-3.2-3B-Instruct`, covering:
- `NEG_tiled`: 2D VMEM-tiled (`col_tile=2048`) `PallasGeGLU`/`PallasSwiGLU` wall-clock + XProf proof of `H1`
- `B5_fwd_only_rmsnorm`: forward-only Pallas RMSNorm + XLA autograd backward training ablation
- Zero-shot held-out 3rd architecture (`llama3_2_3b`) across `prefill`, `decode_kv`, and `train_lora`
- 7 clean XProf traces packaged into an external tarball (`phase4b_xprof_traces.tar.gz`), never inside `paper/`
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import Any


def build_ablation_cells() -> list[dict[str, Any]]:
    """Return the complete list of isolated single-run ablation and XProf cells."""
    cells: list[dict[str, Any]] = []

    # 1. Prefill (B=4, S=512): B1_compile (= AK_gated), K1_rmsnorm (= AK_full), NEG_tiled
    prefill_trace_map = {
        ("llama3_2_3b", "B1_compile"): "llama3_prefill_B1",
        ("llama3_2_3b", "NEG_tiled"): "llama3_prefill_NEG_tiled",
        ("gemma4_e2b", "NEG_tiled"): "gemma4_prefill_NEG_tiled",
    }
    for mkey in ("gemma4_e2b", "qwen3_4b", "llama3_2_3b"):
        for var in ("B1_compile", "K1_rmsnorm", "NEG_tiled"):
            tname = prefill_trace_map.get((mkey, var), "")
            cells.append(
                {
                    "cell_id": f"{mkey}_prefill_{var}",
                    "model": mkey,
                    "regime": "prefill",
                    "variant": var,
                    "batch": 4,
                    "seq": 512,
                    "patch_static_cache": False,
                    "trace_name": tname,
                    "trace_tar": f"trace_{tname}.tar.gz" if tname else "",
                }
            )

    # 2. Decode KV (B=4, kv_len=512)
    # Full Llama-3.2-3B decode ablation + NEG_tiled / AK_gated on Gemma-4 & Qwen3
    cells.append(
        {
            "cell_id": "llama3_2_3b_decode_kv_B1_unpatched",
            "model": "llama3_2_3b",
            "regime": "decode_kv",
            "variant": "B1_compile",
            "batch": 4,
            "seq": 1,
            "kv_len": 512,
            "patch_static_cache": False,
            "trace_name": "",
            "trace_tar": "",
        }
    )
    decode_trace_map = {
        ("llama3_2_3b", "B1_compile"): "llama3_deckv_B1",
        ("llama3_2_3b", "AK_gated"): "llama3_deckv_AK",
    }
    for var in ("B1_compile", "K1_rmsnorm", "K3_decode_attn", "NEG_tiled", "AK_gated"):
        tname = decode_trace_map.get(("llama3_2_3b", var), "")
        cells.append(
            {
                "cell_id": f"llama3_2_3b_decode_kv_{var}",
                "model": "llama3_2_3b",
                "regime": "decode_kv",
                "variant": var,
                "batch": 4,
                "seq": 1,
                "kv_len": 512,
                "patch_static_cache": True,
                "trace_name": tname,
                "trace_tar": f"trace_{tname}.tar.gz" if tname else "",
            }
        )
    for mkey in ("gemma4_e2b", "qwen3_4b"):
        for var in ("B1_compile", "NEG_tiled", "AK_gated"):
            cells.append(
                {
                    "cell_id": f"{mkey}_decode_kv_{var}",
                    "model": mkey,
                    "regime": "decode_kv",
                    "variant": var,
                    "batch": 4,
                    "seq": 1,
                    "kv_len": 512,
                    "patch_static_cache": True,
                    "trace_name": "",
                    "trace_tar": "",
                }
            )

    # 3. Train LoRA (B=4, S=512, real WikiText-2 + LoRA r=16 + compiled AdamW.step())
    train_trace_map = {
        ("llama3_2_3b", "B1_compile"): "llama3_train_lora_B1",
        ("llama3_2_3b", "AK_gated"): "llama3_train_lora_AK",
    }
    train_variants = (
        "B1_compile",
        "K1_rmsnorm",
        "B5_fwd_only_rmsnorm",
        "K2_scan_ce",
        "NEG_tiled",
        "AK_full",
        "AK_gated",
    )
    for mkey in ("gemma4_e2b", "qwen3_4b", "llama3_2_3b"):
        for var in train_variants:
            tname = train_trace_map.get((mkey, var), "")
            cells.append(
                {
                    "cell_id": f"{mkey}_train_lora_{var}",
                    "model": mkey,
                    "regime": "train_lora",
                    "variant": var,
                    "batch": 4,
                    "seq": 512,
                    "patch_static_cache": False,
                    "trace_name": tname,
                    "trace_tar": f"trace_{tname}.tar.gz" if tname else "",
                }
            )

    return cells


def run_ablation_suite(args: argparse.Namespace) -> dict[str, Any]:
    bench_dir = Path(__file__).resolve().parent
    if str(bench_dir) not in sys.path:
        sys.path.insert(0, str(bench_dir))
    from phase4b_lib import run_isolated_tpu_subprocess

    worker_script = bench_dir / "phase4b_eval_worker.py"
    cells = build_ablation_cells()
    if args.filter_models:
        allow_m = {x.strip() for x in args.filter_models.split(",") if x.strip()}
        cells = [c for c in cells if c["model"] in allow_m]
    if args.filter_regimes:
        allow_r = {x.strip() for x in args.filter_regimes.split(",") if x.strip()}
        cells = [c for c in cells if c["regime"] in allow_r]

    tmp_root = Path(tempfile.mkdtemp(prefix="p4b_ablation_"))
    trace_bundle_dir = tmp_root / "traces"
    trace_bundle_dir.mkdir(parents=True, exist_ok=True)
    results_by_cell: dict[str, Any] = {}

    try:
        for idx, cell in enumerate(cells, start=1):
            cid = cell["cell_id"]
            print(f"[Ablation {idx}/{len(cells)}] Running {cid}", flush=True)
            cell_json = tmp_root / f"{cid}.json"
            cmd = [
                sys.executable,
                str(worker_script),
                "--model",
                cell["model"],
                "--regime",
                cell["regime"],
                "--variant",
                cell["variant"],
                "--batch",
                str(cell["batch"]),
                "--seq",
                str(cell["seq"]),
                "--kv-len",
                str(cell.get("kv_len", 512)),
                "--warmup",
                str(args.warmup),
                "--iters",
                str(args.iters),
                "--corpus-path",
                args.corpus_path,
                "--autokernel-path",
                args.autokernel_path,
                "--out-json",
                str(cell_json),
            ]
            if cell.get("patch_static_cache"):
                cmd.append("--patch-static-cache")

            tname = cell.get("trace_name", "")
            if tname and not args.skip_traces:
                raw_tdir = tmp_root / f"raw_trace_{tname}"
                ttar = trace_bundle_dir / f"{tname}.tar.gz"
                cmd.extend(["--trace-dir", str(raw_tdir), "--trace-tar", str(ttar), "--trace-steps", "3"])

            run_isolated_tpu_subprocess(cmd, check=True)
            res = json.loads(cell_json.read_text())
            res["cell_id"] = cid
            res["patch_static_cache_requested"] = bool(cell.get("patch_static_cache"))
            results_by_cell[cid] = res

            if tname and not args.skip_traces:
                shutil.rmtree(tmp_root / f"raw_trace_{tname}", ignore_errors=True)

        if args.traces_bundle_tar:
            with tarfile.open(args.traces_bundle_tar, "w:gz") as tf:
                for tfile in sorted(trace_bundle_dir.glob("*.tar.gz")):
                    tf.add(tfile, arcname=tfile.name)
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    return {
        "total_cells": len(results_by_cell),
        "ok_cells": sum(1 for v in results_by_cell.values() if v.get("status") == "ok"),
        "cells": results_by_cell,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 4B Ablation + XProf Orchestrator")
    parser.add_argument("--corpus-path", default="wikitext2_corpus.json")
    parser.add_argument("--autokernel-path", default="")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--filter-models", default="")
    parser.add_argument("--filter-regimes", default="")
    parser.add_argument("--skip-traces", action="store_true", default=False)
    parser.add_argument("--traces-bundle-tar", default="phase4b_xprof_traces.tar.gz")
    parser.add_argument("--out-json", default="phase4b_ablation_results.json")
    args = parser.parse_args()

    out = run_ablation_suite(args)
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2))
    print(f"PHASE4B_ABLATION_DONE ok={out['ok_cells']}/{out['total_cells']}", flush=True)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from phase4b_lib import exit_cleanly

    return exit_cleanly(0)


if __name__ == "__main__":
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from phase4b_lib import run_entrypoint

    raise SystemExit(run_entrypoint(main))
