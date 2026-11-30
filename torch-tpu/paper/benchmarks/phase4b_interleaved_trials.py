#!/usr/bin/env python3
"""Phase 4B Counterbalanced Paired Interleaved Trials Orchestrator (`N=6`).

Executes `N=6` paired interleaved trials (`AB/BA` order reversal on odd trials) in
100% isolated clean OS subprocesses with fresh `JAX_COMPILATION_CACHE_DIR` across
`google/gemma-4-E2B-it`, `Qwen/Qwen3-4B`, and `unsloth/Llama-3.2-3B-Instruct`, then
computes exact Wilcoxon signed-rank `p`-values (`p_two_sided = 0.03125 < 0.05` on unanimous
6/6 wins), paired `t`-tests, and 95% bootstrap speedup CIs.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

REGIME_VARIANTS: dict[str, list[str]] = {
    "prefill": ["B1_compile", "K1_rmsnorm", "NEG_tiled"],
    "decode_kv": ["B1_compile", "AK_gated"],
    "train_lora": ["B1_compile", "AK_full", "AK_gated"],
}


def build_interleaved_schedule(
    n_trials: int = 6,
    models: tuple[str, ...] = ("gemma4_e2b", "qwen3_4b", "llama3_2_3b"),
    regimes: tuple[str, ...] = ("prefill", "decode_kv", "train_lora"),
) -> list[dict[str, Any]]:
    """Build counterbalanced AB/BA interleaved trial schedule across `(model, regime, trial)`."""
    schedule: list[dict[str, Any]] = []
    for mkey in models:
        for regime in regimes:
            base_vars = list(REGIME_VARIANTS[regime])
            for t_idx in range(n_trials):
                ordered_vars = base_vars if (t_idx % 2 == 0) else list(reversed(base_vars))
                for var in ordered_vars:
                    schedule.append(
                        {
                            "run_key": f"{mkey}__{regime}__t{t_idx}__{var}",
                            "model": mkey,
                            "regime": regime,
                            "trial": t_idx,
                            "variant": var,
                            "batch": 4,
                            "seq": (1 if regime == "decode_kv" else 512),
                            "kv_len": 512,
                            "patch_static_cache": (regime == "decode_kv"),
                        }
                    )
    return schedule


def run_interleaved_trials(args: argparse.Namespace) -> dict[str, Any]:
    bench_dir = Path(__file__).resolve().parent
    if str(bench_dir) not in sys.path:
        sys.path.insert(0, str(bench_dir))
    from phase4b_lib import compute_paired_stats, run_isolated_tpu_subprocess

    models = tuple(m.strip() for m in args.models.split(",") if m.strip())
    regimes = tuple(r.strip() for r in args.regimes.split(",") if r.strip())
    schedule = build_interleaved_schedule(n_trials=args.n_trials, models=models, regimes=regimes)
    worker_script = bench_dir / "phase4b_eval_worker.py"
    tmp_dir = Path(tempfile.mkdtemp(prefix="p4b_interleaved_"))
    raw_runs: dict[str, dict[str, Any]] = {}

    try:
        for idx, item in enumerate(schedule, start=1):
            rkey = item["run_key"]
            print(f"[Interleaved {idx}/{len(schedule)}] {rkey}", flush=True)
            out_file = tmp_dir / f"{rkey}.json"
            cmd = [
                sys.executable,
                str(worker_script),
                "--model",
                item["model"],
                "--regime",
                item["regime"],
                "--variant",
                item["variant"],
                "--batch",
                str(item["batch"]),
                "--seq",
                str(item["seq"]),
                "--kv-len",
                str(item["kv_len"]),
                "--warmup",
                str(args.warmup),
                "--iters",
                str(args.iters),
                "--corpus-path",
                args.corpus_path,
                "--autokernel-path",
                args.autokernel_path,
                "--out-json",
                str(out_file),
            ]
            if item["patch_static_cache"]:
                cmd.append("--patch-static-cache")
            run_isolated_tpu_subprocess(cmd, check=True)
            raw_runs[rkey] = json.loads(out_file.read_text())
            out_file.unlink(missing_ok=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    # Aggregate paired statistics per (model, regime)
    summary: dict[str, Any] = {"n_trials": args.n_trials, "comparisons": {}, "raw_runs": raw_runs}
    for mkey in models:
        summary["comparisons"][mkey] = {}
        for regime in regimes:
            vars_in_reg = REGIME_VARIANTS[regime]
            b1_ms = [raw_runs[f"{mkey}__{regime}__t{t}__B1_compile"]["median_ms"] for t in range(args.n_trials)]
            b1_hbm = [raw_runs[f"{mkey}__{regime}__t{t}__B1_compile"]["peak_hbm_gib"] for t in range(args.n_trials)]
            reg_comp: dict[str, Any] = {
                "B1_compile": {
                    "trial_medians_ms": b1_ms,
                    "mean_ms": round(float(statistics.mean(b1_ms)), 4),
                    "median_ms": round(float(statistics.median(b1_ms)), 4),
                    "mean_peak_hbm_gib": round(float(statistics.mean(x for x in b1_hbm if x is not None)), 4)
                    if any(x is not None for x in b1_hbm)
                    else None,
                },
                "vs_B1_compile": {},
            }
            for cand in vars_in_reg:
                if cand == "B1_compile":
                    continue
                c_ms = [raw_runs[f"{mkey}__{regime}__t{t}__{cand}"]["median_ms"] for t in range(args.n_trials)]
                c_hbm = [raw_runs[f"{mkey}__{regime}__t{t}__{cand}"]["peak_hbm_gib"] for t in range(args.n_trials)]
                pstats = compute_paired_stats(b1_ms, c_ms)
                pstats["candidate_trial_medians_ms"] = c_ms
                if all(x is not None for x in b1_hbm) and all(x is not None for x in c_hbm):
                    hbm_deltas = [float(c) - float(b) for b, c in zip(b1_hbm, c_hbm)]
                    pstats["mean_peak_hbm_gib"] = round(float(statistics.mean(c_hbm)), 4)
                    pstats["mean_hbm_delta_gib"] = round(float(statistics.mean(hbm_deltas)), 4)
                reg_comp["vs_B1_compile"][cand] = pstats

            if regime == "train_lora":
                ak_full_ms = [raw_runs[f"{mkey}__train_lora__t{t}__AK_full"]["median_ms"] for t in range(args.n_trials)]
                ak_gated_ms = [raw_runs[f"{mkey}__train_lora__t{t}__AK_gated"]["median_ms"] for t in range(args.n_trials)]
                reg_comp["AK_gated_vs_AK_full"] = compute_paired_stats(ak_full_ms, ak_gated_ms)

            summary["comparisons"][mkey][regime] = reg_comp

    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 4B N=6 Counterbalanced Interleaved Trials")
    parser.add_argument("--n-trials", type=int, default=6)
    parser.add_argument("--models", default="gemma4_e2b,qwen3_4b,llama3_2_3b")
    parser.add_argument("--regimes", default="prefill,decode_kv,train_lora")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--corpus-path", default="wikitext2_corpus.json")
    parser.add_argument("--autokernel-path", default="")
    parser.add_argument("--out-json", default="phase4b_interleaved_n6.json")
    args = parser.parse_args()

    res = run_interleaved_trials(args)
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(res, indent=2))
    print(f"PHASE4B_INTERLEAVED_DONE n_trials={args.n_trials}", flush=True)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from phase4b_lib import exit_cleanly

    return exit_cleanly(0)


if __name__ == "__main__":
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from phase4b_lib import run_entrypoint

    raise SystemExit(run_entrypoint(main))
