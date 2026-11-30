#!/usr/bin/env python3
"""Merge per-model Phase 4B N=6 counterbalanced interleaved trial outputs into one canonical JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def merge_interleaved_files(input_paths: list[Path]) -> dict[str, Any]:
    merged_comparisons: dict[str, Any] = {}
    merged_raw_runs: dict[str, Any] = {}
    n_trials: int | None = None

    for path in input_paths:
        payload = json.loads(path.read_text())
        file_n = int(payload["n_trials"])
        if n_trials is None:
            n_trials = file_n
        elif n_trials != file_n:
            raise ValueError(f"Mismatched n_trials across inputs: {n_trials} vs {file_n} in {path}")

        for mkey, mcomp in payload.get("comparisons", {}).items():
            merged_comparisons[mkey] = mcomp
        for rkey, rval in payload.get("raw_runs", {}).items():
            merged_raw_runs[rkey] = rval

    return {
        "n_trials": n_trials or 6,
        "models": list(merged_comparisons.keys()),
        "total_isolated_subprocesses": len(merged_raw_runs),
        "comparisons": merged_comparisons,
        "raw_runs": merged_raw_runs,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Merge per-model Phase 4B interleaved trial JSON files")
    parser.add_argument(
        "--inputs",
        nargs="+",
        default=[
            "paper/benchmarks/phase4b_results/phase4b_interleaved_n6_gemma4_e2b.json",
            "paper/benchmarks/phase4b_results/phase4b_interleaved_n6_qwen3_4b.json",
            "paper/benchmarks/phase4b_results/phase4b_interleaved_n6_llama3_2_3b.json",
        ],
    )
    parser.add_argument(
        "--out-json",
        default="paper/benchmarks/phase4b_results/phase4b_interleaved_n6.json",
    )
    args = parser.parse_args()

    in_paths = [Path(p) for p in args.inputs]
    missing = [str(p) for p in in_paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing input files: {missing}")

    merged = merge_interleaved_files(in_paths)
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(merged, indent=2) + "\n")
    print(
        f"Merged {len(in_paths)} files ({merged['total_isolated_subprocesses']} subprocesses) -> {out_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
