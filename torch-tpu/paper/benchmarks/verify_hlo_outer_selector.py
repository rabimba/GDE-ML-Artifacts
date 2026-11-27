#!/usr/bin/env python3
"""Run `autokernel v0.3.2` outer HLO-feature-guided graph-boundary selector on real XProf JSON artifacts.

Extracts `HloOpSignature` vectors directly via `extract_hlo_signatures_from_xprof(...)` from the 6
Phase 2 / Phase 3 XProf `get_hlo_stats*.json` artifacts when available (falling back to the committed
`paper/benchmarks/phase3_extracted_hlo_signatures.json` snapshot for offline reproduction), and writes
`paper/benchmarks/phase3_outer_search_plans.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "autokernel"))

from autokernel import HloOpSignature, extract_hlo_signatures_from_xprof, plan_outer_search

DEFAULT_RUN_ID = "20261124T233751Z-8309504e97a1"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _workload_specs(xprof_root: Path) -> list[dict[str, Any]]:
    return [
        {
            "model_name": "google/gemma-4-E2B-it",
            "phase": "prefill",
            "rel_json": "gemma4_prefill_b4_s512/get_hlo_stats.json",
            "path": xprof_root / "gemma4_prefill_b4_s512/get_hlo_stats.json",
            "module_census": {"mlp": 35, "rmsnorm": 242, "attention": 35},
            "q_length": 512,
            "vocab_size": 262144,
            "batch_tokens": 2048,
            "ple_table_mib": 0.0,
        },
        {
            "model_name": "google/gemma-4-E2B-it",
            "phase": "decode",
            "rel_json": "gemma4_decode_b8_s1/get_hlo_stats.json",
            "path": xprof_root / "gemma4_decode_b8_s1/get_hlo_stats.json",
            "module_census": {"mlp": 35, "rmsnorm": 242, "attention": 35},
            "q_length": 1,
            "vocab_size": 262144,
            "batch_tokens": 8,
            "ple_table_mib": 0.0,
        },
        {
            "model_name": "google/gemma-4-E2B-it",
            "phase": "train",
            "rel_json": "gemma4_train_b2_s512/get_hlo_stats_full.json",
            "path": xprof_root / "gemma4_train_b2_s512/get_hlo_stats_full.json",
            "module_census": {"mlp": 35, "rmsnorm": 242, "attention": 35},
            "q_length": 512,
            "vocab_size": 262144,
            "batch_tokens": 1024,
            "ple_table_mib": 4480.0,
        },
        {
            "model_name": "Qwen/Qwen3-4B",
            "phase": "prefill",
            "rel_json": "qwen3_4b_prefill_b4_s512/get_hlo_stats.json",
            "path": xprof_root / "qwen3_4b_prefill_b4_s512/get_hlo_stats.json",
            "module_census": {"mlp": 36, "rmsnorm": 145, "attention": 36},
            "q_length": 512,
            "vocab_size": 151936,
            "batch_tokens": 2048,
            "ple_table_mib": 0.0,
        },
        {
            "model_name": "Qwen/Qwen3-4B",
            "phase": "decode",
            "rel_json": "phase3/qwen3_deckv_B1/get_hlo_stats.json",
            "path": xprof_root / "phase3/qwen3_deckv_B1/get_hlo_stats.json",
            "module_census": {"mlp": 36, "rmsnorm": 145, "attention": 36},
            "q_length": 1,
            "vocab_size": 151936,
            "batch_tokens": 8,
            "ple_table_mib": 0.0,
        },
        {
            "model_name": "Qwen/Qwen3-4B",
            "phase": "train",
            "rel_json": "qwen3_4b_train_b2_s512/get_hlo_stats_full.json",
            "path": xprof_root / "qwen3_4b_train_b2_s512/get_hlo_stats_full.json",
            "module_census": {"mlp": 36, "rmsnorm": 145, "attention": 36},
            "q_length": 512,
            "vocab_size": 151936,
            "batch_tokens": 1024,
            "ple_table_mib": 0.0,
        },
    ]


def main() -> int:
    ap = argparse.ArgumentParser()
    default_dir = os.environ.get(
        "AUTOKERNEL_XPROF_DIR",
        str(Path.home() / ".tpu-agent-suite" / "runs" / DEFAULT_RUN_ID / "artifacts" / "tpu-diagnostics"),
    )
    ap.add_argument("--xprof-dir", type=Path, default=Path(default_dir))
    args = ap.parse_args()

    specs = _workload_specs(args.xprof_dir)
    extracted_snapshot_path = ROOT / "paper" / "benchmarks" / "phase3_extracted_hlo_signatures.json"
    all_present = all(sp["path"].is_file() for sp in specs)

    extracted_entries: list[dict[str, Any]] = []
    workloads: list[tuple[str, str, list[HloOpSignature], str]] = []

    if all_present:
        for sp in specs:
            sigs = extract_hlo_signatures_from_xprof(
                sp["path"],
                phase=sp["phase"],
                module_census=sp["module_census"],
                q_length=sp["q_length"],
                vocab_size=sp["vocab_size"],
                batch_tokens=sp["batch_tokens"],
                ple_table_mib=sp["ple_table_mib"],
            )
            sha = _sha256_file(sp["path"])
            extracted_entries.append(
                {
                    "model_name": sp["model_name"],
                    "phase": sp["phase"],
                    "xprof_artifact": sp["rel_json"],
                    "xprof_sha256": sha,
                    "signatures": [asdict(s) for s in sigs],
                }
            )
            workloads.append((sp["model_name"], sp["phase"], sigs, f"live_xprof:{sp['rel_json']}"))
        extracted_snapshot_path.write_text(json.dumps({"workloads": extracted_entries}, indent=2) + "\n")
    elif extracted_snapshot_path.is_file():
        snap = json.loads(extracted_snapshot_path.read_text())
        for entry in snap.get("workloads", []):
            sigs = [HloOpSignature(**d) for d in entry["signatures"]]
            workloads.append(
                (entry["model_name"], entry["phase"], sigs, f"snapshot:{entry['xprof_artifact']}")
            )
    else:
        raise FileNotFoundError(
            f"Neither live XProf JSON artifacts under {args.xprof_dir} nor {extracted_snapshot_path} found."
        )

    plans = []
    for model_name, phase, sigs, provenance in workloads:
        plan = plan_outer_search(sigs, model_name=model_name, phase=phase, mode="compile")
        d = plan.to_dict()
        d["provenance"] = provenance
        plans.append(d)
        print(
            f"[{model_name:22s} | {phase:7s}] selected={plan.selected_targets} "
            f"pruned_epilogue={plan.pruned_epilogue_targets} pruned_layout={plan.pruned_layout_targets} ({provenance})"
        )

    out_path = ROOT / "paper" / "benchmarks" / "phase3_outer_search_plans.json"
    out_path.write_text(json.dumps({"plans": plans}, indent=2) + "\n")
    print(f"Saved {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
