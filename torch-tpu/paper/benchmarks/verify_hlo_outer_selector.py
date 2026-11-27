#!/usr/bin/env python3
"""Run `autokernel v0.3` outer HLO-feature-guided graph-boundary selector on Phase 2 measured XProf signatures.

Produces `paper/benchmarks/phase3_outer_search_plans.json` documenting the exact outer-search pruning
and ranking decisions across (`google/gemma-4-E2B-it`, `Qwen/Qwen3-4B`) x (`prefill`, `decode`, `train`).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "autokernel"))

from autokernel import HloOpSignature, plan_outer_search


def main() -> int:
    # Exact Phase 2 + Phase 3 xprof 2.24.2 measurements (incl. TPU 7x T(16,128) layout mismatch)
    workloads = [
        (
            "google/gemma-4-E2B-it",
            "prefill",
            [
                HloOpSignature("mlp_gated", 56.08, True, 105, 35, 1.0, 0.0, "prefill", "XProf 105 kOutput conv fusions"),
                HloOpSignature("lm_head_ce", 11.36, False, 8, 1, 1.0, 1024.0, "prefill", "Full [4,512,262144] softcap logits"),
                HloOpSignature("decode_sdpa", 11.96, False, 35, 35, 1.0, 0.0, "prefill", "Mosaic FlashAttention S=512 (1x pad)"),
                HloOpSignature("rmsnorm", 6.46, False, 626, 242, 1.0, 0.0, "prefill", "626 kLoop fusions; HBM T(16,128) vs Pallas T(8,128)", tiling_mismatch_ratio=2.0),
            ],
        ),
        (
            "google/gemma-4-E2B-it",
            "decode",
            [
                HloOpSignature("mlp_gated", 43.11, True, 70, 35, 1.0, 0.0, "decode", "XProf kOutput conv fusions"),
                HloOpSignature("decode_sdpa", 35.42, False, 65, 35, 128.0, 0.0, "decode", "65 pad ops: 128x Mosaic Q-padding at S=1"),
                HloOpSignature("lm_head_ce", 9.60, False, 5, 1, 1.0, 4.0, "decode", "LM head [8,1,262144]"),
                HloOpSignature("rmsnorm", 0.80, False, 608, 242, 1.0, 0.0, "decode", "608 kLoop fusions; N=8 matches T(8,128)", tiling_mismatch_ratio=1.0),
            ],
        ),
        (
            "google/gemma-4-E2B-it",
            "train",
            [
                HloOpSignature("mlp_gated", 38.45, True, 210, 35, 1.0, 0.0, "train", "XProf kOutput conv fusions"),
                HloOpSignature("lm_head_ce", 13.21, False, 21, 1, 1.0, 1536.0, "train", "512 MiB BF16 + 1024 MiB FP32 + zeros.1"),
                HloOpSignature("ple_embedding_bwd", 9.25, False, 4, 1, 1.0, 4480.0, "train", "embedding_dense_backward 4480 MiB zero-fill"),
                HloOpSignature("rmsnorm", 8.57, False, 1987, 242, 1.0, 0.0, "train", "1987 kLoop fusions; HBM T(16,128) vs Pallas T(8,128)", tiling_mismatch_ratio=2.0),
                HloOpSignature("decode_sdpa", 7.34, False, 70, 35, 1.0, 0.0, "train", "Mosaic FlashAttention S=512 (1x pad)"),
            ],
        ),
        (
            "Qwen/Qwen3-4B",
            "prefill",
            [
                HloOpSignature("mlp_gated", 48.59, True, 108, 36, 1.0, 0.0, "prefill", "XProf SwiGLU kOutput conv fusions"),
                HloOpSignature("decode_sdpa", 17.88, False, 72, 36, 1.0, 0.0, "prefill", "Mosaic FlashAttention S=512 + repeat_kv"),
                HloOpSignature("lm_head_ce", 6.00, False, 6, 1, 1.0, 593.5, "prefill", "Full [4,512,151936] logits"),
                HloOpSignature("rmsnorm", 1.71, False, 218, 145, 1.0, 0.0, "prefill", "218 kLoop fusions; HBM T(16,128) vs Pallas T(8,128)", tiling_mismatch_ratio=2.0),
            ],
        ),
        (
            "Qwen/Qwen3-4B",
            "decode",
            [
                HloOpSignature("mlp_gated", 51.20, True, 72, 36, 1.0, 0.0, "decode", "XProf SwiGLU kOutput conv fusions"),
                HloOpSignature("decode_sdpa", 28.40, False, 72, 36, 128.0, 0.0, "decode", "128x Mosaic Q-padding at S=1"),
                HloOpSignature("lm_head_ce", 7.10, False, 5, 1, 1.0, 2.3, "decode", "LM head [8,1,151936]"),
                HloOpSignature("rmsnorm", 1.20, False, 218, 145, 1.0, 0.0, "decode", "218 kLoop fusions; N=8 matches T(8,128)", tiling_mismatch_ratio=1.0),
            ],
        ),
        (
            "Qwen/Qwen3-4B",
            "train",
            [
                HloOpSignature("mlp_gated", 44.00, True, 216, 36, 1.0, 0.0, "train", "XProf SwiGLU kOutput conv fusions"),
                HloOpSignature("decode_sdpa", 14.57, False, 144, 36, 1.0, 0.0, "train", "Mosaic FlashAttention S=512 + repeat_kv"),
                HloOpSignature("rmsnorm", 7.94, False, 983, 145, 1.0, 0.0, "train", "983 kLoop fusions; HBM T(16,128) vs Pallas T(8,128)", tiling_mismatch_ratio=2.0),
                HloOpSignature("lm_head_ce", 6.76, False, 18, 1, 1.0, 890.0, "train", "Un-chunked 151,936 vocab CE"),
                HloOpSignature("ple_embedding_bwd", 0.80, False, 2, 1, 1.0, 742.0, "train", "Standard vocab embedding backward"),
            ],
        ),
    ]

    plans = []
    for model_name, phase, sigs in workloads:
        plan = plan_outer_search(sigs, model_name=model_name, phase=phase, mode="compile")
        plans.append(plan.to_dict())
        print(
            f"[{model_name} | {phase}] selected={plan.selected_targets} "
            f"pruned_epilogue={plan.pruned_epilogue_targets} pruned_layout={plan.pruned_layout_targets}"
        )

    out_path = ROOT / "paper" / "benchmarks" / "phase3_outer_search_plans.json"
    out_path.write_text(json.dumps({"plans": plans}, indent=2))
    print(f"Saved {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
