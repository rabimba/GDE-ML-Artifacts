"""Outer HLO-feature-guided graph-boundary selector for bi-level TPU kernel search (`autokernel v0.3`).

Implements the structural HLO-boundary pruning and prioritization model:
  - Detects XLA `kOutput` MXU epilogue fusions (`convolution` / `dot` + gated activation) and prunes
    naive custom-call replacements (`SwiGLU`, `GeGLU`) under `torch.compile(backend='tpu')` (H1).
  - Detects fragmented `kLoop` elementwise/reduction ops (`RMSNorm`), `128x`-padded Mosaic `S=1` decode
    SDPA custom calls, un-chunked large-vocab softcapped LM-head+CE materializations, and sparse/low-occupancy
    dense embedding backward tables (Gemma-4 PLE), ranking them by predicted end-to-end speedup & HBM savings.
"""

from __future__ import annotations

import collections
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class HloOpSignature:
    """Structural HLO + XProf feature vector for one candidate operator family."""

    op_family: str
    active_share_pct: float
    is_koutput_fused: bool
    op_count: int
    module_count: int = 1
    padding_waste_ratio: float = 1.0
    hbm_materialization_mib: float = 0.0
    phase: str = "train"
    evidence: str = ""
    tiling_mismatch_ratio: float = 1.0
    activation_bytes_mib: float = 0.0

    @property
    def fragmentation_ratio(self) -> float:
        return float(self.op_count) / float(max(1, self.module_count))


@dataclass(frozen=True)
class OuterSearchCandidate:
    """Decision and priority score produced by the HLO-aware outer graph-boundary selector."""

    op_family: str
    action: str  # "select" | "prune_epilogue" | "prune_layout_mismatch" | "skip_low_impact"
    priority_score: float
    predicted_gain_pct: float
    predicted_hbm_saved_mib: float
    epilogue_risk: str  # "high" | "medium" | "low" | "none"
    reason: str
    signature: HloOpSignature


@dataclass(frozen=True)
class OuterSearchPlan:
    """Full ordered outer-search plan for one (model, regime, mode) tuple."""

    model_name: str
    phase: str
    mode: str
    candidates: list[OuterSearchCandidate] = field(default_factory=list)

    @property
    def selected_targets(self) -> list[str]:
        return [c.op_family for c in self.candidates if c.action == "select"]

    @property
    def pruned_epilogue_targets(self) -> list[str]:
        return [c.op_family for c in self.candidates if c.action == "prune_epilogue"]

    @property
    def pruned_layout_targets(self) -> list[str]:
        return [c.op_family for c in self.candidates if c.action == "prune_layout_mismatch"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "phase": self.phase,
            "mode": self.mode,
            "selected_targets": self.selected_targets,
            "pruned_epilogue_targets": self.pruned_epilogue_targets,
            "pruned_layout_targets": self.pruned_layout_targets,
            "candidates": [asdict(c) for c in self.candidates],
        }


def _rows_from_hlo_stats(hlo_stats_json: dict[str, Any] | list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize XProf `get_hlo_stats` or `get_top_hlo_ops` JSON output into a flat list of op dicts."""
    if isinstance(hlo_stats_json, list):
        return [r for r in hlo_stats_json if isinstance(r, dict)]
    if not isinstance(hlo_stats_json, dict):
        return []
    # XProf table schema: {"cols": [...], "rows": [{"c": [{"v": ...}, ...]}]}
    cols = hlo_stats_json.get("cols")
    rows = hlo_stats_json.get("rows")
    if isinstance(cols, list) and isinstance(rows, list):
        col_names = [c.get("id") or c.get("label") or f"c{i}" for i, c in enumerate(cols)]
        out: list[dict[str, Any]] = []
        for r in rows:
            cells = r.get("c", []) if isinstance(r, dict) else []
            out.append(
                {
                    col_names[i]: (cells[i].get("v") if i < len(cells) and isinstance(cells[i], dict) else None)
                    for i in range(len(col_names))
                }
            )
        return out
    for key in ("records", "top_by_time", "rows", "ops", "hlo_stats", "data"):
        val = hlo_stats_json.get(key)
        if isinstance(val, list):
            return [r for r in val if isinstance(r, dict)]
    return []


def _row_self_time_us(r: dict[str, Any]) -> float:
    for key in ("total_self_time_us", "self_time_us", "total_time_us"):
        v = r.get(key)
        if v is not None:
            try:
                return float(v)
            except (TypeError, ValueError):
                pass
    v_ms = r.get("total_self_time_ms")
    if v_ms is not None:
        try:
            return 1000.0 * float(v_ms)
        except (TypeError, ValueError):
            pass
    return 0.0


def _parse_source_loc(r: dict[str, Any]) -> tuple[str, int, str]:
    """Return `(py_file, line_no, full_source_text_lower)` across HTML `source_file` and `source_info` schemas."""
    sf = str(r.get("source_file") or "")
    si = str(r.get("source_info") or r.get("source") or "")
    combined = f"{sf} {si}"
    m = re.search(r"([A-Za-z0-9_./-]+\.py):(\d+)", combined)
    if m:
        return m.group(1), int(m.group(2)), combined.lower()
    if sf.endswith(".py"):
        try:
            ln = int(r.get("source_line") or 0)
        except (TypeError, ValueError):
            ln = 0
        return sf, ln, combined.lower()
    return "", 0, combined.lower()


def extract_hlo_signatures_from_xprof(
    hlo_stats_path: str | Path,
    phase: str,
    module_census: dict[str, int] | None = None,
    q_length: int = 512,
    vocab_size: int = 262144,
    batch_tokens: int = 1024,
    ple_table_mib: float = 0.0,
) -> list[HloOpSignature]:
    """Extract structural `HloOpSignature` vectors directly from an XProf `get_hlo_stats` JSON file."""
    census = module_census or {}
    path_obj = Path(hlo_stats_path)
    raw = json.loads(path_obj.read_text())
    if isinstance(raw, dict) and raw.get("status") == "SAVED_TO_FILE":
        for cand in (
            Path(str(raw.get("file_path") or "")),
            path_obj.with_name("get_hlo_stats_full.json"),
            path_obj.with_name("get_top_hlo_ops_full.json"),
        ):
            if str(cand) and cand.is_file():
                raw = json.loads(cand.read_text())
                break

    all_rows = _rows_from_hlo_stats(raw)
    idle_us = 0.0
    rows: list[dict[str, Any]] = []
    for r in all_rows:
        cat_upper = str(r.get("category") or "").strip().upper()
        if cat_upper == "IDLE":
            idle_us += _row_self_time_us(r)
            continue
        if r.get("parent_op_name"):
            continue
        rows.append(r)

    total_us = sum(_row_self_time_us(r) for r in rows)
    if isinstance(raw, dict) and raw.get("total_self_time_ms_all_records") is not None:
        try:
            all_active_us = max(0.0, 1000.0 * float(raw["total_self_time_ms_all_records"]) - idle_us)
            total_us = max(total_us, all_active_us)
        except (TypeError, ValueError):
            pass
    denom = max(total_us, 1e-9)

    # Pass 1: anchor source lines for RMSNorm (`rsqrt`/`mean`) and `modeling_*.py` MXU conv fusions (`mlp` vs `lm_head`)
    rms_anchors: dict[str, set[int]] = collections.defaultdict(set)
    conv_lines: dict[tuple[str, int], list[float]] = collections.defaultdict(lambda: [0.0, 0.0])
    for r in rows:
        py_f, ln, src_low = _parse_source_loc(r)
        tfo = str(r.get("tf_op_name") or "").lower()
        opn = str(r.get("hlo_op_name") or r.get("op_name") or r.get("name") or "").lower()
        cat = str(r.get("category") or "").lower()
        occ = float(r.get("occurrences") or 1)
        if py_f and ln > 0:
            if any(k in tfo or k in opn or k in src_low for k in ("rsqrt", "mean/mean", "rmsnorm", "rms_norm")):
                rms_anchors[py_f].add(ln)
            if "convolution" in cat and "modeling_" in py_f:
                conv_lines[(py_f, ln)][0] += _row_self_time_us(r)
                conv_lines[(py_f, ln)][1] += max(1.0, occ)

    n_layers = max(1, census.get("mlp", 35))
    lm_lines: set[tuple[str, int]] = set()
    mlp_lines: set[tuple[str, int]] = set()
    if len(conv_lines) >= 2:
        cand_lm = [k for k, v in conv_lines.items() if v[1] <= max(8.0, float(n_layers) / 3.0)]
        if cand_lm:
            lm_lines.add(max(cand_lm, key=lambda k: (k[1], conv_lines[k][0])))
        rem = {k: v for k, v in conv_lines.items() if k not in lm_lines}
        if rem:
            mlp_lines.add(max(rem.items(), key=lambda kv: kv[1][0])[0])
    elif len(conv_lines) == 1:
        only_loc = next(iter(conv_lines.keys()))
        mlp_lines.add(only_loc)

    buckets: dict[str, dict[str, Any]] = {
        "mlp_gated": {"us": 0.0, "ops": 0, "koutput": False},
        "rmsnorm": {"us": 0.0, "ops": 0, "koutput": False},
        "decode_sdpa": {"us": 0.0, "ops": 0, "koutput": False, "pad_ops": 0},
        "lm_head_ce": {"us": 0.0, "ops": 0, "koutput": False},
        "ple_embedding_bwd": {"us": 0.0, "ops": 0, "koutput": False},
    }

    has_t16_layout = False
    for r in rows:
        name = str(r.get("hlo_op_name") or r.get("op_name") or r.get("name") or "").lower()
        cat = str(r.get("category") or "").lower()
        tfo = str(r.get("tf_op_name") or "").lower()
        py_f, ln, src_low = _parse_source_loc(r)
        src = f"{src_low} {tfo}".strip()
        expr = str(r.get("hlo_op_expression") or r.get("expression") or "").lower()
        if "t(16,128)" in expr:
            has_t16_layout = True
        us = _row_self_time_us(r)
        s_all = f"{src} {name}"

        is_rms_nb = any(abs(ln - a) <= 12 for a in rms_anchors.get(py_f, set())) if (py_f and ln > 0) else False
        is_lm_nb = any(py_f == lf and 0 <= (ln - ll) <= 20 for lf, ll in lm_lines) if (py_f and ln > 0) else False

        if (
            "embedding_dense_backward" in s_all
            or "embed_tokens_per_layer" in s_all
            or ("scatter_fusion" in name and "embedding" in tfo)
        ):
            buckets["ple_embedding_bwd"]["us"] += us
            buckets["ple_embedding_bwd"]["ops"] += 1
        elif (
            "loss_utils" in s_all
            or "lm_head" in s_all
            or "cross_entropy" in s_all
            or "log_softmax" in s_all
            or "nll_loss" in s_all
            or "softcap" in s_all
            or is_lm_nb
        ):
            buckets["lm_head_ce"]["us"] += us
            buckets["lm_head_ce"]["ops"] += 1
        elif (
            "sdpa" in s_all
            or "scaled_dot_product" in s_all
            or "flash_forward" in s_all
            or "flash_attention" in s_all
            or "attention" in name
            or (phase == "decode" and cat == "pad")
        ):
            buckets["decode_sdpa"]["us"] += us
            buckets["decode_sdpa"]["ops"] += 1
            if "pad" in name or "pad" in cat:
                buckets["decode_sdpa"]["pad_ops"] += 1
        elif (py_f, ln) in mlp_lines or any(
            k in s_all for k in ("mlp", "gate_proj", "up_proj", "down_proj", "gelu", "silu", "swiglu", "geglu")
        ):
            buckets["mlp_gated"]["us"] += us
            buckets["mlp_gated"]["ops"] += 1
            if "convolution" in cat or "output fusion" in cat or "kind=koutput" in expr or "convolution" in expr:
                buckets["mlp_gated"]["koutput"] = True
        elif (
            is_rms_nb
            or "rmsnorm" in s_all
            or "layernorm" in s_all
            or "rsqrt" in s_all
            or ("norm" in src and ("modeling_gemma4" in src or "modeling_qwen" in src))
        ):
            if "convolution" not in cat:
                buckets["rmsnorm"]["us"] += us
                buckets["rmsnorm"]["ops"] += 1

    sigs: list[HloOpSignature] = []
    if buckets["mlp_gated"]["ops"] > 0:
        sigs.append(
            HloOpSignature(
                op_family="mlp_gated",
                active_share_pct=100.0 * buckets["mlp_gated"]["us"] / denom,
                is_koutput_fused=bool(buckets["mlp_gated"]["koutput"]),
                op_count=buckets["mlp_gated"]["ops"],
                module_count=max(1, census.get("mlp", 35)),
                phase=phase,
                evidence="XProf HLO stats MLP group",
            )
        )
    if buckets["rmsnorm"]["ops"] > 0:
        # On TPU 7x, XLA lays out surrounding bf16 2D activations as T(8,128)(2,1), while
        # HBM-resident 2D Pallas custom calls (>=16 rows) emit T(16,128)(2,1), forcing an HBM retile per boundary.
        tiling_mismatch = 2.0 if (has_t16_layout or (phase in ("prefill", "train") and batch_tokens >= 16)) else 1.0
        sigs.append(
            HloOpSignature(
                op_family="rmsnorm",
                active_share_pct=100.0 * buckets["rmsnorm"]["us"] / denom,
                is_koutput_fused=False,
                op_count=buckets["rmsnorm"]["ops"],
                module_count=max(1, census.get("rmsnorm", 145)),
                phase=phase,
                evidence="XProf HLO stats RMSNorm loop fusions",
                tiling_mismatch_ratio=tiling_mismatch,
            )
        )
    if buckets["decode_sdpa"]["ops"] > 0:
        pad_waste = (128.0 / float(max(1, q_length))) if (phase == "decode" and q_length < 128) else 1.0
        sigs.append(
            HloOpSignature(
                op_family="decode_sdpa",
                active_share_pct=100.0 * buckets["decode_sdpa"]["us"] / denom,
                is_koutput_fused=False,
                op_count=buckets["decode_sdpa"]["ops"],
                module_count=max(1, census.get("attention", 35)),
                padding_waste_ratio=pad_waste,
                phase=phase,
                evidence="XProf HLO stats SDPA custom calls",
            )
        )
    if buckets["lm_head_ce"]["ops"] > 0:
        # Un-chunked logit + FP32 grad buffers = (2B BF16 + 4B FP32) * batch_tokens * vocab_size
        logit_mib = (6.0 * batch_tokens * vocab_size) / (1024.0 * 1024.0) if phase == "train" else (2.0 * batch_tokens * vocab_size) / (1024.0 * 1024.0)
        sigs.append(
            HloOpSignature(
                op_family="lm_head_ce",
                active_share_pct=100.0 * buckets["lm_head_ce"]["us"] / denom,
                is_koutput_fused=False,
                op_count=buckets["lm_head_ce"]["ops"],
                module_count=1,
                hbm_materialization_mib=logit_mib,
                phase=phase,
                evidence="XProf HLO stats LM-head + CE",
            )
        )
    if buckets["ple_embedding_bwd"]["ops"] > 0 and phase == "train":
        sigs.append(
            HloOpSignature(
                op_family="ple_embedding_bwd",
                active_share_pct=100.0 * buckets["ple_embedding_bwd"]["us"] / denom,
                is_koutput_fused=False,
                op_count=buckets["ple_embedding_bwd"]["ops"],
                module_count=1,
                hbm_materialization_mib=ple_table_mib,
                phase=phase,
                evidence="XProf HLO stats PLE/embedding dense backward",
            )
        )
    return sigs


def plan_outer_search(
    signatures: list[HloOpSignature],
    model_name: str,
    phase: str = "train",
    mode: str = "compile",
    min_share_pct: float = 1.5,
) -> OuterSearchPlan:
    """Rank and gate candidate kernel interventions from structural HLO signatures.

    Core rules (Phase 1 Hypotheses H1 & H2):
      1. **Epilogue-Preservation Gate (H1)**: In `mode='compile'`, any op family already inside an
         XLA `kOutput` MXU fusion (`is_koutput_fused=True`, e.g., GeGLU or SwiGLU) is tagged
         `action='prune_epilogue'` because replacing it with an opaque `tpu_custom_call` severs
         XLA epilogue fusion and materializes `[N, D_inter]` activations to HBM.
      2. **Padding-Waste Gate (K3)**: Short-Q decode SDPA (`padding_waste_ratio >= 8.0`) receives
         top priority since eliminating `128x` Mosaic zero-padding recovers nearly the full SDPA share.
      3. **HBM-Materialization & Fragmentation Scoring (K1/K2/K4)**: Fragmented `kLoop` norms
         (`fragmentation_ratio >= 1.5`) and multi-GiB HBM materializations (`>= 512 MiB`, e.g.,
         un-chunked 262k softcapped CE or 4.48 GiB PLE dense backward) are prioritized by
         expected active-time reduction plus HBM relief bonus.
    """
    decisions: list[OuterSearchCandidate] = []

    for sig in signatures:
        # Rule 1: Epilogue-Preservation Gate under XLA whole-graph compilation
        if mode == "compile" and sig.is_koutput_fused:
            decisions.append(
                OuterSearchCandidate(
                    op_family=sig.op_family,
                    action="prune_epilogue",
                    priority_score=-100.0,
                    predicted_gain_pct=-0.12 * sig.active_share_pct,
                    predicted_hbm_saved_mib=0.0,
                    epilogue_risk="high",
                    reason=(
                        f"Pruned under mode=compile: already fused into XLA kOutput MXU epilogue "
                        f"({sig.active_share_pct:.2f}% active); opaque Pallas custom-call breaks epilogue fusion (H1)."
                    ),
                    signature=sig,
                )
            )
            continue

        # Rule 1b: HBM-Resident Layout-Mismatch Retiling Gate (T(8,128) <-> T(16,128) on TPU 7x)
        # Paired fwd+bwd training norms amortize T(16,128)->T(8,128) boundary retiling only when
        # per-module active share (>= 0.045%/module) and backward fragmentation (>= 4.0 ops/module)
        # exceed the per-boundary retile tax (e.g. Qwen3-4B train: 7.94% / 145 = 0.055%/module, 6.78x frag).
        if mode == "compile" and sig.op_family == "rmsnorm" and sig.tiling_mismatch_ratio >= 1.5:
            per_mod_share = sig.active_share_pct / float(max(1, sig.module_count))
            amortizes_retile = (
                sig.phase == "train" and per_mod_share >= 0.045 and sig.fragmentation_ratio >= 4.0
            )
            if not amortizes_retile:
                decisions.append(
                    OuterSearchCandidate(
                        op_family=sig.op_family,
                        action="prune_layout_mismatch",
                        priority_score=-50.0,
                        predicted_gain_pct=round(-0.45 * sig.active_share_pct, 2),
                        predicted_hbm_saved_mib=0.0,
                        epilogue_risk="medium",
                        reason=(
                            f"Pruned under mode=compile: HBM-resident layout mismatch "
                            f"(tiling_mismatch_ratio={sig.tiling_mismatch_ratio:.1f}x, T(8,128)->T(16,128)) "
                            f"forces XLA copy retiling across {sig.module_count} norm boundaries in phase={sig.phase} "
                            f"({per_mod_share:.3f}%/module), outweighing local VMEM kernel speedup."
                        ),
                        signature=sig,
                    )
                )
                continue

        # Rule 2: Decode padding-waste anomaly (Mosaic 128x Q-padding on S=1 decode)
        if sig.op_family == "decode_sdpa":
            if sig.padding_waste_ratio >= 8.0 and sig.active_share_pct >= min_share_pct:
                est_gain = sig.active_share_pct * 0.75
                score = est_gain * 1.5 + min(sig.padding_waste_ratio, 128.0) * 0.1
                decisions.append(
                    OuterSearchCandidate(
                        op_family=sig.op_family,
                        action="select",
                        priority_score=round(score, 3),
                        predicted_gain_pct=round(est_gain, 2),
                        predicted_hbm_saved_mib=0.0,
                        epilogue_risk="none",
                        reason=(
                            f"Selected (priority={score:.1f}): {sig.padding_waste_ratio:.0f}x Mosaic decode Q-padding "
                            f"consumes {sig.active_share_pct:.2f}% active time; bypass via GQA unpadded decode attention."
                        ),
                        signature=sig,
                    )
                )
            else:
                decisions.append(
                    OuterSearchCandidate(
                        op_family=sig.op_family,
                        action="skip_low_impact",
                        priority_score=0.0,
                        predicted_gain_pct=0.0,
                        predicted_hbm_saved_mib=0.0,
                        epilogue_risk="none",
                        reason=(
                            f"Kept native Mosaic SDPA: padding_waste_ratio={sig.padding_waste_ratio:.1f}x < 8.0x "
                            f"in phase={sig.phase} ({sig.active_share_pct:.2f}% active)."
                        ),
                        signature=sig,
                    )
                )
            continue

        # Rule 3: Low-impact filter (unless massive HBM savings > 1 GiB or high-op-count decode norm fragmentation)
        decode_frag_norm = (
            sig.op_family == "rmsnorm"
            and sig.phase == "decode"
            and sig.op_count >= 100
            and sig.fragmentation_ratio >= 1.5
        )
        if (
            not decode_frag_norm
            and sig.active_share_pct < min_share_pct
            and sig.hbm_materialization_mib < 1024.0
        ):
            decisions.append(
                OuterSearchCandidate(
                    op_family=sig.op_family,
                    action="skip_low_impact",
                    priority_score=round(sig.active_share_pct, 3),
                    predicted_gain_pct=0.0,
                    predicted_hbm_saved_mib=0.0,
                    epilogue_risk="low",
                    reason=(
                        f"Skipped: active share {sig.active_share_pct:.2f}% < {min_share_pct:.1f}% threshold "
                        f"and HBM materialization {sig.hbm_materialization_mib:.0f} MiB < 1024 MiB."
                    ),
                    signature=sig,
                )
            )
            continue

        # Rule 4: Score unfused / high-HBM / fragmented op families
        hbm_saved = 0.0
        if sig.op_family == "lm_head_ce":
            if sig.phase != "train" or sig.hbm_materialization_mib < 64.0:
                decisions.append(
                    OuterSearchCandidate(
                        op_family=sig.op_family,
                        action="skip_low_impact",
                        priority_score=0.0,
                        predicted_gain_pct=0.0,
                        predicted_hbm_saved_mib=0.0,
                        epilogue_risk="none",
                        reason=(
                            f"Skipped chunked LM-head+CE: phase={sig.phase} requires logits (use logits_to_keep=1), not scalar CE loss."
                            if sig.phase != "train"
                            else f"Skipped chunked LM-head+CE: logit buffer {sig.hbm_materialization_mib:.1f} MiB < 64 MiB "
                            f"(small-batch decode already fits in on-chip/L2)."
                        ),
                        signature=sig,
                    )
                )
                continue
            # Chunking C=128 vs full N=1024 saves ~87-92% of logit+grad HBM buffer
            hbm_saved = sig.hbm_materialization_mib * 0.875
            est_gain = sig.active_share_pct * 0.45
            score = est_gain + (hbm_saved / 256.0)
            reason = (
                f"Selected: un-chunked vocab logits+CE ({sig.active_share_pct:.2f}% active, "
                f"{sig.hbm_materialization_mib:.0f} MiB HBM); replace with jax.lax.scan chunked softcapped CE."
            )
        elif sig.op_family == "ple_embedding_bwd":
            hbm_saved = sig.hbm_materialization_mib
            est_gain = sig.active_share_pct * 0.90
            score = est_gain + (hbm_saved / 512.0)
            reason = (
                f"Selected: dense embedding backward zero-fills {sig.hbm_materialization_mib:.0f} MiB "
                f"({sig.active_share_pct:.2f}% active); freeze PLE (LoRA) or sparse indexed backward."
            )
        elif sig.op_family == "rmsnorm":
            frag = sig.fragmentation_ratio
            est_gain = sig.active_share_pct * min(0.55, 0.25 + 0.05 * frag)
            score = est_gain + 0.5 * min(frag, 10.0)
            reason = (
                f"Selected: {sig.op_count} fragmented kLoop RMSNorm ops across {sig.module_count} modules "
                f"(frag={frag:.2f}x, {sig.active_share_pct:.2f}% active); fuse via paired Pallas fwd+bwd kernel."
            )
        else:
            est_gain = sig.active_share_pct * 0.30
            score = est_gain
            reason = f"Selected: {sig.active_share_pct:.2f}% active time ({sig.op_count} ops) outside kOutput fusion."

        decisions.append(
            OuterSearchCandidate(
                op_family=sig.op_family,
                action="select",
                priority_score=round(score, 3),
                predicted_gain_pct=round(est_gain, 2),
                predicted_hbm_saved_mib=round(hbm_saved, 1),
                epilogue_risk="none",
                reason=reason,
                signature=sig,
            )
        )

    decisions.sort(key=lambda d: d.priority_score, reverse=True)
    return OuterSearchPlan(
        model_name=model_name,
        phase=phase,
        mode=mode,
        candidates=decisions,
    )
