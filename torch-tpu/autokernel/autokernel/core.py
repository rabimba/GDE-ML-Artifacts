"""Core facade of `autokernel` v0.3: Pallas VMEM kernels, compile-clean softcapped CE, unpadded decode attention & HLO-guided outer search."""

from __future__ import annotations

from .hlo_selector import (
    HloOpSignature,
    OuterSearchCandidate,
    OuterSearchPlan,
    extract_hlo_signatures_from_xprof,
    plan_outer_search,
)
from .ops import (
    _PALLAS_OP_CACHE,
    _get_or_register_jax_scan_linear_ce,
    _get_or_register_pallas_geglu,
    _get_or_register_pallas_res_rmsnorm,
    _get_or_register_pallas_rmsnorm,
    _get_or_register_pallas_rmsnorm_unscaled,
    _get_or_register_pallas_swiglu,
    fused_geglu,
    fused_linear_cross_entropy,
    fused_res_rmsnorm,
    fused_rmsnorm,
    fused_swiglu,
    unpadded_decode_attention,
)
from .patcher import (
    PallasFusedLMHeadCE,
    PallasGeGLUMLP,
    PallasRMSNorm,
    PallasSwiGLUMLP,
    PatchReport,
    patch_hf,
    register_unpadded_decode_attention,
    unpatch_hf,
)
from .runtime import (
    _has_tpu_pallas,
    init_tpu,
    pad_rows_to_multiple,
    solve_tile_size,
)
from .selector import (
    BenchmarkReport,
    OptimizationDecision,
    OptimizationReport,
    optimize_hf,
    verify_parity_and_speedup,
)

__all__ = [
    "BenchmarkReport",
    "HloOpSignature",
    "OptimizationDecision",
    "OptimizationReport",
    "OuterSearchCandidate",
    "OuterSearchPlan",
    "PallasFusedLMHeadCE",
    "PallasGeGLUMLP",
    "PallasRMSNorm",
    "PallasSwiGLUMLP",
    "PatchReport",
    "_PALLAS_OP_CACHE",
    "_get_or_register_jax_scan_linear_ce",
    "_get_or_register_pallas_geglu",
    "_get_or_register_pallas_res_rmsnorm",
    "_get_or_register_pallas_rmsnorm",
    "_get_or_register_pallas_rmsnorm_unscaled",
    "_get_or_register_pallas_swiglu",
    "_has_tpu_pallas",
    "extract_hlo_signatures_from_xprof",
    "fused_geglu",
    "fused_linear_cross_entropy",
    "fused_res_rmsnorm",
    "fused_rmsnorm",
    "fused_swiglu",
    "init_tpu",
    "optimize_hf",
    "pad_rows_to_multiple",
    "patch_hf",
    "plan_outer_search",
    "register_unpadded_decode_attention",
    "solve_tile_size",
    "unpadded_decode_attention",
    "unpatch_hf",
    "verify_parity_and_speedup",
]
