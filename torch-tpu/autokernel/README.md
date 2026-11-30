# `autokernel` (v0.3.2): HLO-Boundary-Aware Bi-Level Kernel Synthesis, Graph Repair & HF Patcher for `torch_tpu`

`autokernel` is a Python library for **native PyTorch on Cloud TPU (`torch_tpu`)**. It pairs an **outer XLA HLO graph-boundary analyzer** with **inner Pallas Mosaic VMEM kernels, algebraic scan rewrites, and compile-clean graph repairs**:

1. **Collision-Free Single-Chip Initialization (`autokernel.init_tpu`)**:
   Isolates a single TPU chip (`TPU_VISIBLE_CHIPS="0"`) and wakes up `torch_tpu`'s PJRT runtime *before* JAX/Pallas loads, preventing `/dev/vfio` lock collisions.
2. **Differentiable On-Chip Scratchpad (`VMEM`) Pallas Operators (`register_autograd` Forward + Backward VJPs)**:
   - `autokernel.fused_rmsnorm(x, weight, eps=1e-6, fp32_weight_scale=False)` — TPU-7x VREG-budgeted (`sub_m` slice loop, 2-way 128-lane pre-reduction, 1D `w_ref` VMEM BlockSpec, `tile >= 8` decode support, optional Gemma-4 FP32 weight scaling, and in-VMEM `(8, D)` backward `dw` reduction).
   - `autokernel.fused_res_rmsnorm(x, residual, weight, eps=1e-6)` — fused residual add + RMSNorm with dual-input backward VJP (`dx`, `dres`, `dw_rows`).
   - `autokernel.fused_swiglu(gate, up)` & `autokernel.fused_geglu(gate, up)` — 2D column-tiled (`col_tile <= 2048`) forward + backward Pallas VMEM kernels that fit inside TPU scoped VMEM even on wide MLPs (`intermediate_size >= 6144`).
   - **Arbitrary Batch/Sequence Shapes (`seq_len=1` Decode & Ragged Prefill)**: Differentiable 8-row VPU boundary padding (`pad_rows_to_multiple`) lets decode and ragged prefill shapes dispatch cleanly without tile-divisibility crashes.
3. **Algebraic Scan Cross-Entropy & Graph/Dispatch Repairs**:
   - `autokernel.fused_linear_cross_entropy(hidden, weight, targets, chunk_size=1024, softcap=None)` — exact `jax.lax.scan` chunked forward + backward (`dx`, `dw`) supporting Gemma-4 `final_logit_softcapping` without materializing full `[B*S, V]` logits in HBM.
   - `autokernel.unpadded_decode_attention` & `autokernel.register_unpadded_decode_attention` — GQA group-reshaped FP32-score `einsum` bypassing Mosaic FlashAttention's `128x` query padding at `q_len <= 4` while preserving `repeat_kv`-free KV reads and `StaticCache` causal masks.
   - `autokernel.patch_static_cache_for_compile` — branchless `torch.where` rewrite for `transformers` `StaticCache` (`Full` and `SlidingWindow`) eliminating data-dependent `.item()` Dynamo graph breaks.
   - `autokernel.patch_embedding_pallas_boundary` — zero-graph-break 0-D buffer boundary preventing XLA `hlo.gather -> tpu_custom_call` buffer-aliasing corruption on unscaled input embeddings (`fullgraph=True` clean).
4. **HLO-Guided Outer Graph-Boundary Selector (`extract_hlo_signatures_from_xprof`, `plan_outer_search`, `optimize_hf`)**:
   Extracts structural HLO signatures from XProf `get_hlo_stats` JSON traces, prunes `kOutput`-fused MXU epilogue targets (`mlp_gated`) and net-negative `T(8,128) <-> T(16,128)` HBM retiling boundaries under `torch.compile(backend="tpu")`, and benchmarks only non-dominated subsets.

## Quickstart

```python
import torch
import autokernel

device = autokernel.init_tpu()
autokernel.patch_static_cache_for_compile()
autokernel.register_unpadded_decode_attention()

selection = autokernel.optimize_hf(
    model,
    sample_inputs={"input_ids": prompt_ids},
    mode="compile",
    phase="decode",
)
print(
    f"Kept: {selection.kept_families} | Rejected: {selection.rejected_families} | "
    f"Speedup: {selection.overall_speedup:.2f}x ({selection.baseline_ms:.2f} -> {selection.optimized_ms:.2f} ms)"
)
```

## Package Layout & Testing

- `autokernel/runtime.py`: Single-chip `/dev/vfio` lock inspection, `init_tpu`, and `resolve_tile_rows`.
- `autokernel/ops.py`: VREG-budgeted Pallas VMEM RMSNorm (scaled & unscaled), 2D-tiled SwiGLU/GeGLU, `jax.lax.scan` softcapped linear CE, and GQA unpadded decode attention.
- `autokernel/hlo_selector.py`: XProf `get_hlo_stats` parser (`extract_hlo_signatures_from_xprof`) and `plan_outer_search` graph-boundary gating rules.
- `autokernel/patcher.py`: `PallasRMSNorm`, `PallasSwiGLUMLP`, `PallasGeGLUMLP`, `PallasFusedLMHeadCE`, `patch_static_cache_for_compile`, `patch_hf(..., mode=...)`, `unpatch_hf`, and `verify_parity_and_speedup`.
- `autokernel/selector.py`: HLO-guided + empirical `optimize_hf` subset selector.

```bash
pip install -e ./autokernel
pytest -q
```
