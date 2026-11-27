# Phase 4A Results — XProf-Guided Polish, Full-Graph StaticCache Compilation & Layout-Aware Outer Search (`autokernel v0.3.1`)

- **Hardware**: Single-core Google Cloud TPU v7x (`94.74 GiB` usable HBM/core, `3,433.0 GiB/s` peak HBM BW, `1,028.75 TFLOP/s` BF16 peak, `279.085 FLOP/byte` ridge point, `65,472 KiB` merged scoped VMEM).
- **Runtime Stack**: Native `torch_tpu 0.2.0` (`torch.device("tpu")`), `torch 2.13.0+cpu`, `jax 0.11.2`, `libtpu 0.0.50`, `transformers 5.17.0`, `xprof 2.24.2`.
- **Protocol**: Isolated single-configuration TPU processes with fresh `JAX_COMPILATION_CACHE_DIR`, 8 warmup steps, 25 timed steady-state steps (`median`, `IQR`, `p95`), and 3-step XProf trace capture per target configuration.
- **Models**: `google/gemma-4-E2B-it` (35 layers, alternating 256-dim sliding / 512-dim full attention, `scaling=1.0`, `262,144` vocab, Per-Layer Embeddings) and `Qwen/Qwen3-4B` (36 layers, dense GQA `D=128`, `151,936` vocab).

---

## 1. Phase 4A Engineering Changes (`autokernel v0.3.1`)

Phase 3 post-optimization XProf attribution exposed three concrete compiler/kernel gaps that Phase 4A closes directly in `autokernel v0.3.1` (`29/29` CPU `pytest` unit tests passing in `autokernel/tests/test_autokernel.py`):

1. **1D `w_ref` Pallas RMSNorm (`autokernel/autokernel/ops.py`)**:
   - *Phase 3 bottleneck*: Passing `w.reshape(1, d)` into Pallas `pl.BlockSpec((1, d), ...)` emitted `227` standalone `reshape.*.w_ref` HLO data-formatting ops (`477.14 us` / `7.36%` active time across 3 steps on `gemma4_dec8_AK`, `414.48 us` on `gemma4_prefill_K1`).
   - *Fix*: Replaced 2D weight reshape with a native 1D `pl.BlockSpec((d,), lambda i: (0,))` + `pltpu.VMEM((d,), jnp.float32)` scratch buffer and in-kernel `[None, :]` broadcast across all four Pallas RMSNorm kernels (`_rmsnorm_jax`, `_rmsnorm_bwd_jax`, `_res_rmsnorm_jax`, `_res_rmsnorm_bwd_jax`).
2. **Full-Graph `StaticCache` Compilation + Mask Registration (`autokernel/autokernel/patcher.py`)**:
   - *Phase 3 bottleneck*: Hugging Face `StaticSlidingWindowLayer` incremented a Python-int counter (`cumulative_length_int`) on every decode step, invalidating TorchDynamo guards and shattering compiled `gemma4_deckv` into `3,408` eager `tt_jit_*` modules/step (`77.167 ms` B1 / `51.781 ms` AK, `~75%` device IDLE).
   - *Fix*: Added `patch_static_cache_for_compile` / `unpatch_static_cache_for_compile`, converting `cumulative_length` to a persistent 0-D on-device tensor and replacing Python-int branch guards with tensor-safe `torch.minimum`/`torch.clamp` arithmetic, and registered `ALL_MASK_ATTENTION_FUNCTIONS["autokernel_tpu"] = ALL_MASK_ATTENTION_FUNCTIONS["sdpa"]` in `register_unpadded_decode_attention`.
3. **HBM Layout-Mismatch Gate in Outer HLO Selector (`autokernel/autokernel/hlo_selector.py`)**:
   - *Phase 3 finding*: On HBM-resident prefill (`B=4, S=512`), replacing XLA native RMSNorm with Pallas `K1` regressed latency (`17.028 -> 17.773 ms`, `-4.3%`) due to `T(8,128) -> T(16,128)` output layout mismatch and `as_strided.*.x_ref` flatten overhead.
   - *Fix*: Added `tiling_mismatch_ratio` detection (from XProf HLO layout descriptors) and a `prune_layout_mismatch` gate (`tiling_mismatch_ratio >= 1.5` under `mode="compile"`), verified via `paper/benchmarks/verify_hlo_outer_selector.py` (`paper/benchmarks/phase3_outer_search_plans.json`).

---

## 2. Live TPU v7x End-to-End Benchmark Results

All Phase 4A artifacts are archived in `paper/benchmarks/phase4a_results/`.

| Benchmark (`Model`, `Regime`, `Batch / Seq`) | Variant | Phase 3 `B1` (ms) | Phase 3 `AK` (ms) | **Phase 4A Median (ms)** | Phase 4A IQR (ms) | Phase 4A p95 (ms) | Phase 4A Throughput (tok/s) | Peak HBM (GiB) | Speedup vs P3 `B1` | Delta vs P4A `B1` / P3 `AK` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `gemma4_e2b` `decode_b8` (`B=8, S=1`) | `AK_v03_full` (1D `w_ref`) | 4.277 | 3.202 | **3.059** | 0.016 | 3.089 | **2,615.1** | 9.40 | **1.398x** | `-0.143 ms` (`-4.5%`) vs P3 `AK` |
| `gemma4_e2b` `decode_kv` (`B=8, KV=512`) | `B1_compile` + `patch_cache` | 77.167 | — | **6.294** | 0.036 | 6.323 | **1,271.1** | 17.51 | **12.26x** | Baseline for full-graph `decode_kv` |
| `gemma4_e2b` `decode_kv` (`B=8, KV=512`) | `K3_decode_attn` + `patch_cache` | 77.167 | 72.813 | **3.890** | 0.037 | 3.974 | **2,056.4** | 17.51 | **19.84x** | **1.618x** (`-38.2%`) vs P4A `B1` |
| `gemma4_e2b` `decode_kv` (`B=8, KV=512`) | `AK_v03_full` + `patch_cache` | 77.167 | 51.781 | **3.595** | 0.018 | 3.764 | **2,225.0** | 18.04 | **21.47x** | **1.751x** vs P4A `B1`, **`-7.6%`** vs `K3` |
| `qwen3_4b` `decode_kv` (`B=8, KV=512`) | `AK_v03_full` + `patch_cache` | 17.187 | 6.449 | **6.854** | 0.038 | 6.923 | **1,167.1** | 10.78 | **2.508x** | Device active flat (`-3.8 us`); `+0.405 ms` host gap (Sec. 3.4) |
| `gemma4_e2b` `prefill` (`B=4, S=512`) | `K1_rmsnorm` (1D `w_ref`, ablation) | 17.028 | 17.773 | **17.794** | 0.697 | 18.357 | 115,097.8 | 9.54 | **0.957x** (`-4.3%`) | Proves outer layout gate is still required |

*Note on `gemma4_dec8_AK`*: Phase 3 `gemma4_dec8_AK` ran with `logits_to_keep=0` (full `[8, 1, 262144]`, identical to `logits_to_keep=1` at `S=1`), so the `-0.143 ms/step` end-to-end gain matches the XProf active-time reduction (`-0.175 ms/step`, Section 3.1).

---

## 3. Post-Optimization XProf Attribution (`xprof 2.24.2`, 6 Traces)

All 6 Phase 4A traces were analyzed with `xprof 2.24.2` (3 profiled steps each, single-core TPU v7x coverage: `TPU:0`, plus `SparseCore 0/1` on `prefill_K1`).

### Summary of XProf Device & Roofline Telemetry

| Trace | HLO Mods / Step | Duty Cycle | Device IDLE% | 3-Step Active (ms) | Avg Mod / Step (ms) | 3-Step Span (ms) | HBM Roofline / Compute Util* | Bound By | `peak_hbm_gib` |
|---|---:|---:|---:|---:|---:|---:|---|---|---:|
| `p4a_gemma4_dec8_AK` | **1** | `66.1%` | `33.8%` | **5.9566** | **2.017** | 8.992 | `41.53%` (`1,425.8 GiB/s`) | HBM | 9.42 |
| `p4a_gemma4_deckv_B1_patched` | **1** | `74.7%` | `25.3%` | **13.5012** | **4.584** | 18.076 | `26.54%` (`911.2 GiB/s`) | HBM | 9.81 |
| `p4a_gemma4_deckv_K3_patched` | **1** | `59.8%` | `40.2%` | **6.5366** | **2.269** | 10.919 | `36.09%` (`1,239.1 GiB/s`) | HBM | 9.81 |
| `p4a_gemma4_deckv_AK_patched` | **1** | `61.4%` | `38.7%` | **6.4874** | **2.253** | 10.566 | `37.29%` (`1,280.2 GiB/s`) | HBM | 9.81 |
| `p4a_gemma4_prefill_K1` | **1** | `92.3%` | `7.7%` | **47.6126** | **15.928** | 51.578 | `43.88%` (`451.4 TFLOP/s`) | Compute | 10.26 |
| `p4a_qwen3_deckv_AK` | **1** | `72.5%` | `27.5%` | **14.3790** | **4.920** | 19.841 | `42.04%` (`1,443.3 GiB/s`) | HBM | 9.74 |

*Measurement limitations explicitly recorded by `xprof 2.24.2`*:
- **`LLO_DATA_ABSENT`**: Traces were captured without `--xla_xprof_register_llo_debug_info=true`, so `mxu_utilization_percent` reads `0.0%` and per-instruction LLO schedules are unavailable (`get_roofline_model` `compute_efficiency_percent` is `43.88%` on `prefill_K1`, `0.98%–1.72%` on HBM-bound decode).
- **Opaque custom-call lower bounds**: XLA assigns 0 FLOPs/0 bytes to opaque `tpu_custom_call` ops (`_rmsnorm_jax`, `_unscaled_jax`, `X64Split*`); all roofline figures are conservative lower bounds (`flops_provenance`: `opaque_custom_call` on decode AK/K3, `mixed` on `B1_patched` and `prefill_K1`).
- **Missing `StepMarker`**: `tc_idle_ms_average` reports `0.00` in `get_overview`; true per-step module durations and inter-module host dispatch gaps were measured directly from `XLA Modules` timestamps via `create_events_db`.

### 3.1. Verification 1 — `reshape.*.w_ref` 100% Eliminated

| Trace | Phase 3 `reshape.*.w_ref` | Phase 4A `reshape.*.w_ref` | Phase 3 → 4A `data formatting` | Phase 3 → 4A 3-Step Active | Phase 3 → 4A Roofline |
|---|---|---|---|---|---|
| `gemma4_dec8_AK` | 227 ops / **477.14 us** | **0 ops / 0.00 us** | 481.50 → **4.41 us (-99.1%)** | 6.4814 → **5.9566 ms (-8.1%)** | 39.57% → **41.53%** |
| `gemma4_prefill_K1` | 227 ops / **414.48 us** | **0 ops / 0.00 us** | 5,451.96 → **5,273.36 us (-3.3%)** | 47.7438 → **47.6126 ms (-0.3%)** | 43.39% → **43.88%** |
| `qwen3_deckv_AK` | 73 ops / **1.81 us** | **0 ops / 0.00 us** | 1,420.23 → **1,419.36 us (-0.1%)** | 14.3828 → **14.3790 ms (-0.03%)** | 43.65% → 42.04% (host gap) |
| `gemma4_deckv_AK_patched` | 887.79 us (P3 unpatched) | **0 ops / 0.00 us** | 957.93 → **70.99 us (-92.6%)** | 10.678 → **6.4874 ms (-39.2%)** | 11.71% → **37.29%** |

Every `_rmsnorm_jax` custom call now receives a native 1D `w_ref` HLO operand (`bf16[1536]{0:T(1024)(128)(2,1)S(1)}`, `bf16[256]{0:T(256)(128)(2,1)S(1)}`, `bf16[128]{0:T(256)(128)(2,1)S(1)}`). On `gemma4_dec8_AK`, this recovers the full `477 us` (`-8.1%` active device time, `-0.143 ms/step` wall clock).

### 3.2. Verification 2 — Gemma-4 `decode_kv` Breakdown (`B1_patched` → `K3_patched` → `AK_patched`)

| Op Family (3-Step Totals) | `B1_patched` (us) | `K3_patched` (us) | `AK_patched` (us) | Delta `B1 → K3` (us) | Delta `K3 → AK` (us) |
|---|---:|---:|---:|---:|---:|
| `scaled_dot_product_cudnn_attention` (35 Mosaic ops) | 5,857.75 | 0.00 | 0.00 | **-5,857.75** | 0.00 |
| `broadcast` (FlashAttention mask/pad prep) | 777.50 | 0.33 | 0.33 | **-777.17** | 0.00 |
| `pad` (decode `q_len=1 → 128` padding) | 570.25 | 0.00 | 0.00 | **-570.25** | 0.00 |
| `convolution fusion` (MLP/QKV + K3 einsums) | 5,782.72 | 5,984.25 | 5,944.29 | +201.53 (+162.18 K3) | **-39.96** |
| `loop fusion` (native RMSNorm / RoPE / K3 softmax) | 175.84 | 172.07 | 83.47 | -3.77 (+19.43 K3) | **-88.60** |
| Pallas `_rmsnorm_jax` (227) + `_unscaled_jax` (15) | 0.00 | 0.00 | 82.94 | 0.00 | +82.94 |
| X64 index custom calls (`X64Split*`, 46 ops) | 156.98 | 184.61 | 178.44 | +27.63 | -6.17 |
| `data formatting` (`copy`/`reshape`) | 63.59 | 65.51 | 70.99 | +1.92 | +5.48 |
| `slice` + `dynamic-update-slice` (KV cache) | 71.14 | 96.48 | 95.60 | +25.34 | -0.88 |
| **Total 3-Step Active Device Time** | **13,501.2** | **6,536.6** | **6,487.4** | **-6,964.6 (-51.6%)** | **-49.2 (-0.75%)** |
| **Avg XLA Module Duration / Step** | **4.584 ms** | **2.269 ms** | **2.253 ms** | **-2.315 ms (-50.5%)** | **-0.0166 ms (-0.73%)** |
| **Avg Inter-Module Host Gap** | 2.162 ms | 2.056 ms | 1.904 ms | -0.106 ms | -0.152 ms |

- **Stage 1 (`patch_static_cache_for_compile`)**: Collapses `3,408` eager modules/step → `1` full-graph module/step (`77.167 -> 6.294 ms`, **12.26x**).
- **Stage 2 (`K3` unpadded GQA decode attention)**: Eliminates `7,205.17 us` of Mosaic FlashAttention + `q_len=1 -> 128` padding/broadcasts across 3 steps for only `+181.61 us` of XLA einsum + softmax, cutting active device time **-51.6%** (`4.584 -> 2.269 ms/step`, wall clock `6.294 -> 3.890 ms`, **1.618x**).
- **Stage 3 (`K1` 1D-`w_ref` Pallas RMSNorm)**: Cuts active time another `-49.2 us` (`3.890 -> 3.595 ms` wall clock, aided by shorter host gaps), raising HBM roofline utilization from `26.54%` (`B1_patched`) → `36.09%` (`K3_patched`) → **`37.29%`** (`AK_patched`, `1,280.2 GiB/s`).

### 3.3. Verification 3 — Why Prefill `K1` Still Regresses (Validating the Outer Layout Gate)

On `p4a_gemma4_prefill_K1`, eliminating `reshape.*.w_ref` saved `414.48 us`, yet overall prefill remained `17.794 ms` vs `B1` `17.028 ms` (`-4.3%`). XProf HLO layout parsing pinpoints the exact three mechanisms:
1. **`as_strided.*.x_ref` input flattens (`1,377.29 us`, 36 ops)**: Flattening 3D/4D activations (`[2048,2048]->[16384,256]`, `[2048,4096]->[16384,512]`, `[4,512,8960]->[71680,256]`) before 2D Pallas RMSNorm.
2. **`_rmsnorm_jax` `T(8,128) -> T(16,128)` outputs (`1,434.48 us`, 170 ops) driving `565.43 us` of `copy-done` VMEM→HBM evictions** (111 ops on `bf16[2048,1536]{1,0:T(16,128)(2,1)S(1)}`) plus `202.55 us` `reshape.443` unflatten.
3. **VMEM pressure spillover (`+216.01 us`)**: 23 empty-source `bf16[256,8,8,256]` attention permute copies spilled from `S(1)->S(1)` to `S(1)->HBM` (`183.82 -> 399.83 us`).

Because these HBM-resident layout boundary costs persist even after removing `w_ref` reshapes, the `prune_layout_mismatch` gate in `hlo_selector.py` is empirically necessary—and accurately prunes `K1` on HBM-resident prefill while keeping `K1` on VMEM-resident decode.

### 3.4. Verification 4 — Qwen3-4B `decode_kv` Device Stability vs Host Dispatch

On `p4a_qwen3_deckv_AK`, XProf confirms **zero TPU device regression**:
- 3-step active device time: **`14.3790 ms` vs Phase 3 `14.3828 ms` (`-3.8 us`, flat)**; avg XLA module duration **`4.920 ms` vs `4.922 ms/step`**.
- Pallas `_rmsnorm_jax` (`49.67 vs 49.58 us`), K3 bool mask/softmax (`49.60 vs 49.55 us`), `cache_utils` `select`/`pred` ops (`306.17 us`), and 72 un-donated `bf16[8,8,528,128]` KV-cache HBM copies (`1,407.72 vs 1,409.60 us`) are all invariant within `±3 us`.
- The `6.449 -> 6.854 ms` (`+0.405 ms/step`) wall-clock shift is **100% host-side inter-module dispatch gap growth** (`2.051 -> 2.540 ms/gap`, `ExecutionTask::Run` `3.099 -> 3.892 ms`, `SetOutputNodesAsMaterialized` `1.529 -> 2.138 ms`), exacerbated by marshaling 72 un-donated KV-cache output tensors per step.

---

## 4. Numerical Parity Verification

Archived in `paper/benchmarks/phase4a_results/parity_p4a.json` and `paper/benchmarks/phase4a_results/parity_p4a_verified.json`:

| Verification Check | Scope | `max_abs` | `mean_abs` | `top1_agreement` | Verdict |
|---|---|---:|---:|---:|---|
| 1D `w_ref` Pallas RMSNorm vs FP32 ref | 8 Gemma-4 & Qwen3 shapes (`[8,1536]`..`[2048,2560]`) | `0.03125–0.0625` (≤1 BF16 ULP) | `0.00178–0.00193` | `0.987–1.000` | **PASS** |
| `patch_static_cache_for_compile` (35-layer Gemma-4, 4 decode steps) | `eager(patched, sdpa)` vs `eager(unpatched, sdpa)` | **`0.000000`** (all 4 steps) | **`0.000000`** | **`1.0000`** | **BIT-EXACT** |
| Single-op `K3` vs HF `eager_attention_forward` | `gemma4_d256`, `gemma4_d512`, `qwen3_d128` (`KV=512`) | `0.000000` / `0.003906` / `0.000000` | **`0.000000`** | — | **BIT-EXACT** |
| Single-op `K3` vs CPU FP32 ground truth | `gemma4_d256` / `gemma4_d512` / `qwen3_d128` | `0.0390` / `0.0552` / `0.00031` | `0.00245` / `0.00299` / `0.000056` | — | **PASS (BF16)** |
| 6-layer Gemma-4 `StaticCache` decode vs CPU FP32 | `TPU K3` vs `CPU FP32` (`TPU SDPA` vs `CPU FP32`) | `3.2167` (`2.9706`) | **`0.5029`** (`0.5039`) | **`1.0000`** (`1.0000`) | **PASS** |
| 6-layer Gemma-4 `StaticCache` decode (`K3` vs `eager`, `AK` vs `K3`) | `TPU K3` vs `TPU eager` / `TPU AK` vs `TPU K3` | **`0.000000`** / **`0.000000`** | **`0.000000`** / **`0.000000`** | **`1.0000`** / **`1.0000`** | **BIT-EXACT** |
| 36-layer Qwen3-4B `StaticCache` decode (`B=8, KV=512`) | `compile(AK)` vs `compile(B1)` | `0.3115` | `0.0507` | **`1.0000`** | **PASS** |

*Why random-init 35-layer Gemma-4 `compile` vs `eager` diverges on logits (`parity_p4a.json`)*: Gemma-4 sets `scaling = 1.0` with `D = 256 / 512` (no `1 / sqrt(D)` damping), so under random initialization, QK-normed dot products have standard deviation `~16–22.6`, creating sharp softmax distributions where even `compile(sdpa)` vs `eager(sdpa)` differs by `max_abs = 2.84` across 35 layers due to BF16 reassociation. Against CPU FP32 ground truth (6-layer Gemma-4), `TPU K3` and `TPU AK` match `CPU FP32` slightly closer (`mean_abs = 0.5029`) than Mosaic `TPU SDPA` (`mean_abs = 0.5039`) with `1.0000` top-1 agreement, and match Hugging Face `eager_attention_forward` bit-for-bit (`0.000000`).

---

## 5. Outer HLO Selector Verification (All 6 Gemma-4 / Qwen3 Workloads)

Running `paper/benchmarks/verify_hlo_outer_selector.py` with `autokernel v0.3.2` directly on the 6 real XProf `get_hlo_stats*.json` artifacts (`extract_hlo_signatures_from_xprof` -> `plan_outer_search`, saved to `paper/benchmarks/phase3_outer_search_plans.json` and `paper/benchmarks/phase3_extracted_hlo_signatures.json`) achieves **6/6 exact alignment** with empirical Phase 3 & Phase 4A winners:

| Workload | `selected_targets` | `pruned_epilogue_targets` | `pruned_layout_targets` | Empirical Match |
|---|---|---|---|---|
| `google/gemma-4-E2B-it` `prefill` (`compile`) | `[]` (keep `B1` + `l2k=1`) | `["mlp_gated"]` | **`["rmsnorm"]`** | Exact (`B1` optimal; `K1` regressed `-4.2%`, `lm_head_ce` skipped outside `train`) |
| `google/gemma-4-E2B-it` `decode` (`compile`) | `["decode_sdpa", "rmsnorm"]` | `["mlp_gated"]` | `[]` | Exact (`AK = K3 + K1` won `1.749x` `decode_b8` & `1.622x` `decode_kv`) |
| `google/gemma-4-E2B-it` `train` (`compile`) | `["ple_embedding_bwd", "lm_head_ce"]` | `["mlp_gated"]` | **`["rmsnorm"]`** | Exact (`K2 + K4` `-5.87 GiB` HBM at `0.997x` speed; `K1` regressed `-7.4%` at `0.036%/module`) |
| `Qwen/Qwen3-4B` `prefill` (`compile`) | `[]` (keep `B1` + `l2k=1`) | `["mlp_gated"]` | **`["rmsnorm"]`** | Exact (`B1` optimal; `K1` regressed `-9.3%` via HBM retiling) |
| `Qwen/Qwen3-4B` `decode` (`compile`) | `["decode_sdpa", "rmsnorm"]` | `["mlp_gated"]` | `[]` | Exact (`AK = K3 + K1` won `2.658x` `decode_b8` & `2.512x` `decode_kv`) |
| `Qwen/Qwen3-4B` `train` (`compile`) | `["rmsnorm", "lm_head_ce"]` | `["mlp_gated"]` | `[]` (`0.055%/mod`, `6.78x` frag amortizes retile) | Exact (`AK = K1 + K2` won `1.029x` speed & `-0.642 GiB` HBM on LoRA; `K1` `1.002x` on full train) |

---

## 6. Remaining Bottleneck Levers (Post-Phase 4A)

Ordered by measured share of 3-step device span across the optimized Phase 4A traces (`xprof 2.24.2`):

1. **`other` — HBM-bound dense projection & MLP matmuls** (`56.3%` span on `gemma4_deckv_AK_patched` at `37.29%` HBM roofline; `59.5%` on `qwen3_deckv_AK` at `42.04%` roofline; `64.4%` on `gemma4_dec8_AK` at `41.53%` roofline): *Next step*: Increase decode batch size or apply weight quantization (INT8/FP8) to raise arithmetic intensity toward the `279.1 FLOP/byte` ridge point.
2. **`host-critical-path` — Inter-module host dispatch gaps** (`38.7%` span / `1.904 ms/gap` on `gemma4_deckv_AK_patched`; `33.8%` / `1.470 ms/gap` on `gemma4_dec8_AK`; `27.5%` / `2.540 ms/gap` on `qwen3_deckv_AK`): *Next step*: Fuse multi-step compiled decode loops / async input-output pipelining to amortize TorchDynamo cache lookup and `ExecutionTask::Run` (`SetOutputNodesAsMaterialized`).
3. **`other` — Un-donated KV-cache HBM buffer copies** (`7.2%` span / `1,407.72 us` across 72 `bf16[8,8,528,128]` copies on `qwen3_deckv_AK`): *Next step*: Donate static KV-cache buffers in-place (`donate_argnums` / in-place buffer aliasing) to recover `~0.47 ms/step` device time and shrink host output materialization.
4. **`other` — Int64 cache-index emulation (`X64SplitLow/High/Combine`)** (`1.7%` span / `178.44 us` on `gemma4_deckv_AK_patched`; `1.9%` / `373.48 us` on `qwen3_deckv_AK`): *Next step*: Pass `int32` `cache_position` tensors into `StaticCache` updates.
5. **`other` — Prefill 4D SDPA layout permutes (`3.69 ms` / `7.7%` active) & Pallas `x.reshape` flattens (`1.38 ms`)** (`12.0%` span combined on `gemma4_prefill_K1`): *Next step*: Keep Q/K/V in `[B, H, S, D]` layout across projections and accept 3D/4D inputs with `T(8,128)` output tiling in future Pallas prefill kernels.
6. **`kernel-block` — Pallas custom-call RMSNorm** (`0.8%` span on `gemma4_deckv_AK_patched`, `0.25%` on `qwen3_deckv_AK`): *Next step*: Sub-1% on decode; no further decode RMSNorm optimization needed.
