# Phase 2: Empirical TPU Baselines & XProf/HLO Bottleneck Attribution (`tpu7x`)

> **Track:** Open Scientific Research Paper (`paper/`).  
> **Hardware:** Single-core `tpu7x` (`94.74 GiB` usable HBM per chiplet, `3,433.0 GiB/s` peak HBM BW, `1,028.75 TFLOP/s` peak BF16 compute, `279.085 FLOP/byte` ridge point, `65,472 KiB` merged scoped VMEM).  
> **Software Stack:** Native `torch_tpu 0.2.0`, `torch 2.13.0+cpu`, `jax 0.11.2`, `libtpu 0.0.50`, `transformers 5.17.0`, `xprof 2.24.2`.  
> **Measurement Protocol:** Isolated fresh-process worker per configuration (`paper/benchmarks/phase2_baseline_worker.py`), fresh `JAX_COMPILATION_CACHE_DIR`, `5` warmup + `15` measured steps (`median_ms` and `IQR`), followed by 3-step steady-state XProf `.xplane.pb` capture analyzed via `xprof 2.24.2`.

---

## 1. Architectural Census (Live Verified on `transformers 5.17.0`)

| Property | `google/gemma-4-E2B-it` (Primary Novel Target) | `Qwen/Qwen3-4B` (Mid-Scale Dense Control) |
|---|---:|---:|
| Total Text Parameters | `4,628,569,344` (`4.63B`) | `4,022,468,096` (`4.02B`) |
| Decoder Layers | `35` (`28` sliding + `7` full; `20` KV-shared) | `36` (all full causal) |
| Hidden Size / MLP Intermediate | `1536` / `6144` (`15` std + `20` double-wide `12288`) | `2560` / `9728` (uniform dense) |
| Vocabulary Size | `262,144` (`final_logit_softcapping = 30.0`) | `151,936` (no softcapping) |
| RMSNorm Modules (Total / Scaled / Unscaled) | **`242`** (`227` scaled + `15` unscaled `v_norm`) | `145` (`145` scaled + `0` unscaled; incl. Q/K-norm) |
| Unique Architectural Blocks | `35` PLE blocks (`hidden_size_per_layer_input = 256`, `4,480 MiB` table), `70` `GELUTanh` | `36` `SiLU` SwiGLU, `32:8` (4:1) GQA |
| Linear Submodules | `277` | `253` |

---

## 2. End-to-End Steady-State Wall-Clock Baselines (B0, B1, B2)

Raw machine-readable logs: `paper/benchmarks/phase2_gemma4_e2b_summary.json` and `paper/benchmarks/phase2_qwen3_4b_summary.json`.

| Model | Regime (`B, S`) | B0: `DeferAndFuse` (ms [IQR]) | B1: `torch.compile` Default (ms [IQR]) | B2: `vmem=61440 KiB` (ms [IQR]) | B2: `vmem=49152 KiB` (ms [IQR]) | `B0 -> B1` Speedup | B1 Throughput |
|---|---|---:|---:|---:|---:|---:|---:|
| **Gemma-4-E2B** | Prefill (`4, 512`) | `56.271` [`0.833`] | **`18.823`** [`0.634`] | `19.794` [`0.239`] (`-5.2%`) | `18.722` [`0.530`] (`+0.5%`) | **`2.99x`** | `108,801 tok/s` |
| **Gemma-4-E2B** | Decode (`1, 1`) | — | `3.458` [`0.038`] | — | — | — | `289 tok/s` |
| **Gemma-4-E2B** | Decode (`8, 1`) | `35.573` [`0.329`] | **`4.336`** [`0.045`] | — | — | **`8.20x`** | `1,845 tok/s` |
| **Gemma-4-E2B** | Train (`2, 512`) | `238.894` [`24.896`] | **`47.624`** [`0.224`] | `55.385` [`0.363`] (**`-16.3%`**) | — | **`5.02x`** | `21,502 tok/s` |
| **Qwen3-4B** | Prefill (`4, 512`) | `39.938` [`0.216`] | **`32.201`** [`0.307`] | — | — | `1.24x` | `63,601 tok/s` |
| **Qwen3-4B** | Decode (`8, 1`) | — | **`11.426`** [`0.321`] | — | — | — | `700 tok/s` |
| **Qwen3-4B** | Train (`2, 512`) | `143.928` [`1.262`] | **`67.929`** [`0.167`] | `73.282` [`0.298`] (**`-7.9%`**) | — | `2.12x` | `15,075 tok/s` |

### Key Wall-Clock Findings
1. **Cross-architecture inversion (`B0 -> B1`)**: Under `DeferAndFuse`, Gemma-4-E2B is `1.41x` slower in prefill and `1.66x` slower in training than Qwen3-4B due to extreme small-op dispatch density (`242` RMSNorms + `35` PLE gates). Under `torch.compile(backend="tpu")`, Gemma-4-E2B flips `1.71x` faster in prefill, `2.64x` faster in `B=8` decode, and `1.43x` faster in training (`2.99x–8.20x` compile gain vs `1.24x–2.12x` on Qwen3-4B).
2. **Naive scoped-VMEM inflation (`B2`) regresses training across BOTH architectures on `tpu7x`**: Passing `--xla_tpu_scoped_vmem_limit_kib=61440` slows steady-state training by **`-16.3%`** on Gemma-4-E2B (`47.624 -> 55.385 ms`) and **`-7.9%`** on Qwen3-4B (`67.929 -> 73.282 ms`), and prefill by `-5.2%` on Gemma-4-E2B. On Ironwood's `65,472 KiB`/chiplet VMEM budget, hand-tuning scoped VMEM alone cannot substitute for compiler-aware kernel and graph-boundary optimization.
3. **VPU `(8,128)` batching efficiency in decode**: Scaling Gemma-4-E2B decode from `B=1` to `B=8` (`8x` tokens) incurs only `1.25x` latency (`3.458 -> 4.336 ms`), yielding `6.38x` higher throughput (`289 -> 1,845 tok/s`).

---

## 3. Side-by-Side XProf / HLO Bottleneck Attribution (`B1: torch.compile`)

All metrics below are directly measured by `xprof 2.24.2` across 3 warmed steady-state steps per trace on single-core `/device:TPU:0`.

### 3.1 System-Level Roofline & HBM Metrics

| Metric | Gemma-4 Prefill (`4, 512`) | Gemma-4 Decode (`8, 1`) | Gemma-4 Train (`2, 512`) | Qwen3-4B Prefill (`4, 512`) | Qwen3-4B Train (`2, 512`) |
|---|---:|---:|---:|---:|---:|
| Active XLA Time / Step | `16.715 ms` (`1` mod) | `3.212 ms` (`1` mod) | `39.951 ms` (`4` mods) | `30.315 ms` (`1` mod) | `60.564 ms` (`4` mods) |
| Duty Cycle (`get_kpi_metrics`) | `90.8%` | `76.0%` | `82.1%` | `95.4%` | `88.2%` |
| Device IDLE (`%` of profile) | `12.93%` | `24.13%` | `17.88%` | `4.55%` | `11.75%` |
| Roofline Util / Bound By | `49.82%` (Compute*) | `30.61%` (HBM*) | `36.65%` (HBM) | `50.86%` (Compute*) | `35.36%` (Compute) |
| Operational Intensity (ridge `279.1`) | `270.0 FLOP/B` | `10.91 FLOP/B` | `217.2 FLOP/B` | `457.9 FLOP/B` | `191.4 FLOP/B` |
| Peak HBM (`%` of `94.74 GiB`) | `10.85 GiB` (`11.5%`) | `9.44 GiB` (`10.0%`) | `31.84 GiB` (`33.6%`) | `9.07 GiB` (`9.6%`) | `33.23 GiB` (`35.1%`) |
| Fusion Ops (`conv` / `loop` / `custom`) | `277` / `423` / `0` | `207` / `479` / `2` | `831` / `1,642` / `9` | `108` / `459` / `0` | `324` / `1,480` / `2` |

*\*Lower bound on compute roofline due to opaque Mosaic `tpu_custom_call` FlashAttention ops (`has_opaque_custom_calls=true`). All traces captured without `--xla_xprof_register_llo_debug_info=true` (`get_llo_analysis`: `LLO_DATA_ABSENT`) and without explicit step markers (`tc_idle_ms_average` / `tc_infeed_ms_average` read `0.00`; `sc_idle_ms_average` is `null`; actual IDLE measured from `get_hlo_op_profile`).*

### 3.2 Component-Level Breakdown (`%` of Active TPU HLO Time)

| Architectural Component | Gemma-4 Prefill | Gemma-4 Decode (`B=8`) | Gemma-4 Train | Qwen3-4B Prefill | Qwen3-4B Train | Compiler / Kernel Implication |
|---|---:|---:|---:|---:|---:|---|
| **Gated MLP (`kOutput` fused)** | `56.08%` | `43.11%` | `38.45%` | `48.59%` | `~44%` | **Preserve XLA `kOutput` fusion** (H1: custom call breaks epilogue) |
| **AOTAutograd `fwd->bwd` `%copy` / Relayout** | `2.03%` (`78` ops) | `0.08%` (`71` ops) | **`15.34%`** (`1,776` ops) | `<1%` | **`14.46%`** (`1,429` ops) | **Systemic `torch_tpu` training bug** (`4.7–6.4 GiB` dup weight copies) |
| **Attention SDPA (Mosaic + pad/GQA/support)** | `11.96%` | **`35.42%`** (`128x` pad!) | `7.34%` | `17.88%` | `14.57%` | **Bypass `128x`-padded Mosaic on `S=1` decode**; native GQA on Qwen3 |
| **LM-Head + Softcap + CE Loss** | **`11.36%`** | `9.60%` | **`13.21%`** | `~6%` | `6.76%` | **Chunked fused softcapped Linear+CE** (`1.5 GiB` HBM + `zeros.1` fix) |
| **RMSNorm (unfused loop fusions)** | **`6.46%`** (`626` ops) | `0.80%` (`608` ops) | **`8.57%`** (`1,987` ops) | `1.71%` (`218` ops) | **`7.94%`** (`983` ops) | **High-value Pallas fwd+bwd target** (242 Gemma-4 / per-head Q-norm) |
| **PLE / Embedding Backward** | `2.83%` | `1.84%` | **`9.25%`** (`#1` op!) | `<1%` | `0.80%` | **11.6× Gemma-4-specific tax**: `4,480 MiB` zero-fill for `0.39%` rows |

---

## 4. Five Publication-Grade Empirical Discoveries Governing Phase 3 Search

1. **H1 Directly Verified in HLO IR (Epilogue-Preservation Rule)**:
   - On both Gemma-4-E2B (`GeGLU + GELUTanh`, `105` `kOutput` convolution fusions in prefill) and Qwen3-4B (`SwiGLU`, `kOutput` fusions), XLA already fuses the entire MLP activation into the MXU matmul epilogue.
   - Meanwhile, **`242` `Gemma4RMSNorm`** layers (`1,987` train ops, `8.57%` active, incl. 51-output `fusion.304` at `239.01 us/call`) and **`145` `Qwen3RMSNorm`** layers (`983` train ops, `7.94%` active, `~71%` from per-head Q-norm `[2,512,32,128]`) remain fragmented loop fusions that fail to fuse into MXU ops. This gives the Phase 3 outer HLO-feature selector an exact, measurable structural signature (`fusion_kind == kOutput` vs fragmented `kLoop`).

2. **Decode `S=1` 128× Mosaic FlashAttention Padding Catastrophe (`35.42%` active on Gemma-4)**:
   - Under `torch.compile`, `sdpa_attention.py:159` lowers `S=1` decode to Mosaic `flash_forward`, forcing `65` `pad` ops (`0_0x0_0x0_127x0_0`) that zero-pad Q/K/V **128×** to `bf16[8,8,128,512]` and `bf16[8,8,128,256]`.
   - The `7` full-attention layers (`D=512`) run at `47.09–48.63 us/call` at `S=1` — **slower than `B=4, S=512` prefill (`40.96–41.35 us/call`)**. Replacing padded Mosaic decode SDPA with an unpadded decode attention kernel attacks `~35%` of active decode time directly.

3. **Systemic `torch_tpu` AOTAutograd `fwd -> bwd` Module-Boundary `%copy` Explosion (`14.5%–15.3%` active across BOTH models)**:
   - Both Gemma-4-E2B (`1,559` FWD ROOT outputs, `1,776` `%copy` ops, `15.34%` active, `90` identical-layout weight copies = `>4.7 GiB` HBM) and Qwen3-4B (`1,165` FWD ROOT outputs, `1,429` `%copy` ops, `14.46%` active, `145` identical-layout weight copies = `6.437 GiB` HBM) suffer an identical training-graph boundary tax, plus `11.75%–17.88%` host-dispatch IDLE across 4 split modules (`fwd`, `ones_like`, `zeros`, `bwd`).
   - Importantly, any Pallas custom kernel in training must minimize extra saved-tensor outputs at the `fwd -> bwd` boundary (via backward recomputation inside the Pallas VJP, e.g., recomputing `rstd` or RMSNorm input scaling) rather than inflating the `ROOT` tuple further.

4. **PLE `4.48 GiB` Dense Embedding Backward (`#1` Single Op in Gemma-4 Training: `1,395.55 us`, `9.25%` active)**:
   - `embedding_dense_backward.39` zero-fills `bf16[262144, 8960]` (`4,480 MiB`) every step so `scatter_fusion.1` (`609.93 us`) can scatter `1,024` active token rows (`0.39%`), an `11.6×` larger embedding backward tax than Qwen3-4B (`0.80%`).
   - Targeted fix for Phase 3: (a) LoRA/adapter-mode PLE freezing (zeroes the entire `9.25%` + `4.48 GiB` tax) AND (b) sparse/unique-token indexed PLE gradient accumulation for full fine-tuning.

5. **Un-Chunked `262k` Softcapped LM-Head + Cross-Entropy (`13.21%` train / `11.36%` prefill + `1.5 GiB` HBM)**:
   - Training materializes `512 MiB` BF16 + `1,024 MiB` FP32 full-vocab buffers across 21 ops plus a standalone `tt_jit_zeros` (`zeros.1`) graph break (`0.482 ms`).
   - Targeted fix for Phase 3: extend `autokernel`'s chunked fused Linear+CE kernel to support **exact `tanh(logits / cap) * cap` softcapping + `-100` prompt masking + paired exact backward** (eliminating `>1.5 GiB` logit HBM traffic and `zeros.1`), plus last-token prefill logit slicing for inference.

---

## 5. Phase 3 Action Plan (Immediate Targets for `autokernel v0.3` + `tpu-kernel-development`)

Based strictly on Phase 2 empirical attribution, Phase 3 will synthesize, verify (`atol/rtol` parity), and hill-climb four concrete kernel/graph interventions and validate the HLO-aware outer selector across all 3 models:

1. **Target K1 — Paired Fwd+Bwd Pallas `Gemma4RMSNorm` (scaled + unscaled `v_norm`) & `Qwen3` QK-RMSNorm** (`8.57%` / `7.94%` train active; `6.46%` Gemma-4 prefill): single-pass VMEM-resident kernel with VJP recomputation to avoid inflating AOTAutograd saved tensors.
2. **Target K2 — Chunked Fused Softcapped `Linear + CrossEntropy` (`262k` / `152k` vocab, `softcap=30.0`, `-100` masking)** (`13.21%` Gemma-4 / `6.76%` Qwen3-4B train active + `>1.5 GiB` HBM savings).
3. **Target K3 — Unpadded `S=1` Decode Attention Bypass / Pallas Decode Kernel** (`35.42%` active on Gemma-4 `B=8, S=1` decode — eliminates `128x` Mosaic zero-padding).
4. **Target K4 — Sparse / Frozen-PLE Training Path & Negative-Control Epilogue Proof (`GeGLU` / `SwiGLU`)**: demonstrate that the outer HLO-feature selector automatically **accepts** K1/K2/K3 and **rejects** `GeGLU`/`SwiGLU` Pallas replacement (preserving `kOutput` fusion) — proving H1 and H2 quantitatively against B0–B5.
