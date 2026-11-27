# Phase 1: Problem Formulation & Experimental Design Specification

**Working Title:** *Epilogue-Aware Bi-Level Kernel Search for Native PyTorch on Cloud TPUs*  
**Status:** Phase 1 Locked (Ready for Phase 2 Baseline Profiling once TPU cluster auth is refreshed)  
**Date:** November 24, 2026  
**Codebase Anchor:** `torch-tpu/autokernel/` (v0.2 → v0.3 research track; independent open-science artifact, zero employer/internal identifiers)

---

## 1. Target Venue Selection & Schedule

Verified submission calendar (as of Nov 24, 2026):

| Venue | Focus / Fit | Abstract Deadline | Full Paper Deadline | Fit Assessment |
| :--- | :--- | :--- | :--- | :--- |
| **ICML 2027** | ML Systems / Efficient ML | Jan 14, 2027 (AoE) | Jan 22, 2027 (AoE) | Tight (~8.5 weeks); viable only if single-TPU-gen + 2 models is sufficient. |
| **COLM 2027** | Language Modeling & Efficiency | ~Mar 2027 (est.) | ~Mar 31, 2027 (est.) | Strong fit for Gemma-4 / Qwen LLM architecture-kernel co-design. |
| **SOSP 2027** | Premier Computer Systems (CORE A*) | Mar 26, 2027 (AoE, est.) | Apr 1, 2027 (AoE, est.) | Flagship systems fit for compiler-kernel boundary co-optimization + artifact badge. |
| **NeurIPS 2027** | Flagship ML (CORE A*) | May 14, 2027 (AoE) | May 21, 2027 (AoE) | **Recommended Primary Target** — ~6 months runway for full cross-generation TPU (`tpu7x` + `v6e`/`v5e`) validation, 3+ model families, and 1,000-step training convergence curves. |
| *MLSys 2027* | *ML Systems* | *Closed (Oct 30, 2026)* | *Closed* | *Next cycle: late Oct 2027 (fallback / extended journal track).* |

**Primary Submission Plan:** Target **SOSP 2027 (Apr 1, 2027)** or **NeurIPS 2027 (May 21, 2027)** with an arXiv preprint + reproducible open-source artifact (`autokernel v0.3`) timed ahead of review. *(Confirm venue choice before locking page-budget formatting: 12 pp ACM for SOSP vs. 9 pp NeurIPS.)*

---

## 2. Motivation & Verified Research Gap

Automated LLM kernel generators (`AlphaEvolve`, `KernelEvolve`, `K-Search`) and TPU kernel libraries (`OpenXLA Tokamax`) optimize kernels primarily under two assumptions that break down on modern Cloud TPUs running native PyTorch (`torch_tpu`):

1. **The Compiler-Boundary Blind Spot (`stablehlo.custom_call` Wall):** On Cloud TPUs, custom Pallas kernels lower to opaque `stablehlo.custom_call` (`tpu_custom_call`) nodes [1, 2]. While an isolated Pallas micro-benchmark can report massive gains (e.g., `6.32x` on isolated `RMSNorm`), wrapping an elementwise op such as `SwiGLU` or `GeGLU` in an opaque custom call prevents XLA from fusing that activation into the upstream MXU matrix-multiply `kOutput` epilogue, forcing an extra HBM round-trip and potential `(8, 128)` layout `%copy` shuffles [2, 3]. Furthermore, `tpu_custom_call` zeros native XProf LLO utilization metrics (`flops=0`, `bandwidthUtils=[0,0,0]`) [4], misleading profiler-driven search loops that rely on raw utilization counters without graph-boundary verification.
2. **Forward-Only & Single-Generation Brittleness:**
   - OpenXLA Tokamax ships Mosaic TPU kernels for FlashAttention, ragged dot, and fused Linear+CE, but has **no Mosaic TPU kernel** for `layer_norm`/`RMSNorm` or `gated_linear_unit` (`SwiGLU`/`GeGLU`), falling back to XLA on TPU [5, 6]; its `PallasMosaicTpuFlashAttention` also raises `NotImplementedError` (falling back to quadratic XLA) when `local_window_size` is set for sliding-window attention [7].
   - Newly released architectures such as `google/gemma-4-E2B-it` are currently **unverified for TPU deployment** in official Ironwood and Trillium recipes [8, 9] and introduce unoptimized primitives (`Gemma4RMSNorm` with `with_scale=False` `v_norm`, Per-Layer Embeddings `per_layer_dim=256`, `final_logit_softcapping=30` on a `262,144` vocab, and double-wide `gelu_pytorch_tanh` GeGLU) [5, 6, 10].
   - Cloud TPU generations diverge sharply in on-chip memory and compute geometry: scoped VMEM **halves** from `131,072 KiB` (`v5e`) and `131,008 KiB` (`v6e`) down to `65,472 KiB` per chiplet on Ironwood (`tpu7x`), while MXU edge doubles (`128×128` on `v5e` → `256×256` on `v6e`/`tpu7x`) and HBM bandwidth climbs from `800 GiB/s` (`v5e`) → `1,638 GB/s` (`v6e`) → `7,380 GB/s` per dual-chiplet chip (`tpu7x`) [11, 12, 13, 14]. Static hand-tuned tiles cannot transfer across generations without OOMing VMEM or missing the roofline.

---

## 3. Formal Bi-Level Problem Formulation

Let a PyTorch model graph $\mathcal{G} = (V, E)$ execute on Cloud TPU device $H$ (characterized by scoped VMEM capacity $M_{\text{VMEM}}(H)$, MXU tile edge $D_{\text{MXU}}(H)$, and HBM bandwidth $B_{\text{HBM}}(H)$) under execution regime $r \in \{\text{prefill}, \text{decode}, \text{train\_fwd\_bwd}\}$ and compiler configuration $c$ (including `torch.compile(backend="tpu")` and `LIBTPU_INIT_ARGS` VMEM budget).

Let $\mathcal{S} = \{s_1, \dots, s_K\}$ be the set of candidate operator families or subgraph boundaries in $\mathcal{G}$ (e.g., scaled `RMSNorm`, unscaled `v_norm`, `Res+RMSNorm`, `PLE` gated injection, `GeGLU`/`SwiGLU` vs. fused `MatMul+GLU`, and softcapped `Linear+CE`).

We formulate **Epilogue-Aware Bi-Level Kernel Search** as:

$$\min_{\mathbf{z} \in \{0, 1\}^K,\; \boldsymbol{\theta} = (\theta_1, \dots, \theta_K)} \;\; \mathcal{L}_{\text{end-to-end}}\!\left(\mathcal{G}(\mathbf{z}, \boldsymbol{\theta});\; H, r, c\right)$$

subject to:
1. **Paired Autograd Correctness Constraint (Inference + Training):**
   $$\max \left| f_{\text{patched}}(x) - f_{\text{ref}}(x) \right| \le \epsilon_{\text{fwd}}, \quad \text{Top1Agree} \ge \tau, \quad \max \left| \nabla_{\theta} \mathcal{L}_{\text{patched}} - \nabla_{\theta} \mathcal{L}_{\text{ref}} \right| \le \epsilon_{\text{bwd}}$$
2. **Hardware VMEM & Layout Feasibility Constraint:**
   $$\text{VMEM}(\theta_k) \le M_{\text{VMEM}}(H), \quad \text{TileShape}(\theta_k) \equiv 0 \pmod{(8, 128)}$$
3. **Epilogue-Boundary Dominance Constraint (Outer Gate):**
   A candidate kernel $\theta_k^*$ at site $s_k$ is activated ($z_k = 1$) **iff** its net whole-graph delta under the active compiler $c$ clears noise threshold $\delta_{\min}$:
   $$\Delta T_{\text{graph}}(s_k) = T_{\text{e2e}}(\mathbf{z}_{-k}, z_k{=}0) - T_{\text{e2e}}(\mathbf{z}_{-k}, z_k{=}1) \ge \delta_{\min}$$
   accounting for (a) HLO fusion-boundary breakage (`kOutput` epilogue split), (b) introduced `%copy` layout shuffles, and (c) backward-pass VJP cost when $r = \text{train\_fwd\_bwd}$.

### Two-Level Search Architecture (`autokernel v0.3`)
- **Inner Loop (Kernel & VJP Synthesis / Hill-Climbing):** For each candidate site $s_k$, searches Pallas Mosaic TPU parameters $\theta_k$ (row/feature block sizes, VMEM pipelining depth, FP32 vs. BF16 VMEM staging, 8-row VPU decode padding, recomputation vs. activation saving in `register_autograd` VJP, and fused `MatMul+Act` vs. standalone `Act`). Candidate generation uses roofline/VMEM pruning before TPU execution.
- **Outer Loop (Compiler-Aware Graph Boundary Selector):** Replaces naive greedy micro-benchmark acceptance with HLO-feature-guided search:
  1. Extracts HLO fusion features before/after each candidate (`fusion_count_delta`, `copy_bytes_delta`, whether upstream op is an MXU `dot_general` `kOutput` fusion) [2, 3].
  2. Uses beam / contextual-bandit selection with paired warm-cache end-to-end timing under `torch.compile(backend="tpu")` to choose $\mathbf{z}^*$ without exhaustive $2^K$ search.

---

## 4. Falsifiable Hypotheses & Refutation Criteria

| ID | Hypothesis | Primary Metric | Falsification / Refutation Criterion |
| :--- | :--- | :--- | :--- |
| **H1 (Epilogue Awareness)** | Compiler-blind micro-benchmark hill-climbing systematically degrades or leaves end-to-end performance on the table relative to our epilogue-aware bi-level search on `torch.compile(backend="tpu")`, because opaque `tpu_custom_call` barriers split XLA `kOutput` MXU epilogues and trigger `%copy` relayouts. | End-to-end step latency (ms) & HLO fusion/copy count across prefill, decode, and training. | Refuted if compiler-blind search matches or beats epilogue-aware search within measurement IQR across $\ge 2$ of 3 model families after tuning `--xla_tpu_scoped_vmem_limit_kib`. |
| **H2 (Joint Fwd+Bwd Search)** | Optimizing paired Pallas forward+backward VJPs (`register_autograd`) jointly with chunked softcapped `Linear+CE` achieves both lower training step latency and substantially lower peak HBM than forward-only kernel search or stock `torch.compile`, with zero convergence degradation over 1,000 steps. | Fwd+Bwd step time (ms), peak HBM (GiB), 1,000-step loss curve & held-out perplexity delta. | Refuted if joint fwd+bwd search yields $< 1.05\times$ training speedup over stock `torch.compile` (with VMEM-tuned XLA) and $< 25\%$ HBM reduction, OR diverges in 1,000-step loss ($> 0.5\%$ relative PPL delta). |
| **H3 (Cross-Generation Transfer)** | Because scoped VMEM halves from `v6e`/`v5e` (`~128 MiB`) to `tpu7x` (`~64 MiB`) and MXU geometry shifts (`128×128` → `256×256`), running the same bi-level search untouched across two TPU generations discovers different optimal $(\mathbf{z}^*, \boldsymbol{\theta}^*)$ configurations that outperform transferring static tiles tuned on the other generation. | Cross-gen speedup ratio: $\text{Search}(H_B)$ vs. $\text{Transfer}(H_A \to H_B)$ and VMEM OOM rate. | Refuted if static configurations tuned on `tpu7x` achieve $\ge 98\%$ of native-searched performance on `v6e`/`v5e` (and vice versa) with zero VMEM OOMs. |

---

## 5. Experimental Matrix

### 5.1 Models (3 Architectural Regimes)
1. **`google/gemma-4-E2B-it`** *(Primary novel target — unverified on TPU)*: 35 layers, `hidden_size=1536`, `280+` `Gemma4RMSNorm` (scaled + `with_scale=False` `v_norm`), PLE (`per_layer_dim=256`), `gelu_pytorch_tanh` double-wide MLP, `4:1` sliding/global GQA, `262,144` tied vocab + `final_logit_softcapping=30`.
2. **`Qwen/Qwen2.5-0.5B-Instruct`** *(Verified anchor & dense small baseline)*: 24 layers, `hidden_size=896`, `49` `RMSNorm` + `24` `SwiGLU`, `151,936` vocab — links continuity with `autokernel v0.2` ablations.
3. **Mid-Scale Dense Control (`Qwen/Qwen3-4B` or `meta-llama/Llama-3.1-8B-Instruct` or `google/gemma-3-4b-it`)** *(Scale validity)*: Proves epilogue barriers, `RMSNorm` savings, and chunked `Linear+CE` memory cuts persist at realistic 4B–8B parameter scales and higher arithmetic intensity.

### 5.2 Baselines (5 Strict Controls — Eliminating Reviewer Objections)
1. **B0 — Stock `torch_tpu` (`DeferAndFuse`):** `TORCH_TPU_DEFER_AND_FUSE=1` (eager-dispatched baseline).
2. **B1 — Stock `torch.compile(backend="tpu")` (Default XLA):** Out-of-the-box XLA compiler baseline.
3. **B2 — VMEM-Tuned XLA (`torch.compile` + `LIBTPU_INIT_ARGS`):** Probes `--xla_tpu_scoped_vmem_limit_kib` (per TPU KB guidance [2]) so we never claim a Pallas win that a single XLA flag achieves.
4. **B3 — OpenXLA `Tokamax` on TPU:** Uses Tokamax Mosaic TPU kernels wherever available (`linear_softmax_cross_entropy_loss`, `splash_attention`) + XLA fallback elsewhere [5, 6, 7].
5. **B4 — Compiler-Blind Micro-Benchmark Hill-Climber:** Uses our exact same inner Pallas search space, but sets $z_k = 1$ whenever isolated op speedup $> 1.03\times$ (ignores HLO epilogue breakage).
6. **B5 — Forward-Only Hill-Climber:** Optimizes inference forward kernels only; relies on PyTorch/XLA default autograd for backward.

### 5.3 Workload Regimes & Shape Sweep
- **Prefill:** Batch $B \in \{1, 4, 8\}$, sequence length $S \in \{512, 2048, 4096\}$.
- **Decode:** Batch $B \in \{1, 8, 32, 64\}$, $S = 1$ (explicitly testing 8-row VPU padding & ragged shapes).
- **Training (Fwd+Bwd + Optimizer Step):** Full fine-tuning & LoRA ($r=16$), $B \in \{2, 4, 8\}$, $S \in \{512, 1024, 2048\}$, `bfloat16` weights/activations + FP32 master grads/reductions.
- **End-to-End Serving Verification:** Plug winning `autokernel` config into `sglang-torchtpu` / `vllm-torchtpu` and measure TTFT, ITL, and output tokens/s under shared-prefix burst traffic.

---

## 6. Statistical Rigor & Confounder Controls

Per `scientific-critical-thinking` standards, every experiment enforces:
- **Compilation Isolation:** Separate compilation time (`first_step_ms`, cold cache with fresh `JAX_COMPILATION_CACHE_DIR`) from steady-state execution (`warmup >= 5`, `measured_iters >= 30`). Never mix compile jitter into step latency.
- **Paired Interleaved Timing:** Run baseline and candidate in interleaved A/B/A/B blocks (`N = 5` independent trials per point) to control for host noise, cluster thermal variance, and background preemption.
- **Reporting Format:** Report **median**, **IQR (25th–75th percentile)**, **p95**, and paired **Wilcoxon signed-rank $p$-value** / bootstrap 95% CI on speedup ratios — never single-run means.
- **Pinned Software & Hardware Provenance:** Record exact `torch`, `torch_tpu`, `jax`, `jaxlib`, `libtpu`, `tokamax`, `transformers`, and `compute inspect` hardware topology JSON in every benchmark artifact.
- **Numerical & Training Integrity:** Verify `max_abs_diff`, `cos_sim`, `top1_agreement`, gradient-norm parity, and **1,000-step training loss + held-out perplexity** against stock `torch.compile`.
- **Threats to Validity (Explicitly Planned for Paper Section):** Single-chip vs. multi-chip collective overlap (`TP`/`FSDP` communication hiding), XProf LLO blind spot on `tpu_custom_call` (mitigated via HLO dump + paired wall-clock), and compiler version sensitivity across future `libtpu` releases.

---

## 7. Phase 2 Execution Plan (Immediate Next Step)

Once TPU compute credentials are refreshed (`gcloud auth login` + `compute inspect --json` returning active `accelerator_type`):

1. **Step 2.1 — Environment & Version Snapshot:** Run `compute inspect --json` and `compute versions --json` to pin exact `accelerator_type` and installed `torch_tpu` / `libtpu` / `tokamax` / `transformers` releases.
2. **Step 2.2 — `google/gemma-4-E2B-it` Onboarding & Compatibility Check:** Confirm `transformers` loads `google/gemma-4-E2B-it` cleanly on `torch.device("tpu")` (checking HF gated access if required, `Gemma4RMSNorm`, PLE, `4:1` sliding/global GQA, and `final_logit_softcapping=30` lowering under Eager, `DeferAndFuse`, and `torch.compile`).
3. **Step 2.3 — Ground-Truth XProf + HLO Baseline Capture:** Delegate profiling to `tpu-diagnostics` across **prefill (`B=4, S=1024`)**, **decode (`B=8, S=1`)**, and **fwd+bwd training (`B=4, S=512`)** for B0 (`Defer`), B1 (`torch.compile`), B2 (`--xla_tpu_scoped_vmem_limit_kib` sweep), and B3 (`Tokamax`).
4. **Step 2.4 — Bottleneck Attribution Table:** Produce verified per-op wall-time shares (`% step time`), HLO fusion counts, `%copy` relayout bytes, and peak HBM for `Gemma4RMSNorm` (`v_norm`), PLE, `GeGLU`, attention, and `262k` softcapped Linear+CE. **Gate:** Only ops empirically confirmed as top-5 latency or HBM bottlenecks advance into the Phase 3 hill-climber search space.

---

## References (KB Provenance)

1. `torch_tpu` Custom Pallas Kernel Guide: https://github.com/google-pytorch/torch_tpu/blob/main/docs/custom_kernels.md
2. TPU Kernel Optimization & Epilogue Fusion Playbook (`kernel-gemm-conv-epilogue.md`, `xla_lowering_and_flags.md`): installed TPU KB pages (`tpu-agent-suite@0.7.0`)
3. OpenXLA Tiled Layout Documentation: https://github.com/openxla/xla/blob/main/docs/tiled_layout.md
4. OpenXLA XProf Custom Call Profiling: https://github.com/openxla/xprof/blob/master/docs/custom_call_profiling.md
5. OpenXLA Tokamax Normalization API: https://raw.githubusercontent.com/openxla/tokamax/main/tokamax/_src/ops/normalization/api.py
6. OpenXLA Tokamax Gated Linear Unit API: https://raw.githubusercontent.com/openxla/tokamax/main/tokamax/_src/ops/gated_linear_unit/api.py
7. OpenXLA Tokamax Dot-Product Attention (`PallasMosaicTpuFlashAttention`): https://github.com/google-pytorch/tpu-agent-suite/blob/main/package/data/knowledgebase/wiki/codebases/tokamax/concepts/dot-product-attention.md
8. AI-Hypercomputer Ironwood Gemma 4 TPU Recipe: https://github.com/AI-Hypercomputer/tpu-recipes/blob/main/inference/ironwood/vLLM/Gemma4/README.md
9. AI-Hypercomputer Trillium Gemma 4 TPU Recipe: https://github.com/AI-Hypercomputer/tpu-recipes/blob/main/inference/trillium/vLLM/Gemma4/README.md
10. `torch_tpu` Internal Ops Catalog: https://github.com/google-pytorch/torch_tpu/tree/main/src/torch_tpu/_internal/ops
11. Cloud TPU v5e Architecture Docs: https://docs.cloud.google.com/tpu/docs/v5e
12. Cloud TPU v6e (Trillium) Architecture Docs: https://docs.cloud.google.com/tpu/docs/v6e
13. Cloud TPU tpu7x (Ironwood) Architecture Docs: https://docs.cloud.google.com/tpu/docs/tpu7x
14. OpenXLA SparseCore & System Architecture: https://docs.cloud.google.com/tpu/docs/system-architecture-tpu-vm
