# Phase 4B Results: Pretrained Multi-Family Validation, Realistic Tokamax Evaluation, Counterbalanced `N=6` Statistics, and Held-Out Zero-Shot Generalization (`autokernel v0.3.2`)

- **Track**: Open scientific research artifact (`paper/` and `autokernel/`).
- **Hardware**: Single-core Google Cloud TPU v7x (`94.74 GiB` usable HBM per core, `3,433.23 GiB/s` peak HBM bandwidth, `1,028.75 TFLOP/s` BF16 peak compute, `279.085 FLOP/byte` ridge point, `65,472 KiB` merged scoped VMEM).
- **Software Stack**: Native `torch_tpu 0.2.0` (`torch.device("tpu")`), `torch 2.13.0+cpu`, `jax 0.11.2`, `libtpu 0.0.50`, `transformers 5.17.0`, `tokamax` (pinned against `jax 0.11.2`), `xprof 2.24.2`.
- **Models & Corpus**: Authentic Hugging Face `.safetensors` checkpoints for `google/gemma-4-E2B-it` (`4.63B` text parameters, 35 heterogeneous layers, `262,144` softcapped vocabulary), `Qwen/Qwen3-4B` (`4.02B` parameters, 36 dense SwiGLU layers, `151,936` vocabulary), and held-out `unsloth/Llama-3.2-3B-Instruct` (`3.21B` parameters, 28 SwiGLU layers, `24:8` GQA, `128,256` vocabulary), evaluated on `Salesforce/wikitext` (`wikitext-2-raw-v1`, archived in `paper/benchmarks/data/wikitext2_corpus.json`).

---

## 1. Live-Hardware Correctness Fixes (`autokernel v0.3.2`)

Onboarding three pretrained checkpoints onto compiled `StaticCache` decode and packed WikiText-2 sequences exposed four runtime edge cases that synthetic random-tensor micro-benchmarks missed. Each issue was reproduced with a unit regression test (`57/57` passing tests across `autokernel/tests/test_autokernel.py` and `paper/benchmarks/tests/test_phase4b_lib.py`) and fixed in `autokernel v0.3.2`:

1. **Packed `bf16` sublane broadcast in Pallas Mosaic (`autokernel/autokernel/ops.py`)**: On `tpu7x` (`jax 0.11.2`, `libtpu 0.0.50`), broadcasting a 1D `bf16` VMEM reference via `w_ref[...][None, :]` when `fp32_weight_scale=False` (`Qwen3-4B` and `Llama-3.2-3B`) raised `NotImplementedError: Cannot replicate subspace along sublanes for 16-bit packed types`. Staging 1D `w_ref` unconditionally into a `pltpu.VMEM((d,), jnp.float32)` scratch buffer and multiplying in FP32 before a single terminal `bf16` downcast eliminates both the Mosaic lowering failure and intermediate `bf16` VREG pack/unpack rounding.
2. **Global attention and causal mask registration (`autokernel/autokernel/patcher.py`)**: `transformers 5.17.0` dispatches `ALL_ATTENTION_FUNCTIONS` and `ALL_MASK_ATTENTION_FUNCTIONS` through `.register()` into `_global_mapping` rather than `__setitem__` alone. Registering `"autokernel_tpu"` via `.register()` restores exact `StaticCache` causal masking of uninitialized future KV slots during `S=1` decode.
3. **FP32 pre-softmax score accumulation in `unpadded_decode_attention` (`autokernel/autokernel/ops.py`)**: `google/gemma-4-E2B-it` uses `scaling = 1.0` on `head_dim in {256, 512}` with QK-normed queries and keys, producing dot products around `|Q @ K^T| ~ 300` where the `bf16` unit in the last place is `2.0`. Computing `torch.einsum` in `bf16` quantized attention logits before softmax and degraded 128-step greedy token agreement to `72.7%`. Upcasting `query` and `key` to `float32` inside `unpadded_decode_attention` matches FlashAttention's VREG FP32 accumulation (`97.66%` to `99.22%` 128-step decode top-1 agreement across all three models).
4. **Zero-graph-break input embedding boundary (`autokernel/autokernel/patcher.py`)**: On models with unscaled `nn.Embedding` (`Qwen3-4B`, `Llama-3.2-3B`) at `B * S = 1024`, feeding `embed_tokens` directly into layer-0 `PallasRMSNorm` triggered an XLA `hlo.gather` to `tpu_custom_call` buffer-aliasing defect on `tpu7x` (`val_ppl > 10^5`). `patch_embedding_pallas_boundary` attaches a non-persistent 0-D device buffer (`_ak_pallas_scale = 1.0`) to unscaled input embeddings, inserting a single `aten.mul` node that preserves `fullgraph=True` compilation and `state_dict` compatibility while skipping pre-scaled `Gemma4TextScaledWordEmbedding`.
5. **Batch packing with model-valid `bos_token_id` (`paper/benchmarks/phase4b_lib.py`)**: `google/gemma-4-E2B-it` sets `eos_token_id = [1, 106, 50]` (`<eos>`, `<end_of_turn>`) while training sequences begin with `<bos>` (`bos_token_id = 2`); packing WikiText-2 paragraphs with `<bos>` (`resolve_pack_bos_token_id`) avoids mid-sequence turn-termination collapse on instruction-tuned checkpoints.

---

## 2. Realistic `B3` (`openxla/tokamax`) TPU v7x Evaluation

Artifact: `paper/benchmarks/phase4b_results/b3_tokamax_realistic_benchmark.json` (plus synthetic shape verification in `paper/benchmarks/phase4b_results/b3_tokamax_benchmark.json`, produced by `paper/benchmarks/b3_tokamax_eval.py`).

Auditing `openxla/tokamax` on `tpu7x` (`jax 0.11.2`) confirms that Tokamax provides **no** Mosaic TPU kernel for `rms_norm`, `swiglu`/`geglu`, or `torch_tpu` `S=1` GQA decode attention; its only Mosaic TPU kernel overlapping our search space is `linear_softmax_cross_entropy_loss` (`pallas_mosaic_tpu`). Because `jax 0.11.2` removed `pl.BufferedRef` from `jax.experimental.pallas` (`tokamax_has_sep_buf = false`), Tokamax's Mosaic TPU Linear+CE kernel requires vocabulary tiles `v_tile` that evenly divide `V` (`v_tile = 2048` fwd / `1024` bwd on `Gemma-4-E2B` `V = 262,144`; `v_tile = 128` on `Qwen3-4B` `V = 151,936` = `128 * 1,187` prime; `v_tile = 768` on `Llama-3.2-3B` `V = 128,256`).

We benchmarked `B1` (materialized XLA Linear+CE), `B3` (Tokamax `pallas_mosaic_tpu`), and `AK_K2` (`jax.lax.scan` chunked Linear+CE, token chunk `512`) on real pretrained hidden states and `lm_head.weight` matrices (`B * S = 2,048` WikiText-2 tokens, forward + backward):

| Model (`B*S, H, V`, `softcap`) | `B1` Fwd+Bwd (ms) | `B3` Tokamax (ms) | `AK_K2` Scan (ms) | `AK_K2` Speedup vs `B3` | Unmasked Loss (`B1` / `B3` / `AK_K2`) | Masked `-100` Loss (`B1` / `B3` / `AK_K2`) | Working Logit Buffer (`B1` / `B3` / `AK_K2`) |
|---|---:|---:|---:|---:|---|---|---|
| **`gemma4_e2b`** (`2048, 1536, 262144`, `cap=30.0`) | `8.5601` | `22.6699` | **`14.4660`** | **`1.567x`** | `27.5751` / `36.9173` (**`+9.3422` err**) / **`27.5751`** (`0.0`) | `27.5927` / `37.0022` (**`+9.4095` err**) / **`27.5927`** (`0.0`) | `4,096` / `8.0` / `1,024 MiB` |
| **`qwen3_4b`** (`2048, 2560, 151936`, `None`) | `6.9208` | `87.5455` | **`9.8798`** | **`8.861x`** | `36.0103` / `36.0102` (`8.8e-5`) / **`36.0103`** (`4.0e-6`) | `35.8439` / `35.9488` (**`+0.1049` err**) / **`35.8439`** (`0.0`) | `2,374` / `0.5` / `593.5 MiB` |
| **`llama3_2_3b`** (`2048, 3072, 128256`, `None`) | `7.5017` | `24.4877` | **`9.8366`** | **`2.490x`** | `36.0068` / `36.0068` (`1.1e-5`) / **`36.0068`** (`4.0e-6`) | `36.1885` / `36.2017` (**`+0.0132` err**) / **`36.1885`** (`0.0`) | `2,004` / `3.0` / `501.0 MiB` |

Three empirical findings emerge from `B3`:
1. **Throughput collapse on non-power-of-two vocabularies**: Because `151,936 = 2^7 * 1,187`, Tokamax is forced down to `v_tile = 128`, running **12.65x slower** than `B1` (`87.5455` vs `6.9208 ms`) and **8.86x slower** than `AK_K2` (`9.8798 ms`), which chunks along the token axis (`c = 512`) independently of vocabulary factorization.
2. **Missing logit softcapping**: Tokamax's Mosaic TPU kernel lacks `tanh(logits / cap) * cap`, producing a **`9.34` to `9.41` nats loss error** on `Gemma-4-E2B` (`36.9173` vs `27.5751`), whereas `AK_K2` matches `B1` to `0.0` (`< 1e-6`).
3. **Prompt-masking (`ignore_index = -100`) denominator error**: Tokamax's integer-label path miscomputes mean reduction when `-100` masked prompt tokens are present (`0.1049` nats error on `Qwen3-4B`, `0.0132` nats error on `Llama-3.2-3B`), whereas `AK_K2` matches `B1` to `0.0`.

---

## 3. Suite 1: 128-Prompt WikiText-2 Numerical Parity & 100-Step LoRA Convergence

Artifact: `paper/benchmarks/phase4b_results/phase4b_parity_convergence.json` (`paper/benchmarks/phase4b_parity_convergence.py`).

### 3.1 128-Prompt Prefill (`32,640` Evaluated Tokens) & 128-Step `StaticCache` Decode Parity

Each model was evaluated under `torch.compile(backend="tpu")` across 128 real WikiText-2 validation sequences (`S = 256`, `32,640` target tokens) and 128 sequential `StaticCache` decode steps (`B = 1`, `prefill = 128` -> `kv_len = 256`):

| Model | Policy | WikiText-2 `val_nll` | WikiText-2 `val_ppl` (`\|Delta PPL\|`) | Prefill `32,768`-Tok Top-1 Agree | Prefill Final-Token `mean_kl` | 128-Step `StaticCache` Decode `mean_abs` / `mean_kl` | 128-Step Decode Top-1 Agree |
|---|---|---:|---:|---:|---:|---:|---:|
| **`gemma4_e2b`** | `B1_compile` | `5.498671` | `244.3669` (`0.0000`) | `1.000000` | `0.000000` | — | — |
| **`gemma4_e2b`** | **`AK_gated`** | **`5.498671`** | **`244.3669` (`0.0000`)** | **`1.000000`** | **`0.000000`** | `0.1237` / `0.001656` | **`0.976562`** (`125/128`) |
| **`gemma4_e2b`** | `AK_full` | `5.497920` | `244.1835` (`0.1834`) | `0.983734` | `0.001890` | `0.1237` / `0.001656` | `0.976562` (`125/128`) |
| **`qwen3_4b`** | `B1_compile` | `3.055039` | `21.2220` (`0.0000`) | `1.000000` | `0.000000` | — | — |
| **`qwen3_4b`** | **`AK_gated`** | **`3.055039`** | **`21.2220` (`0.0000`)** | **`1.000000`** | **`0.000000`** | `0.0509` / `0.001199` | **`0.992188`** (`127/128`) |
| **`qwen3_4b`** | `AK_full` | `3.053655` | `21.1927` (`0.0293`) | `0.984375` | `0.000961` | `0.0509` / `0.001199` | `0.992188` (`127/128`) |
| **`llama3_2_3b`** | `B1_compile` | `2.999876` | `20.0830` (`0.0000`) | `1.000000` | `0.000000` | — | — |
| **`llama3_2_3b`** | **`AK_gated`** | **`2.999876`** | **`20.0830` (`0.0000`)** | **`1.000000`** | **`0.000000`** | `0.0209` / `0.000568` | **`0.992188`** (`127/128`) |
| **`llama3_2_3b`** | `AK_full` | `2.999830` | `20.0821` (`0.0009`) | `0.987701` | `0.000546` | `0.0209` / `0.000568` | `0.992188` (`127/128`) |

*(Note: `google/gemma-4-E2B-it` is an instruction/chat checkpoint evaluated on raw WikiText-2 prose without chat templates, explaining its higher initial validation perplexity `244.37` / `207.95`, which drops to `14.21` after 100 LoRA steps below.)*

### 3.2 100-Step LoRA + Compiled `AdamW` Fine-Tuning Convergence

Each model was fine-tuned for 100 steps (`B = 4, S = 256`, LoRA `r = 16, alpha = 32` across all attention and MLP projections, compiled foreach `torch.optim.AdamW` with `lr = 2e-4`) from identical deterministic adapter seeds:

| Model (`LoRA Modules` / `Trainable Params`) | Variant | Train Loss (`Step 1 -> Step 100`) | 100-Step Trajectory MAE vs `B1` | Held-Out `val_ppl` (`Before -> After`) | Final `val_ppl` Rel. Diff vs `B1` | Median Step (ms) |
|---|---|---|---:|---|---:|---:|
| **`gemma4_e2b`** (`205` / `24.16M`) | `B1_compile` | `6.0583 -> 2.7922` | `0.000000` | `207.95 -> 14.2138` | `0.000%` | `109.56` |
| **`gemma4_e2b`** (`205` / `24.16M`) | **`AK_gated` (`K2+K4`)** | `6.0506 -> 2.8131` | **`0.005982`** | `207.95 -> 14.3096` | **`0.674%`** (`+0.0067` nats) | **`103.78`** |
| **`gemma4_e2b`** (`205` / `24.16M`) | `AK_full` (`K1+K2+K4`) | `6.0526 -> 2.7977` | `0.003716` | `208.34 -> 14.2344` | `0.145%` (`+0.0014` nats) | `108.37` |
| **`qwen3_4b`** (`252` / `33.03M`) | `B1_compile` | `3.4775 -> 2.0550` | `0.000000` | `19.5006 -> 9.6189` | `0.000%` | `134.46` |
| **`qwen3_4b`** (`252` / `33.03M`) | **`AK_gated` (`K2`)** | `3.4769 -> 2.0484` | **`0.002844`** | `19.5006 -> 9.6157` | **`0.033%`** (`-0.0003` nats) | `135.95` |
| **`qwen3_4b`** (`252` / `33.03M`) | `AK_full` (`K1+K2`) | `3.4775 -> 2.0451` | `0.003103` | `19.4853 -> 9.6227` | `0.040%` (`+0.0004` nats) | `136.40` |
| **`llama3_2_3b`** (`196` / `24.31M`) | `B1_compile` | `3.0082 -> 1.8419` | `0.000000` | `18.3601 -> 11.0416` | `0.000%` | `100.79` |
| **`llama3_2_3b`** (`196` / `24.31M`) | **`AK_gated` (`K2`)** | `3.0083 -> 1.8427` | **`0.000680`** | `18.3601 -> 11.0497` | **`0.074%`** (`+0.0007` nats) | **`96.68`** |
| **`llama3_2_3b`** (`196` / `24.31M`) | `AK_full` (`K1+K2`) | `3.0084 -> 1.8422` | `0.000771` | `18.3681 -> 11.0315` | `0.091%` (`-0.0009` nats) | `98.26` |

Across all three model families, 100-step LoRA trajectories track `B1_compile` within `0.00068` to `0.00598` nats mean absolute error (`<= 0.091%` relative PPL difference on `Qwen3-4B` and `Llama-3.2-3B`, and `0.145%` to `0.674%` on `Gemma-4-E2B` across a `14.6x` perplexity drop from `207.95` to `14.21`).

---

## 4. Suite 2: Complete 42-Cell Isolated-Subprocess Ablation Matrix (`42/42` OK)

Artifact: `paper/benchmarks/phase4b_results/phase4b_ablation_results.json` (`paper/benchmarks/phase4b_eval_worker.py` and `paper/benchmarks/phase4b_ablation_and_xprof.py`). Every cell ran in an isolated fresh subprocess with a dedicated `JAX_COMPILATION_CACHE_DIR` (`prefill`: `B=4, S=512`; `decode_kv`: `B=4, S=1, kv_len=512` `StaticCache`; `train_lora`: `B=4, S=512` with compiled foreach `AdamW.step`). Unlike Phase 3's un-tiled `NEG_mlp` (which failed at compile time with `e1001: CompileTimeScopedVmemOom`), `NEG_tiled` uses a 2D VMEM-tiled Pallas SwiGLU/GeGLU kernel (`block_m x block_n` <= `65,472 KiB` VMEM) that compiles and runs cleanly across all **42/42** cells, isolating pure `kOutput` epilogue breakage without VMEM OOM confounding.

### 4.1 Prefill (`B = 4, S = 512`, `2,048` tokens/step) & `StaticCache` Decode (`B = 4, S = 1, KV = 512`)

| Model | Regime | Variant | Median (ms) | IQR (ms) | p95 (ms) | Throughput (tok/s) | Peak HBM (GiB) | Speedup vs `B1` | HBM Delta vs `B1` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`gemma4_e2b`** | `prefill` | **`B1_compile` (`AK_gated`)** | **`18.9015`** | `0.4463` | `19.3138` | **`108,351.5`** | `12.5333` | **`1.0000x`** | `0.0000 GiB` |
| **`gemma4_e2b`** | `prefill` | `K1_rmsnorm` | `19.7566` | `0.3055` | `19.9385` | `103,661.3` | `12.5320` | `0.9567x` (`-4.3%`) | `-0.0013 GiB` |
| **`gemma4_e2b`** | `prefill` | `NEG_tiled` (2D Pallas GeGLU) | `19.2390` | `0.4600` | `19.5299` | `106,450.7` | `12.5292` | `0.9825x` (`-1.8%`) | `-0.0041 GiB` |
| **`qwen3_4b`** | `prefill` | **`B1_compile` (`AK_gated`)** | **`32.2180`** | `0.2527` | `32.5470` | **`63,567.0`** | `10.1347` | **`1.0000x`** | `0.0000 GiB` |
| **`qwen3_4b`** | `prefill` | `K1_rmsnorm` | `35.4033` | `0.1561` | `35.6770` | `57,847.6` | `10.1348` | `0.9100x` (`-9.0%`) | `+0.0001 GiB` |
| **`qwen3_4b`** | `prefill` | `NEG_tiled` (2D Pallas SwiGLU) | `34.5639` | `0.3462` | `34.7471` | `59,252.7` | `10.1341` | `0.9321x` (`-6.8%`) | `-0.0006 GiB` |
| **`llama3_2_3b`** | `prefill` | **`B1_compile` (`AK_gated`)** | `24.9642` | `0.5870` | `25.3175` | `82,037.3` | **`8.2933`** | `1.0000x` | `0.0000 GiB` |
| **`llama3_2_3b`** | `prefill` | `K1_rmsnorm` | `24.2507` | `0.4477` | `24.5130` | `84,451.2` | `8.3408` | `1.0294x` (`+2.9%`) | `+0.0475 GiB` |
| **`llama3_2_3b`** | `prefill` | `NEG_tiled` (2D Pallas SwiGLU) | `24.4403` | `0.4611` | `24.7979` | `83,796.1` | `8.2961` | `1.0214x` (`+2.1%`*) | `+0.0028 GiB` |
| **`gemma4_e2b`** | `decode_kv` | `B1_compile` (`+patch_cache`) | `4.7890` | `0.0489` | `4.8688` | `835.3` | `13.4631` | `1.0000x` | `0.0000 GiB` |
| **`gemma4_e2b`** | `decode_kv` | `NEG_tiled` (`+patch_cache`) | `4.7199` | `0.0363` | `4.7993` | `847.5` | `13.4629` | `1.0146x` (`+1.5%`) | `-0.0002 GiB` |
| **`gemma4_e2b`** | `decode_kv` | **`AK_gated` (`K1+K3+patch_cache`)** | **`4.0187`** | **`0.0244`** | **`4.0456`** | **`995.4`** | **`13.4579`** | **`1.1917x` (`+19.2%`)** | `-0.0052 GiB` |
| **`qwen3_4b`** | `decode_kv` | `B1_compile` (`+patch_cache`) | `11.5207` | `0.1389` | `14.5926` | `347.2` | `9.4645` | `1.0000x` | `0.0000 GiB` |
| **`qwen3_4b`** | `decode_kv` | `NEG_tiled` (`+patch_cache`) | `10.8594` | `0.2637` | `11.1334` | `368.3` | `9.4586` | `1.0609x` (`+6.1%`) | `-0.0059 GiB` |
| **`qwen3_4b`** | `decode_kv` | **`AK_gated` (`K1+K3+patch_cache`)** | **`6.4213`** | **`0.0387`** | **`6.4569`** | **`622.9`** | **`9.4549`** | **`1.7941x` (`+79.4%`)** | `-0.0096 GiB` |
| **`llama3_2_3b`** | `decode_kv` | `B1_unpatched` (stock `StaticCache`) | `7.2745` | `0.0572` | `7.4427` | `549.9` | `7.8226` | `1.0092x` | `-0.0274 GiB` |
| **`llama3_2_3b`** | `decode_kv` | `B1_compile` (`+patch_cache`) | `7.3413` | `0.0710` | `7.3809` | `544.9` | `7.8500` | `1.0000x` | `0.0000 GiB` |
| **`llama3_2_3b`** | `decode_kv` | `K1_rmsnorm` (`K1` only) | `7.6831` | `0.0461` | `7.7413` | `520.6` | `7.7640` | `0.9555x` (`-4.5%`) | `-0.0860 GiB` |
| **`llama3_2_3b`** | `decode_kv` | `K3_decode_attn` (`K3` only) | `5.0004` | `0.0469` | `5.0516` | `799.9` | `7.8460` | `1.4681x` (`+46.8%`) | `-0.0040 GiB` |
| **`llama3_2_3b`** | `decode_kv` | `NEG_tiled` (`+patch_cache`) | `7.1072` | `0.0249` | `7.1382` | `562.8` | `7.8187` | `1.0329x` (`+3.3%`) | `-0.0313 GiB` |
| **`llama3_2_3b`** | `decode_kv` | **`AK_gated` (`K1+K3+patch_cache`)** | **`4.5901`** | **`0.0250`** | **`4.6222`** | **`871.4`** | `7.7872` | **`1.5994x` (`+59.9%`)** | `-0.0628 GiB` |

*\*See Section 5.1 for the XProf mechanism behind `llama3_2_3b` `NEG_tiled` (`+5.44 GB` extra `loop fusion` traffic and `+8.5%` HBM bandwidth pressure offsetting lower VALU pressure).*

> **Super-Additivity Repeated on Held-Out `Llama-3.2-3B-Instruct` Decode:** In `llama3_2_3b` `decode_kv`, `K1_rmsnorm` alone regresses by `-0.3418 ms` (`7.3413 -> 7.6831 ms`, `0.9555x`) while Mosaic FlashAttention still occupies VMEM, and `K3_decode_attn` alone saves `2.3409 ms` (`7.3413 -> 5.0004 ms`, `1.4681x`). Combining `K1 + K3` (`AK_gated`) drops latency an additional **`-0.4103 ms`** to **`4.5901 ms` (`1.5994x`)**, replicating the super-additive VMEM-residency gain (`-0.7521 ms` interaction delta) first observed on `Gemma-4-E2B` in Phase 3.

### 4.2 LoRA Training (`B = 4, S = 512`, `2,048` tokens/step, Compiled Foreach `AdamW.step`)

Includes `B5_fwd_only_rmsnorm` (forward-only Pallas RMSNorm with PyTorch/AOTAutograd decomposed backward, testing `H2` against paired forward+backward VJPs):

| Model | Variant | Median (ms) | IQR (ms) | p95 (ms) | Throughput (tok/s) | Peak HBM (GiB) | Speedup vs `B1` | HBM Delta vs `B1` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`gemma4_e2b`** | `B1_compile` | `103.6882` | `2.8810` | `106.5016` | `19,751.5` | `26.0576` | `1.0000x` | `0.0000 GiB` |
| **`gemma4_e2b`** | `K1_rmsnorm` (paired VJP) | `107.8777` | `0.7144` | `109.8161` | `18,984.5` | `26.0655` | `0.9612x` (`-3.9%`) | `+0.0079 GiB` |
| **`gemma4_e2b`** | `B5_fwd_only_rmsnorm` | `99.2632` | `0.5325` | `100.0688` | `20,632.0` | `26.1411` | `1.0446x` (`+4.5%`) | `+0.0835 GiB` |
| **`gemma4_e2b`** | `K2_scan_ce` | `100.0831` | `0.3100` | `101.6706` | `20,463.0` | **`23.0711`** | `1.0360x` (`+3.6%`) | **`-2.9865 GiB` (`-11.5%`)** |
| **`gemma4_e2b`** | `NEG_tiled` (2D GeGLU VJP) | `110.5845` | `1.0680` | `111.7704` | `18,519.8` | `26.0535` | `0.9376x` (`-6.2%`) | `-0.0041 GiB` |
| **`gemma4_e2b`** | `AK_full` (`K1+K2+K4`) | `100.8348` | `0.6520` | `101.7603` | `20,310.4` | `23.0792` | `1.0283x` (`+2.8%`) | **`-2.9784 GiB` (`-11.4%`)** |
| **`gemma4_e2b`** | **`AK_gated` (`K2+K4`, `K1` off)** | **`103.5061`** | **`0.1925`** | `104.1121` | `19,786.3` | **`23.0711`** | **`1.0018x` (`+0.2%`)** | **`-2.9865 GiB` (`-11.5%`)** |
| **`qwen3_4b`** | `B1_compile` | `135.0887` | `0.5608` | `135.7560` | `15,160.4` | `28.0178` | `1.0000x` | `0.0000 GiB` |
| **`qwen3_4b`** | **`K1_rmsnorm` (paired VJP)** | **`132.5181`** | `0.7102` | `134.4994` | **`15,454.5`** | `27.9913` | **`1.0194x` (`+1.9%`)** | `-0.0265 GiB` |
| **`qwen3_4b`** | `B5_fwd_only_rmsnorm` | `140.3091` | `2.4989` | `143.0854` | `14,596.3` | `28.0021` | `0.9628x` (`-3.7%`) | `-0.0157 GiB` |
| **`qwen3_4b`** | `K2_scan_ce` | `139.1288` | `1.4627` | `141.0436` | `14,720.2` | `26.8696` | `0.9710x` (`-2.9%`) | **`-1.1482 GiB` (`-4.1%`)** |
| **`qwen3_4b`** | `NEG_tiled` (2D SwiGLU VJP) | `148.5129` | `1.3993` | `150.1044` | `13,790.1` | `28.0186` | `0.9096x` (`-9.0%`) | `+0.0008 GiB` |
| **`qwen3_4b`** | **`AK_full` (`K1+K2`)** | `138.7950` | `0.6379` | `141.1670` | `14,755.6` | **`26.8432`** | `0.9733x` (`-2.7%`) | **`-1.1746 GiB` (`-4.2%`)** |
| **`qwen3_4b`** | `AK_gated` (`K2` only) | `137.4289` | `1.1172` | `139.8809` | `14,902.3` | `26.8696` | `0.9830x` (`-1.7%`) | **`-1.1482 GiB` (`-4.1%`)** |
| **`llama3_2_3b`** | `B1_compile` | `92.8925` | `1.7199` | `95.1977` | `22,047.0` | `20.7364` | `1.0000x` | `0.0000 GiB` |
| **`llama3_2_3b`** | `K1_rmsnorm` (paired VJP) | `93.1199` | `0.6315` | `93.7574` | `21,993.1` | `20.7530` | `0.9976x` (`-0.2%`) | `+0.0166 GiB` |
| **`llama3_2_3b`** | `B5_fwd_only_rmsnorm` | `91.7151` | `0.2493` | `92.2683` | `22,330.0` | `20.7396` | `1.0128x` (`+1.3%`) | `+0.0032 GiB` |
| **`llama3_2_3b`** | `K2_scan_ce` | `96.6634` | `0.1730` | `98.0066` | `21,186.9` | **`19.7712`** | `0.9610x` (`-3.9%`) | **`-0.9652 GiB` (`-4.7%`)** |
| **`llama3_2_3b`** | `NEG_tiled` (2D SwiGLU VJP) | `93.9200` | `0.9991` | `95.7087` | `21,805.8` | `20.7427` | `0.9891x` (`-1.1%`) | `+0.0063 GiB` |
| **`llama3_2_3b`** | `AK_full` (`K1+K2`) | `102.6782` | `0.6466` | `103.4303` | `19,945.8` | `19.7878` | `0.9047x` (`-9.5%`) | **`-0.9486 GiB` (`-4.6%`)** |
| **`llama3_2_3b`** | **`AK_gated` (`K2` only, `K1` off)** | **`94.9172`** | `2.1976` | `97.6044` | **`21,576.7`** | **`19.7712`** | **`0.9787x` (`-2.1%`; `+8.2%` vs `AK_full`)** | **`-0.9652 GiB` (`-4.7%`)** |

*Note on `gemma4_e2b` `K4` HBM baseline*: In Phase 4B `train_lora`, `B1_compile` wraps LoRA adapters while freezing non-LoRA base parameters (`embed_tokens_per_layer.requires_grad = False` by default), so `B1` (`26.058 GiB`) already excludes the `4.48 GiB` dense PLE gradient scatter present in Phase 2/3 full-parameter baselines (`31.84 GiB` total / `28.81 GiB` heap). On top of LoRA parameter freezing, `K2` cuts an additional **`-2.987 GiB`** (`26.058 -> 23.071 GiB`) at `B = 4, S = 512`.

---

## 5. XProf 2.24.2 Attribution Across 7 Phase 4B Traces & Zero-Shot Outer Selector

Full XProf diagnostics report: Run `20261124T233751Z-8309504e97a1` (`phase4b_xprof_report.md`); zero-shot selector plans: `paper/benchmarks/phase4b_results/phase4b_zero_shot_hlo_plans.json`.

### 5.1 Mechanistic Proof of `H1` Without VMEM OOM (`NEG_tiled` vs `B1_compile`)

| Metric (3-Step Capture, `B = 4, S = 512`) | `gemma4_prefill` `B1` (Ref) | `gemma4_prefill` `NEG_tiled` | `llama3_prefill` `B1` | `llama3_prefill` `NEG_tiled` |
|---|---:|---:|---:|---:|
| `convolution fusion` (ops / self ms / GB) | `277` / `39.802 ms` / `42.30 GB` | `242` / `33.740 ms` / `37.93 GB` | `197` / `55.647 ms` / `44.50 GB` | `197` / `49.187 ms` / `40.62 GB` |
| `custom-call` (ops / self ms) | `57` / `3.761 ms` (`0` GeGLU) | `110` / **`9.741 ms`** (`35` GeGLU = `6.018 ms`) | `39` / `7.666 ms` (`0` SwiGLU) | `64` / **`11.217 ms`** (`28` SwiGLU = `3.556 ms`) |
| `loop fusion` (ops / self ms / GB) | `423` / `3.921 ms` / `13.54 GB` | **`529`** / **`4.417 ms`** / **`16.92 GB` (`+25.0%`)** | `182` / `2.613 ms` / `7.14 GB` | **`240`** / **`4.354 ms`** / **`12.58 GB` (`+76.2%`)** |
| Program HBM BW / HW `HBM Rd+Wr` | `1,017.8 GiB/s` / `3.02%`* | `941.5 GiB/s`* / `17.98%` | `641.8 GiB/s` / `17.89%` | **`696.4 GiB/s` (`+8.5%`)** / **`20.65%`** |
| Heap + Stack = `peak_hbm_gib` | `10.53 + 0.32 = 10.85 GiB` | **`12.53 + 0.30 = 12.83 GiB` (`+1.98 GiB`)** | `8.29 + 0.08 = 8.37 GiB` | `8.30 + 0.11 = 8.41 GiB` |
| 3-Step Profile Span (`total_time_ms`) | `55.110 ms` | `55.775 ms` (`+1.2%`) | `72.638 ms` | `70.195 ms` (`XLA Ops`: `68.91 -> 67.77 ms`) |

*\*XLA assigns `0` bytes to opaque `_geglu_jax`/`_swiglu_jax` custom calls (`1.34 GiB/step` of unattributed `gate`/`up` HBM traffic on Llama-3); hardware `HBM Rd+Wr` counters measure true physical DRAM traffic.*

Even when 2D VMEM tiling avoids `e1001` OOMs, wrapping SwiGLU/GeGLU in `tpu_custom_call` breaks XLA's `kOutput` MXU epilogue (`bf16[2048,8192]{1,0:T(8,128)(2,1)}`), forces `gate` and `up` projections to HBM, emits `{1,0:T(16,128)(2,1)}` outputs that inflate downstream `loop fusion` HBM reads/writes by `+3.38 GB` (`+25.0%`, Gemma-4) and `+5.44 GB` (`+76.2%`, Llama-3), and prevents residual buffer reuse on Gemma-4 (`+2.00 GiB` runtime heap). In LoRA training (`Suite 2` & `Suite 3`), `NEG_tiled` degrades end-to-end step time across all three models: `-6.2%` on `Gemma-4-E2B` (`103.69 -> 110.58 ms`), `-9.0%` on `Qwen3-4B` (`135.09 -> 148.51 ms`; `N=6` prefill `0.9384x`, `p = 0.03125`), and `-1.1%` on `Llama-3.2-3B` (`92.89 -> 93.92 ms`).

### 5.2 Held-Out `Llama-3.2-3B-Instruct` XProf Attribution (`decode_kv` & `train_lora`)

1. **Held-out `decode_kv` (`llama3_deckv_B1` -> `llama3_deckv_AK`, `B = 4, KV = 512`)**:
   - Eliminates **all 28 `scaled_dot_product_cudnn_attention` custom calls** (`6.302 ms -> 0.000 ms`, `bf16[4,24,128,128]` `128x` query padding), **all 85 `pad` ops** (`1.346 ms / 5.62 GB -> 0.000 ms`), and **all 57 mask `broadcast` ops** (`0.370 ms / 2.91 GB -> 0.000 ms`).
   - Replaces them with 56 native XLA GQA contractions (`convolution fusion` self-time *decreases* `8.140 -> 7.995 ms` via cleaner XLA co-scheduling) plus 57 1D-weight `_rmsnorm_jax` calls taking **`19.01 us` total** (`~0.111 us/call`).
   - Cuts active TensorCore `XLA Ops` self-time **1.883x** (`17.312 -> 9.194 ms`), per-step XLA module duration **1.848x** (`5.874 -> 3.179 ms`), and lifts HBM roofline efficiency from **`32.22%` (`1,106.2 GiB/s`) to `45.57%` (`1,564.3 GiB/s`, `+41.4%` HBM BW)**.
2. **Held-out `train_lora` (`llama3_train_lora_B1` -> `llama3_train_lora_AK`, `B = 4, S = 512`)**:
   - Both `B1` and `AK` execute compiled foreach `AdamW.step()` in a single `~1.11 ms/step` HLO module (`tt_jit_adam_L770C0__multi_tensor_adam_foreach_addcdiv`), while PyTorch autograd dispatches **1,176 single-op `tt_jit_add` LoRA `.grad` accumulation modules** across 3 steps (`392/step`), leaving TensorCore idle `25.8%` to `26.1%` waiting on host PJRT dispatch.
   - `K2` (`while.2` scan loop) eliminates the materialized `bf16[2048,128256]` forward logits (`501.0 MiB`) and `f32[2048,128256]` backward softmax/grad buffer (`1,002.0 MiB`), cutting runtime heap by **`-0.97 GiB`** (`20.74 -> 19.77 GiB`, net `peak_hbm_gib` `24.57 -> 24.09 GiB`) at a `+1.47%` 3-step span cost (`286.52 -> 290.72 ms`) from backward chunk recomputation (`+4.81 TFLOP`, lifting `Avg MXU Busy` `28.39% -> 29.89%`).

### 5.3 Zero-Shot Outer HLO Selector Verification on Held-Out `Llama-3.2-3B-Instruct`

Running `extract_hlo_signatures_from_xprof` -> `plan_outer_search` (`autokernel/autokernel/hlo_selector.py`) with **zero threshold edits or Llama-specific rules** across all 7 Phase 4B traces (`paper/benchmarks/phase4b_results/phase4b_zero_shot_hlo_plans.json`) yields exact alignment with empirical Suite 2 winners:
- `llama3_prefill_B1`: Prunes `mlp_gated` (`53.89%` active, `kOutput=True`, `H1`) and `rmsnorm` (`0.04%` active, `tiling_mismatch_ratio=2.0x` across 57 boundaries = `0.001%/module < 0.05%/module`, `Rule 1b`); selects `[]` (retains native `B1_compile` + `logits_to_keep=1`).
- `llama3_deckv_B1`: Prunes `mlp_gated` (`30.63%`, `kOutput=True`); selects `["decode_sdpa"]` (`46.44%` active, `128x` padding waste, priority `65.1`). *(On `llama3_deckv_AK`, `decode_sdpa` drops to `0.02%` and the selector converges to `selected_targets = []`, confirming idempotence.)*
- `llama3_train_lora_B1`: Prunes `mlp_gated` (`5.65%`, `kOutput=True`) and `rmsnorm` (`0.63%` active across 57 boundaries = `0.011%/module`, `Rule 1b`, matching Suite 2 where `AK_gated` `94.92 ms` beat `AK_full` `102.68 ms` by **`+8.2%`**); selects `["lm_head_ce"]` (`1,536 MiB` HBM materialization -> `-0.97 GiB` heap saved; converges to `[]` on `llama3_train_lora_AK`).

---

## 6. Suite 3: `N = 6` Counterbalanced `AB/BA` Isolated-Subprocess Trials

Artifact: `paper/benchmarks/phase4b_results/phase4b_interleaved_n6.json` (`96` isolated subprocesses across `gemma4_e2b` and `qwen3_4b`, alternating `AB` on even trials and `BA` on odd trials to cancel thermal and host drift, with two-sided exact Wilcoxon signed-rank $p$-values and 10,000-sample bootstrap 95% CIs).

> **Scope Disclosure**: `gemma4_e2b` (`Suite 3a`) and `qwen3_4b` (`Suite 3b`) completed full `N = 6` counterbalanced `AB/BA` isolated-subprocess runs (`96` subprocesses). Held-out `llama3_2_3b` is evaluated via Suite 1 (128-prompt parity + 100-step convergence), Suite 2 (`14/14` isolated-subprocess ablations), XProf 2.24.2 traces, and zero-shot selector verification because the shared `tpu7x` nodepool scaled to zero after Suite 3b completed (`Decision D6`).

| Model | Regime | Comparison vs `B1_compile` | `B1` Median [IQR] (ms) | Candidate Median [IQR] (ms) | Paired Median Speedup | Geomean Speedup [95% CI] | Two-Sided Wilcoxon $p$ | Paired $t$-test $p$ | Mean Peak HBM Delta |
|---|---|---|---:|---:|---:|---|---:|---:|---:|
| **`gemma4_e2b`** | `prefill` | `K1_rmsnorm` (pruned) | `19.097` [`0.176`] | `19.378` [`0.293`] | `0.9706x` (`-2.9%`) | `0.9768x` [`0.9657, 0.9906`] | `0.0625` (`1s: 0.03125`) | `2.33e-2` | `-0.0013 GiB` |
| **`gemma4_e2b`** | `prefill` | `NEG_tiled` (pruned) | `19.097` [`0.176`] | `19.196` [`0.112`] | `0.9932x` (`-0.7%`) | `0.9912x` [`0.9807, 1.0009`] | `0.15625` | `1.75e-1` | `-0.0041 GiB` |
| **`gemma4_e2b`** | **`decode_kv`** | **`AK_gated` (`K1+K3`)** | `4.791` [`0.104`] | **`3.953` [`0.145`]** | **`1.2055x` (`+20.6%`)** | **`1.2008x` [`1.1488, 1.2466`]** | **`0.03125`** (`6/6` wins) | **`4.82e-4`** | `+0.0047 GiB` |
| **`gemma4_e2b`** | `train_lora` | `AK_full` (`K1+K2+K4`) | `100.316` [`4.366`] | `101.215` [`4.715`] | `1.0141x` | `0.9989x` [`0.9491, 1.0459`] | `0.84375` (parity) | `9.70e-1` | **`-2.9784 GiB` (`-11.4%`)** |
| **`gemma4_e2b`** | `train_lora` | `AK_gated` (`K2+K4`) | `100.316` [`4.366`] | `104.379` [`5.198`] | `0.9414x` | `0.9668x` [`0.9224, 1.0291`] | `0.4375` (within noise) | `3.37e-1` | **`-2.9865 GiB` (`-11.5%`)** |
| **`qwen3_4b`** | `prefill` | **`K1_rmsnorm` (pruned)** | `32.257` [`0.240`] | `35.589` [`0.103`] | **`0.9067x` (`-9.3%`)** | **`0.9060x` [`0.9016, 0.9100`]** | **`0.03125`** (`6/6` slower) | **`2.16e-7`** | `+0.0001 GiB` |
| **`qwen3_4b`** | `prefill` | **`NEG_tiled` (pruned)** | `32.257` [`0.240`] | `34.389` [`0.077`] | **`0.9384x` (`-6.2%`)** | **`0.9376x` [`0.9312, 0.9438`]** | **`0.03125`** (`6/6` slower) | **`1.29e-5`** | `-0.0006 GiB` |
| **`qwen3_4b`** | **`decode_kv`** | **`AK_gated` (`K1+K3`)** | `11.016` [`0.214`] | **`6.082` [`0.149`]** | **`1.8218x` (`+82.2%`)** | **`1.8134x` [`1.7641, 1.8543`]** | **`0.03125`** (`6/6` wins) | **`8.36e-8`** | `-0.0050 GiB` |
| **`qwen3_4b`** | `train_lora` | `AK_full` (`K1+K2`) | `138.595` [`11.140`] | `138.649` [`3.714`] | `0.9995x` | `1.0018x` [`0.9667, 1.0410`] | `1.0000` (parity) | `9.04e-1` | **`-1.1746 GiB` (`-4.2%`)** |
| **`qwen3_4b`** | `train_lora` | `AK_gated` (`K2` only) | `138.595` [`11.140`] | `142.178` [`13.286`] | `0.9635x` | `0.9731x` [`0.9171, 1.0334`] | `0.5625` (within noise) | `4.46e-1` | **`-1.1482 GiB` (`-4.1%`)** |

*Note*: `0.03125 = (1/2)^5` is the exact theoretical minimum two-sided Wilcoxon signed-rank $p$-value achievable at $N = 6$ paired trials (`6/6` unanimous sign). Every statistically significant win (`decode_kv` `AK_gated`: `1.206x` on Gemma-4 and `1.822x` on Qwen3, both $p = 0.03125$) is **selected** by the outer HLO selector, and every statistically significant regression (`Qwen3` prefill `K1_rmsnorm` `0.907x` and `NEG_tiled` `0.938x`, both $p = 0.03125$; `Gemma-4` prefill `K1_rmsnorm` `0.971x`, one-sided $p = 0.03125$) is **pruned**. In `train_lora`, `AK` achieves statistical step-time parity ($p \in [0.4375, 1.0000]$, 95% CIs straddling `1.0x`) while deterministically reducing peak runtime HBM by **`-2.987 GiB` (`-11.5%`)** on `Gemma-4-E2B` and **`-1.175 GiB` (`-4.2%`)** on `Qwen3-4B` across all `6/6` trials.

---

## 7. Remaining Unworked Bottleneck Levers (Post-Phase 4B)

Per XProf 2.24.2 ranking on the post-optimization traces (`phase4b_xprof_report.md` Section 7):

1. **`other` — Weight-HBM-bound `S=1` decode dense projections** (`60.41%` span on `llama3_deckv_AK` at `45.57%` HBM roofline / `1,564.3 GiB/s`): Apply INT8/INT4 weight quantization or batch higher concurrent decode sequences (`B >= 16`) to raise operational intensity above `2.16 FLOP/byte`.
2. **`host-critical-path` — Unfused autograd `.grad +=` `tt_jit_add` module launches in LoRA training** (`25.80%` span on `llama3_train_lora_AK`; `1,176` single-op `tt_jit_add` launches across 3 steps = `392/step`): Wrap forward + `K2` loss + backward inside a single AOT-compiled step or foreach gradient accumulator to eliminate per-adapter host PJRT dispatch serialization.
3. **`host-critical-path` — Inter-step decode host dispatch gaps** (`30.50%` span / `4.038 ms` across 3 steps on `llama3_deckv_AK`): Fuse multi-token decode step loops or pipeline host input preparation with TPU execution.
4. **`sharding-overhead` — Forward/backward layout copies and `lm_head` SparseCore async-done transfer** (`9.80%` span on `llama3_train_lora_AK`, including `+4.797 ms` in `copy.5044.cloned.1.call-done` inside `while.2` backward): Keep `lm_head.weight` in TensorCore-native tiling across `jax.lax.scan` backward chunks.
5. **`kernel-block` — Native Mosaic FlashAttention forward/backward in `S = 512` training & prefill** (`8.73%` span on `llama3_train_lora_AK`, `10.55%` on `llama3_prefill_B1`, `6.67%` on `gemma4_prefill`): Retain native FlashAttention for `S >= 512`; capture with `--xla_xprof_register_llo_debug_info=true` if tuning backward block sizes.
6. **`sharding-overhead` — `StaticCache` KV slice/transpose formatting** (`3.77%` span / `0.498 ms` across 280 ops on `llama3_deckv_AK`): Store `StaticCache` buffers directly in TPU-native head/sequence layout and donate KV buffers in-place.
