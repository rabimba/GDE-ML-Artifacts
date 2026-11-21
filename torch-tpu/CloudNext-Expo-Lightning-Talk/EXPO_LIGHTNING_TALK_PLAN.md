# Google Cloud Next Expo Stage Lightning Talk Plan

## **When Faster Kernels Make Your Model Slower: Native PyTorch (`torch_tpu`) on Ironwood**

- **Format:** Google Cloud Next Expo Stage Lightning Talk (**15 minutes**: 14 min talk + 1 min wrap; Q&A moves off-stage)
- **Backup Cutdown:** **10-minute** Expo Theater slot (see Section 5)
- **Track / Level:** AI Infrastructure & Developers • Level 300 (Technical Deep Dive)
- **Speaker:** Rabimba Karanjai — Google Developer Expert (AI/ML)
- **Voice & Scope:** Independent practitioner / GDE framing (first-person `"I"`, zero employer-specific branding or internal infrastructure identifiers)
- **Hardware Source of Truth:** Live single-chip measurements on Google Cloud TPU Ironwood (`tpu7x` Chip 0) — `../autokernel/benchmarks/ablation_and_tokamax_summary.json` and `../torchtpu-inference-workshop-main/demos/`

---

## 1. Expo Stage Constraints (Why This Is Built Differently from a Breakout)

1. **The 15-Second Aisle Test:** Attendees walking past an open-floor Expo theater decide in 10–15 seconds whether to put on silent-disco headphones. Open immediately with a bold, contrarian claim — never a bio slide or agenda slide.
2. **Billboard Typography:** Assume row 30 and peripheral aisle viewers. Cap slides at **~15 words + 1 hero chart or animated visual** (`>= 64pt` headline, `>= 36pt` body). Put full tables in the companion GitHub repo, never on the projector.
3. **House Machine / Zero Live SSH:** Expo changeovers are 5–10 minutes with a house clicker and unreliable floor Wi-Fi. Embed looping high-contrast GIFs/MP4s directly into the slides rather than gambling on a live terminal.
4. **Silent-Disco Rhythm:** Headsets mute crowd reactions. Speak ~10% slower than normal and pause 2 full seconds when the centerpiece ablation chart appears so the twist lands before explaining the compiler mechanics.

---

## 2. Expo Stage Listing & CFP Copy

### Title
**Primary:** *When Faster Kernels Make Your Model Slower: Native PyTorch (`torch_tpu`) on Ironwood*  
*(Alternative: Zero-Rewrite PyTorch on Cloud TPU: XProf, Pallas Kernel Traps, and SGLang Serving)*

### Schedule Blurb (45 words — Mobile App / Expo Board)
> Can you run PyTorch on Cloud TPU without rewriting in JAX — and do custom Pallas kernels actually help? In 15 minutes, see real Ironwood (`tpu7x`) traces where patching all 73 Transformer submodules ran *slower* than patching 49 `RMSNorm` layers, plus the open-source fix.

### Full Abstract (110 words — CFP Submission)
> Most PyTorch engineers assume moving to Cloud TPU requires rewriting their stack in JAX — and that hand-writing custom kernels always beats the compiler. I tested both assumptions on Ironwood (`tpu7x`) using native `torch_tpu` (`torch.device("tpu")`).
>
> In 15 minutes, I trace an automated code and compliance auditing pipeline from Hugging Face LoRA fine-tuning through XProf profiling, Pallas kernel patching, and SGLang prefix-cached serving. Along the way, I unpack the surprise that broke my intuition: patching all 73 Transformer submodules with Pallas kernels ran slower than patching 49 `RMSNorm` layers alone because standalone Pallas `SwiGLU` broke XLA's MXU epilogue fusion. Leave with a 3-step playbook and runnable open-source code.

### 3 Key Takeaways
1. **Stay in PyTorch on Cloud TPU:** Native `torch_tpu` runs standard Hugging Face `peft` LoRA, `torch.compile(backend="tpu")`, and `sglang-torchtpu` directly on `torch.device("tpu")`.
2. **Micro-benchmarks lie:** A `6.32x` isolated Pallas speedup does not guarantee a full-model win — standalone elementwise custom calls (`SwiGLU`) break XLA's MXU epilogue fusion, whereas cross-lane reductions (`RMSNorm`) win across both inference and training.
3. **Profile end-to-end and cache prefixes:** Pairing static shapes, profile-gated Pallas `RMSNorm` (`optimize_hf`), chunked Linear+CE (`-83.3%` logit memory), and SGLang RadixAttention (`2.46x` faster TTFT) compounds across the entire stack.

---

## 3. 7-Slide Run-of-Show & Verbatim Stage Script (14 Minutes)

| Time | Dur | Slide | Billboard Visual | Primary Media Asset |
| :--- | :---: | :--- | :--- | :--- |
| **00:00–01:30** | 1.5m | **1. Hook** | **`6.3x` FASTER KERNEL. SLOWER MODEL.** | Solid dark billboard + corner speaker credit |
| **01:30–03:30** | 2.0m | **2. Native `torch_tpu` + Cutting Board** | `torch.device("tpu")` + HBM→VMEM→MXU diagram | `../blog/media/00-autokernel-how-it-works.gif` |
| **03:30–05:30** | 2.0m | **3. Free Wins First (XProf)** | `47` → `3` → `1` TPU programs (`2.28x`) | `../blog/media/01-autokernel-xprof-pallas-fusion.gif` |
| **05:30–07:30** | 2.0m | **4. The Bait: Pallas in PyTorch** | `torch.tpu.pallas.jax_op` + **`6.32x`** isolated `RMSNorm` | 4-box PyTorch→Pallas→VMEM diagram |
| **07:30–10:30** | 3.0m | **5. The Twist: 49 Beat 73** | 3-bar `tpu7x` ablation + MXU epilogue wall | Phone-camera hero chart (`ablation_and_tokamax_summary.json`) |
| **10:30–12:30** | 2.0m | **6. Auto-Verify + SGLang Serving** | `optimize_hf` (`-83.3%` logit mem) + **`2.46x`** TTFT | `../blog/media/03-multi-model-domain-adaptation-73-pallas-patch.gif` + SGLang burst clip |
| **12:30–14:00** | 1.5m | **7. 3 Rules + Giant QR** | 3 five-word rules + 40%-width QR code | Repo QR (`autokernel` + Colab notebooks `04–06`) |

---

### Slide 1 — The Hook (`00:00–01:30`)
- **On Screen:** Giant headline **`6.3x` FASTER KERNEL. SLOWER MODEL.** Sub-line: *Native PyTorch (`torch_tpu`) on Ironwood (`tpu7x`)* • Corner credit: *Rabimba Karanjai • GDE AI/ML*.
- **Spoken Script:**
  > "Stop for 15 minutes if you write PyTorch. Last month I wrote a custom TPU Pallas kernel that ran 6.3x faster in isolation — and when I plugged it into my Transformer, the whole model slowed down. Today I'm going to show you why that happened, how you run full-stack PyTorch on Cloud TPU without rewriting a single line in JAX, and the open-source rule that catches the trap automatically."

### Slide 2 — Zero-Rewrite PyTorch & The Kitchen Cutting Board (`01:30–03:30`)
- **On Screen:**
  - Left: 2 giant lines of code (`import torch, torch_tpu` / `device = torch.device("tpu")`) + badge: *HF LoRA: `0% → 83%` unseen rules • `0` recompiles*.
  - Right: Looping animation (`00-autokernel-how-it-works.gif`) labeling `96 GiB` HBM (**Pantry**) → `64 MiB` VMEM (**Cutting Board**) → `256×256` MXUs (**Chefs**).
- **Spoken Script:**
  > "First myth: using Cloud TPU means rewriting your codebase in JAX. Not anymore. With native `torch_tpu`, a TPU is literally `torch.device('tpu')`. I took standard Hugging Face `peft` LoRA on Ironwood, fine-tuned two domain compliance auditors in static `bfloat16`, lifted strictly unseen-rule accuracy from 0% to 75–83%, and hit zero XLA recompilations after step one.
  >
  > Now keep one hardware picture in your head for the next twelve minutes. Think of off-chip HBM — 96 gigabytes per chiplet — as your pantry. Think of on-chip VMEM — 64 megabytes — as your cutting board right next to the 256-by-256 matrix units. If PyTorch walks back to the pantry after every tiny elementwise op, your chefs sit idle waiting for ingredients."

### Slide 3 — Free Wins First: The XProf Waterfall (`03:30–05:30`)
- **On Screen:** Auto-playing XProf waterfall (`01-autokernel-xprof-pallas-fusion.gif`) with three giant callout pills:
  - **Eager:** `47` programs (`3.591 ms`)
  - **`TORCH_TPU_DEFER_AND_FUSE=1`:** `3` programs (`2.126 ms` • **`1.69x`**)
  - **`torch.compile(backend="tpu")`:** `1` program (`1.579 ms` • **`2.28x`**)
- **Spoken Script:**
  > "Rule number one: never write a custom kernel until you take the free compiler wins. Look at the XProf trace on a 4-layer Transformer block. Naive eager PyTorch dispatches 47 separate TPU programs — 47 trips back to the pantry. Flipping one environment variable, `TORCH_TPU_DEFER_AND_FUSE=1`, collapses that to 3 programs for a 1.69x speedup. Wrapping the block in `torch.compile(backend='tpu')` fuses the entire block into 1 XLA program at 2.28x faster. Always start here."

### Slide 4 — The Bait: Dropping Into Pallas from PyTorch (`05:30–07:30`)
- **On Screen:** Clean 3-step horizontal flow: `PyTorch nn.Module` → `torch.tpu.pallas.jax_op + register_autograd` → `On-Chip VMEM Tile`. Giant green pill: **`6.32x` faster isolated `RMSNorm` (`2.587 ms → 0.409 ms`)**.
- **Spoken Script:**
  > "Once XProf shows a real memory-bound bottleneck left over, `torch.tpu.pallas.jax_op` lets you drop a custom VMEM Pallas kernel right inside PyTorch — complete with paired backward VJPs via `register_autograd` so training works too. We even checked OpenXLA Tokamax in the exact same environment: Tokamax already ships great Mosaic TPU kernels for FlashAttention and fused Linear Cross-Entropy, while its `RMSNorm` and `SwiGLU` still fall back to XLA on TPU.
  >
  > When I wrote a VMEM-tiled Pallas `RMSNorm`, the isolated micro-benchmark jumped 6.32x — from 2.59 milliseconds down to 0.41. So naturally, I got greedy. I wrote a Pallas `SwiGLU` kernel too and hot-patched all 73 Hugging Face submodules inside a 24-layer Qwen2.5 model."

### Slide 5 — The Twist: 49 Beat 73 (The Phone-Camera Slide) (`07:30–10:30`)
- **On Screen:** **Giant 3-bar chart** (24-layer Qwen2.5 on `tpu7x` Chip 0):
  - **Patch `49 RMSNorm` only:** **`1.56x`** Defer (`12.17 ms`) • **`1.16x`** Compile (`1.60 ms`) • **`2.18x`** Fwd+Bwd Train (`75.05 → 34.48 ms`) — **WINNER**
  - **Patch `24 SwiGLU` only:** **`0.97x`** Defer (`19.67 ms`) — **SLOWER THAN UNPATCHED**
  - **Patch `All 73` (`RMSNorm` + `SwiGLU`):** **`1.14x`** Defer (`16.68 ms`) • `36.93 ms` Train — **WORSE THAN 49**
  - Bottom 2-box schematic: **XLA Fused** (`MatMul + SiLU * Mul` in one MXU epilogue) vs. **Broken by Custom Call** (`MatMul → HBM → Pallas SwiGLU → HBM`).
- **Spoken Script:**
  > *(Pause 2 full seconds while the chart lands.)*
  >
  > "Here is the slide worth taking a photo of. Patching 49 `RMSNorm` layers cut a full 24-layer forward-and-backward training step more than in half — 75 milliseconds down to 34.5, a 2.18x win, and 1.56x faster in `DeferAndFuse`.
  >
  > Now look at what happened when I added 24 custom Pallas `SwiGLU` kernels on top. Latency got *worse* across every mode. Patching `SwiGLU` alone actually ran at 0.97x — slower than untouched PyTorch.
  >
  > Why? Because XLA already fuses elementwise `SwiGLU` directly onto the epilogue of the upstream MXU matrix multiply. The moment I wrapped `SwiGLU` in an opaque Pallas custom call, I built a wall the compiler could not fuse across, forcing an extra HBM round-trip. `RMSNorm` wins because cross-lane variance reductions don't fuse cleanly in VMEM on their own; standalone `SwiGLU` loses because it fights the compiler."

### Slide 6 — Auto-Verify + Prefix-Cached Serving (`10:30–12:30`)
- **On Screen:** Clean 2-column split:
  - **Left — `autokernel.optimize_hf` (60-sec looping terminal clip):**
    - Auto-accepts `49 RMSNorm` (`1.59x` Defer / `1.12x` Compile)
    - **Auto-rejects `24 SwiGLU`** (`0.79x` Defer / `0.96x` Compile)
    - Chunked Linear+CE cuts training logit memory **`-83.3%`** (`384 MB → 64 MB`)
  - **Right — `sglang-torchtpu` Serving (`03-...gif` / burst clip):**
    - Cold TTFT `102.86 ms` → Warm RadixAttention **`41.80 ms` (`2.46x`)**
    - 16-file concurrent PR audit in **`2.05 s` (`226.8 chunks/s`)**
    - Honest tuning callout: Wave 1 (`75.5 ms`) vs Wave 2 (`950.4 ms`) at `--max-running-requests 8`
- **Spoken Script:**
  > "Never trust a micro-benchmark again. I turned that ablation lesson into `autokernel.optimize_hf`: it profiles each candidate kernel inside your real Hugging Face model, keeps the 49 `RMSNorm`s, automatically rejects `SwiGLU` when XLA epilogue fusion is faster, and swaps in chunked Linear Cross-Entropy to cut training logit memory by 83.3 percent.
  >
  > Then hand the merged checkpoint to `sglang-torchtpu`. When a pull-request scanner audits 16 files against the same 1,280-token compliance rubric, RadixAttention caches that prefix in TPU HBM — cutting time-to-first-token 2.46x from 103 milliseconds down to 41.8, and clearing the whole 16-file burst in two seconds flat."

### Slide 7 — 3 Rules for Monday + Giant QR (`12:30–14:00`)
- **On Screen:**
  - Left (giant 44pt bullets):
    1. **Start native:** `torch.device("tpu")` + `torch.compile` first
    2. **Respect the compiler:** Fuse reductions, protect MXU epilogues
    3. **Measure end-to-end:** Gate kernels with `optimize_hf` + cache prefixes in SGLang
  - Right: **Giant QR code (`40%` of slide width)** pointing to the open-source repo (`autokernel/` + Colab notebooks `04–06`).
- **Spoken Script:**
  > "Three rules to take back Monday: start native with `torch.compile`, fuse reductions without breaking MXU epilogues, and always verify end-to-end before shipping a kernel. Scan the QR code for the open-source `autokernel` package and runnable Colab notebooks. I'll be right at the side of the stage for the next fifteen minutes if you want to look at the XProf traces or Pallas code up close. Thank you!"

---

## 4. Off-Stage / Side-of-Stage Q&A Cheat Sheet

| Question | 20-Second Answer |
| :--- | :--- |
| *"Why not rewrite in JAX / MaxText?"* | If your team already maintains Hugging Face `peft` training loops, PyTorch data pipelines, and custom eval harnesses, rewriting takes months. `torch_tpu` keeps PyTorch ergonomics while letting you drop to Pallas only where XProf proves a gap. |
| *"How does this compare to OpenXLA Tokamax?"* | Verified in the same `tpu7x` environment: Tokamax ships Mosaic TPU kernels for FlashAttention, ragged dot, and fused Linear+CE (integrated via adapter in `autokernel`), whereas its `RMSNorm` and `SwiGLU` are GPU Triton/CUDA only and fall back to XLA on TPU. |
| *"Does this scale beyond 0.5B–0.6B models?"* | Yes — `RMSNorm` reduction overhead and `Linear+CE` logit buffers (`-83.3%`) grow even more critical at larger hidden dims and `256k+` vocabularies. Multi-chip `TP=4` serving for `Qwen3-32B` is already included in the companion `sglang`/`vllm` workshop demos. |
| *"Why is `top1_agreement` ~95.6% instead of 100%?"* | Pure `bfloat16` reduction rounding order (`max_abs_diff = 0.109` on logits) — essentially identical to unpatched `torch.compile` (`95.96%` vs `95.57%`), with zero downstream accuracy loss. |
| *"What about TPU v5e or v6e?"* | `torch_tpu` and `autokernel` run across TPU generations. Because VMEM capacity and MXU tile dimensions change by chip generation, hardcoding kernel patches is brittle — which is exactly why profile-gated selection (`optimize_hf`) matters. |

---

## 5. 10-Minute Expo Theater Cutdown

If the Expo organizer assigns a strict **10-minute** slot (9 min talk + 1 min transition):
- **Merge Slides 3 & 4** into one 90-second beat (*"Free XLA wins (`47 → 1` program, `2.28x`) → `6.32x` isolated Pallas `RMSNorm` bait"*).
- **Keep Slide 5 (49 beat 73 + MXU epilogue wall)** at the full **3 minutes** — this is the entire memorable thesis.
- **Trim Slide 6** to one number per side (`optimize_hf` rejects `SwiGLU` + `-83.3%` logit memory | SGLang `2.46x` TTFT) and drop the Wave 1/Wave 2 queueing commentary unless asked off-stage.

---

## 6. Verified Metrics Ledger (`tpu7x` Chip 0)

Every number referenced in this plan maps directly to live hardware outputs in this repository:

| Metric | Value | Source |
| :--- | :--- | :--- |
| Ironwood (`tpu7x`) per-chiplet specs | `256×256` MXU, `2` MXUs/TC, `64 MiB` VMEM (`65,472 KiB` scoped), `96 GiB` HBM | TPU KB provenance |
| 4L Transformer XProf ladder | Eager `47` progs `3.591 ms` → Defer `3` progs `2.126 ms` (`1.69x`) → Compile `1` prog `1.579 ms` (`2.28x`) | `../blog/tpu-sprint-torchtpu-blogpost.md` |
| Isolated 8-norm Pallas `RMSNorm` | `2.587 ms → 0.409 ms` (`6.32x`) | `../blog/tpu-sprint-torchtpu-blogpost.md` |
| 24L Qwen2.5 `4×2` ablation (`Defer`) | Unpatched `18.996 ms` · `RMSNorm` (49) `12.173 ms` (`1.56x`) · `SwiGLU` (24) `19.673 ms` (`0.97x`) · Both (73) `16.682 ms` (`1.14x`) | `../autokernel/benchmarks/ablation_and_tokamax_summary.json` |
| 24L Qwen2.5 `4×2` ablation (`Compile`) | Unpatched `1.856 ms` · `RMSNorm` (49) `1.602 ms` (`1.16x`, `11.86x` vs unpatched Defer) · Both (73) `1.628 ms` (`1.14x`) | `../autokernel/benchmarks/ablation_and_tokamax_summary.json` |
| 24L Fwd+Bwd training step | Unpatched `75.052 ms` · `RMSNorm` (49) `34.482 ms` (`2.18x`) · Both (73) `36.934 ms` (`2.03x`) | `../autokernel/benchmarks/ablation_and_tokamax_summary.json` |
| `optimize_hf` auto-selector | Defer: `RMSNorm` `+1.59x` (kept), `SwiGLU` `0.79x` (rejected) • Compile: `RMSNorm` `+1.12x` (kept), `SwiGLU` `0.96x` (rejected) | `../autokernel/benchmarks/ablation_and_tokamax_summary.json` |
| Chunked Linear+CE memory | `384.0 MB → 64.0 MB` (`-83.3%` logit buffer memory, `loss_abs_diff = 3.1e-05`) | `../autokernel/benchmarks/ablation_and_tokamax_summary.json` |
| Domain LoRA (disjoint held-out rules) | `Qwen3-0.6B` `0% → 83.33%` (`181.72 ms/step`); `Qwen2.5-0.5B` `0% → 75.0%` (`105.23 ms/step`); `0` recompiles after Step 1 | `../blog/tpu-sprint-torchtpu-blogpost.md` |
| SGLang RadixAttention serving | Cold TTFT `102.86 ms` → Warm `41.80 ms` (`2.46x`); 16-file burst `2.05 s` (`226.8 chunks/s`); Wave 1 `75.5 ms` vs Wave 2 `950.4 ms` | `../blog/tpu-sprint-torchtpu-blogpost.md` |
