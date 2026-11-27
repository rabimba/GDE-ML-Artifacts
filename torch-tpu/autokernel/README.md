# `autokernel` (v0.2.0) — Profile-Guided Pallas VMEM Kernel Fusion, Autograd VJPs & Hugging Face Patcher for `torch_tpu`

`autokernel` is a lightweight Python library for **native PyTorch on Cloud TPU (`torch_tpu`)**. It fills the PyTorch-to-Pallas integration and TPU kernel gaps on `torch_tpu`:

1. **Collision-Free Single-Chip Initialization (`autokernel.init_tpu`)**:
   Isolates a single TPU chip (`TPU_VISIBLE_CHIPS="0"`) and wakes up `torch_tpu`'s PJRT runtime *before* JAX/Pallas loads, preventing `/dev/vfio` lock collisions.
2. **Differentiable On-Chip Scratchpad (`VMEM`) Pallas Operators (`register_autograd` Forward + Backward VJPs)**:
   - `autokernel.fused_rmsnorm(x, weight, eps=1e-6)` — forward + backward Pallas VMEM kernels (`dx`, `dw_rows`).
   - `autokernel.fused_res_rmsnorm(x, residual, weight, eps=1e-6)` — fused residual add + RMSNorm with dual-input backward VJP (`dx`, `dres`, `dw_rows`).
   - `autokernel.fused_swiglu(gate, up)` — forward + backward Pallas VMEM kernels (`dgate`, `dup`).
   - **Arbitrary Batch/Sequence Shapes (`seq_len=1` Decode & Ragged Prefill)**: Differentiable 8-row VPU boundary padding (`pad_rows_to_multiple`) lets `seq_len=1` decode (`(1, 1, 896)`) and prime-length ragged prefills (`(1, 17, 896)`) execute in Pallas without falling back to eager PyTorch.
3. **Chunked Memory-Saving `fused_linear_cross_entropy` + OpenXLA Tokamax Adapter**:
   - `autokernel.fused_linear_cross_entropy(hidden, weight, targets, ignore_index=-100, chunk_size=1024, backend="auto")` computes LM head projection + cross-entropy loss in chunks (`4.0x` lower peak logit memory on `V=32,768`, **`1.21x` faster** than `Linear + F.cross_entropy` on `tpu7x`) with exact `-100` ignore-index masking.
   - When `tokamax` is installed (`has_tokamax() == True`) and labels are unmasked with `N % 1024 == 0`, `backend="tokamax"` dispatches directly to OpenXLA Tokamax's `PallasMosaicTpuLinearSoftmaxCrossEntropyLoss`.
4. **Profile-Guided Hugging Face Model Selector (`autokernel.optimize_hf`) & Patcher (`autokernel.patch_hf`)**:
   - `patch_hf(model, patch_rmsnorm=True, patch_swiglu=True)` swaps `RMSNorm` (`49` layers on 24-layer Qwen2.5) and/or `SwiGLU MLP` (`24` layers) in-place with zero weight copies (`unpatch_hf(model)` restores the exact original modules).
   - `optimize_hf(model, sample_input, mode="defer"|"compile")` benchmarks each kernel family on the target TPU and automatically keeps winning families (`PallasRMSNorm`: **`1.59x`** in `DeferAndFuse`, **`1.12x`** in `torch.compile`) while rolling back families whose `jax_op` custom-call boundary impedes XLA's MXU matmul epilogue fusion (`PallasSwiGLUMLP`).

## Verified `4 x 2` Patching x Compiler Ablation on `tpu7x` Chip 0

Measured on a 24-layer `Qwen2.5-0.5B` backbone (`(6, 128, 896)` `bfloat16`, `autokernel/benchmarks/bench_ablation_and_tokamax.py`):

| Patching Mode | Submodules Swapped | `DeferAndFuse` Forward (`ms`) | `torch.compile(backend="tpu")` Forward (`ms`) | `24L` Forward + Backward Training Step (`ms`) |
| :--- | :---: | :---: | :---: | :---: |
| **`unpatched`** | `0` | `18.996 ms` (`1.00x`) | `1.856 ms` (`1.00x`) | `43.249 ms` (`1.00x`) |
| **`rmsnorm_only` (`optimize_hf` choice)** | **`49` `PallasRMSNorm`** | **`12.173 ms` (`1.56x`)** | **`1.602 ms` (`1.16x`)** | **`34.482 ms` (`1.25x`)** |
| **`swiglu_only`** | `24` `PallasSwiGLUMLP` | `23.516 ms` (`0.81x`) | `1.908 ms` (`0.97x`) | — |
| **`both_patched`** | `73` (`49` RMS + `24` MLP) | `16.682 ms` (`1.14x`) | `1.628 ms` (`1.14x`) | `36.934 ms` (`1.17x`) |

## Quickstart

```python
import autokernel

# 1. Isolate Chip 0 & wake up torch_tpu before JAX/Pallas
autokernel.init_tpu(chip=0, defer_and_fuse=True)

import torch
from transformers import AutoModelForCausalLM

device = torch.device("tpu")
model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-0.5B-Instruct", torch_dtype=torch.bfloat16
).to(device).eval()

sample_ids = torch.randint(0, 1000, (6, 128), device=device)

# 2. Profile-guided patching: keeps 49 PallasRMSNorm layers, rolls back 24 SwiGLU layers if slower
selection = autokernel.optimize_hf(model, sample_input=sample_ids, mode="defer")
print(
    f"Kept: {selection.kept_families} | Rejected: {selection.rejected_families} | "
    f"Speedup: {selection.overall_speedup:.2f}x ({selection.baseline_ms:.2f} -> {selection.optimized_ms:.2f} ms)"
)
```

## Package Layout & Testing

- `autokernel/runtime.py`: Single-chip `/dev/vfio` lock inspection, `init_tpu`, and `resolve_tile_rows`.
- `autokernel/ops.py`: Forward + backward Pallas VMEM kernels (`register_autograd`), `pad_rows_to_multiple`, and `fused_linear_cross_entropy` (+ Tokamax Mosaic TPU adapter).
- `autokernel/patcher.py`: `PallasRMSNorm`, `PallasSwiGLUMLP`, `patch_hf`, `unpatch_hf`, and `verify_parity_and_speedup`.
- `autokernel/selector.py`: Profile-guided `optimize_hf` cost-model selector.

```bash
pip install -e ./autokernel
pytest autokernel/tests/test_autokernel.py -v
```
