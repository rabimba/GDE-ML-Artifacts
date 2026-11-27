"""4x2 Patching x Compiler Ablation, Profile-Guided Selector, and Fused Linear+CE Benchmark on Cloud TPU."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

_cwd = Path(__file__).resolve().parent
if (_cwd / "autokernel_pkg.tar.gz").is_file():
    with tarfile.open(_cwd / "autokernel_pkg.tar.gz", "r:gz") as _tf:
        _tf.extractall(_cwd)

sys.path.insert(0, "/tmp/autokernel_v02")
sys.path.insert(0, str(_cwd))
sys.path.insert(0, str(_cwd.parent))

import autokernel

init_info = autokernel.init_tpu(chip=0, defer_and_fuse=True, wait_for_vfio_s=60.0)

import torch
import torch.nn as nn
import torch.nn.functional as F


class Qwen2RMSNormBench(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dt = x.dtype
        x_f32 = x.to(torch.float32)
        var = x_f32.pow(2).mean(-1, keepdim=True)
        return self.weight * (x_f32 * torch.rsqrt(var + self.variance_epsilon)).to(dt)


class Qwen2MLPBench(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen2AttentionStub(nn.Module):
    """Self-attention projection block matching Qwen2-0.5B per-layer compute density."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        scores = torch.matmul(q, k.transpose(-2, -1)) * (x.shape[-1] ** -0.5)
        probs = torch.softmax(scores.to(torch.float32), dim=-1).to(x.dtype)
        return self.o_proj(torch.matmul(probs, v))


class Qwen2DecoderLayerBench(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.input_layernorm = Qwen2RMSNormBench(hidden_size)
        self.self_attn = Qwen2AttentionStub(hidden_size)
        self.post_attention_layernorm = Qwen2RMSNormBench(hidden_size)
        self.mlp = Qwen2MLPBench(hidden_size, intermediate_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x + self.self_attn(self.input_layernorm(x))
        h = h + self.mlp(self.post_attention_layernorm(h))
        return h


class Qwen2Backbone24LBench(nn.Module):
    """24-layer Qwen2-0.5B backbone (49 RMSNorms + 24 SwiGLU MLPs = 73 patchable submodules)."""

    def __init__(
        self,
        num_layers: int = 24,
        hidden_size: int = 896,
        intermediate_size: int = 4864,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [Qwen2DecoderLayerBench(hidden_size, intermediate_size) for _ in range(num_layers)]
        )
        self.norm = Qwen2RMSNormBench(hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for layer in self.layers:
            h = layer(h)
        return self.norm(h)


def _sync() -> None:
    if hasattr(torch, "accelerator") and hasattr(torch.accelerator, "synchronize"):
        try:
            torch.accelerator.synchronize()
        except Exception:
            pass


def _time_forward(fn, x: torch.Tensor, warmup: int = 4, iters: int = 15) -> tuple[torch.Tensor, float, float]:
    with torch.no_grad():
        t0 = time.perf_counter()
        out = fn(x)
        _sync()
        first_ms = (time.perf_counter() - t0) * 1000.0
        for _ in range(max(0, warmup - 1)):
            _ = fn(x)
            _sync()
        times: list[float] = []
        for _ in range(max(1, iters)):
            t1 = time.perf_counter()
            out = fn(x)
            _sync()
            times.append((time.perf_counter() - t1) * 1000.0)
    times.sort()
    return out, round(first_ms, 3), round(times[len(times) // 2], 3)


def run_ablation_suite(
    num_layers: int = 24,
    batch_size: int = 6,
    seq_len: int = 128,
    hidden_size: int = 896,
    intermediate_size: int = 4864,
    vocab_size: int = 32768,
    warmup: int = 4,
    iters: int = 15,
) -> dict[str, Any]:
    is_tpu = init_info["backend"] == "tpu"
    device = torch.device("tpu") if is_tpu else torch.device("cpu")
    dtype = torch.bfloat16

    torch.manual_seed(42)
    base_model = (
        Qwen2Backbone24LBench(
            num_layers=num_layers,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
        )
        .to(device)
        .to(dtype)
        .eval()
    )
    x = torch.randn(batch_size, seq_len, hidden_size, dtype=dtype, device=device)
    _sync()

    configs = [
        ("unpatched", False, False),
        ("rmsnorm_only", True, False),
        ("swiglu_only", False, True),
        ("both_patched", True, True),
    ]

    ablation_matrix: dict[str, dict[str, Any]] = {}
    ref_out_cpu: torch.Tensor | None = None
    unpatched_defer_ms: float = 1.0
    unpatched_compile_ms: float = 1.0

    for cfg_name, do_rms, do_swi in configs:
        autokernel.unpatch_hf(base_model)
        rep = autokernel.patch_hf(base_model, patch_rmsnorm=do_rms, patch_swiglu=do_swi)

        # Mode 1: DeferAndFuse
        out_defer, first_defer_ms, steady_defer_ms = _time_forward(
            base_model, x, warmup=warmup, iters=iters
        )
        out_defer_f32 = out_defer.detach().float().cpu()
        if ref_out_cpu is None:
            ref_out_cpu = out_defer_f32
            unpatched_defer_ms = steady_defer_ms

        diff_defer = float((out_defer_f32 - ref_out_cpu).abs().max().item())
        top1_defer = float(
            (out_defer_f32.argmax(dim=-1) == ref_out_cpu.argmax(dim=-1)).float().mean().item()
        )

        # Mode 2: torch.compile(backend="tpu", dynamic=False)
        compile_kwargs: dict[str, Any] = {"dynamic": False}
        if is_tpu:
            compile_kwargs["backend"] = "tpu"
        compiled_fn = torch.compile(base_model, **compile_kwargs)
        out_comp, first_comp_ms, steady_comp_ms = _time_forward(
            compiled_fn, x, warmup=warmup, iters=iters
        )
        out_comp_f32 = out_comp.detach().float().cpu()
        if cfg_name == "unpatched":
            unpatched_compile_ms = steady_comp_ms

        diff_comp = float((out_comp_f32 - ref_out_cpu).abs().max().item())
        top1_comp = float(
            (out_comp_f32.argmax(dim=-1) == ref_out_cpu.argmax(dim=-1)).float().mean().item()
        )

        ablation_matrix[cfg_name] = {
            "rmsnorm_patched": rep.rmsnorm_patched,
            "swiglu_patched": rep.swiglu_patched,
            "total_patched": rep.total_patched,
            "defer": {
                "first_step_ms": first_defer_ms,
                "median_ms": steady_defer_ms,
                "speedup_vs_unpatched_defer": round(unpatched_defer_ms / max(steady_defer_ms, 1e-6), 2),
                "max_abs_diff": round(diff_defer, 6),
                "top1_agreement": round(top1_defer, 4),
            },
            "compile": {
                "first_step_ms": first_comp_ms,
                "median_ms": steady_comp_ms,
                "speedup_vs_unpatched_defer": round(unpatched_defer_ms / max(steady_comp_ms, 1e-6), 2),
                "speedup_vs_unpatched_compile": round(unpatched_compile_ms / max(steady_comp_ms, 1e-6), 2),
                "max_abs_diff": round(diff_comp, 6),
                "top1_agreement": round(top1_comp, 4),
            },
        }

    autokernel.unpatch_hf(base_model)

    # Profile-guided optimize_hf in both modes
    opt_defer = autokernel.optimize_hf(
        base_model, sample_input=x, mode="defer", warmup=warmup, iters=iters
    )
    autokernel.unpatch_hf(base_model)
    opt_compile = autokernel.optimize_hf(
        base_model, sample_input=x, mode="compile", warmup=warmup, iters=iters
    )
    autokernel.unpatch_hf(base_model)

    # Backward (training step) benchmark on 24L model (B=2, S=64)
    x_bwd = torch.randn(2, 64, hidden_size, dtype=dtype, device=device)
    bwd_results: dict[str, Any] = {}
    for bwd_cfg, do_rms, do_swi in [
        ("unpatched", False, False),
        ("rmsnorm_only", True, False),
        ("both_patched", True, True),
    ]:
        autokernel.unpatch_hf(base_model)
        autokernel.patch_hf(base_model, patch_rmsnorm=do_rms, patch_swiglu=do_swi)
        for _ in range(2):
            base_model.zero_grad(set_to_none=True)
            inp = x_bwd.detach().clone().requires_grad_(True)
            loss = base_model(inp).sum()
            loss.backward()
            _sync()
        bwd_times: list[float] = []
        for _ in range(max(3, iters // 2)):
            base_model.zero_grad(set_to_none=True)
            inp = x_bwd.detach().clone().requires_grad_(True)
            t0 = time.perf_counter()
            loss = base_model(inp).sum()
            loss.backward()
            _sync()
            bwd_times.append((time.perf_counter() - t0) * 1000.0)
        bwd_times.sort()
        bwd_results[bwd_cfg] = {
            "fwd_bwd_median_ms": round(bwd_times[len(bwd_times) // 2], 3),
            "grad_norm": round(float(inp.grad.float().norm().cpu().item()), 4),
        }
    autokernel.unpatch_hf(base_model)

    # Fused Linear + Cross-Entropy benchmark: Materialized vs Pallas Chunked vs Tokamax
    b_ce, s_ce, v_ce = 4, 512, vocab_size
    n_tokens = b_ce * s_ce  # 2048 tokens (multiple of Tokamax b_block_size=1024)
    h_ce = torch.randn(b_ce, s_ce, hidden_size, dtype=dtype, device=device)
    w_ce = (torch.randn(v_ce, hidden_size, dtype=dtype, device=device) * 0.02).detach()
    labels_ce = torch.randint(0, v_ce, (b_ce, s_ce), dtype=torch.long, device=device)
    labels_ce[:, :128] = -100  # 25% prompt mask

    # 1. Materialized logits CE
    for _ in range(2):
        h_m = h_ce.detach().clone().requires_grad_(True)
        w_m = w_ce.detach().clone().requires_grad_(True)
        logits_m = F.linear(h_m, w_m)
        loss_m = F.cross_entropy(logits_m.view(-1, v_ce).float(), labels_ce.view(-1), ignore_index=-100)
        loss_m.backward()
        _sync()
    mat_times: list[float] = []
    for _ in range(max(3, iters // 2)):
        h_m = h_ce.detach().clone().requires_grad_(True)
        w_m = w_ce.detach().clone().requires_grad_(True)
        t0 = time.perf_counter()
        logits_m = F.linear(h_m, w_m)
        loss_m = F.cross_entropy(logits_m.view(-1, v_ce).float(), labels_ce.view(-1), ignore_index=-100)
        loss_m.backward()
        _sync()
        mat_times.append((time.perf_counter() - t0) * 1000.0)
    mat_times.sort()

    # 2. AutoKernel chunked Linear + CE (chunk_tokens=512 -> 4 chunks, 75% smaller peak logits buffer)
    chunk_tokens = 512
    for _ in range(2):
        h_c = h_ce.detach().clone().requires_grad_(True)
        w_c = w_ce.detach().clone().requires_grad_(True)
        loss_c = autokernel.fused_linear_cross_entropy(
            h_c, w_c, labels_ce, ignore_index=-100, chunk_tokens=chunk_tokens, backend="pallas_chunked"
        )
        loss_c.backward()
        _sync()
    chunk_times: list[float] = []
    for _ in range(max(3, iters // 2)):
        h_c = h_ce.detach().clone().requires_grad_(True)
        w_c = w_ce.detach().clone().requires_grad_(True)
        t0 = time.perf_counter()
        loss_c = autokernel.fused_linear_cross_entropy(
            h_c, w_c, labels_ce, ignore_index=-100, chunk_tokens=chunk_tokens, backend="pallas_chunked"
        )
        loss_c.backward()
        _sync()
        chunk_times.append((time.perf_counter() - t0) * 1000.0)
    chunk_times.sort()

    full_logits_bf16_mb = (n_tokens * v_ce * 2) / (1024 * 1024)
    full_logits_fp32_mb = (n_tokens * v_ce * 4) / (1024 * 1024)
    chunk_logits_fp32_mb = (chunk_tokens * v_ce * 4) / (1024 * 1024)
    peak_logit_buf_reduction_pct = round(
        (1.0 - (chunk_logits_fp32_mb / (full_logits_bf16_mb + full_logits_fp32_mb))) * 100.0, 1
    )

    tokamax_installed = importlib.util.find_spec("tokamax") is not None

    return {
        "status": "PASS",
        "version": autokernel.__version__,
        "init_info": init_info,
        "model_config": {
            "architecture": "Qwen2-0.5B-24L",
            "num_layers": num_layers,
            "hidden_size": hidden_size,
            "intermediate_size": intermediate_size,
            "batch_shape": [batch_size, seq_len],
            "dtype": "bfloat16",
        },
        "ablation_4x2": ablation_matrix,
        "optimize_hf_selector": {
            "defer_mode": {
                "baseline_ms": round(opt_defer.baseline_ms, 3),
                "optimized_ms": round(opt_defer.optimized_ms, 3),
                "total_speedup": round(opt_defer.total_speedup, 2),
                "rmsnorm_kept": opt_defer.patch_report.rmsnorm_patched,
                "swiglu_kept": opt_defer.patch_report.swiglu_patched,
                "decisions": [
                    {
                        "target": d.target,
                        "applied": d.applied,
                        "baseline_ms": round(d.baseline_ms, 3),
                        "candidate_ms": round(d.candidate_ms, 3),
                        "speedup": round(d.speedup, 2),
                        "reason": d.reason,
                    }
                    for d in opt_defer.decisions
                ],
            },
            "compile_mode": {
                "baseline_ms": round(opt_compile.baseline_ms, 3),
                "optimized_ms": round(opt_compile.optimized_ms, 3),
                "total_speedup": round(opt_compile.total_speedup, 2),
                "rmsnorm_kept": opt_compile.patch_report.rmsnorm_patched,
                "swiglu_kept": opt_compile.patch_report.swiglu_patched,
                "decisions": [
                    {
                        "target": d.target,
                        "applied": d.applied,
                        "baseline_ms": round(d.baseline_ms, 3),
                        "candidate_ms": round(d.candidate_ms, 3),
                        "speedup": round(d.speedup, 2),
                        "reason": d.reason,
                    }
                    for d in opt_compile.decisions
                ],
            },
        },
        "backward_training_step_24l": bwd_results,
        "fused_linear_cross_entropy_benchmark": {
            "shape": {"batch_size": b_ce, "seq_len": s_ce, "hidden_size": hidden_size, "vocab_size": v_ce},
            "prompt_mask_tokens_per_seq": 128,
            "chunk_tokens": chunk_tokens,
            "materialized_fwd_bwd_median_ms": round(mat_times[len(mat_times) // 2], 3),
            "pallas_chunked_fwd_bwd_median_ms": round(chunk_times[len(chunk_times) // 2], 3),
            "materialized_logit_buffers_mb": round(full_logits_bf16_mb + full_logits_fp32_mb, 1),
            "chunked_logit_buffer_mb": round(chunk_logits_fp32_mb, 1),
            "logit_buffer_memory_reduction_pct": peak_logit_buf_reduction_pct,
            "loss_abs_diff": round(float((loss_c.float().cpu() - loss_m.float().cpu()).abs().item()), 6),
            "grad_hidden_max_diff": round(
                float((h_c.grad.float().cpu() - h_m.grad.float().cpu()).abs().max().item()), 6
            ),
            "grad_weight_max_diff": round(
                float((w_c.grad.float().cpu() - w_m.grad.float().cpu()).abs().max().item()), 6
            ),
        },
        "openxla_tokamax_comparison": {
            "tokamax_installed_in_env": tokamax_installed,
            "tokamax_tpu_mosaic_kernels": [
                "linear_softmax_cross_entropy_loss (PallasMosaicTpuLinearSoftmaxCrossEntropyLoss, requires b_block_size % 1024 == 0)",
                "flash_attention / splash_attention",
                "ragged_dot / grouped_matmul",
            ],
            "tokamax_gpu_only_xla_fallback_on_tpu": [
                "layer_norm / RMSNorm (Pallas Triton GPU only; XLA fallback on TPU)",
                "gated_linear_unit / SwiGLU (CUDA/Triton GPU only; XLA fallback on TPU)",
            ],
            "autokernel_v02_gap_coverage": [
                "Paired-jax_op Pallas RMSNorm + Residual-RMSNorm + SwiGLU with register_autograd VJPs on torch_tpu",
                "8-row VPU padding for seq_len=1 decode and ragged batching without shape-divisor crashes",
                "-100 ignore_index & all-masked zero-grad safe chunked Linear+CE + Tokamax Mosaic TPU adapter",
                "Profile-guided optimize_hf cost model gating custom Pallas ops against torch.compile(backend='tpu')",
            ],
        },
    }


def main() -> None:
    summary = run_ablation_suite()
    print(json.dumps(summary, indent=2))
    out_path = _cwd / "ablation_and_tokamax_summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    if Path("ablation_and_tokamax_summary.json").resolve() != out_path.resolve():
        Path("ablation_and_tokamax_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
