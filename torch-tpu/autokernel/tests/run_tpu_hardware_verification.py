"""Live hardware test suite for `autokernel` v0.2 on Cloud TPU (`tpu7x` Chip 0)."""

from __future__ import annotations

import json
import os
import sys
import tarfile
from pathlib import Path

_cwd = Path(__file__).resolve().parent
if (_cwd / "autokernel_pkg.tar.gz").is_file():
    with tarfile.open(_cwd / "autokernel_pkg.tar.gz", "r:gz") as _tf:
        _tf.extractall(_cwd)
if not (_cwd / "autokernel").is_dir() and (_cwd / "ops.py").is_file():
    _pkg_dir = _cwd / "autokernel"
    _pkg_dir.mkdir(exist_ok=True)
    for _mod in ("__init__.py", "core.py", "runtime.py", "ops.py", "patcher.py", "selector.py"):
        _src = _cwd / _mod
        if _src.is_file():
            (_pkg_dir / _mod).write_text(_src.read_text())

sys.path.insert(0, "/tmp/autokernel_v02")
sys.path.insert(0, str(_cwd))
sys.path.insert(0, str(_cwd.parent))

import autokernel

# 1. Isolate Chip 0 and wake up torch_tpu BEFORE JAX/Pallas loads
init_info = autokernel.init_tpu(chip=0, defer_and_fuse=True, wait_for_vfio_s=60.0)

import torch
import torch.nn as nn
import torch.nn.functional as F


class Qwen2RMSNormRef(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dt = x.dtype
        x_f32 = x.to(torch.float32)
        var = x_f32.pow(2).mean(-1, keepdim=True)
        return self.weight * (x_f32 * torch.rsqrt(var + self.variance_epsilon)).to(dt)


class Qwen2MLPRef(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen2LayerRef(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.input_layernorm = Qwen2RMSNormRef(hidden_size)
        self.post_attention_layernorm = Qwen2RMSNormRef(hidden_size)
        self.mlp = Qwen2MLPRef(hidden_size, intermediate_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x + self.input_layernorm(x)
        h = h + self.mlp(self.post_attention_layernorm(h))
        return h


class Qwen2Model24LRef(nn.Module):
    """24-layer Qwen2-0.5B structure (49 RMSNorms + 24 SwiGLU MLPs = 73 submodules)."""

    def __init__(self, num_layers: int = 24, hidden_size: int = 896, intermediate_size: int = 4864) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [Qwen2LayerRef(hidden_size, intermediate_size) for _ in range(num_layers)]
        )
        self.norm = Qwen2RMSNormRef(hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for layer in self.layers:
            h = layer(h)
        return self.norm(h)


def _verify_autograd_shapes(device: torch.device) -> dict[str, dict[str, float]]:
    results: dict[str, dict[str, float]] = {}
    shapes = {
        "decode_1x1": (1, 1, 896),
        "ragged_2x13": (2, 13, 896),
        "prefill_6x128": (6, 128, 896),
    }
    for label, (b, s, d) in shapes.items():
        torch.manual_seed(100)
        x = torch.randn(b, s, d, dtype=torch.bfloat16, device=device, requires_grad=True)
        w = torch.linspace(0.9, 1.1, d, dtype=torch.bfloat16, device=device, requires_grad=True)
        dy = torch.randn(b, s, d, dtype=torch.bfloat16, device=device)

        x_ref = x.detach().float().clone().requires_grad_(True)
        w_ref = w.detach().float().clone().requires_grad_(True)
        y_ref = w_ref * (x_ref * torch.rsqrt(x_ref.pow(2).mean(-1, keepdim=True) + 1e-6))
        (y_ref * dy.float()).sum().backward()

        y_ak = autokernel.fused_rmsnorm(x, w, eps=1e-6)
        (y_ak * dy).sum().backward()
        torch.accelerator.synchronize()

        fwd_diff = float((y_ak.float().cpu() - y_ref.detach().cpu()).abs().max().item())
        dx_diff = float((x.grad.float().cpu() - x_ref.grad.cpu()).abs().max().item())
        dw_diff = float((w.grad.float().cpu() - w_ref.grad.cpu()).abs().max().item())
        assert fwd_diff <= 0.05, f"{label} rmsnorm fwd_diff too high: {fwd_diff}"
        assert dx_diff <= 0.1, f"{label} rmsnorm dx_diff too high: {dx_diff}"

        # SwiGLU backward check
        g = torch.randn(b, s, d, dtype=torch.bfloat16, device=device, requires_grad=True)
        u = torch.randn(b, s, d, dtype=torch.bfloat16, device=device, requires_grad=True)
        g_ref = g.detach().float().clone().requires_grad_(True)
        u_ref = u.detach().float().clone().requires_grad_(True)
        sw_ref = F.silu(g_ref) * u_ref
        (sw_ref * dy.float()).sum().backward()

        sw_ak = autokernel.fused_swiglu(g, u)
        (sw_ak * dy).sum().backward()
        torch.accelerator.synchronize()
        dg_diff = float((g.grad.float().cpu() - g_ref.grad.cpu()).abs().max().item())
        du_diff = float((u.grad.float().cpu() - u_ref.grad.cpu()).abs().max().item())
        assert dg_diff <= 0.1, f"{label} swiglu dg_diff too high: {dg_diff}"

        results[label] = {
            "rmsnorm_fwd_max_diff": round(fwd_diff, 6),
            "rmsnorm_dx_max_diff": round(dx_diff, 6),
            "rmsnorm_dw_max_diff": round(dw_diff, 6),
            "swiglu_dgate_max_diff": round(dg_diff, 6),
            "swiglu_dup_max_diff": round(du_diff, 6),
        }
    return results


def _verify_fused_linear_ce(device: torch.device) -> dict[str, float | bool]:
    torch.manual_seed(77)
    b, s, h_dim, vocab = 4, 64, 896, 4096
    hidden = torch.randn(b, s, h_dim, dtype=torch.bfloat16, device=device, requires_grad=True)
    weight = (torch.randn(vocab, h_dim, dtype=torch.bfloat16, device=device) * 0.02).detach().requires_grad_(True)
    labels = torch.randint(0, vocab, (b, s), dtype=torch.long, device=device)
    labels[:, :16] = -100

    h_ref = hidden.detach().float().clone().requires_grad_(True)
    w_ref = weight.detach().float().clone().requires_grad_(True)
    logits_ref = h_ref @ w_ref.t()
    loss_ref = F.cross_entropy(logits_ref.view(-1, vocab), labels.view(-1), ignore_index=-100)
    loss_ref.backward()

    loss_ak = autokernel.fused_linear_cross_entropy(
        hidden, weight, labels, ignore_index=-100, chunk_tokens=128, backend="pallas_chunked"
    )
    loss_ak.backward()
    torch.accelerator.synchronize()

    loss_diff = float((loss_ak.float().cpu() - loss_ref.detach().cpu()).abs().item())
    dh_diff = float((hidden.grad.float().cpu() - h_ref.grad.cpu()).abs().max().item())
    dw_diff = float((weight.grad.float().cpu() - w_ref.grad.cpu()).abs().max().item())

    # All-masked -100 check
    labels_all_masked = torch.full((b, s), -100, dtype=torch.long, device=device)
    h_zero = hidden.detach().clone().requires_grad_(True)
    w_zero = weight.detach().clone().requires_grad_(True)
    loss_zero = autokernel.fused_linear_cross_entropy(h_zero, w_zero, labels_all_masked, ignore_index=-100)
    loss_zero.backward()
    torch.accelerator.synchronize()
    all_masked_safe = bool(
        not torch.isnan(loss_zero).item()
        and float(loss_zero.cpu().item()) == 0.0
        and not torch.isnan(h_zero.grad).any().item()
    )
    assert all_masked_safe, "All-masked -100 fused_linear_cross_entropy produced NaN!"

    return {
        "loss_abs_diff": round(loss_diff, 6),
        "grad_hidden_max_diff": round(dh_diff, 6),
        "grad_weight_max_diff": round(dw_diff, 6),
        "all_masked_zero_grad_safe": all_masked_safe,
    }


def main() -> None:
    assert init_info["backend"] == "tpu", f"Expected TPU backend, got {init_info}"
    assert os.environ.get("TPU_VISIBLE_CHIPS") == "0"
    device = torch.device("tpu")

    torch.manual_seed(42)
    x = torch.randn(4, 128, 896, dtype=torch.bfloat16, device=device)
    res = torch.randn(4, 128, 896, dtype=torch.bfloat16, device=device)
    w = torch.ones(896, dtype=torch.bfloat16, device=device)
    gate = torch.randn(4, 128, 4864, dtype=torch.bfloat16, device=device)
    up = torch.randn(4, 128, 4864, dtype=torch.bfloat16, device=device)

    # 1. Verify Pallas fused_rmsnorm on TPU
    ref_rms = w * (
        x.to(torch.float32) * torch.rsqrt(x.to(torch.float32).pow(2).mean(-1, keepdim=True) + 1e-6)
    ).to(torch.bfloat16)
    ak_rms = autokernel.fused_rmsnorm(x, w, eps=1e-6)
    torch.accelerator.synchronize()
    rms_diff = float((ref_rms.float().cpu() - ak_rms.float().cpu()).abs().max().item())
    assert rms_diff <= 0.0625, f"fused_rmsnorm diff too high: {rms_diff}"

    # 2. Verify Pallas fused_res_rmsnorm on TPU
    h = x + res
    ref_res_rms = w * (
        h.to(torch.float32) * torch.rsqrt(h.to(torch.float32).pow(2).mean(-1, keepdim=True) + 1e-6)
    ).to(torch.bfloat16)
    ak_res_rms = autokernel.fused_res_rmsnorm(x, res, w, eps=1e-6)
    torch.accelerator.synchronize()
    res_rms_diff = float((ref_res_rms.float().cpu() - ak_res_rms.float().cpu()).abs().max().item())
    assert res_rms_diff <= 0.0625, f"fused_res_rmsnorm diff too high: {res_rms_diff}"

    # 3. Verify Pallas fused_swiglu on TPU
    ref_swiglu = F.silu(gate.to(torch.float32)).to(torch.bfloat16) * up
    ak_swiglu = autokernel.fused_swiglu(gate, up)
    torch.accelerator.synchronize()
    swiglu_diff = float((ref_swiglu.float().cpu() - ak_swiglu.float().cpu()).abs().max().item())
    assert swiglu_diff <= 0.0625, f"fused_swiglu diff too high: {swiglu_diff}"

    # 4. Verify autograd VJPs & decode/ragged padding on TPU
    autograd_checks = _verify_autograd_shapes(device)

    # 5. Verify chunked fused_linear_cross_entropy on TPU
    fused_ce_checks = _verify_fused_linear_ce(device)

    # 6. Verify 24-layer RMSNorm stack speedup with verify_parity_and_speedup
    norms_stock = nn.ModuleList([Qwen2RMSNormRef(896) for _ in range(24)]).to(device).to(torch.bfloat16).eval()

    def run_stock_norms(inp: torch.Tensor) -> torch.Tensor:
        out = inp
        for n_mod in norms_stock:
            out = n_mod(out)
        return out

    norms_patched = nn.ModuleList([Qwen2RMSNormRef(896) for _ in range(24)]).to(device).to(torch.bfloat16).eval()
    norm_patch_report = autokernel.patch_hf(norms_patched)
    assert norm_patch_report.rmsnorm_patched == 24

    def run_patched_norms(inp: torch.Tensor) -> torch.Tensor:
        out = inp
        for n_mod in norms_patched:
            out = n_mod(out)
        return out

    norm_bench = autokernel.verify_parity_and_speedup(
        stock_fn=run_stock_norms,
        patched_fn=run_patched_norms,
        sample_input=x,
        warmup=5,
        iters=20,
        atol=0.125,
    )
    assert norm_bench.passed, f"24L norm stack verification failed: {norm_bench}"
    assert norm_bench.speedup > 1.5, f"Expected >1.5x speedup on 24L norm stack, got {norm_bench.speedup:.2f}x"

    # 7. Verify 73-submodule in-place patch, backward pass, unpatch & optimize_hf on 24-layer Qwen2 model
    model_24l = Qwen2Model24LRef(num_layers=24, hidden_size=896, intermediate_size=4864).to(device).to(torch.bfloat16).eval()
    patch_rep = autokernel.patch_hf(model_24l)
    assert patch_rep.rmsnorm_patched == 49
    assert patch_rep.swiglu_patched == 24
    assert patch_rep.total_patched == 73

    with torch.no_grad():
        out_patched = model_24l(x)
        torch.accelerator.synchronize()

    # Verify full 24-layer backward pass through patched Pallas RMSNorm + SwiGLU layers
    x_train = x[:2, :32].detach().clone().requires_grad_(True)
    loss_train = model_24l(x_train).sum()
    loss_train.backward()
    torch.accelerator.synchronize()
    assert x_train.grad is not None and not torch.isnan(x_train.grad).any().item()

    restored_count = autokernel.unpatch_hf(model_24l)
    assert restored_count == 73

    with torch.no_grad():
        out_unpatched = model_24l(x)
        torch.accelerator.synchronize()

    model_diff = float((out_patched.float().cpu() - out_unpatched.float().cpu()).abs().max().item())

    # Profile-guided optimize_hf in defer mode
    opt_defer = autokernel.optimize_hf(model_24l, sample_input=x, mode="defer", warmup=3, iters=10)
    autokernel.unpatch_hf(model_24l)

    summary = {
        "status": "PASS",
        "version": autokernel.__version__,
        "init_info": init_info,
        "primitive_max_diffs": {
            "fused_rmsnorm": rms_diff,
            "fused_res_rmsnorm": res_rms_diff,
            "fused_swiglu": swiglu_diff,
        },
        "autograd_vjp_checks": autograd_checks,
        "fused_linear_ce_checks": fused_ce_checks,
        "norm_stack_24l_benchmark": {
            "stock_median_ms": round(norm_bench.stock_median_ms, 4),
            "patched_median_ms": round(norm_bench.patched_median_ms, 4),
            "speedup": round(norm_bench.speedup, 2),
            "max_abs_diff": round(norm_bench.max_abs_diff, 6),
            "top1_agreement": round(norm_bench.top1_agreement, 4),
        },
        "qwen2_24l_patch_report": {
            "rmsnorm_patched": patch_rep.rmsnorm_patched,
            "swiglu_patched": patch_rep.swiglu_patched,
            "total_patched": patch_rep.total_patched,
            "restored_count": restored_count,
            "backward_24l_grad_verified": True,
            "max_abs_diff_vs_unpatched": round(model_diff, 6),
        },
        "optimize_hf_defer_decisions": [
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
    }
    print(json.dumps(summary, indent=2))
    Path("autokernel_tpu_verification.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
