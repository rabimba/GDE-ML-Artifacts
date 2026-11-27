"""Profile-guided selective fusion cost-model (`optimize_hf`) and parity/latency verification."""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass, field
from typing import Callable

import torch
import torch.nn as nn

from .hlo_selector import HloOpSignature, plan_outer_search
from .patcher import PatchReport, _is_swiglu_mlp_candidate, patch_hf, unpatch_hf


@dataclass(frozen=True)
class BenchmarkReport:
    """Latency and numerical parity summary produced by `verify_parity_and_speedup`."""

    stock_median_ms: float
    patched_median_ms: float
    speedup: float
    max_abs_diff: float
    top1_agreement: float
    passed: bool


@dataclass(frozen=True)
class OptimizationDecision:
    """Per-submodule-class profile-guided fusion decision made by `optimize_hf`."""

    target: str
    applied: bool
    baseline_ms: float
    candidate_ms: float
    speedup: float
    max_abs_diff: float
    reason: str


@dataclass(frozen=True)
class OptimizationReport:
    """Summary returned by `optimize_hf` across candidate kernel swaps."""

    mode: str
    decisions: list[OptimizationDecision] = field(default_factory=list)
    patch_report: PatchReport = field(default_factory=lambda: PatchReport(0, 0, []))
    final_benchmark: BenchmarkReport | None = None

    @property
    def baseline_ms(self) -> float:
        if self.final_benchmark is not None:
            return self.final_benchmark.stock_median_ms
        return self.decisions[0].baseline_ms if self.decisions else 0.0

    @property
    def optimized_ms(self) -> float:
        if self.final_benchmark is not None:
            return self.final_benchmark.patched_median_ms
        return self.baseline_ms

    @property
    def total_speedup(self) -> float:
        if self.final_benchmark is not None:
            return self.final_benchmark.speedup
        return 1.0


def _sync_device(tensor: torch.Tensor) -> None:
    if tensor.device.type == "tpu":
        torch.accelerator.synchronize()


def _extract_tensor(out: object) -> torch.Tensor:
    if isinstance(out, torch.Tensor):
        return out
    if hasattr(out, "logits") and isinstance(getattr(out, "logits"), torch.Tensor):
        return getattr(out, "logits")
    if isinstance(out, (tuple, list)) and len(out) > 0 and isinstance(out[0], torch.Tensor):
        return out[0]
    raise TypeError(f"Expected Tensor or ModelOutput with .logits, got {type(out)}")


def _measure_runner(
    fn: Callable[[torch.Tensor], torch.Tensor],
    sample_input: torch.Tensor,
    warmup: int,
    iters: int,
) -> tuple[torch.Tensor, float]:
    warmup = max(1, warmup)
    iters = max(1, iters)
    with torch.no_grad():
        for _ in range(warmup):
            out = _extract_tensor(fn(sample_input))
            _sync_device(out)
        times: list[float] = []
        for _ in range(iters):
            t0 = time.perf_counter()
            out = _extract_tensor(fn(sample_input))
            _sync_device(out)
            times.append((time.perf_counter() - t0) * 1000.0)
    return out.detach().to(torch.float32).cpu(), float(statistics.median(times))


def _compare_measured(
    stock_f32: torch.Tensor,
    stock_med: float,
    patched_f32: torch.Tensor,
    patched_med: float,
    atol: float,
    min_top1_agreement: float,
) -> BenchmarkReport:
    max_diff = float((stock_f32 - patched_f32).abs().max().item())
    if stock_f32.ndim >= 2:
        top1_agree = float((stock_f32.argmax(dim=-1) == patched_f32.argmax(dim=-1)).to(torch.float32).mean().item())
    else:
        top1_agree = 1.0 if max_diff <= atol else 0.0
    speedup = stock_med / max(patched_med, 1e-9)
    passed = (max_diff <= atol) and (top1_agree >= min_top1_agreement)
    return BenchmarkReport(
        stock_median_ms=stock_med,
        patched_median_ms=patched_med,
        speedup=speedup,
        max_abs_diff=max_diff,
        top1_agreement=top1_agree,
        passed=passed,
    )


def verify_parity_and_speedup(
    stock_fn: Callable[[torch.Tensor], torch.Tensor],
    patched_fn: Callable[[torch.Tensor], torch.Tensor],
    sample_input: torch.Tensor,
    warmup: int = 3,
    iters: int = 10,
    atol: float = 0.125,
    min_top1_agreement: float = 0.99,
) -> BenchmarkReport:
    """Benchmark `stock_fn` vs `patched_fn` and verify numerical parity and top-1 token agreement."""
    s_f32, stock_med = _measure_runner(stock_fn, sample_input, warmup=warmup, iters=iters)
    p_f32, patched_med = _measure_runner(patched_fn, sample_input, warmup=warmup, iters=iters)
    return _compare_measured(
        s_f32,
        stock_med,
        p_f32,
        patched_med,
        atol=atol,
        min_top1_agreement=min_top1_agreement,
    )


def _make_runner(model: nn.Module, mode: str, device_type: str) -> Callable[[torch.Tensor], torch.Tensor]:
    def _raw(inp: torch.Tensor) -> torch.Tensor:
        return _extract_tensor(model(inp))

    if mode == "compile" and device_type == "tpu":
        # Enforce dynamic=False so jax_op fake kernels never receive symbolic SymInt dimensions
        compiled = torch.compile(_raw, backend="tpu", dynamic=False)
        return compiled
    return _raw


def _rejection_reason(
    bench: BenchmarkReport,
    min_speedup: float,
    mode: str,
    atol: float,
    min_top1_agreement: float,
    epilogue_hint: bool = False,
) -> str:
    if bench.max_abs_diff > atol:
        return f"Rejected (parity diff {bench.max_abs_diff:.4f} > atol={atol})"
    if bench.top1_agreement < min_top1_agreement:
        return f"Rejected (top1_agreement {bench.top1_agreement:.4f} < {min_top1_agreement})"
    suffix = "; XLA epilogue fusion faster" if epilogue_hint else ""
    return f"Rejected ({bench.speedup:.2f}x < {min_speedup:.2f}x threshold in mode={mode}{suffix})"


def optimize_hf(
    model: nn.Module,
    sample_input: torch.Tensor,
    mode: str = "defer",
    min_speedup: float = 1.03,
    warmup: int = 3,
    iters: int = 10,
    atol: float = 0.25,
    min_top1_agreement: float = 0.95,
) -> OptimizationReport:
    """Profile-guided selective patcher: tests RMSNorm and SwiGLU swaps independently under `mode` (`"defer"` or `"compile"`).

    Commits only submodule classes whose measured speedup >= `min_speedup` and numerical parity passes;
    automatically rolls back any candidate that loses to the baseline compiler/runtime.
    """
    if mode not in ("defer", "compile", "eager"):
        raise ValueError(f"Unsupported mode={mode!r}; expected 'defer', 'compile', or 'eager'")

    unpatch_hf(model)
    device_type = sample_input.device.type
    decisions: list[OptimizationDecision] = []
    kept_rmsnorm = False
    kept_swiglu = False
    all_patched_paths: list[str] = []
    rmsnorm_count = 0
    swiglu_count = 0

    # Measure unpatched baseline BEFORE mutating model in-place
    orig_runner = _make_runner(model, mode=mode, device_type=device_type)
    orig_f32, orig_med = _measure_runner(orig_runner, sample_input, warmup=warmup, iters=iters)
    cur_f32, cur_med = orig_f32, orig_med

    # 1. Evaluate RMSNorm candidate
    rep_rms = patch_hf(model, patch_rmsnorm=True, patch_swiglu=False)
    if rep_rms.rmsnorm_patched > 0:
        cand_runner = _make_runner(model, mode=mode, device_type=device_type)
        rms_f32, rms_med = _measure_runner(cand_runner, sample_input, warmup=warmup, iters=iters)
        bench_rms = _compare_measured(
            cur_f32,
            cur_med,
            rms_f32,
            rms_med,
            atol=atol,
            min_top1_agreement=min_top1_agreement,
        )
        if bench_rms.passed and bench_rms.speedup >= min_speedup:
            kept_rmsnorm = True
            rmsnorm_count = rep_rms.rmsnorm_patched
            all_patched_paths.extend(rep_rms.patched_paths)
            cur_f32, cur_med = rms_f32, rms_med
            decisions.append(
                OptimizationDecision(
                    target="rmsnorm",
                    applied=True,
                    baseline_ms=bench_rms.stock_median_ms,
                    candidate_ms=bench_rms.patched_median_ms,
                    speedup=bench_rms.speedup,
                    max_abs_diff=bench_rms.max_abs_diff,
                    reason=f"Accepted ({bench_rms.speedup:.2f}x >= {min_speedup:.2f}x threshold in mode={mode})",
                )
            )
        else:
            unpatch_hf(model, unpatch_rmsnorm=True, unpatch_swiglu=False)
            decisions.append(
                OptimizationDecision(
                    target="rmsnorm",
                    applied=False,
                    baseline_ms=bench_rms.stock_median_ms,
                    candidate_ms=bench_rms.patched_median_ms,
                    speedup=bench_rms.speedup,
                    max_abs_diff=bench_rms.max_abs_diff,
                    reason=_rejection_reason(
                        bench_rms,
                        min_speedup=min_speedup,
                        mode=mode,
                        atol=atol,
                        min_top1_agreement=min_top1_agreement,
                        epilogue_hint=False,
                    ),
                )
            )

    # 2. Evaluate SwiGLU candidate on top of current kept state (gated by HLO outer epilogue rule in compile mode)
    swi_candidates = sum(1 for m in model.modules() if _is_swiglu_mlp_candidate(m))
    if swi_candidates > 0 and mode == "compile":
        outer_plan = plan_outer_search(
            [
                HloOpSignature(
                    op_family="mlp_gated",
                    active_share_pct=45.0,
                    is_koutput_fused=True,
                    op_count=swi_candidates * 3,
                    module_count=swi_candidates,
                    phase="prefill",
                )
            ],
            model_name=model.__class__.__name__,
            phase="prefill",
            mode="compile",
        )
        mlp_cand = outer_plan.candidates[0]
        if mlp_cand.action == "prune_epilogue":
            decisions.append(
                OptimizationDecision(
                    target="swiglu",
                    applied=False,
                    baseline_ms=cur_med,
                    candidate_ms=cur_med,
                    speedup=1.0,
                    max_abs_diff=0.0,
                    reason=f"{mlp_cand.action}: {mlp_cand.reason}",
                )
            )
            swi_candidates = 0

    rep_swi = patch_hf(model, patch_rmsnorm=False, patch_swiglu=True) if swi_candidates > 0 else PatchReport(0, 0, [])
    if rep_swi.swiglu_patched > 0:
        cand_swi_runner = _make_runner(model, mode=mode, device_type=device_type)
        swi_f32, swi_med = _measure_runner(cand_swi_runner, sample_input, warmup=warmup, iters=iters)
        bench_swi = _compare_measured(
            cur_f32,
            cur_med,
            swi_f32,
            swi_med,
            atol=atol,
            min_top1_agreement=min_top1_agreement,
        )
        if bench_swi.passed and bench_swi.speedup >= min_speedup:
            kept_swiglu = True
            swiglu_count = rep_swi.swiglu_patched
            all_patched_paths.extend(rep_swi.patched_paths)
            cur_f32, cur_med = swi_f32, swi_med
            decisions.append(
                OptimizationDecision(
                    target="swiglu",
                    applied=True,
                    baseline_ms=bench_swi.stock_median_ms,
                    candidate_ms=bench_swi.patched_median_ms,
                    speedup=bench_swi.speedup,
                    max_abs_diff=bench_swi.max_abs_diff,
                    reason=f"Accepted ({bench_swi.speedup:.2f}x >= {min_speedup:.2f}x threshold in mode={mode})",
                )
            )
        else:
            unpatch_hf(model, unpatch_rmsnorm=False, unpatch_swiglu=True)
            decisions.append(
                OptimizationDecision(
                    target="swiglu",
                    applied=False,
                    baseline_ms=bench_swi.stock_median_ms,
                    candidate_ms=bench_swi.patched_median_ms,
                    speedup=bench_swi.speedup,
                    max_abs_diff=bench_swi.max_abs_diff,
                    reason=_rejection_reason(
                        bench_swi,
                        min_speedup=min_speedup,
                        mode=mode,
                        atol=atol,
                        min_top1_agreement=min_top1_agreement,
                        epilogue_hint=True,
                    ),
                )
            )

    final_patch_report = PatchReport(
        rmsnorm_patched=rmsnorm_count if kept_rmsnorm else 0,
        swiglu_patched=swiglu_count if kept_swiglu else 0,
        patched_paths=all_patched_paths,
    )
    final_bench = _compare_measured(
        orig_f32,
        orig_med,
        cur_f32,
        cur_med,
        atol=atol,
        min_top1_agreement=min_top1_agreement,
    )
    return OptimizationReport(
        mode=mode,
        decisions=decisions,
        patch_report=final_patch_report,
        final_benchmark=final_bench,
    )
