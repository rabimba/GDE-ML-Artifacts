"""Tests for the reusable `autokernel` library (TPU Pallas kernel fusion & HF model patcher)."""

from __future__ import annotations

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytest

import autokernel
from autokernel import (
    BenchmarkReport,
    PallasRMSNorm,
    PallasSwiGLUMLP,
    PatchReport,
    fused_res_rmsnorm,
    fused_rmsnorm,
    fused_swiglu,
    init_tpu,
    patch_hf,
    solve_tile_size,
    unpatch_hf,
    verify_parity_and_speedup,
)
from autokernel.runtime import pad_rows_to_multiple
from autokernel.ops import (
    _PALLAS_OP_CACHE,
    _get_or_register_pallas_res_rmsnorm,
    _get_or_register_pallas_rmsnorm,
    _get_or_register_pallas_swiglu,
    fused_linear_cross_entropy,
)
from autokernel.patcher import PallasFusedLMHeadCE
from autokernel.selector import OptimizationDecision, OptimizationReport, optimize_hf


class _DummyRMSNorm(nn.Module):
    """Mimics Hugging Face Qwen2RMSNorm / LlamaRMSNorm."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.linspace(0.8, 1.2, hidden_size))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f32 = x.to(torch.float32)
        var = x_f32.pow(2).mean(-1, keepdim=True)
        normed = x_f32 * torch.rsqrt(var + self.variance_epsilon)
        return self.weight * normed.to(orig_dtype)


class _DummySwiGLUMLP(nn.Module):
    """Mimics Hugging Face Qwen2MLP / LlamaMLP."""

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _DummyDecoderLayer(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.input_layernorm = _DummyRMSNorm(hidden_size)
        self.post_attention_layernorm = _DummyRMSNorm(hidden_size)
        self.mlp = _DummySwiGLUMLP(hidden_size, intermediate_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x + self.input_layernorm(x)
        h = h + self.mlp(self.post_attention_layernorm(h))
        return h


class _DummyCausalLM(nn.Module):
    def __init__(self, num_layers: int = 4, hidden_size: int = 64, intermediate_size: int = 128) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [_DummyDecoderLayer(hidden_size, intermediate_size) for _ in range(num_layers)]
        )
        self.norm = _DummyRMSNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, 32, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for layer in self.layers:
            h = layer(h)
        h = self.norm(h)
        return self.lm_head(h)


@pytest.mark.parametrize(
    "n_rows,max_tile,expected",
    [
        (2048, 512, 512),
        (768, 512, 256),
        (384, 512, 128),
        (96, 512, 32),
        (17, 512, 1),
    ],
)
def test_solve_tile_size_divides_rows_cleanly(n_rows: int, max_tile: int, expected: int) -> None:
    """Catch Pallas grid division crashes when B*S is not a multiple of a hardcoded tile size."""
    tile = solve_tile_size(n_rows, max_tile=max_tile)
    assert tile == expected
    assert n_rows % tile == 0


def test_pad_rows_to_multiple_decode_and_ragged() -> None:
    """Catch decode (n_rows=1) and ragged (n_rows=13) row-padding bugs."""
    x1 = torch.randn(1, 128, dtype=torch.bfloat16)
    padded1, orig1 = pad_rows_to_multiple(x1, multiple=8)
    assert orig1 == 1 and padded1.shape == (8, 128)
    assert torch.equal(padded1[:1], x1)
    assert (padded1[1:] == 0).all()

    x13 = torch.randn(13, 256, dtype=torch.bfloat16)
    padded13, orig13 = pad_rows_to_multiple(x13, multiple=8)
    assert orig13 == 13 and padded13.shape == (16, 256)
    assert torch.equal(padded13[:13], x13)
    assert (padded13[13:] == 0).all()

    x16 = torch.randn(16, 128, dtype=torch.bfloat16)
    padded16, orig16 = pad_rows_to_multiple(x16, multiple=8)
    assert orig16 == 16 and padded16 is x16



def test_init_tpu_sets_single_chip_isolation_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Catch multi-chip /dev/vfio lock collisions caused by stale TPU_VISIBLE_DEVICES."""
    monkeypatch.setenv("TPU_VISIBLE_DEVICES", "0,1,2,3")
    info = init_tpu(chip=0, defer_and_fuse=True)
    assert os.environ.get("TPU_VISIBLE_CHIPS") == "0"
    assert os.environ.get("TPU_CHIPS_PER_HOST_BOUNDS") == "1,1,1"
    assert "TPU_VISIBLE_DEVICES" not in os.environ
    assert os.environ.get("TORCH_TPU_DEFER_AND_FUSE") == "1"
    assert info["chip"] == "0"


def test_fused_primitives_match_exact_math() -> None:
    """Catch numerical regressions in fused_rmsnorm, fused_res_rmsnorm, and fused_swiglu."""
    torch.manual_seed(0)
    x = torch.randn(2, 16, 64, dtype=torch.float32)
    res = torch.randn(2, 16, 64, dtype=torch.float32)
    w = torch.linspace(0.9, 1.1, 64, dtype=torch.float32)

    # Hand-derived RMSNorm
    rms_expected = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
    rms_actual = fused_rmsnorm(x, w, eps=1e-6)
    assert torch.allclose(rms_actual, rms_expected, atol=1e-5)

    # Hand-derived Residual + RMSNorm
    h = x + res
    res_rms_expected = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6) * w
    res_rms_actual = fused_res_rmsnorm(x, res, w, eps=1e-6)
    assert torch.allclose(res_rms_actual, res_rms_expected, atol=1e-5)

    # Hand-derived SwiGLU
    gate = torch.randn(2, 16, 128, dtype=torch.float32)
    up = torch.randn(2, 16, 128, dtype=torch.float32)
    swiglu_expected = (gate * torch.sigmoid(gate)) * up
    swiglu_actual = fused_swiglu(gate, up)
    assert torch.allclose(swiglu_actual, swiglu_expected, atol=1e-5)


def test_patch_hf_replaces_submodules_inplace_without_copying_weights() -> None:
    """Catch missing submodule swaps, broken weight references, or output drift after patch_hf."""
    torch.manual_seed(7)
    model = _DummyCausalLM(num_layers=4, hidden_size=64, intermediate_size=128).eval()
    x = torch.randn(2, 16, 64)

    orig_norm0_weight = model.layers[0].input_layernorm.weight
    orig_gate0_weight = model.layers[0].mlp.gate_proj.weight

    with torch.no_grad():
        baseline_logits = model(x)

    report: PatchReport = patch_hf(model)
    # 4 layers * 2 norms + 1 final norm = 9 RMSNorms; 4 layers * 1 MLP = 4 SwiGLUMLPs -> 13 total
    assert report.rmsnorm_patched == 9
    assert report.swiglu_patched == 4
    assert report.total_patched == 13
    assert isinstance(model.layers[0].input_layernorm, PallasRMSNorm)
    assert isinstance(model.layers[0].mlp, PallasSwiGLUMLP)

    # Verify zero weight copying: underlying Parameter objects must be identical
    assert model.layers[0].input_layernorm.weight is orig_norm0_weight
    assert model.layers[0].mlp.gate_proj.weight is orig_gate0_weight

    with torch.no_grad():
        patched_logits = model(x)

    assert torch.allclose(patched_logits, baseline_logits, atol=1e-5)

    # Verify unpatch_hf restores original module types cleanly
    restored = unpatch_hf(model)
    assert restored == 13
    assert not isinstance(model.layers[0].input_layernorm, PallasRMSNorm)


def test_verify_parity_and_speedup_computes_metrics() -> None:
    """Catch wrong parity or top-1 agreement calculation in BenchmarkReport."""
    torch.manual_seed(11)
    model_a = _DummyCausalLM(num_layers=2, hidden_size=32, intermediate_size=64).eval()
    x = torch.randn(2, 8, 32)

    def run_stock(inp: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return model_a(inp)

    bench: BenchmarkReport = verify_parity_and_speedup(
        stock_fn=run_stock,
        patched_fn=run_stock,
        sample_input=x,
        warmup=1,
        iters=3,
    )
    assert bench.max_abs_diff == 0.0
    assert bench.top1_agreement == 1.0
    assert bench.stock_median_ms > 0.0
    assert bench.patched_median_ms > 0.0
    assert bench.passed is True


def test_pallas_registration_handles_pep563_string_annotations(monkeypatch: pytest.MonkeyPatch) -> None:
    """Catch NameError when torch.tpu.pallas.jax_op calls inspect.signature(fn, eval_str=True)."""
    import inspect
    import sys
    import types

    dummy_jax = types.ModuleType("jax")
    dummy_jax.Array = torch.Tensor  # type: ignore[attr-defined]
    dummy_jnp = types.ModuleType("jax.numpy")
    dummy_jnp.float32 = torch.float32  # type: ignore[attr-defined]
    dummy_pl = types.ModuleType("jax.experimental.pallas")
    dummy_exp = types.ModuleType("jax.experimental")
    dummy_exp.pallas = dummy_pl  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "jax", dummy_jax)
    monkeypatch.setitem(sys.modules, "jax.numpy", dummy_jnp)
    monkeypatch.setitem(sys.modules, "jax.experimental", dummy_exp)
    monkeypatch.setitem(sys.modules, "jax.experimental.pallas", dummy_pl)

    captured_sigs: list[tuple[str, inspect.Signature]] = []
    registered_autograd: list[str] = []

    class _FakeCustomOp:
        def __init__(self, op_name: str, fn):
            self.op_name = op_name
            self.fn = fn

        def register_autograd(self, bwd_fn, setup_context=None):
            assert callable(bwd_fn)
            assert callable(setup_context)
            registered_autograd.append(self.op_name)

        def __call__(self, *args, **kwargs):
            return self.fn(*args, **kwargs)

    def fake_jax_op(name: str, fn):
        assert name.count("::") == 1, f"jax_op name must contain exactly one '::', got {name}"
        sig = inspect.signature(inspect.unwrap(fn), eval_str=True)
        captured_sigs.append((name, sig))
        return _FakeCustomOp(name, fn)

    fake_tpu = types.SimpleNamespace(pallas=types.SimpleNamespace(jax_op=fake_jax_op))
    monkeypatch.setattr(torch, "tpu", fake_tpu, raising=False)
    _PALLAS_OP_CACHE.clear()

    _get_or_register_pallas_rmsnorm(eps=1e-6)
    _get_or_register_pallas_res_rmsnorm(eps=1e-6)
    _get_or_register_pallas_swiglu()

    # 3 forward ops + 3 backward ops = 6 jax_op registrations, 3 register_autograd attachments
    assert len(captured_sigs) == 6
    assert len(registered_autograd) == 3
    _PALLAS_OP_CACHE.clear()


@pytest.mark.parametrize("shape", [(1, 1, 128), (2, 13, 256)])
def test_pallas_kernels_and_registered_autograd_end_to_end(
    monkeypatch: pytest.MonkeyPatch, shape: tuple[int, int, int]
) -> None:
    """Execute the Pallas kernel bodies, BlockSpec tile grids, and register_autograd VJPs on decode & ragged shapes."""
    import sys
    import types
    import autokernel.ops as ops_mod

    class _FakeArray:
        def __init__(self, t: torch.Tensor):
            self.t = t

        @property
        def shape(self) -> tuple[int, ...]:
            return tuple(self.t.shape)

        @property
        def dtype(self) -> torch.dtype:
            return self.t.dtype

        def reshape(self, *dims: int) -> "_FakeArray":
            if len(dims) == 1 and isinstance(dims[0], (tuple, list)):
                dims = tuple(dims[0])
            return _FakeArray(self.t.reshape(*dims))

        def astype(self, dt: torch.dtype) -> "_FakeArray":
            return _FakeArray(self.t.to(dt))

        def __getitem__(self, idx: object) -> "_FakeArray":
            return _FakeArray(self.t[idx])

        def __add__(self, other: object) -> "_FakeArray":
            o = other.t if isinstance(other, _FakeArray) else other
            return _FakeArray(self.t + o)

        __radd__ = __add__

        def __sub__(self, other: object) -> "_FakeArray":
            o = other.t if isinstance(other, _FakeArray) else other
            return _FakeArray(self.t - o)

        def __rsub__(self, other: object) -> "_FakeArray":
            o = other.t if isinstance(other, _FakeArray) else other
            return _FakeArray(o - self.t)

        def __mul__(self, other: object) -> "_FakeArray":
            o = other.t if isinstance(other, _FakeArray) else other
            return _FakeArray(self.t * o)

        def __rmul__(self, other: object) -> "_FakeArray":
            o = other.t if isinstance(other, _FakeArray) else other
            return _FakeArray(o * self.t)

    class _FakeRef:
        def __init__(self, buf: torch.Tensor):
            self.buf = buf
            self.dtype = buf.dtype

        def __getitem__(self, idx: object) -> _FakeArray:
            return _FakeArray(self.buf[idx])

        def __setitem__(self, idx: object, val: object) -> None:
            v = val.t if isinstance(val, _FakeArray) else val
            self.buf[idx] = v.to(self.buf.dtype)

    class _BlockSpec:
        def __init__(self, block_shape: tuple[int, int], index_map):
            self.block_shape = block_shape
            self.index_map = index_map

    class _ShapeDtypeStruct:
        def __init__(self, shape: tuple[int, ...], dtype: torch.dtype):
            self.shape = tuple(shape)
            self.dtype = dtype

    def _pallas_call(kernel_fn, grid, in_specs, out_specs, out_shape):
        multi_out = isinstance(out_shape, list)
        out_shapes = out_shape if multi_out else [out_shape]
        out_spec_list = out_specs if isinstance(out_specs, list) else [out_specs]

        def _runner(*args: _FakeArray):
            outs = [torch.zeros(s.shape, dtype=s.dtype) for s in out_shapes]
            for i in range(grid[0]):
                in_refs = []
                for arg, spec in zip(args, in_specs):
                    idxs = spec.index_map(i)
                    slices = tuple(slice(b * s, (b + 1) * s) for b, s in zip(idxs, spec.block_shape))
                    in_refs.append(_FakeRef(arg.t[slices]))
                out_refs = []
                for out_t, spec in zip(outs, out_spec_list):
                    idxs = spec.index_map(i)
                    slices = tuple(slice(b * s, (b + 1) * s) for b, s in zip(idxs, spec.block_shape))
                    out_refs.append(_FakeRef(out_t[slices]))
                kernel_fn(*in_refs, *out_refs)
            wrapped = [_FakeArray(o) for o in outs]
            return tuple(wrapped) if multi_out else wrapped[0]

        return _runner

    dummy_jax = types.ModuleType("jax")
    dummy_jax.Array = _FakeArray  # type: ignore[attr-defined]
    dummy_jax.ShapeDtypeStruct = _ShapeDtypeStruct  # type: ignore[attr-defined]
    dummy_jax.lax = types.SimpleNamespace(  # type: ignore[attr-defined]
        rsqrt=lambda a: _FakeArray(torch.rsqrt(a.t)),
        logistic=lambda a: _FakeArray(torch.sigmoid(a.t)),
    )
    dummy_jnp = types.ModuleType("jax.numpy")
    dummy_jnp.float32 = torch.float32  # type: ignore[attr-defined]
    dummy_jnp.mean = lambda a, axis=-1, keepdims=False: _FakeArray(  # type: ignore[attr-defined]
        torch.mean(a.t, dim=axis, keepdim=keepdims)
    )
    dummy_jnp.sum = lambda a, axis=0: _FakeArray(torch.sum(a.t, dim=axis))  # type: ignore[attr-defined]
    dummy_pl = types.ModuleType("jax.experimental.pallas")
    dummy_pl.BlockSpec = _BlockSpec  # type: ignore[attr-defined]
    dummy_pl.pallas_call = _pallas_call  # type: ignore[attr-defined]
    dummy_exp = types.ModuleType("jax.experimental")
    dummy_exp.pallas = dummy_pl  # type: ignore[attr-defined]
    dummy_jax.numpy = dummy_jnp  # type: ignore[attr-defined]
    dummy_jax.experimental = dummy_exp  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "jax", dummy_jax)
    monkeypatch.setitem(sys.modules, "jax.numpy", dummy_jnp)
    monkeypatch.setitem(sys.modules, "jax.experimental", dummy_exp)
    monkeypatch.setitem(sys.modules, "jax.experimental.pallas", dummy_pl)

    class _SimJaxOp:
        def __init__(self, name: str, fn):
            self.name = name
            self.fn = fn
            self.bwd_fn = None
            self.setup_ctx = None

        def register_autograd(self, bwd_fn, setup_context=None):
            self.bwd_fn = bwd_fn
            self.setup_ctx = setup_context

        def _invoke_jax(self, *tensors: torch.Tensor):
            res = self.fn(*[_FakeArray(t.detach()) for t in tensors])
            if isinstance(res, tuple):
                return tuple(r.t for r in res)
            return res.t

        def __call__(self, *tensors: torch.Tensor):
            op_self = self
            if op_self.bwd_fn is None:
                return op_self._invoke_jax(*tensors)

            class _BridgeFn(torch.autograd.Function):
                @staticmethod
                def forward(ctx, *inputs):
                    out = op_self._invoke_jax(*inputs)
                    if op_self.setup_ctx is not None:
                        op_self.setup_ctx(ctx, inputs, out)
                    return out

                @staticmethod
                def backward(ctx, grad_out):
                    return op_self.bwd_fn(ctx, grad_out)

            return _BridgeFn.apply(*tensors)

    fake_tpu = types.SimpleNamespace(pallas=types.SimpleNamespace(jax_op=lambda name, fn: _SimJaxOp(name, fn)))
    monkeypatch.setattr(torch, "tpu", fake_tpu, raising=False)
    monkeypatch.setattr(ops_mod, "_has_tpu_pallas", lambda _t: True)
    _PALLAS_OP_CACHE.clear()

    b, s, d = shape
    torch.manual_seed(101)
    x = torch.randn(b, s, d, dtype=torch.bfloat16, requires_grad=True)
    res = torch.randn(b, s, d, dtype=torch.bfloat16, requires_grad=True)
    w = torch.linspace(0.9, 1.1, d, dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn(b, s, d, dtype=torch.bfloat16)

    # 1. Pallas RMSNorm forward + backward with 8-row padding
    x_ref = x.detach().float().clone().requires_grad_(True)
    w_ref = w.detach().float().clone().requires_grad_(True)
    y_ref = w_ref * (x_ref * torch.rsqrt(x_ref.pow(2).mean(-1, keepdim=True) + 1e-6))
    (y_ref * dy.float()).sum().backward()

    y_pallas = fused_rmsnorm(x, w, eps=1e-6)
    (y_pallas * dy).sum().backward()
    assert torch.allclose(y_pallas.float(), y_ref, atol=2e-2, rtol=2e-2)
    assert x.grad is not None and w.grad is not None
    assert torch.allclose(x.grad.float(), x_ref.grad, atol=3e-2, rtol=3e-2)
    assert torch.allclose(w.grad.float(), w_ref.grad, atol=3e-2, rtol=3e-2)

    # 2. Pallas Residual + RMSNorm forward + backward with 8-row padding
    x2 = x.detach().clone().requires_grad_(True)
    r2 = res.detach().clone().requires_grad_(True)
    w2 = w.detach().clone().requires_grad_(True)
    x2_ref = x2.detach().float().clone().requires_grad_(True)
    r2_ref = r2.detach().float().clone().requires_grad_(True)
    w2_ref = w2.detach().float().clone().requires_grad_(True)
    h_ref = x2_ref + r2_ref
    y2_ref = w2_ref * (h_ref * torch.rsqrt(h_ref.pow(2).mean(-1, keepdim=True) + 1e-6))
    (y2_ref * dy.float()).sum().backward()

    y2_pallas = fused_res_rmsnorm(x2, r2, w2, eps=1e-6)
    (y2_pallas * dy).sum().backward()
    assert torch.allclose(y2_pallas.float(), y2_ref, atol=2e-2, rtol=2e-2)
    assert torch.allclose(x2.grad.float(), x2_ref.grad, atol=3e-2, rtol=3e-2)
    assert torch.allclose(r2.grad.float(), r2_ref.grad, atol=3e-2, rtol=3e-2)
    assert torch.allclose(w2.grad.float(), w2_ref.grad, atol=3e-2, rtol=3e-2)

    # 3. Pallas SwiGLU forward + backward with 8-row padding
    g = torch.randn(b, s, d, dtype=torch.bfloat16, requires_grad=True)
    u = torch.randn(b, s, d, dtype=torch.bfloat16, requires_grad=True)
    g_ref = g.detach().float().clone().requires_grad_(True)
    u_ref = u.detach().float().clone().requires_grad_(True)
    y3_ref = F.silu(g_ref) * u_ref
    (y3_ref * dy.float()).sum().backward()

    y3_pallas = fused_swiglu(g, u)
    (y3_pallas * dy).sum().backward()
    assert torch.allclose(y3_pallas.float(), y3_ref, atol=2e-2, rtol=2e-2)
    assert torch.allclose(g.grad.float(), g_ref.grad, atol=3e-2, rtol=3e-2)
    assert torch.allclose(u.grad.float(), u_ref.grad, atol=3e-2, rtol=3e-2)

    _PALLAS_OP_CACHE.clear()


def test_bench_ablation_and_tokamax_suite() -> None:
    """Verify the 4x2 ablation matrix, optimize_hf selector, and fused Linear+CE benchmark harness."""
    from benchmarks.bench_ablation_and_tokamax import run_ablation_suite

    res = run_ablation_suite(
        num_layers=2,
        batch_size=2,
        seq_len=16,
        hidden_size=64,
        intermediate_size=128,
        vocab_size=1024,
        warmup=1,
        iters=2,
    )
    assert res["status"] == "PASS"
    assert set(res["ablation_4x2"].keys()) == {"unpatched", "rmsnorm_only", "swiglu_only", "both_patched"}
    assert res["ablation_4x2"]["unpatched"]["total_patched"] == 0
    assert res["ablation_4x2"]["rmsnorm_only"]["total_patched"] == 5
    assert res["ablation_4x2"]["swiglu_only"]["total_patched"] == 2
    assert res["ablation_4x2"]["both_patched"]["total_patched"] == 7
    assert res["fused_linear_cross_entropy_benchmark"]["logit_buffer_memory_reduction_pct"] > 70.0
    assert res["fused_linear_cross_entropy_benchmark"]["loss_abs_diff"] < 0.05


@pytest.mark.parametrize("shape", [(1, 1, 128), (2, 13, 256), (2, 8, 192)])
def test_ops_autograd_parity_across_decode_ragged_and_unaligned_dims(shape: tuple[int, int, int]) -> None:
    """Verify forward + backward gradients for fused_rmsnorm, fused_res_rmsnorm, and fused_swiglu."""
    torch.manual_seed(19)
    b, s, d = shape

    # 1. fused_rmsnorm backward parity
    x = torch.randn(b, s, d, dtype=torch.float32, requires_grad=True)
    w = torch.linspace(0.85, 1.15, d, dtype=torch.float32, requires_grad=True)
    grad_out = torch.randn(b, s, d, dtype=torch.float32)

    x_ref = x.detach().clone().requires_grad_(True)
    w_ref = w.detach().clone().requires_grad_(True)
    y_ref = w_ref * (x_ref * torch.rsqrt(x_ref.pow(2).mean(-1, keepdim=True) + 1e-6))
    (y_ref * grad_out).sum().backward()

    y_ak = fused_rmsnorm(x, w, eps=1e-6)
    (y_ak * grad_out).sum().backward()

    assert torch.allclose(y_ak, y_ref, atol=1e-5)
    assert x.grad is not None and w.grad is not None
    assert torch.allclose(x.grad, x_ref.grad, atol=1e-4)
    assert torch.allclose(w.grad, w_ref.grad, atol=1e-4)

    # 2. fused_res_rmsnorm backward parity
    x2 = torch.randn(b, s, d, dtype=torch.float32, requires_grad=True)
    r2 = torch.randn(b, s, d, dtype=torch.float32, requires_grad=True)
    w2 = torch.linspace(0.9, 1.1, d, dtype=torch.float32, requires_grad=True)

    x2_ref = x2.detach().clone().requires_grad_(True)
    r2_ref = r2.detach().clone().requires_grad_(True)
    w2_ref = w2.detach().clone().requires_grad_(True)
    h_ref = x2_ref + r2_ref
    y2_ref = w2_ref * (h_ref * torch.rsqrt(h_ref.pow(2).mean(-1, keepdim=True) + 1e-6))
    (y2_ref * grad_out).sum().backward()

    y2_ak = fused_res_rmsnorm(x2, r2, w2, eps=1e-6)
    (y2_ak * grad_out).sum().backward()

    assert torch.allclose(y2_ak, y2_ref, atol=1e-5)
    assert torch.allclose(x2.grad, x2_ref.grad, atol=1e-4)
    assert torch.allclose(r2.grad, r2_ref.grad, atol=1e-4)
    assert torch.allclose(w2.grad, w2_ref.grad, atol=1e-4)

    # 3. fused_swiglu backward parity
    gate = torch.randn(b, s, d, dtype=torch.float32, requires_grad=True)
    up = torch.randn(b, s, d, dtype=torch.float32, requires_grad=True)
    gate_ref = gate.detach().clone().requires_grad_(True)
    up_ref = up.detach().clone().requires_grad_(True)

    y3_ref = F.silu(gate_ref) * up_ref
    (y3_ref * grad_out).sum().backward()

    y3_ak = fused_swiglu(gate, up)
    (y3_ak * grad_out).sum().backward()

    assert torch.allclose(y3_ak, y3_ref, atol=1e-5)
    assert torch.allclose(gate.grad, gate_ref.grad, atol=1e-4)
    assert torch.allclose(up.grad, up_ref.grad, atol=1e-4)


def test_fused_linear_ce_ignore_index_and_all_masked() -> None:
    """Verify chunked fused_linear_cross_entropy matches exact float32 CE and handles all -100 labels safely."""
    torch.manual_seed(23)
    b, s, h_dim, vocab = 3, 16, 128, 256
    hidden = torch.randn(b, s, h_dim, dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(vocab, h_dim, dtype=torch.bfloat16, requires_grad=True)
    labels = torch.randint(0, vocab, (b, s), dtype=torch.long)
    # Mask first 5 prompt tokens per sequence with -100
    labels[:, :5] = -100

    hidden_ref = hidden.detach().clone().requires_grad_(True)
    weight_ref = weight.detach().clone().requires_grad_(True)
    logits_ref = hidden_ref.float() @ weight_ref.float().t()
    loss_ref = F.cross_entropy(logits_ref.view(-1, vocab), labels.view(-1), ignore_index=-100)
    loss_ref.backward()

    loss_ak = fused_linear_cross_entropy(
        hidden, weight, labels, ignore_index=-100, chunk_tokens=16, backend="pallas_chunked"
    )
    loss_ak.backward()

    assert torch.allclose(loss_ak.float(), loss_ref.float(), atol=2e-2)
    assert hidden.grad is not None and weight.grad is not None
    assert torch.allclose(hidden.grad.float(), hidden_ref.grad.float(), atol=5e-2, rtol=5e-2)
    assert torch.allclose(weight.grad.float(), weight_ref.grad.float(), atol=5e-2, rtol=5e-2)

    # All-masked -100 batch must return 0.0 with zero (non-NaN) gradients (Review Focus #1)
    hidden_empty = torch.randn(2, 8, h_dim, dtype=torch.bfloat16, requires_grad=True)
    weight_empty = torch.randn(vocab, h_dim, dtype=torch.bfloat16, requires_grad=True)
    labels_empty = torch.full((2, 8), -100, dtype=torch.long)
    loss_empty = fused_linear_cross_entropy(hidden_empty, weight_empty, labels_empty, ignore_index=-100)
    loss_empty.backward()

    assert not torch.isnan(loss_empty)
    assert loss_empty.item() == 0.0
    assert hidden_empty.grad is not None and not torch.isnan(hidden_empty.grad).any()
    assert weight_empty.grad is not None and not torch.isnan(weight_empty.grad).any()
    assert (hidden_empty.grad == 0).all()
    assert (weight_empty.grad == 0).all()


def test_patched_hf_model_supports_backward_and_fused_lm_head_ce() -> None:
    """Verify a patched HF model can run forward + backward training with PallasRMSNorm, PallasSwiGLUMLP, and PallasFusedLMHeadCE."""
    torch.manual_seed(31)
    model = _DummyCausalLM(num_layers=2, hidden_size=128, intermediate_size=256)
    patch_rep = patch_hf(model)
    assert patch_rep.total_patched == 7  # 5 norms + 2 MLPs

    fused_ce = PallasFusedLMHeadCE(model.lm_head, ignore_index=-100)
    x = torch.randn(2, 8, 128, requires_grad=True)
    labels = torch.randint(0, 32, (2, 8), dtype=torch.long)
    labels[:, :2] = -100

    # Walk hidden states through patched layers + norm, then compute fused LM head CE
    h = x
    for layer in model.layers:
        h = layer(h)
    h = model.norm(h)
    loss = fused_ce(h, labels)
    loss.backward()

    assert not torch.isnan(loss)
    assert x.grad is not None and not torch.isnan(x.grad).any()
    assert model.layers[0].input_layernorm.weight.grad is not None
    assert model.layers[0].mlp.gate_proj.weight.grad is not None
    assert model.lm_head.weight.grad is not None


def test_optimize_hf_cost_model_gates_decisions_and_rolls_back_losers() -> None:
    """Verify optimize_hf keeps winning submodule classes and automatically unpatches losing ones."""
    torch.manual_seed(41)
    model = _DummyCausalLM(num_layers=2, hidden_size=64, intermediate_size=128).eval()
    x = torch.randn(2, 8, 64)

    # Set an impossibly high min_speedup threshold (e.g. 100.0x) so every candidate is rejected and rolled back
    rep_strict: OptimizationReport = optimize_hf(
        model,
        sample_input=x,
        mode="defer",
        min_speedup=100.0,
        warmup=1,
        iters=2,
    )
    assert isinstance(rep_strict, OptimizationReport)
    assert len(rep_strict.decisions) == 2
    assert all(not d.applied for d in rep_strict.decisions)
    assert rep_strict.patch_report.total_patched == 0
    assert not isinstance(model.layers[0].input_layernorm, PallasRMSNorm)
    assert not isinstance(model.layers[0].mlp, PallasSwiGLUMLP)

    # Now set min_speedup=0.01 so parity-passing candidates are accepted
    rep_accept: OptimizationReport = optimize_hf(
        model,
        sample_input=x,
        mode="defer",
        min_speedup=0.01,
        warmup=1,
        iters=2,
    )
    assert all(d.applied for d in rep_accept.decisions)
    assert rep_accept.patch_report.total_patched == 7
    assert isinstance(model.layers[0].input_layernorm, PallasRMSNorm)
    assert isinstance(model.layers[0].mlp, PallasSwiGLUMLP)
    unpatch_hf(model)


class _DummyGemma4RMSNorm(nn.Module):
    """Exact mirror of transformers 5.17.0 Gemma4RMSNorm (scaled and unscaled v_norm)."""

    def __init__(self, dim: int, eps: float = 1e-6, with_scale: bool = True) -> None:
        super().__init__()
        self.eps = eps
        self.with_scale = with_scale
        if self.with_scale:
            self.weight = nn.Parameter(torch.linspace(0.9, 1.1, dim))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        x_f32 = hidden_states.float()
        ms = x_f32.pow(2).mean(-1, keepdim=True) + self.eps
        out = x_f32 * torch.pow(ms, -0.5)
        if self.with_scale:
            out = out * self.weight.float()
        return out.type_as(hidden_states)


class _DummyGemma4TextMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.act_fn = nn.GELU(approximate="tanh")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class _DummyGemma4Model(nn.Module):
    def __init__(self, hidden_size: int = 128, intermediate_size: int = 256) -> None:
        super().__init__()
        self.embed_tokens_per_layer = nn.Embedding(64, 32)
        self.input_layernorm = _DummyGemma4RMSNorm(hidden_size, with_scale=True)
        self.v_norm = _DummyGemma4RMSNorm(hidden_size, with_scale=False)
        self.mlp = _DummyGemma4TextMLP(hidden_size, intermediate_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_layernorm(x)
        h = self.v_norm(h)
        return self.mlp(h)


def test_gemma4_scaled_unscaled_rmsnorm_geglu_and_freeze_ple() -> None:
    """Verify Gemma4RMSNorm (scaled + unscaled v_norm), GeGLU, and PLE freeze/restore parity."""
    from autokernel import PallasGeGLUMLP, fused_geglu

    torch.manual_seed(55)
    model = _DummyGemma4Model(hidden_size=128, intermediate_size=256).to(torch.bfloat16)
    x = torch.randn(2, 8, 128, dtype=torch.bfloat16, requires_grad=True)

    # 1. Unscaled RMSNorm fwd+bwd parity
    x_u = x.detach().float().clone().requires_grad_(True)
    x_u_ref = x.detach().float().clone().requires_grad_(True)
    dy = torch.randn_like(x_u)
    y_u_ref = x_u_ref * torch.rsqrt(x_u_ref.pow(2).mean(-1, keepdim=True) + 1e-6)
    (y_u_ref * dy).sum().backward()
    y_u = fused_rmsnorm(x_u, None, eps=1e-6)
    (y_u * dy).sum().backward()
    assert torch.allclose(y_u, y_u_ref, atol=1e-5)
    assert torch.allclose(x_u.grad, x_u_ref.grad, atol=1e-4)

    # 2. GeGLU fwd+bwd parity
    g = torch.randn(2, 8, 256, requires_grad=True)
    u = torch.randn(2, 8, 256, requires_grad=True)
    g_ref = g.detach().clone().requires_grad_(True)
    u_ref = u.detach().clone().requires_grad_(True)
    dy_mlp = torch.randn_like(g)
    y_g_ref = F.gelu(g_ref, approximate="tanh") * u_ref
    (y_g_ref * dy_mlp).sum().backward()
    y_g = fused_geglu(g, u)
    (y_g * dy_mlp).sum().backward()
    assert torch.allclose(y_g, y_g_ref, atol=1e-5)
    assert torch.allclose(g.grad, g_ref.grad, atol=1e-4)
    assert torch.allclose(u.grad, u_ref.grad, atol=1e-4)

    # 3. In-place Gemma4 patching + PLE freeze + clean unpatch
    with torch.no_grad():
        base_out = model(x)
    rep = patch_hf(model, patch_rmsnorm=True, patch_swiglu=False, patch_geglu=True, freeze_ple=True)
    assert rep.rmsnorm_patched == 2
    assert rep.unscaled_rmsnorm_patched == 1
    assert rep.geglu_patched == 1
    assert rep.ple_frozen is True
    assert isinstance(model.input_layernorm, PallasRMSNorm) and model.input_layernorm.with_scale is True
    assert isinstance(model.v_norm, PallasRMSNorm) and model.v_norm.with_scale is False
    assert isinstance(model.mlp, PallasGeGLUMLP)
    assert model.embed_tokens_per_layer.weight.requires_grad is False

    with torch.no_grad():
        patched_out = model(x)
    assert torch.allclose(patched_out.float(), base_out.float(), atol=2e-2)

    restored = unpatch_hf(model)
    assert restored == 4  # 2 norms + 1 GeGLU MLP + 1 PLE unfreeze
    assert model.embed_tokens_per_layer.weight.requires_grad is True


def test_softcapped_fused_linear_ce_exact_fwd_and_bwd_parity() -> None:
    """Verify softcapped (cap=30.0) chunked Linear+CE matches exact PyTorch loss and dH/dW gradients."""
    torch.manual_seed(77)
    b, s, h_dim, vocab = 2, 16, 128, 512
    hidden = torch.randn(b, s, h_dim, dtype=torch.float32, requires_grad=True)
    weight = torch.randn(vocab, h_dim, dtype=torch.float32, requires_grad=True)
    labels = torch.randint(0, vocab, (b, s), dtype=torch.long)
    labels[:, :4] = -100

    h_ref = hidden.detach().clone().requires_grad_(True)
    w_ref = weight.detach().clone().requires_grad_(True)
    raw_logits = h_ref @ w_ref.t()
    capped_logits = torch.tanh(raw_logits / 30.0) * 30.0
    loss_ref = F.cross_entropy(capped_logits.view(-1, vocab), labels.view(-1), ignore_index=-100)
    loss_ref.backward()

    loss_ak = fused_linear_cross_entropy(
        hidden,
        weight,
        labels,
        ignore_index=-100,
        chunk_tokens=8,
        backend="pallas_chunked",
        softcap=30.0,
    )
    loss_ak.backward()

    assert torch.allclose(loss_ak, loss_ref, atol=1e-5)
    assert hidden.grad is not None and weight.grad is not None
    assert torch.allclose(hidden.grad, h_ref.grad, atol=1e-4, rtol=1e-4)
    assert torch.allclose(weight.grad, w_ref.grad, atol=1e-4, rtol=1e-4)

    # PallasFusedLMHeadCE wrapper with softcap & logits_to_keep
    lm_head = nn.Linear(h_dim, vocab, bias=False)
    with torch.no_grad():
        lm_head.weight.copy_(weight.detach())
    wrapper = PallasFusedLMHeadCE(lm_head, softcap=30.0, chunk_tokens=8)
    last_logits = wrapper(hidden.detach(), labels=None, logits_to_keep=1)
    assert last_logits.shape == (b, 1, vocab)
    assert torch.allclose(last_logits, capped_logits[:, -1:, :], atol=1e-5)


@pytest.mark.parametrize("n_q,n_kv,q_len,kv_len,head_dim", [(8, 2, 1, 1, 512), (8, 4, 1, 128, 256), (32, 8, 1, 64, 128)])
def test_unpadded_decode_attention_matches_eager_gqa(
    n_q: int, n_kv: int, q_len: int, kv_len: int, head_dim: int
) -> None:
    """Verify zero-copy GQA unpadded_decode_attention matches exact repeat_kv eager attention."""
    from autokernel import unpadded_decode_attention

    torch.manual_seed(91)
    bsz = 4
    q = torch.randn(bsz, n_q, q_len, head_dim, dtype=torch.bfloat16)
    k = torch.randn(bsz, n_kv, kv_len, head_dim, dtype=torch.bfloat16)
    v = torch.randn(bsz, n_kv, kv_len, head_dim, dtype=torch.bfloat16)
    mask = torch.zeros(bsz, 1, q_len, kv_len, dtype=torch.bfloat16)
    if kv_len > 4:
        mask[:, :, :, -4:] = -1e4

    scale = 1.0 if head_dim >= 256 else (head_dim ** -0.5)
    out_ak = unpadded_decode_attention(q, k, v, attention_mask=mask, scaling=scale)

    # Exact repeat_kv fp32-score reference (matching SDPA / FlashAttention contract)
    groups = n_q // n_kv
    k_rep = k.repeat_interleave(groups, dim=1)
    v_rep = v.repeat_interleave(groups, dim=1)
    scores = torch.matmul(q.float(), k_rep.float().transpose(-1, -2)) * scale + mask.float()
    probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
    out_ref = torch.matmul(probs, v_rep).transpose(1, 2).contiguous()

    assert out_ak.shape == (bsz, q_len, n_q, head_dim)
    assert torch.allclose(out_ak.float(), out_ref.float(), atol=2e-2, rtol=2e-2)


def test_hlo_outer_selector_prunes_koutput_mlp_and_prioritizes_real_levers() -> None:
    """Verify Phase 1 H1/H2 outer graph-boundary selector on measured Gemma-4-E2B XProf signatures."""
    from autokernel import HloOpSignature, plan_outer_search

    gemma4_train_sigs = [
        HloOpSignature("mlp_gated", active_share_pct=38.45, is_koutput_fused=True, op_count=105, module_count=35, phase="train"),
        HloOpSignature("lm_head_ce", active_share_pct=13.21, is_koutput_fused=False, op_count=21, module_count=1, hbm_materialization_mib=1536.0, phase="train"),
        HloOpSignature("ple_embedding_bwd", active_share_pct=9.25, is_koutput_fused=False, op_count=4, module_count=1, hbm_materialization_mib=4480.0, phase="train"),
        HloOpSignature("rmsnorm", active_share_pct=8.57, is_koutput_fused=False, op_count=1987, module_count=242, phase="train"),
    ]
    plan_train = plan_outer_search(gemma4_train_sigs, model_name="google/gemma-4-E2B-it", phase="train", mode="compile")
    assert plan_train.pruned_epilogue_targets == ["mlp_gated"]
    assert set(plan_train.selected_targets) == {"lm_head_ce", "ple_embedding_bwd", "rmsnorm"}
    assert plan_train.selected_targets[0] == "ple_embedding_bwd" or plan_train.selected_targets[0] == "lm_head_ce"

    gemma4_decode_sigs = [
        HloOpSignature("mlp_gated", active_share_pct=43.11, is_koutput_fused=True, op_count=70, module_count=35, phase="decode"),
        HloOpSignature("decode_sdpa", active_share_pct=35.42, is_koutput_fused=False, op_count=65, module_count=35, padding_waste_ratio=128.0, phase="decode"),
        HloOpSignature("rmsnorm", active_share_pct=0.80, is_koutput_fused=False, op_count=608, module_count=242, phase="decode"),
    ]
    plan_decode = plan_outer_search(gemma4_decode_sigs, model_name="google/gemma-4-E2B-it", phase="decode", mode="compile")
    assert plan_decode.pruned_epilogue_targets == ["mlp_gated"]
    assert plan_decode.selected_targets == ["decode_sdpa", "rmsnorm"]


def test_hlo_outer_selector_layout_mismatch_gate(tmp_path) -> None:
    """Verify Phase 4A T(8,128)->T(16,128) layout-mismatch gate prunes prefill/train RMSNorm while permitting decode."""
    import json
    from autokernel import HloOpSignature, extract_hlo_signatures_from_xprof, plan_outer_search

    # 1. Explicit tiling_mismatch_ratio=2.0 on train/prefill prunes rmsnorm into pruned_layout_targets
    sigs_train = [
        HloOpSignature("mlp_gated", 38.45, True, 210, 35, phase="train"),
        HloOpSignature("lm_head_ce", 13.21, False, 21, 1, hbm_materialization_mib=1536.0, phase="train"),
        HloOpSignature("ple_embedding_bwd", 9.25, False, 4, 1, hbm_materialization_mib=4480.0, phase="train"),
        HloOpSignature("rmsnorm", 8.57, False, 1987, 242, phase="train", tiling_mismatch_ratio=2.0),
    ]
    plan_train = plan_outer_search(sigs_train, model_name="google/gemma-4-E2B-it", phase="train", mode="compile")
    assert plan_train.pruned_epilogue_targets == ["mlp_gated"]
    assert plan_train.pruned_layout_targets == ["rmsnorm"]
    assert set(plan_train.selected_targets) == {"ple_embedding_bwd", "lm_head_ce"}

    # 2. Decode with N=8 (tiling_mismatch_ratio=1.0) does NOT prune rmsnorm
    sigs_decode = [
        HloOpSignature("decode_sdpa", 35.42, False, 65, 35, padding_waste_ratio=128.0, phase="decode"),
        HloOpSignature("rmsnorm", 4.50, False, 608, 242, phase="decode", tiling_mismatch_ratio=1.0),
    ]
    plan_decode = plan_outer_search(sigs_decode, model_name="google/gemma-4-E2B-it", phase="decode", mode="compile")
    assert plan_decode.pruned_layout_targets == []
    assert set(plan_decode.selected_targets) == {"decode_sdpa", "rmsnorm"}

    # 3. XProf JSON extraction auto-detects T(16,128) layout mismatch
    hlo_json = tmp_path / "hlo_stats.json"
    hlo_json.write_text(
        json.dumps(
            {
                "rows": [
                    {
                        "hlo_op_name": "fusion.10",
                        "category": "loop fusion",
                        "source_info": "modeling_gemma4.py:rmsnorm",
                        "hlo_op_expression": "%fusion.10 = bf16[2048,1536]{1,0:T(16,128)(2,1)} fusion(...)",
                        "total_self_time_us": 850.0,
                    },
                    {
                        "hlo_op_name": "conv.1",
                        "category": "convolution fusion",
                        "source_info": "modeling_gemma4.py:mlp:gate_proj",
                        "hlo_op_expression": "convolution kind=kOutput",
                        "total_self_time_us": 5600.0,
                    },
                ]
            }
        )
    )
    extracted = extract_hlo_signatures_from_xprof(hlo_json, phase="prefill", batch_tokens=2048)
    rmsnorm_sig = [s for s in extracted if s.op_family == "rmsnorm"][0]
    assert rmsnorm_sig.tiling_mismatch_ratio == 2.0
    plan_ext = plan_outer_search(extracted, model_name="google/gemma-4-E2B-it", phase="prefill", mode="compile")
    assert plan_ext.pruned_layout_targets == ["rmsnorm"]
    assert plan_ext.pruned_epilogue_targets == ["mlp_gated"]


def test_patch_static_cache_for_compile_zero_int_mutation() -> None:
    """Verify compile-safe StaticSlidingWindowLayer patch preserves exact rolling semantics with 0 Python-int mutation."""
    from autokernel import patch_static_cache_for_compile, unpatch_static_cache_for_compile

    class _MockSlidingLayer:
        is_sliding = True

        def __init__(self, max_cache_len: int = 8):
            self.max_cache_len = max_cache_len
            self.cumulative_length_int = 0
            self.cumulative_length = torch.tensor(0, dtype=torch.long)
            self.is_initialized = False
            self.keys = None
            self.values = None
            self.device = torch.device("cpu")

        def lazy_initialization(self, k: torch.Tensor, v: torch.Tensor):
            self.keys = torch.zeros((k.shape[0], k.shape[1], self.max_cache_len, k.shape[3]), dtype=k.dtype)
            self.values = torch.zeros_like(self.keys)
            self.is_initialized = True
            self.device = k.device

        def update(self, k: torch.Tensor, v: torch.Tensor, *args, **kwargs):
            if not self.is_initialized:
                self.lazy_initialization(k, v)
            kv_len = k.shape[-2]
            cur = self.cumulative_length_int
            is_full = cur >= self.max_cache_len
            self.cumulative_length_int += kv_len
            if is_full and kv_len == 1:
                nk = self.keys.roll(-1, dims=-2)
                nv = self.values.roll(-1, dims=-2)
                idx = torch.tensor([-1], dtype=torch.long)
                nk[:, :, idx] = k
                nv[:, :, idx] = v
                self.keys.copy_(nk)
                self.values.copy_(nv)
                return self.keys, self.values
            pos = torch.arange(kv_len) + self.cumulative_length
            self.keys.index_copy_(2, pos, k)
            self.values.index_copy_(2, pos, v)
            self.cumulative_length.add_(kv_len)
            return self.keys, self.values

        def get_mask_sizes(self, query_length: int):
            sw = self.max_cache_len
            is_full = self.cumulative_length_int >= sw
            kv_offset = max(self.cumulative_length_int - sw + 1, 0)
            kv_len = (sw + query_length - 1) if is_full else sw
            return kv_len, kv_offset

        def get_seq_length(self):
            return self.cumulative_length_int

    class _MockCache:
        def __init__(self, layers):
            self.layers = layers

    torch.manual_seed(0)
    ref_layer = _MockSlidingLayer(max_cache_len=8)
    pat_layer = _MockSlidingLayer(max_cache_len=8)
    prefill_k = torch.randn(2, 1, 8, 4)
    prefill_v = torch.randn(2, 1, 8, 4)
    ref_layer.update(prefill_k, prefill_v)
    pat_layer.update(prefill_k, prefill_v)

    cache = _MockCache([pat_layer])
    assert patch_static_cache_for_compile(cache) == 1
    assert pat_layer.cumulative_length_int == 8  # frozen Python int

    for step in range(5):
        step_k = torch.randn(2, 1, 1, 4)
        step_v = torch.randn(2, 1, 1, 4)
        rk, rv = ref_layer.update(step_k, step_v)
        pk, pv = pat_layer.update(step_k, step_v)
        assert torch.equal(pk, rk)
        assert torch.equal(pv, rv)
        # Python int MUST NOT mutate during decode steps
        assert pat_layer.cumulative_length_int == 8
        assert int(pat_layer.get_seq_length().item()) == 8 + step + 1
        r_len, r_off = ref_layer.get_mask_sizes(1)
        p_len, p_off = pat_layer.get_mask_sizes(1)
        assert p_len == r_len
        assert int(p_off.item()) == r_off

    assert unpatch_static_cache_for_compile(cache) == 1
    assert pat_layer.cumulative_length_int == 13


def test_ops_rmsnorm_uses_1d_wref_without_reshape() -> None:
    """Confirm Phase 4A eliminates `w.reshape(1, d)` from RMSNorm and Residual-RMSNorm Pallas bindings."""
    import inspect
    import autokernel.ops as ops_mod

    src = inspect.getsource(ops_mod._get_or_register_pallas_rmsnorm) + inspect.getsource(
        ops_mod._get_or_register_pallas_res_rmsnorm
    )
    assert "w.reshape(1, d)" not in src
    assert "pl.BlockSpec((d,), lambda i: (0,))" in src


def test_patch_static_cache_crosses_sliding_window_boundary() -> None:
    """Bug C1 regression: prefill < max_cache_len followed by decode steps crossing max_cache_len must roll cleanly."""
    from autokernel import patch_static_cache_for_compile, unpatch_static_cache_for_compile

    class _MockSlidingLayer:
        is_sliding = True

        def __init__(self, max_cache_len: int = 8):
            self.max_cache_len = max_cache_len
            self.cumulative_length_int = 0
            self.cumulative_length = torch.tensor(0, dtype=torch.long)
            self.is_initialized = False
            self.keys = None
            self.values = None
            self.device = torch.device("cpu")

        def lazy_initialization(self, k: torch.Tensor, v: torch.Tensor):
            self.keys = torch.zeros((k.shape[0], k.shape[1], self.max_cache_len, k.shape[3]), dtype=k.dtype)
            self.values = torch.zeros_like(self.keys)
            self.is_initialized = True
            self.device = k.device

        def update(self, k: torch.Tensor, v: torch.Tensor, *args, **kwargs):
            if not self.is_initialized:
                self.lazy_initialization(k, v)
            kv_len = k.shape[-2]
            cur = self.cumulative_length_int
            is_full = cur >= self.max_cache_len
            self.cumulative_length_int += kv_len
            if is_full and kv_len == 1:
                nk = self.keys.roll(-1, dims=-2)
                nv = self.values.roll(-1, dims=-2)
                idx = torch.tensor([-1], dtype=torch.long)
                nk[:, :, idx] = k
                nv[:, :, idx] = v
                self.keys.copy_(nk)
                self.values.copy_(nv)
                return self.keys, self.values
            pos = torch.arange(kv_len) + self.cumulative_length
            self.keys.index_copy_(2, pos, k)
            self.values.index_copy_(2, pos, v)
            self.cumulative_length.add_(kv_len)
            return self.keys, self.values

        def get_mask_sizes(self, query_length: int):
            sw = self.max_cache_len
            is_full = self.cumulative_length_int >= sw
            kv_offset = max(self.cumulative_length_int - sw + 1, 0)
            kv_len = (sw + query_length - 1) if is_full else sw
            return kv_len, kv_offset

        def get_seq_length(self):
            return self.cumulative_length_int

    class _MockCache:
        def __init__(self, layers):
            self.layers = layers

    torch.manual_seed(123)
    ref_layer = _MockSlidingLayer(max_cache_len=8)
    pat_layer = _MockSlidingLayer(max_cache_len=8)

    # Prefill ONLY 5 tokens (< max_cache_len=8) so cache starts non-full!
    prefill_k = torch.randn(2, 1, 5, 4)
    prefill_v = torch.randn(2, 1, 5, 4)
    ref_layer.update(prefill_k, prefill_v)
    pat_layer.update(prefill_k, prefill_v)

    cache = _MockCache([pat_layer])
    assert patch_static_cache_for_compile(cache) == 1
    assert pat_layer.cumulative_length_int == 5

    # Run 7 decode steps: steps 0,1,2 fill slots 5,6,7; steps 3,4,5,6 roll window past 8!
    for step in range(7):
        r_len, r_off = ref_layer.get_mask_sizes(1)
        p_len, p_off = pat_layer.get_mask_sizes(1)
        assert int(p_len) == r_len
        assert int(p_off.item()) == r_off

        step_k = torch.randn(2, 1, 1, 4)
        step_v = torch.randn(2, 1, 1, 4)
        rk, rv = ref_layer.update(step_k, step_v)
        pk, pv = pat_layer.update(step_k, step_v)
        assert torch.equal(pk, rk), f"Key mismatch at step {step} (cum_len={5 + step + 1})"
        assert torch.equal(pv, rv), f"Value mismatch at step {step} (cum_len={5 + step + 1})"
        assert pat_layer.cumulative_length_int == 5  # Python int never mutates!
        assert int(pat_layer.get_seq_length().item()) == 5 + step + 1

    assert unpatch_static_cache_for_compile(cache) == 1
    assert pat_layer.cumulative_length_int == 12


def test_patch_hf_compile_mode_and_optimize_hf_v032() -> None:
    """Bug C2 regression: patch_hf(mode='compile') skips MLP epilogue breaking by default, and optimize_hf prunes SwiGLU in compile mode."""
    torch.manual_seed(202)
    model = _DummyCausalLM(num_layers=2, hidden_size=64, intermediate_size=128).eval()
    x = torch.randn(2, 1, 64)

    # mode='compile' must NOT patch SwiGLU/GeGLU unless explicitly requested
    rep_compile = patch_hf(model, mode="compile")
    assert rep_compile.rmsnorm_patched == 5
    assert rep_compile.swiglu_patched == 0
    unpatch_hf(model)

    # Default mode='defer' preserves legacy behavior (patches both RMSNorm and SwiGLU)
    rep_defer = patch_hf(model)
    assert rep_defer.rmsnorm_patched == 5
    assert rep_defer.swiglu_patched == 2
    unpatch_hf(model)

    # optimize_hf in mode='compile' prunes swiglu via HLO epilogue rule without applying it
    opt_rep = optimize_hf(
        model,
        sample_input=x,
        mode="compile",
        min_speedup=0.01,
        warmup=1,
        iters=2,
    )
    swi_decisions = [d for d in opt_rep.decisions if d.target == "swiglu"]
    assert len(swi_decisions) == 1
    assert swi_decisions[0].applied is False
    assert "prune_epilogue" in swi_decisions[0].reason or "kOutput" in swi_decisions[0].reason
    unpatch_hf(model)


def test_rmsnorm_vreg_supports_tile8_decode_and_avoids_bf16_sublane_broadcast(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pallas RMSNorm must support tile=8 decode and upcast 1D w_ref to float32 before [None, :] sublane broadcast on tpu7x."""
    import sys
    import types
    import autokernel.ops as ops_mod

    pallas_calls: list[dict] = []
    sublane_broadcast_dtypes: list[torch.dtype] = []
    astype_target_dtypes: list[torch.dtype] = []

    class _Slice:
        def __init__(self, start: int, size: int):
            self.s = slice(start, start + size)

    class _FakeArray:
        def __init__(self, t: torch.Tensor):
            self.t = t

        @property
        def shape(self):
            return tuple(self.t.shape)

        @property
        def dtype(self):
            return self.t.dtype

        def reshape(self, *dims):
            if len(dims) == 1 and isinstance(dims[0], (tuple, list)):
                dims = tuple(dims[0])
            return _FakeArray(self.t.reshape(*dims))

        def astype(self, dt):
            astype_target_dtypes.append(dt)
            return _FakeArray(self.t.to(dt))

        def __getitem__(self, idx):
            if isinstance(idx, tuple) and len(idx) > 0 and idx[0] is None:
                sublane_broadcast_dtypes.append(self.t.dtype)
            if isinstance(idx, tuple):
                idx = tuple(x.s if isinstance(x, _Slice) else x for x in idx)
            elif isinstance(idx, _Slice):
                idx = idx.s
            return _FakeArray(self.t[idx])

        def __add__(self, o):
            return _FakeArray(self.t + (o.t if isinstance(o, _FakeArray) else o))

        def __mul__(self, o):
            return _FakeArray(self.t * (o.t if isinstance(o, _FakeArray) else o))

        __rmul__ = __mul__

    class _FakeRef:
        def __init__(self, buf: torch.Tensor):
            self.buf = buf
            self.dtype = buf.dtype

        def __getitem__(self, idx):
            if isinstance(idx, tuple):
                idx = tuple(x.s if isinstance(x, _Slice) else x for x in idx)
            elif isinstance(idx, _Slice):
                idx = idx.s
            return _FakeArray(self.buf[idx])

        def __setitem__(self, idx, val):
            if isinstance(idx, tuple):
                idx = tuple(x.s if isinstance(x, _Slice) else x for x in idx)
            elif isinstance(idx, _Slice):
                idx = idx.s
            v = val.t if isinstance(val, _FakeArray) else val
            self.buf[idx] = v.to(self.buf.dtype)

    class _BlockSpec:
        def __init__(self, block_shape, index_map, memory_space=None, pipeline_mode=None):
            self.block_shape = block_shape
            self.index_map = index_map
            self.memory_space = memory_space

    def _pallas_call(kernel_fn, grid, in_specs, out_specs, out_shape, scratch_shapes=None, compiler_params=None):
        pallas_calls.append(
            {
                "grid": grid,
                "scratch_shapes": scratch_shapes or [],
                "memory_space": getattr(in_specs[0], "memory_space", None),
            }
        )

        def _runner(*args):
            out = torch.zeros(out_shape.shape, dtype=out_shape.dtype)
            scratch_refs = [_FakeRef(torch.zeros(s[0], dtype=s[1])) for s in (scratch_shapes or [])]
            for i in range(grid[0]):
                in_refs = []
                for arg, spec in zip(args, in_specs):
                    idxs = spec.index_map(i)
                    sl = tuple(slice(b * s, (b + 1) * s) for b, s in zip(idxs, spec.block_shape))
                    in_refs.append(_FakeRef(arg.t[sl]))
                idxs_o = out_specs.index_map(i)
                sl_o = tuple(slice(b * s, (b + 1) * s) for b, s in zip(idxs_o, out_specs.block_shape))
                out_ref = _FakeRef(out[sl_o])
                kernel_fn(*in_refs, out_ref, *scratch_refs)
            return _FakeArray(out)

        return _runner

    dummy_jax = types.ModuleType("jax")
    dummy_jax.Array = _FakeArray
    dummy_jax.ShapeDtypeStruct = lambda shape, dtype: types.SimpleNamespace(shape=tuple(shape), dtype=dtype)
    dummy_jax.lax = types.SimpleNamespace(rsqrt=lambda a: _FakeArray(torch.rsqrt(a.t)))
    dummy_jnp = types.ModuleType("jax.numpy")
    dummy_jnp.float32 = lambda x=0.0: float(x) if not isinstance(x, type) else torch.float32
    dummy_jnp.float32 = torch.float32
    dummy_jnp.sum = lambda a, axis=-1, keepdims=False: _FakeArray(torch.sum(a.t, dim=axis, keepdim=keepdims))
    dummy_jnp.mean = lambda a, axis=-1, keepdims=False: _FakeArray(torch.mean(a.t, dim=axis, keepdim=keepdims))

    dummy_pltpu = types.ModuleType("jax.experimental.pallas.tpu")
    dummy_pltpu.VMEM = lambda shape=None, dtype=None: (shape, dtype) if shape is not None else "VMEM"
    dummy_pltpu.CompilerParams = lambda **kw: kw

    dummy_pl = types.ModuleType("jax.experimental.pallas")
    dummy_pl.BlockSpec = _BlockSpec
    dummy_pl.pallas_call = _pallas_call
    dummy_pl.ds = lambda start, size: _Slice(start, size)
    dummy_pl.Buffered = lambda buffer_count=2: ("Buffered", buffer_count)
    dummy_pl.tpu = dummy_pltpu
    dummy_exp = types.ModuleType("jax.experimental")
    dummy_exp.pallas = dummy_pl

    monkeypatch.setitem(sys.modules, "jax", dummy_jax)
    monkeypatch.setitem(sys.modules, "jax.numpy", dummy_jnp)
    monkeypatch.setitem(sys.modules, "jax.experimental", dummy_exp)
    monkeypatch.setitem(sys.modules, "jax.experimental.pallas", dummy_pl)
    monkeypatch.setitem(sys.modules, "jax.experimental.pallas.tpu", dummy_pltpu)

    fake_tpu = types.SimpleNamespace(
        pallas=types.SimpleNamespace(
            jax_op=lambda _n, fn: lambda *ts: fn(*[_FakeArray(t.detach()) for t in ts]).t
        )
    )
    monkeypatch.setattr(torch, "tpu", fake_tpu, raising=False)
    monkeypatch.setattr(ops_mod, "_has_tpu_pallas", lambda _t: True)
    _PALLAS_OP_CACHE.clear()

    # 1. Decode B=1, S=1, D=256 (h_chunk == hidden_dim) -> padded to (8, 256) -> tile=8
    torch.manual_seed(505)
    x = torch.randn(1, 1, 256, dtype=torch.bfloat16)
    w = torch.linspace(0.9, 1.1, 256, dtype=torch.bfloat16)
    astype_target_dtypes.clear()
    y_qwen = fused_rmsnorm(x, w, eps=1e-6, fp32_weight_scale=False)
    assert len(pallas_calls) == 1
    assert pallas_calls[0]["memory_space"] is not None  # Must hit VREG/VMEM kernel on tile=8!
    assert len(pallas_calls[0]["scratch_shapes"]) == 1  # Must stage 1D w_ref into float32 VMEM scratch!
    assert torch.bfloat16 not in sublane_broadcast_dtypes  # Never [None, :] broadcast packed bf16 on tpu7x!
    # Exactly 1 terminal f32->bf16 cast for the single (8, 256) slice store (never intermediate bf16 VREG pack/unpack!)
    assert astype_target_dtypes.count(torch.bfloat16) == 1

    y_ref_qwen = ((x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6)) * w.float()).to(
        torch.bfloat16
    )
    assert torch.equal(y_qwen, y_ref_qwen)

    # 2. Multi-chunk D=512 (h_chunk=256 < hidden_dim=512, B=4, S=256 -> n=1024, grid=2) for both fp32_weight_scale=False and True
    x512 = torch.randn(4, 256, 512, dtype=torch.bfloat16)
    w512 = torch.linspace(0.7, 1.3, 512, dtype=torch.bfloat16)
    astype_target_dtypes.clear()
    y_qwen_512 = fused_rmsnorm(x512, w512, eps=1e-5, fp32_weight_scale=False)
    assert torch.bfloat16 not in sublane_broadcast_dtypes
    # grid=2 * (512//64=8 slices) * (512//256=2 chunks) = 32 output stores -> must have 32 terminal bf16 casts, NOT 64!
    assert astype_target_dtypes.count(torch.bfloat16) == 32
    y_ref_512 = ((x512.float() * torch.rsqrt(x512.float().pow(2).mean(-1, keepdim=True) + 1e-5)) * w512.float()).to(
        torch.bfloat16
    )
    assert torch.equal(y_qwen_512, y_ref_512)

    astype_target_dtypes.clear()
    y_gemma_512 = fused_rmsnorm(x512, w512, eps=1e-5, fp32_weight_scale=True)
    assert torch.bfloat16 not in sublane_broadcast_dtypes
    assert astype_target_dtypes.count(torch.bfloat16) == 32
    assert torch.equal(y_gemma_512, y_ref_512)
    _PALLAS_OP_CACHE.clear()


def test_2d_tiled_swiglu_and_geglu_for_wide_mlps(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bug M4 regression: wide intermediate dims (e.g. D=4096/9728/12288) must 2D-tile columns <= 2048 to prevent VMEM OOM."""
    import sys
    import types
    import autokernel.ops as ops_mod
    from autokernel import fused_geglu

    recorded_block_shapes: list[tuple[int, int]] = []

    class _FakeArray:
        def __init__(self, t: torch.Tensor):
            self.t = t

        @property
        def shape(self):
            return tuple(self.t.shape)

        @property
        def dtype(self):
            return self.t.dtype

        def reshape(self, *dims):
            if len(dims) == 1 and isinstance(dims[0], (tuple, list)):
                dims = tuple(dims[0])
            return _FakeArray(self.t.reshape(*dims))

        def astype(self, dt):
            return _FakeArray(self.t.to(dt))

        def __getitem__(self, idx):
            return _FakeArray(self.t[idx])

        def __add__(self, o):
            return _FakeArray(self.t + (o.t if isinstance(o, _FakeArray) else o))

        __radd__ = __add__

        def __sub__(self, o):
            return _FakeArray(self.t - (o.t if isinstance(o, _FakeArray) else o))

        def __rsub__(self, o):
            return _FakeArray((o.t if isinstance(o, _FakeArray) else o) - self.t)

        def __mul__(self, o):
            return _FakeArray(self.t * (o.t if isinstance(o, _FakeArray) else o))

        __rmul__ = __mul__

    class _FakeRef:
        def __init__(self, buf: torch.Tensor):
            self.buf = buf
            self.dtype = buf.dtype

        def __getitem__(self, idx):
            return _FakeArray(self.buf[idx])

        def __setitem__(self, idx, val):
            v = val.t if isinstance(val, _FakeArray) else val
            self.buf[idx] = v.to(self.buf.dtype)

    class _BlockSpec:
        def __init__(self, block_shape, index_map, **kw):
            self.block_shape = block_shape
            self.index_map = index_map

    def _pallas_call(kernel_fn, grid, in_specs, out_specs, out_shape, **kw):
        recorded_block_shapes.append(tuple(in_specs[0].block_shape))
        multi_out = isinstance(out_shape, list)
        out_shapes = out_shape if multi_out else [out_shape]
        out_spec_list = out_specs if isinstance(out_specs, list) else [out_specs]

        def _runner(*args):
            outs = [torch.zeros(s.shape, dtype=s.dtype) for s in out_shapes]
            if len(grid) == 2:
                coords = [(i, j) for i in range(grid[0]) for j in range(grid[1])]
            else:
                coords = [(i,) for i in range(grid[0])]
            for c in coords:
                in_refs = []
                for arg, spec in zip(args, in_specs):
                    idxs = spec.index_map(*c)
                    sl = tuple(slice(b * s, (b + 1) * s) for b, s in zip(idxs, spec.block_shape))
                    in_refs.append(_FakeRef(arg.t[sl]))
                out_refs = []
                for out_t, spec in zip(outs, out_spec_list):
                    idxs = spec.index_map(*c)
                    sl = tuple(slice(b * s, (b + 1) * s) for b, s in zip(idxs, spec.block_shape))
                    out_refs.append(_FakeRef(out_t[sl]))
                kernel_fn(*in_refs, *out_refs)
            wrapped = [_FakeArray(o) for o in outs]
            return tuple(wrapped) if multi_out else wrapped[0]

        return _runner

    dummy_jax = types.ModuleType("jax")
    dummy_jax.Array = _FakeArray
    dummy_jax.ShapeDtypeStruct = lambda shape, dtype: types.SimpleNamespace(shape=tuple(shape), dtype=dtype)
    dummy_jax.lax = types.SimpleNamespace(logistic=lambda a: _FakeArray(torch.sigmoid(a.t)))
    dummy_jnp = types.ModuleType("jax.numpy")
    dummy_jnp.float32 = torch.float32
    dummy_jnp.tanh = lambda a: _FakeArray(torch.tanh(a.t))
    dummy_pl = types.ModuleType("jax.experimental.pallas")
    dummy_pl.BlockSpec = _BlockSpec
    dummy_pl.pallas_call = _pallas_call
    dummy_exp = types.ModuleType("jax.experimental")
    dummy_exp.pallas = dummy_pl

    monkeypatch.setitem(sys.modules, "jax", dummy_jax)
    monkeypatch.setitem(sys.modules, "jax.numpy", dummy_jnp)
    monkeypatch.setitem(sys.modules, "jax.experimental", dummy_exp)
    monkeypatch.setitem(sys.modules, "jax.experimental.pallas", dummy_pl)

    fake_tpu = types.SimpleNamespace(
        pallas=types.SimpleNamespace(
            jax_op=lambda _n, fn: lambda *ts: fn(*[_FakeArray(t.detach()) for t in ts]).t
        )
    )
    monkeypatch.setattr(torch, "tpu", fake_tpu, raising=False)
    monkeypatch.setattr(ops_mod, "_has_tpu_pallas", lambda _t: True)
    _PALLAS_OP_CACHE.clear()

    g = torch.randn(2, 64, 4096, dtype=torch.bfloat16)
    u = torch.randn(2, 64, 4096, dtype=torch.bfloat16)
    y_swi = fused_swiglu(g, u)
    y_ge = fused_geglu(g, u)

    assert len(recorded_block_shapes) == 2
    for blk_m, blk_d in recorded_block_shapes:
        assert blk_m <= 256
        assert blk_d <= 2048, f"Expected column tile <= 2048 to stay within TPU VMEM, got ({blk_m}, {blk_d})"

    assert torch.allclose(y_swi.float(), (F.silu(g.float()).to(torch.bfloat16) * u).float(), atol=2e-2, rtol=2e-2)
    assert torch.allclose(
        y_ge.float(), (F.gelu(g.float(), approximate="tanh").to(torch.bfloat16) * u).float(), atol=2e-2, rtol=2e-2
    )
    _PALLAS_OP_CACHE.clear()


def test_extract_hlo_signatures_real_xprof_records_and_6cell_outer_selector(tmp_path) -> None:
    """Bugs M2 & M3 regression: parse real XProf `records` + `source_file` schema and verify all 6 (model, phase) cells."""
    import json
    from autokernel import HloOpSignature, extract_hlo_signatures_from_xprof, plan_outer_search

    # 1. Real XProf `get_hlo_stats.json` schema uses `"records"` and HTML `"source_file"`
    real_xprof = tmp_path / "real_get_hlo_stats.json"
    real_xprof.write_text(
        json.dumps(
            {
                "capture": {"run": "2026_11_24"},
                "records": [
                    {
                        "rank": 1,
                        "category": "convolution fusion",
                        "op_name": "fusion.907",
                        "tf_op_name": "mm/mm:",
                        "total_self_time_us": 28000.0,
                        "source_file": "<div class='source-info-cell' title='/usr/local/lib/python3.12/site-packages/transformers/models/gemma4/modeling_gemma4.py:1077:0'>",
                    },
                    {
                        "rank": 2,
                        "category": "custom-call",
                        "op_name": "scaled_dot_product_cudnn_attention.109",
                        "tf_op_name": "scaled_dot_product_cudnn_attention:",
                        "total_self_time_us": 6000.0,
                        "source_file": "<div class='source-info-cell' title='/usr/local/lib/python3.12/site-packages/transformers/integrations/sdpa_attention.py:159:0'>",
                    },
                    {
                        "rank": 3,
                        "category": "loop fusion",
                        "op_name": "pow_rsqrt_fusion.12",
                        "tf_op_name": "rsqrt/rsqrt:",
                        "total_self_time_us": 3200.0,
                        "source_file": "<div class='source-info-cell' title='/usr/local/lib/python3.12/site-packages/transformers/models/gemma4/modeling_gemma4.py:412:0'>",
                    },
                ],
            }
        )
    )
    sigs_p = extract_hlo_signatures_from_xprof(
        real_xprof,
        phase="prefill",
        module_census={"mlp": 35, "rmsnorm": 242, "attention": 35},
        q_length=512,
        vocab_size=262144,
        batch_tokens=2048,
    )
    families = {s.op_family: s for s in sigs_p}
    assert "mlp_gated" in families and families["mlp_gated"].is_koutput_fused is True
    assert "rmsnorm" in families and families["rmsnorm"].tiling_mismatch_ratio == 2.0
    assert "decode_sdpa" in families

    # 2. Verify all 6 (model, phase) cells match actual tpu7x empirical winners
    # Prefill (with logits_to_keep=1 -> 2 MiB logits, no CE loss): stock B1 wins (selected == [])
    g4_prefill = plan_outer_search(
        [
            HloOpSignature("mlp_gated", 56.08, True, 105, 35, 1.0, 0.0, "prefill"),
            HloOpSignature("lm_head_ce", 1.20, False, 2, 1, 1.0, 2.0, "prefill"),
            HloOpSignature("decode_sdpa", 11.96, False, 35, 35, 1.0, 0.0, "prefill"),
            HloOpSignature("rmsnorm", 6.46, False, 626, 242, 1.0, 0.0, "prefill", tiling_mismatch_ratio=2.0),
        ],
        model_name="google/gemma-4-E2B-it",
        phase="prefill",
        mode="compile",
    )
    assert g4_prefill.selected_targets == []
    assert g4_prefill.pruned_epilogue_targets == ["mlp_gated"]
    assert g4_prefill.pruned_layout_targets == ["rmsnorm"]

    q3_prefill = plan_outer_search(
        [
            HloOpSignature("mlp_gated", 48.59, True, 108, 36, 1.0, 0.0, "prefill"),
            HloOpSignature("lm_head_ce", 0.90, False, 2, 1, 1.0, 1.2, "prefill"),
            HloOpSignature("decode_sdpa", 13.88, False, 36, 36, 1.0, 0.0, "prefill"),
            HloOpSignature("rmsnorm", 1.71, False, 290, 145, 1.0, 0.0, "prefill", tiling_mismatch_ratio=2.0),
        ],
        model_name="Qwen/Qwen3-4B",
        phase="prefill",
        mode="compile",
    )
    assert q3_prefill.selected_targets == []
    assert q3_prefill.pruned_epilogue_targets == ["mlp_gated"]
    assert q3_prefill.pruned_layout_targets == ["rmsnorm"]

    # Qwen3-4B Train: 7.94% active RMSNorm across 145 modules (71% per-head QK-norm) overcomes 145-module retile cost -> selects K2 + K1!
    q3_train = plan_outer_search(
        [
            HloOpSignature("mlp_gated", 37.80, True, 216, 36, 1.0, 0.0, "train"),
            HloOpSignature("lm_head_ce", 6.76, False, 14, 1, 1.0, 890.0, "train"),
            HloOpSignature("decode_sdpa", 14.57, False, 72, 36, 1.0, 0.0, "train"),
            HloOpSignature("rmsnorm", 7.94, False, 983, 145, 1.0, 0.0, "train", tiling_mismatch_ratio=2.0),
        ],
        model_name="Qwen/Qwen3-4B",
        phase="train",
        mode="compile",
    )
    assert q3_train.pruned_epilogue_targets == ["mlp_gated"]
    assert q3_train.pruned_layout_targets == []
    assert set(q3_train.selected_targets) == {"lm_head_ce", "rmsnorm"}


def test_version_consistency_v032() -> None:
    """Bug C4 regression: __version__ and pyproject.toml must stay synchronized at 0.3.2."""
    import pathlib
    import tomllib

    pyproject = pathlib.Path(__file__).resolve().parents[1] / "pyproject.toml"
    data = tomllib.loads(pyproject.read_text())
    assert autokernel.__version__ == "0.3.2"
    assert data["project"]["version"] == "0.3.2"


def test_register_unpadded_decode_attention_preserves_static_cache_causal_mask() -> None:
    """StaticCache S=1 decode with patch_decode_attn=True must mask uninitialized future KV slots via _global_mapping."""
    from transformers import LlamaConfig, LlamaForCausalLM
    from transformers.cache_utils import StaticCache
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    torch.manual_seed(303)
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=32,
    )
    model = LlamaForCausalLM(cfg).eval()
    prefill_ids = torch.randint(0, 64, (2, 4), dtype=torch.long)
    decode_ids = torch.randint(0, 64, (2, 1), dtype=torch.long)
    cache_pos = torch.tensor([4], dtype=torch.long)

    ref_cache = StaticCache(config=model.config, max_cache_len=16)
    with torch.no_grad():
        _ = model(input_ids=prefill_ids, past_key_values=ref_cache, use_cache=True)
        ref_logits = model(
            input_ids=decode_ids,
            past_key_values=ref_cache,
            cache_position=cache_pos,
            use_cache=True,
        ).logits

    patch_hf(model, patch_rmsnorm=False, patch_swiglu=False, patch_decode_attn=True, mode="compile")
    try:
        cand_cache = StaticCache(config=model.config, max_cache_len=16)
        with torch.no_grad():
            _ = model(input_ids=prefill_ids, past_key_values=cand_cache, use_cache=True)
            cand_logits = model(
                input_ids=decode_ids,
                past_key_values=cand_cache,
                cache_position=cache_pos,
                use_cache=True,
            ).logits
        assert torch.allclose(cand_logits, ref_logits, atol=1e-5, rtol=1e-5)
        assert "autokernel_tpu" in ALL_ATTENTION_FUNCTIONS._global_mapping
        assert "autokernel_tpu" in ALL_MASK_ATTENTION_FUNCTIONS._global_mapping
    finally:
        unpatch_hf(model)


@pytest.mark.parametrize("n_q,n_kv", [(8, 2), (4, 4)])
def test_unpadded_decode_attention_fp32_score_precision_under_high_magnitude_qk(n_q: int, n_kv: int) -> None:
    """Gemma4-style unscaled QK-norm (scaling=1.0, |Q@K^T|~300 where bf16 ULP=2.0) requires fp32 score accumulation."""
    from autokernel import unpadded_decode_attention

    torch.manual_seed(404)
    bsz, q_len, kv_len, head_dim = 2, 1, 32, 256
    # Construct bf16 Q and K whose dot products sit around ~300 (bf16 ULP = 2.0) with ~O(1) sub-ULP differences
    anchor = torch.ones(1, 1, 1, head_dim, dtype=torch.float32)
    q = (anchor * 1.1 + 0.08 * torch.randn(bsz, n_q, q_len, head_dim)).to(torch.bfloat16)
    k = (anchor * 1.1 + 0.08 * torch.randn(bsz, n_kv, kv_len, head_dim)).to(torch.bfloat16)
    v = torch.randn(bsz, n_kv, kv_len, head_dim, dtype=torch.bfloat16) * 4.0
    mask = torch.ones(bsz, 1, q_len, kv_len, dtype=torch.bool)
    mask[:, :, :, -4:] = False

    out_ak = unpadded_decode_attention(q, k, v, attention_mask=mask, scaling=1.0)

    # Exact float32 pre-softmax dot-product reference (matching FlashAttention VREG fp32 score accumulation)
    out_ref = (
        F.scaled_dot_product_attention(
            q.float(),
            k.float(),
            v.float(),
            attn_mask=mask,
            scale=1.0,
            enable_gqa=(n_q != n_kv),
        )
        .to(torch.bfloat16)
        .transpose(1, 2)
        .contiguous()
    )

    max_diff = float((out_ak.float() - out_ref.float()).abs().max().item())
    assert max_diff < 5e-2, f"Expected fp32 score parity (<0.05), got max_diff={max_diff:.4f}"


def test_patch_hf_inserts_zero_break_embedding_boundary_and_restores_cleanly() -> None:
    """Bugfix #3 regression: patch_hf must guard unscaled input nn.Embedding with a zero-graph-break non-persistent scale buffer when Pallas ops are active, skip pre-scaled Gemma4/PLE embeddings, survive partial unpatch, and restore cleanly on full unpatch."""

    class _ToyCausalLMWithEmb(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(64, 32)
            self.norm = _DummyRMSNorm(32)
            self.mlp = _DummySwiGLUMLP(32, 64)

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            h = self.embed_tokens(input_ids)
            return self.mlp(self.norm(h))

    torch.manual_seed(314)
    model = _ToyCausalLMWithEmb()
    ids = torch.randint(0, 64, (2, 8))

    ref_emb_w = model.embed_tokens.weight.detach().clone().requires_grad_(True)
    h_ref = F.embedding(ids, ref_emb_w)
    y_ref = model.mlp(model.norm(h_ref))
    y_ref.sum().backward()

    rep = patch_hf(model, patch_rmsnorm=True, patch_swiglu=True, mode="compile")
    assert rep.embedding_boundary_patched == 1
    assert "_ak_pallas_scale" in model.embed_tokens._buffers
    assert "_ak_pallas_scale" not in model.state_dict()

    # Must follow dtype/device casts via registered buffer semantics
    import copy

    model_bf16 = copy.deepcopy(model).to(torch.bfloat16)
    assert model_bf16.embed_tokens._ak_pallas_scale.dtype == torch.bfloat16

    # Must trace in 1 graph (0 graph breaks) under fullgraph=True with explicit aten.mul tensor node
    captured_graphs: list[torch.fx.GraphModule] = []

    def _recording_backend(gm: torch.fx.GraphModule, example_inputs):
        captured_graphs.append(gm)
        return gm.forward

    compiled = torch.compile(model, backend=_recording_backend, fullgraph=True)
    model.zero_grad()
    y_patched = compiled(ids)
    y_patched.sum().backward()

    assert len(captured_graphs) == 1
    op_targets = [str(n.target) for n in captured_graphs[0].graph.nodes if n.op == "call_function"]
    assert any("mul" in t for t in op_targets), f"Expected buffer mul node in FX graph, got {op_targets}"
    assert torch.allclose(y_patched, y_ref.detach(), atol=1e-5, rtol=1e-5)
    assert torch.allclose(model.embed_tokens.weight.grad, ref_emb_w.grad, atol=1e-5, rtol=1e-5)

    # Partial unpatch (removing SwiGLU while PallasRMSNorm remains) must keep the boundary active
    unpatch_hf(model, unpatch_rmsnorm=False, unpatch_swiglu=True)
    assert "_ak_pallas_scale" in model.embed_tokens._buffers

    # Full unpatch must restore original embedding forward and remove temporary buffer
    unpatch_hf(model)
    assert "_ak_pallas_scale" not in model.embed_tokens._buffers
    assert "forward" not in model.embed_tokens.__dict__

    # Models whose input embedding already defines embed_scale (Gemma4) or PLE embeddings must be skipped
    class _ScaledEmb(nn.Embedding):
        def __init__(self) -> None:
            super().__init__(64, 32)
            self.register_buffer("embed_scale", torch.tensor(5.656854), persistent=False)

    class _PreScaledModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = _ScaledEmb()
            self.embed_tokens_per_layer = nn.Embedding(64, 16)
            self.norm = _DummyRMSNorm(32)

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            return self.norm(self.embed_tokens(input_ids))

    from autokernel import patch_embedding_pallas_boundary, unpatch_embedding_pallas_boundary

    assert callable(patch_embedding_pallas_boundary)
    assert callable(unpatch_embedding_pallas_boundary)
    g4_like = _PreScaledModel()
    rep_g4 = patch_hf(g4_like, patch_rmsnorm=True, patch_swiglu=False, mode="compile")
    assert rep_g4.embedding_boundary_patched == 0
    assert "_ak_pallas_scale" not in g4_like.embed_tokens._buffers
    assert "_ak_pallas_scale" not in g4_like.embed_tokens_per_layer._buffers
    unpatch_hf(g4_like)









