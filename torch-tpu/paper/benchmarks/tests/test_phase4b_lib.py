from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "autokernel"))
sys.path.insert(0, str(REPO_ROOT / "paper" / "benchmarks"))


class _TinyMLP(nn.Module):
    def __init__(self, h: int = 64, inter: int = 128) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(h, inter, bias=False)
        self.up_proj = nn.Linear(h, inter, bias=False)
        self.down_proj = nn.Linear(inter, h, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class _TinyDecoderBlock(nn.Module):
    def __init__(self, h: int = 64, inter: int = 128) -> None:
        super().__init__()
        self.q_proj = nn.Linear(h, h, bias=False)
        self.k_proj = nn.Linear(h, h, bias=False)
        self.v_proj = nn.Linear(h, h, bias=False)
        self.o_proj = nn.Linear(h, h, bias=False)
        self.mlp = _TinyMLP(h=h, inter=inter)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn = self.o_proj(self.q_proj(x) + self.k_proj(x) + self.v_proj(x))
        x = x + attn
        return x + self.mlp(x)


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab: int = 256, h: int = 64) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, h)
        self.block = _TinyDecoderBlock(h=h, inter=128)
        self.weight_norm_eps = 1e-6
        self.lm_head = nn.Linear(h, vocab, bias=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.embed_tokens(ids)
        x = self.block(x)
        return self.lm_head(x)


def test_inject_lora_preserves_step0_logits_and_updates_only_adapters():
    from autokernel import patch_hf
    from phase4b_lib import LoRALinear, inject_lora

    torch.manual_seed(7)
    m_ref = _TinyCausalLM().to(torch.float32)
    m_lora = _TinyCausalLM().to(torch.float32)
    m_lora.load_state_dict(m_ref.state_dict())

    ids = torch.randint(0, 256, (2, 16))
    with torch.no_grad():
        y_ref = m_ref(ids)

    lora_params, n_wrapped = inject_lora(m_lora, rank=8, alpha=16.0, seed=101)
    assert n_wrapped == 7
    assert len(lora_params) == 14  # lora_A + lora_B per wrapped Linear
    assert isinstance(m_lora.block.q_proj, LoRALinear)
    assert not m_lora.lm_head.weight.requires_grad
    assert not m_lora.embed_tokens.weight.requires_grad

    # Step 0 must be bit-for-bit identical because lora_B is zero-initialized
    with torch.no_grad():
        y_step0 = m_lora(ids)
    assert torch.equal(y_ref, y_step0)

    # Compatibility with patch_hf after inject_lora
    rep = patch_hf(m_lora, patch_rmsnorm=False, patch_swiglu=True)
    assert rep.swiglu_patched == 1

    opt = torch.optim.AdamW(lora_params, lr=1e-2)
    base_q_before = m_lora.block.q_proj.base_layer.weight.detach().clone()
    for _ in range(3):
        opt.zero_grad()
        loss = m_lora(ids).pow(2).mean()
        loss.backward()
        opt.step()

    # Base weights untouched; adapters updated and output changed
    assert torch.equal(base_q_before, m_lora.block.q_proj.base_layer.weight)
    with torch.no_grad():
        y_after = m_lora(ids)
    assert (y_after - y_ref).abs().max().item() > 1e-4


def test_paired_stats_wilcoxon_two_sided_significant_at_n6():
    from phase4b_lib import compute_paired_stats

    b1 = [4.32, 4.35, 4.31, 4.34, 4.33, 4.36]
    ak = [1.82, 1.84, 1.81, 1.83, 1.82, 1.85]
    stats = compute_paired_stats(b1, ak, n_boot=2000, seed=42)
    assert stats["n_trials"] == 6
    assert stats["wilcoxon_two_sided_p"] == pytest.approx(0.03125, rel=1e-6)
    assert stats["wilcoxon_one_sided_p"] == pytest.approx(0.015625, rel=1e-6)
    assert stats["speedup_median"] > 2.35
    assert stats["ci95_speedup_low"] > 2.30
    assert stats["ci95_speedup_high"] < 2.45
    assert stats["ttest_two_sided_p"] < 1e-6


def test_b5_pytorch_bwd_rmsnorm_wrapper_matches_autograd_gradients():
    from phase4b_lib import FwdOnlyRMSNorm

    torch.manual_seed(11)
    norm_ref = nn.RMSNorm(64, eps=1e-6)
    norm_b5 = FwdOnlyRMSNorm(norm_ref)

    x1 = torch.randn(4, 16, 64, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    dy = torch.randn(4, 16, 64)

    y1 = norm_ref(x1)
    y1.backward(dy)
    grad_w_ref = norm_ref.weight.grad.detach().clone()
    norm_ref.weight.grad = None

    y2 = norm_b5(x2)
    y2.backward(dy)
    grad_w_b5 = norm_b5.weight.grad.detach().clone()

    assert torch.allclose(y1, y2, atol=1e-5, rtol=1e-5)
    assert torch.allclose(x1.grad, x2.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(grad_w_ref, grad_w_b5, atol=1e-5, rtol=1e-5)


def test_compute_logit_parity_metrics_zero_on_identical_and_positive_kl_on_perturbed():
    from phase4b_lib import compute_logit_parity_metrics

    torch.manual_seed(19)
    logits_ref = torch.randn(2, 16, 128, dtype=torch.float32)
    m_ident = compute_logit_parity_metrics(logits_ref, logits_ref.clone())
    assert m_ident["max_abs_diff"] == 0.0
    assert m_ident["mean_kl_div"] == pytest.approx(0.0, abs=1e-7)
    assert m_ident["top1_agreement"] == 1.0

    logits_pert = logits_ref + 0.05 * torch.randn_like(logits_ref)
    m_pert = compute_logit_parity_metrics(logits_ref, logits_pert)
    assert m_pert["max_abs_diff"] > 0.05
    assert m_pert["mean_kl_div"] > 0.0
    assert 0.8 <= m_pert["top1_agreement"] <= 1.0


def test_pack_token_sequences_produces_deterministic_batches():
    from phase4b_lib import pack_token_ids_into_batches

    token_lists = [list(range(10, 150)) for _ in range(20)]
    batches = pack_token_ids_into_batches(token_lists, batch_size=2, seq_len=64, max_batches=3)
    assert len(batches) == 3
    assert batches[0].shape == (2, 64)
    assert batches[0].dtype == torch.long
    batches2 = pack_token_ids_into_batches(token_lists, batch_size=2, seq_len=64, max_batches=3)
    assert all(torch.equal(a, b) for a, b in zip(batches, batches2))


def test_resolve_variant_flags_maps_all_phase4b_ablations():
    from phase4b_eval_worker import resolve_variant_flags

    f_neg_g4 = resolve_variant_flags("gemma4_e2b", "prefill_b4_s512", "NEG_tiled")
    assert f_neg_g4["patch_geglu"] is True
    assert f_neg_g4["patch_swiglu"] is False

    f_neg_l3 = resolve_variant_flags("llama3_2_3b", "prefill_b4_s512", "NEG_tiled")
    assert f_neg_l3["patch_swiglu"] is True
    assert f_neg_l3["patch_geglu"] is False

    f_b5 = resolve_variant_flags("qwen3_4b", "train_lora_b4_s512", "B5_fwd_only_rmsnorm")
    assert f_b5["use_b5_fwd_only_rmsnorm"] is True
    assert f_b5["patch_rmsnorm"] is False

    f_ak_dec = resolve_variant_flags("llama3_2_3b", "decode_kv_b4_c512", "AK_full")
    assert f_ak_dec["patch_decode_attn"] is True
    assert f_ak_dec["patch_rmsnorm"] is True


def test_apply_variant_to_model_invokes_patch_hf_cleanly():
    from phase4b_eval_worker import apply_variant_to_model

    m = _TinyCausalLM().to(torch.float32)
    rep, b5_count, fused_head = apply_variant_to_model(
        m,
        model_key="llama3_2_3b",
        regime="prefill",
        variant="NEG_tiled",
        softcap=None,
        rmsnorm_max_tile=512,
        chunk_tokens=64,
    )
    assert rep.swiglu_patched == 1
    assert b5_count == 0
    assert fused_head is None


def test_build_adamw_places_step_tensor_on_param_device():
    from phase4b_lib import build_lora_adamw

    lin = nn.Linear(16, 16, bias=False)
    opt_cpu = build_lora_adamw([lin.weight], lr=2e-4)
    assert opt_cpu.param_groups[0]["capturable"] is False
    loss = lin.weight.pow(2).sum()
    loss.backward()
    opt_cpu.step()
    assert opt_cpu.state[lin.weight]["step"].device == lin.weight.device

    opt_cap = build_lora_adamw([lin.weight], lr=2e-4, capturable=True)
    assert opt_cap.param_groups[0]["capturable"] is True


def test_summarize_convergence_comparison_computes_ppl_and_trajectory_mae():
    from phase4b_parity_convergence import summarize_convergence_comparison

    ref_curve = [3.2, 2.8, 2.5, 2.3]
    cand_curve = [3.201, 2.799, 2.502, 2.298]
    summary = summarize_convergence_comparison(
        ref_curve=ref_curve,
        cand_curve=cand_curve,
        ref_val_nll_before=3.10,
        cand_val_nll_before=3.10,
        ref_val_nll_after=2.40,
        cand_val_nll_after=2.402,
    )
    assert summary["steps"] == 4
    assert summary["trajectory_mae"] == pytest.approx(0.0015, abs=1e-6)
    assert summary["trajectory_max_abs_diff"] == pytest.approx(0.002, abs=1e-6)
    assert summary["ref_val_ppl_after"] == pytest.approx(math.exp(2.40), rel=1e-4)
    assert summary["cand_val_ppl_after"] == pytest.approx(math.exp(2.402), rel=1e-4)
    assert summary["val_ppl_rel_diff_pct"] < 0.25


def test_build_ablation_cells_covers_three_models_neg_tiled_b5_and_xprof():
    from phase4b_ablation_and_xprof import build_ablation_cells

    cells = build_ablation_cells()
    models = {c["model"] for c in cells}
    assert models == {"gemma4_e2b", "qwen3_4b", "llama3_2_3b"}

    variants = {c["variant"] for c in cells}
    assert {"B1_compile", "K1_rmsnorm", "B5_fwd_only_rmsnorm", "K2_scan_ce", "K3_decode_attn", "NEG_tiled", "AK_full", "AK_gated"} <= variants

    trace_cells = [c for c in cells if c.get("trace_name")]
    trace_names = {c["trace_name"] for c in trace_cells}
    assert {
        "llama3_prefill_B1",
        "llama3_prefill_NEG_tiled",
        "gemma4_prefill_NEG_tiled",
        "llama3_deckv_B1",
        "llama3_deckv_AK",
        "llama3_train_lora_B1",
        "llama3_train_lora_AK",
    } <= trace_names
    for tc in trace_cells:
        assert "paper/" not in tc.get("trace_tar", "")


def test_build_interleaved_schedule_counterbalances_trial_order():
    from phase4b_interleaved_trials import build_interleaved_schedule

    sched = build_interleaved_schedule(n_trials=6)
    dec_trials = [s for s in sched if s["model"] == "llama3_2_3b" and s["regime"] == "decode_kv"]
    t0 = [s["variant"] for s in dec_trials if s["trial"] == 0]
    t1 = [s["variant"] for s in dec_trials if s["trial"] == 1]
    assert len(t0) == 2 and len(t1) == 2
    assert t1 == list(reversed(t0))


def test_exit_cleanly_uses_os_exit_when_torch_tpu_loaded(monkeypatch: pytest.MonkeyPatch):
    import os
    import types
    from phase4b_lib import exit_cleanly

    exits: list[int] = []
    monkeypatch.setattr(os, "_exit", lambda code: exits.append(code))

    monkeypatch.delitem(sys.modules, "torch_tpu", raising=False)
    assert exit_cleanly(0) == 0
    assert exits == []

    monkeypatch.setitem(sys.modules, "torch_tpu", types.ModuleType("torch_tpu"))
    exit_cleanly(0)
    assert exits == [0]


def test_b5_fwd_only_rmsnorm_uses_jax_op_with_pytorch_autograd_and_prewarms(monkeypatch: pytest.MonkeyPatch):
    import types
    import phase4b_lib as p4b

    jax_ops_registered: list[str] = []
    autograd_fns: list[Any] = []

    fake_jax = types.ModuleType("jax")
    fake_jax.Array = torch.Tensor
    fake_jax.ShapeDtypeStruct = lambda shape, dtype: (shape, dtype)
    fake_jnp = types.ModuleType("jax.numpy")
    fake_jnp.float32 = torch.float32
    fake_pl = types.ModuleType("jax.experimental.pallas")
    fake_pl.BlockSpec = lambda *a, **kw: (a, kw)
    fake_exp = types.ModuleType("jax.experimental")
    fake_exp.pallas = fake_pl
    fake_jax.numpy = fake_jnp
    fake_jax.experimental = fake_exp
    monkeypatch.setitem(sys.modules, "jax", fake_jax)
    monkeypatch.setitem(sys.modules, "jax.numpy", fake_jnp)
    monkeypatch.setitem(sys.modules, "jax.experimental", fake_exp)
    monkeypatch.setitem(sys.modules, "jax.experimental.pallas", fake_pl)

    class _FakeJaxOp:
        def __init__(self, name: str):
            self.name = name

        def register_autograd(self, bwd_fn, setup_context=None):
            autograd_fns.append((bwd_fn, setup_context))

        def __call__(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            x_f32 = x.float()
            normed = x_f32 * torch.rsqrt(x_f32.pow(2).mean(-1, keepdim=True) + 1e-6)
            return normed.to(x.dtype) * w

    fake_pallas = types.SimpleNamespace(
        jax_op=lambda name, fn: (jax_ops_registered.append(name), _FakeJaxOp(name))[1]
    )
    fake_tpu = types.SimpleNamespace(pallas=fake_pallas)
    monkeypatch.setattr(torch, "tpu", fake_tpu, raising=False)
    p4b._B5_OP_CACHE.clear()

    orig_norm = nn.RMSNorm(256, eps=1e-6).to(torch.bfloat16)
    _ = p4b.FwdOnlyRMSNorm(orig_norm, max_tile=512, prewarm_tpu=True)

    # Must register exactly ONE jax_op (forward only — NO Pallas backward jax_op!)
    assert len(jax_ops_registered) == 1
    assert jax_ops_registered[0].startswith("pallas::autokernel_b5_rmsnorm_")
    assert len(autograd_fns) == 1

    # Verify registered PyTorch backward matches reference autograd
    bwd_fn, setup_ctx = autograd_fns[0]
    x_test = torch.randn(16, 256, dtype=torch.bfloat16, requires_grad=True)
    y_ref = orig_norm(x_test)
    dy = torch.randn_like(y_ref)
    dx_ref, dw_ref = torch.autograd.grad(y_ref, (x_test, orig_norm.weight), dy)

    class _Ctx:
        saved_tensors: tuple[torch.Tensor, ...] = ()

        def save_for_backward(self, *ts: torch.Tensor):
            self.saved_tensors = ts

    ctx = _Ctx()
    setup_ctx(ctx, (x_test.detach(), orig_norm.weight.detach()), y_ref.detach())
    dx_b5, dw_b5 = bwd_fn(ctx, dy)
    assert torch.allclose(dx_b5.float(), dx_ref.float(), atol=3e-2, rtol=3e-2)
    assert torch.allclose(dw_b5.float(), dw_ref.float(), atol=5e-2, rtol=5e-2)
    p4b._B5_OP_CACHE.clear()


def test_run_entrypoint_exits_cleanly_on_uncaught_exception_when_torch_tpu_loaded(
    monkeypatch: pytest.MonkeyPatch,
):
    import os
    import types
    from phase4b_lib import run_entrypoint

    exits: list[int] = []
    monkeypatch.setattr(os, "_exit", lambda code: exits.append(code))
    monkeypatch.setitem(sys.modules, "torch_tpu", types.ModuleType("torch_tpu"))

    def _boom() -> int:
        raise RuntimeError("tpu busy")

    rc = run_entrypoint(_boom)
    assert rc == 1
    assert exits == [1]

    exits.clear()
    rc_ok = run_entrypoint(lambda: 0)
    assert rc_ok == 0
    assert exits == [0]


def test_b5_tpu_pallas_vreg_kernel_avoids_intermediate_bf16_casts(monkeypatch: pytest.MonkeyPatch):
    """Bugfix #4 regression: B5 Pallas VREG kernel must scale in float32 and pack to bf16 once per store (never intermediate bf16 VREG pack/unpack at n=1024, grid=2)."""
    import types
    import phase4b_lib as p4b

    astype_target_dtypes: list[torch.dtype] = []
    sublane_broadcast_dtypes: list[torch.dtype] = []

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
        pallas=types.SimpleNamespace(jax_op=lambda _n, fn: lambda *ts: fn(*[_FakeArray(t.detach()) for t in ts]).t)
    )
    monkeypatch.setattr(torch, "tpu", fake_tpu, raising=False)
    p4b._B5_OP_CACHE.clear()

    torch.manual_seed(606)
    x512 = torch.randn(4, 256, 512, dtype=torch.bfloat16)
    w512 = torch.linspace(0.7, 1.3, 512, dtype=torch.bfloat16)
    op = p4b._get_or_register_b5_rmsnorm_tpu(eps=1e-5, fp32_weight_scale=False, max_tile=512)
    y = op(x512.reshape(-1, 512), w512).reshape(4, 256, 512)
    assert torch.bfloat16 not in sublane_broadcast_dtypes
    # grid=2 * 8 slices * 2 chunks = 32 output stores -> must have 32 terminal bf16 casts, NOT 64!
    assert astype_target_dtypes.count(torch.bfloat16) == 32
    y_ref = ((x512.float() * torch.rsqrt(x512.float().pow(2).mean(-1, keepdim=True) + 1e-5)) * w512.float()).to(
        torch.bfloat16
    )
    assert torch.allclose(y.float(), y_ref.float(), atol=2e-2, rtol=1e-2)
    p4b._B5_OP_CACHE.clear()


def test_b5_fwd_only_rmsnorm_patches_embedding_pallas_boundary():
    """B5_fwd_only_rmsnorm invokes Pallas jax_op without patch_hf(patch_rmsnorm=True); must still guard unscaled embed_tokens."""
    from phase4b_eval_worker import apply_variant_to_model

    class _CausalWithNorm(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(64, 32)
            self.norm = nn.RMSNorm(32, eps=1e-6)
            self.lm_head = nn.Linear(32, 64, bias=False)

        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            return self.lm_head(self.norm(self.embed_tokens(ids)))

    m = _CausalWithNorm()
    rep, b5_count, _ = apply_variant_to_model(
        m,
        model_key="llama3_2_3b",
        regime="train_lora",
        variant="B5_fwd_only_rmsnorm",
        softcap=None,
        rmsnorm_max_tile=512,
        chunk_tokens=64,
    )
    assert b5_count == 1
    assert rep.rmsnorm_patched == 0
    assert "_ak_pallas_scale" in m.embed_tokens._buffers

    ids = torch.randint(0, 64, (2, 8))
    c_fn = torch.compile(m, backend="eager", fullgraph=True)
    out = c_fn(ids)
    assert out.shape == (2, 8, 64)


def test_pack_token_sequences_prepends_bos_at_col0_when_tokenizer_omits_bos():
    """Gemma-4 AutoTokenizer.encode(add_special_tokens=True) omits bos_token_id=2; packed rows must prepend bos at col 0 without dropping stream tokens."""
    from phase4b_lib import pack_token_ids_into_batches, resolve_pack_bos_token_id

    class _GemmaLikeTok:
        bos_token_id = 2

        def encode(self, _text: str, add_special_tokens: bool = True) -> list[int]:
            return [105, 209]

    class _QwenLikeTok:
        bos_token_id = None

        def encode(self, _text: str, add_special_tokens: bool = True) -> list[int]:
            return [785, 1200]

    class _LlamaLikeTok:
        bos_token_id = 128000

        def encode(self, _text: str, add_special_tokens: bool = True) -> list[int]:
            return [128000, 791] if add_special_tokens else [791]

    assert resolve_pack_bos_token_id(_GemmaLikeTok()) == 2
    assert resolve_pack_bos_token_id(_QwenLikeTok()) is None
    assert resolve_pack_bos_token_id(_LlamaLikeTok()) is None

    batches = pack_token_ids_into_batches(
        [[10, 11, 12, 13, 14, 15, 16, 17]],
        batch_size=2,
        seq_len=4,
        max_batches=1,
        bos_token_id=2,
    )
    expected = torch.tensor([[2, 10, 11, 12], [2, 13, 14, 15]], dtype=torch.long)
    assert len(batches) == 1
    assert torch.equal(batches[0], expected)


def test_run_isolated_tpu_subprocess_strips_backend_autoload_disabler_and_uses_new_session(
    monkeypatch: pytest.MonkeyPatch,
):
    """Parent orchestrator sets TORCH_DEVICE_BACKEND_AUTOLOAD=0 to avoid holding /dev/vfio; child worker must NOT inherit it and must run in its own session."""
    import json
    import os
    from phase4b_lib import run_isolated_tpu_subprocess

    monkeypatch.setenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    monkeypatch.setenv("PARENT_SID_CHECK", str(os.getsid(0)))

    rc, out, _err = run_isolated_tpu_subprocess(
        [
            sys.executable,
            "-c",
            (
                "import json, os; "
                "print(json.dumps({"
                "'autoload': os.environ.get('TORCH_DEVICE_BACKEND_AUTOLOAD'), "
                "'new_session': os.getsid(0) != int(os.environ['PARENT_SID_CHECK'])"
                "}))"
            ),
        ]
    )
    assert rc == 0
    payload = json.loads(out.strip())
    assert payload["autoload"] is None
    assert payload["new_session"] is True









