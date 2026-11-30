#!/usr/bin/env python3
"""Deterministic vector figure synthesis for the Phase 5 LaTeX manuscript.

Reads verified empirical benchmark JSON artifacts under `paper/benchmarks/` and
verified XProf 2.24.2 HLO-category breakdowns to generate four accessible,
Type-42-font-embedded PDF figures under `paper/figures/` plus a provenance manifest.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
PAPER_DIR = REPO_ROOT / "paper"
BENCH_DIR = PAPER_DIR / "benchmarks"
FIG_DIR = PAPER_DIR / "figures"

# Okabe-Ito accessible palette (verified >= 3.0 WCAG 2.2 graphical contrast on #FFFFFF)
PALETTE = {
    "blue": "#0072B2",      # AK_gated / Selected policy
    "vermilion": "#D55E00", # Pruned / Negative control (NEG_tiled, B3)
    "green": "#009E73",     # K3 / Positive component
    "purple": "#CC79A7",    # K1 / Layout-sensitive component
    "black": "#111111",     # B1_compile baseline / Reference
    "gray": "#595959",      # Secondary structural categories
    "lightgray": "#D9D9D9", # Grid / neutral reference fill
}


def configure_mpl() -> None:
    mpl.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 7.8,
            "axes.titlesize": 8.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 7.8,
            "xtick.labelsize": 6.9,
            "ytick.labelsize": 6.9,
            "legend.fontsize": 6.3,
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def load_json(rel_path: str) -> dict[str, Any]:
    path = PAPER_DIR / rel_path
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def make_fig1_boundary_paradox(ablation: dict[str, Any]) -> dict[str, Any]:
    """Figure 1: (a) Suite 2 speedup sign-flips & selector decisions; (b) XProf decode breakdown."""
    cells = ablation["cells"]
    fig, (ax_a, ax_b) = plt.subplots(
        1,
        2,
        figsize=(7.0, 2.85),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.06},
    )

    models = [
        ("gemma4_e2b", "Gemma-4-E2B"),
        ("qwen3_4b", "Qwen3-4B"),
        ("llama3_2_3b", "Llama-3.2-3B*"),
    ]

    y_positions: list[float] = []
    y_labels: list[str] = []
    idx = 0.0
    for r_key, r_short in [("prefill", "Prefill"), ("decode_kv", "Decode"), ("train_lora", "Train")]:
        for m_key, m_short in models:
            y_positions.append(idx)
            y_labels.append(f"{m_short} · {r_short}")
            b1_ms = float(cells[f"{m_key}_{r_key}_B1_compile"]["median_ms"])

            neg_ms = float(cells[f"{m_key}_{r_key}_NEG_tiled"]["median_ms"])
            ax_a.plot(
                b1_ms / neg_ms,
                idx - 0.18,
                marker="X",
                markersize=5.0,
                color=PALETTE["vermilion"],
                linestyle="None",
                label="NEG_tiled (Pruned: H1 kOutput)" if idx == 0 else None,
                zorder=4,
            )

            k1_cell_key = f"{m_key}_{r_key}_K1_rmsnorm"
            if k1_cell_key in cells:
                k1_ms = float(cells[k1_cell_key]["median_ms"])
                is_qwen_train = m_key == "qwen3_4b" and r_key == "train_lora"
                ax_a.plot(
                    b1_ms / k1_ms,
                    idx,
                    marker="^" if is_qwen_train else "v",
                    markersize=4.8,
                    color=PALETTE["purple"],
                    linestyle="None",
                    label="K1 RMSNorm (Pruned: Rule 1b / VMEM)"
                    if idx == 0
                    else ("K1 RMSNorm (Selected: Qwen3 Train)" if is_qwen_train else None),
                    zorder=4,
                )

            ak_key = f"{m_key}_{r_key}_AK_gated"
            ak_speedup = 1.0 if r_key == "prefill" else b1_ms / float(cells[ak_key]["median_ms"])
            ax_a.plot(
                ak_speedup,
                idx + 0.18,
                marker="o",
                markersize=5.2,
                color=PALETTE["blue"],
                linestyle="None",
                label="AK_gated (HLO Selector Policy)" if idx == 0 else None,
                zorder=5,
            )
            if r_key == "decode_kv":
                ax_a.text(
                    ak_speedup + 0.025,
                    idx + 0.18,
                    f"{ak_speedup:.2f}x",
                    va="center",
                    ha="left",
                    fontsize=6.5,
                    fontweight="bold",
                    color=PALETTE["blue"],
                )
            idx += 1.0
        idx += 0.45

    ax_a.axvline(1.0, color=PALETTE["black"], linestyle="-", linewidth=0.9, zorder=2)
    ax_a.axvline(
        1.1386,
        color=PALETTE["purple"],
        linestyle="--",
        linewidth=0.85,
        zorder=2,
        label="Isolated k01 Micro-Bench (1.14x)",
    )
    for sep_y in (2.72, 6.17):
        ax_a.axhline(sep_y, color="#CCCCCC", linestyle=":", linewidth=0.7, zorder=1)

    ax_a.set_yticks(y_positions)
    ax_a.set_yticklabels(y_labels)
    ax_a.invert_yaxis()
    ax_a.set_xlim(0.86, 1.98)
    ax_a.set_xlabel("End-to-End Speedup vs. B1 (torch.compile)")
    ax_a.set_title("(a) Kernel Sign-Flip & Selector Gating")
    ax_a.grid(axis="x", color="#EAEAEA", linewidth=0.6, zorder=0)
    ax_a.legend(loc="lower right", frameon=True, framealpha=0.95, edgecolor="#CCCCCC", fontsize=5.9)

    # Panel (b): Verified 3-step XProf 2.24.2 Active TensorCore Breakdown on StaticCache Decode
    bars_labels = [
        "Gemma-4 B1",
        "Gemma-4 AK",
        "Qwen3-4B B1",
        "Qwen3-4B AK",
        "Llama-3.2* B1",
        "Llama-3.2* AK",
    ]
    sdpa_pad_ms = np.array([7.205, 0.000, 30.839, 0.000, 8.019, 0.000])
    conv_proj_ms = np.array([5.783, 5.944, 10.650, 11.494, 8.140, 7.995])
    other_ms = np.array([0.513, 0.543, 2.100, 2.885, 1.153, 1.199])

    yb = np.arange(len(bars_labels))
    ax_b.barh(
        yb,
        sdpa_pad_ms,
        height=0.60,
        color=PALETTE["vermilion"],
        edgecolor=PALETTE["black"],
        linewidth=0.5,
        hatch="///",
        label="128x-Padded SDPA + pad",
    )
    ax_b.barh(
        yb,
        conv_proj_ms,
        left=sdpa_pad_ms,
        height=0.60,
        color=PALETTE["blue"],
        edgecolor=PALETTE["black"],
        linewidth=0.5,
        hatch="",
        label="MXU Conv (MLP/QKV + K3)",
    )
    ax_b.barh(
        yb,
        other_ms,
        left=sdpa_pad_ms + conv_proj_ms,
        height=0.60,
        color=PALETTE["lightgray"],
        edgecolor=PALETTE["black"],
        linewidth=0.5,
        hatch="...",
        label="Norms / KV / Loop",
    )

    totals = sdpa_pad_ms + conv_proj_ms + other_ms
    for i, tot in enumerate(totals):
        ax_b.text(tot + 0.7, yb[i], f"{tot:.1f} ms", va="center", ha="left", fontsize=6.4)

    ax_b.set_yticks(yb)
    ax_b.set_yticklabels(bars_labels)
    ax_b.invert_yaxis()
    ax_b.set_xlim(0.0, 58.0)
    ax_b.set_xlabel("3-Step Active TensorCore Time (ms)")
    ax_b.set_title("(b) Decode HLO Time (XProf 2.24.2)")
    ax_b.grid(axis="x", color="#EAEAEA", linewidth=0.6, zorder=0)
    # Lower-right sits cleanly in empty space to the right of Llama-3.2* bars (17.3 ms, 9.2 ms)
    ax_b.legend(loc="lower right", frameon=True, framealpha=0.95, edgecolor="#CCCCCC", fontsize=5.7)

    out_pdf = FIG_DIR / "fig1_hlo_boundary_paradox.pdf"
    fig.savefig(out_pdf, format="pdf", dpi=600)
    plt.close(fig)
    return {
        "file": str(out_pdf.relative_to(PAPER_DIR)),
        "sources": [
            "benchmarks/phase4b_results/phase4b_ablation_results.json",
            "PHASE3_RESULTS.md",
            "PHASE4A_RESULTS.md",
            "PHASE4B_RESULTS.md",
        ],
        "estimator": "Panel (a): paired median step-time ratios across isolated subprocesses (*held-out model); Panel (b): exact 3-step XProf 2.24.2 HLO category self-time sums from baseline zero.",
        "alt_text": "Two-panel chart showing how standalone Pallas RMSNorm speedups reverse sign in HBM-resident prefill and training while yielding 1.19x to 1.79x gains in StaticCache decode via 100% elimination of 128x-padded FlashAttention.",
    }


def make_fig2_n6_and_superadditivity(n6: dict[str, Any], ablation: dict[str, Any]) -> dict[str, Any]:
    """Figure 2: (a) Suite 3 N=6 AB/BA paired trials + 95% CIs; (b) K1+K3 super-additivity."""
    fig, (ax_a, ax_b) = plt.subplots(
        1,
        2,
        figsize=(7.0, 2.90),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.07},
    )

    rows_spec = [
        ("gemma4_e2b", "prefill", "K1_rmsnorm", "Gemma-4 Prefill · K1 (Pruned)", "prune"),
        ("gemma4_e2b", "prefill", "NEG_tiled", "Gemma-4 Prefill · NEG_tiled (Pruned)", "prune"),
        ("gemma4_e2b", "decode_kv", "AK_gated", "Gemma-4 Decode · AK_gated*", "select"),
        ("gemma4_e2b", "train_lora", "AK_full", "Gemma-4 LoRA · AK_full (-2.98 GiB)", "parity"),
        ("gemma4_e2b", "train_lora", "AK_gated", "Gemma-4 LoRA · AK_gated (-2.99 GiB)", "parity"),
        ("qwen3_4b", "prefill", "K1_rmsnorm", "Qwen3 Prefill · K1* (Pruned)", "prune"),
        ("qwen3_4b", "prefill", "NEG_tiled", "Qwen3 Prefill · NEG_tiled* (Pruned)", "prune"),
        ("qwen3_4b", "decode_kv", "AK_gated", "Qwen3 Decode · AK_gated*", "select"),
        ("qwen3_4b", "train_lora", "AK_full", "Qwen3 LoRA · AK_full (-1.17 GiB)", "parity"),
        ("qwen3_4b", "train_lora", "AK_gated", "Qwen3 LoRA · AK_gated (-1.15 GiB)", "parity"),
    ]

    rng = np.random.default_rng(20261130)
    y_coords = np.arange(len(rows_spec), dtype=float)
    style_map = {
        "select": (PALETTE["blue"], "o", "Selected (p = 0.03125)"),
        "prune": (PALETTE["vermilion"], "X", "Pruned by Outer Selector"),
        "parity": (PALETTE["green"], "s", "LoRA Memory-Saving Parity"),
    }
    seen_roles: set[str] = set()

    for idx, (m_key, r_key, c_key, label, role) in enumerate(rows_spec):
        rec = n6["comparisons"][m_key][r_key]["vs_B1_compile"][c_key]
        pairs = np.array(rec["pair_speedups"], dtype=float)
        geomean = float(rec["speedup_geomean"])
        ci_lo = float(rec["ci95_speedup_low"])
        ci_hi = float(rec["ci95_speedup_high"])
        color, marker, role_lbl = style_map[role]

        jitter = rng.uniform(-0.14, 0.14, size=len(pairs))
        ax_a.scatter(
            pairs,
            np.full_like(pairs, idx) + jitter,
            s=12,
            facecolors="none",
            edgecolors=color,
            linewidths=0.8,
            alpha=0.85,
            zorder=3,
        )
        ax_a.errorbar(
            geomean,
            idx,
            xerr=[[max(0.0, geomean - ci_lo)], [max(0.0, ci_hi - geomean)]],
            fmt=marker,
            markersize=4.6,
            color=color,
            ecolor=color,
            elinewidth=1.2,
            capsize=2.4,
            label=role_lbl if role not in seen_roles else None,
            zorder=5,
        )
        seen_roles.add(role)

    ax_a.axvline(1.0, color=PALETTE["black"], linestyle="-", linewidth=0.9, zorder=2)
    ax_a.axhline(4.5, color="#CCCCCC", linestyle=":", linewidth=0.7, zorder=1)
    ax_a.set_yticks(y_coords)
    ax_a.set_yticklabels([r[3] for r in rows_spec], fontsize=6.4)
    ax_a.invert_yaxis()
    ax_a.set_xlim(0.84, 1.95)
    ax_a.set_xlabel("Paired Speedup vs. B1 (N=6 AB/BA, 95% CI)")
    ax_a.set_title("(a) N=6 Paired Trials (*p=0.03125)")
    ax_a.grid(axis="x", color="#EAEAEA", linewidth=0.6, zorder=0)
    ax_a.legend(loc="lower right", frameon=True, framealpha=0.95, edgecolor="#CCCCCC", fontsize=5.9)

    # Panel (b): Super-additive VMEM residency across Gemma-4 and Held-Out Llama-3.2
    p3_g4_b1 = float(load_json("benchmarks/phase3_results/gemma4_dec8_B1.json")["median_ms"])
    p3_g4_k1 = float(load_json("benchmarks/phase3_results/gemma4_dec8_K1.json")["median_ms"])
    p3_g4_k3 = float(load_json("benchmarks/phase3_results/gemma4_dec8_K3.json")["median_ms"])
    p3_g4_ak = float(load_json("benchmarks/phase3_results/gemma4_dec8_AK.json")["median_ms"])

    cells = ablation["cells"]
    l3_b1 = float(cells["llama3_2_3b_decode_kv_B1_compile"]["median_ms"])
    l3_k1 = float(cells["llama3_2_3b_decode_kv_K1_rmsnorm"]["median_ms"])
    l3_k3 = float(cells["llama3_2_3b_decode_kv_K3_decode_attn"]["median_ms"])
    l3_ak = float(cells["llama3_2_3b_decode_kv_AK_gated"]["median_ms"])

    groups = ["Gemma-4-E2B\n(Decode B=8, S=1)", "Llama-3.2-3B*\n(StaticCache B=4)"]
    xg = np.arange(len(groups))
    width = 0.18

    variants_data = [
        ("B1 (compile)", [p3_g4_b1, l3_b1], PALETTE["lightgray"], ""),
        ("K1 Only", [p3_g4_k1, l3_k1], PALETTE["purple"], "///"),
        ("K3 Only", [p3_g4_k3, l3_k3], PALETTE["green"], "\\\\\\"),
        ("K1+K3 (Co-Res.)", [p3_g4_ak, l3_ak], PALETTE["blue"], "..."),
    ]

    for i, (v_lbl, vals, col, hatch) in enumerate(variants_data):
        offset = (i - 1.5) * width
        rects = ax_b.bar(
            xg + offset,
            vals,
            width=width,
            color=col,
            edgecolor=PALETTE["black"],
            linewidth=0.6,
            hatch=hatch,
            label=v_lbl,
            zorder=3,
        )
        for g_idx, (rect, val) in enumerate(zip(rects, vals)):
            dy = 0.50 if (g_idx == 0 and i == 0) else 0.14
            dx = -0.02 if (g_idx == 0 and i == 0) else (0.02 if (g_idx == 0 and i == 1) else 0.0)
            ax_b.text(
                rect.get_x() + rect.get_width() / 2.0 + dx,
                val + dy,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=5.7,
            )

    ax_b.annotate(
        "Super-additive\n-0.14 ms extra",
        xy=(0 + 1.5 * width, p3_g4_ak + 0.65),
        xytext=(0 + 0.35 * width, 5.95),
        arrowprops={"arrowstyle": "->", "lw": 0.75, "color": PALETTE["blue"]},
        fontsize=6.0,
        ha="center",
        color=PALETTE["blue"],
        fontweight="bold",
    )
    ax_b.annotate(
        "-0.75 ms\nsuper-add.",
        xy=(1 + 1.5 * width, l3_ak + 0.62),
        xytext=(1 + 1.12 * width, 6.20),
        arrowprops={"arrowstyle": "->", "lw": 0.75, "color": PALETTE["blue"]},
        fontsize=5.9,
        ha="left",
        color=PALETTE["blue"],
        fontweight="bold",
    )

    ax_b.set_xticks(xg)
    ax_b.set_xticklabels(groups)
    ax_b.set_xlim(-0.48, 1.72)
    ax_b.set_ylim(0.0, 11.2)
    ax_b.set_ylabel("Median Step Latency (ms, Zero Base)")
    ax_b.set_title("(b) Super-Additive VMEM Decode")
    ax_b.grid(axis="y", color="#EAEAEA", linewidth=0.6, zorder=0)
    ax_b.legend(
        loc="upper center",
        ncol=2,
        frameon=True,
        framealpha=0.95,
        edgecolor="#CCCCCC",
        fontsize=5.8,
        columnspacing=0.9,
    )

    out_pdf = FIG_DIR / "fig2_n6_paired_trials.pdf"
    fig.savefig(out_pdf, format="pdf", dpi=600)
    plt.close(fig)
    return {
        "file": str(out_pdf.relative_to(PAPER_DIR)),
        "sources": [
            "benchmarks/phase4b_results/phase4b_interleaved_n6.json",
            "benchmarks/phase4b_results/phase4b_ablation_results.json",
            "benchmarks/phase3_results/gemma4_dec8_B1.json",
            "benchmarks/phase3_results/gemma4_dec8_K1.json",
            "benchmarks/phase3_results/gemma4_dec8_K3.json",
            "benchmarks/phase3_results/gemma4_dec8_AK.json",
        ],
        "estimator": "Panel (a): all N=6 individual AB/BA paired trial ratios plus geomean and 10,000-resample bootstrap 95% CI; Panel (b): isolated-subprocess steady-state median step latency (ms) from zero baseline.",
        "alt_text": "Panel (a) shows N=6 paired speedup distributions and 95% CIs for Gemma-4-E2B and Qwen3-4B; Panel (b) shows super-additive latency reductions when combining K1 Pallas RMSNorm and K3 unpadded GQA decode on Gemma-4-E2B and Llama-3.2-3B.",
    }


def make_fig3_convergence_and_b3(
    parity_conv: dict[str, Any], b3_tokamax: dict[str, Any], ablation: dict[str, Any]
) -> dict[str, Any]:
    """Figure 3: (a) 100-step WikiText-2 LoRA loss curves; (b) B3 Tokamax vs AK_K2 & HBM savings."""
    fig, (ax_a, ax_b) = plt.subplots(
        1,
        2,
        figsize=(7.0, 2.85),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.06},
    )

    steps = np.arange(1, 101)
    model_specs = [
        ("gemma4_e2b", "Gemma-4-E2B", PALETTE["blue"]),
        ("qwen3_4b", "Qwen3-4B", PALETTE["vermilion"]),
        ("llama3_2_3b", "Llama-3.2-3B", PALETTE["green"]),
    ]

    for m_key, m_lbl, col in model_specs:
        runs = parity_conv["models"][m_key]["lora_100_step_convergence"]["runs"]
        comps = parity_conv["models"][m_key]["lora_100_step_convergence"]["comparisons_vs_B1"]
        mae = float(comps["AK_gated"]["trajectory_mae"])
        b1_curve = np.array(runs["B1_compile"]["loss_curve"], dtype=float)
        ak_curve = np.array(runs["AK_gated"]["loss_curve"], dtype=float)

        ax_a.plot(
            steps,
            b1_curve,
            color=col,
            linestyle="-",
            linewidth=0.95,
            alpha=0.45,
            label=f"{m_lbl} · B1",
        )
        ax_a.plot(
            steps,
            ak_curve,
            color=col,
            linestyle="--",
            linewidth=1.15,
            marker="o" if m_key == "gemma4_e2b" else ("s" if m_key == "qwen3_4b" else "^"),
            markevery=14,
            markersize=3.5,
            label=f"{m_lbl} · AK_gated (MAE={mae:.4f})",
        )

    ax_a.set_xlim(1, 100)
    ax_a.set_ylim(1.4, 6.45)
    ax_a.set_xlabel("LoRA Fine-Tuning Step (B=4, S=256, Foreach AdamW)")
    ax_a.set_ylabel("Training Cross-Entropy Loss (nats)")
    ax_a.set_title("(a) 100-Step WikiText-2 LoRA Convergence")
    ax_a.grid(True, color="#EAEAEA", linewidth=0.6, zorder=0)
    ax_a.legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor="#CCCCCC", fontsize=5.7, ncol=1)

    m_keys = ["gemma4_e2b", "qwen3_4b", "llama3_2_3b"]
    m_titles = [
        "Gemma-4\nV=262k (cap=30)",
        "Qwen3-4B\nV=151,936",
        "Llama-3.2*\nV=128,256",
    ]
    b1_lat = [float(b3_tokamax["models"][k]["latency_fwd_bwd_ms"]["B1_materialized_xla"]) for k in m_keys]
    b3_lat = [float(b3_tokamax["models"][k]["latency_fwd_bwd_ms"]["B3_tokamax_pallas_mosaic"]) for k in m_keys]
    ak_lat = [float(b3_tokamax["models"][k]["latency_fwd_bwd_ms"]["AK_K2_jax_scan_c512"]) for k in m_keys]

    xb = np.arange(len(m_keys))
    w = 0.24
    ax_b.bar(
        xb - w,
        b1_lat,
        width=w,
        color=PALETTE["lightgray"],
        edgecolor=PALETTE["black"],
        linewidth=0.6,
        hatch="",
        label="B1 Materialized XLA (2.0–4.0 GiB)",
        zorder=3,
    )
    rects_b3 = ax_b.bar(
        xb,
        b3_lat,
        width=w,
        color=PALETTE["vermilion"],
        edgecolor=PALETTE["black"],
        linewidth=0.6,
        hatch="///",
        label="B3 Tokamax Mosaic TPU",
        zorder=3,
    )
    rects_ak = ax_b.bar(
        xb + w,
        ak_lat,
        width=w,
        color=PALETTE["blue"],
        edgecolor=PALETTE["black"],
        linewidth=0.6,
        hatch="...",
        label="AK_K2 Token-Scan CE (0.5–1.0 GiB)",
        zorder=3,
    )

    for rect, val in zip(rects_b3, b3_lat):
        ax_b.text(
            rect.get_x() + rect.get_width() / 2.0,
            val + 1.8,
            f"{val:.1f}",
            ha="center",
            va="bottom",
            fontsize=6.1,
            color=PALETTE["vermilion"],
            fontweight="bold",
        )
    for rect, val in zip(rects_ak, ak_lat):
        ax_b.text(
            rect.get_x() + rect.get_width() / 2.0,
            val + 1.8,
            f"{val:.1f}",
            ha="center",
            va="bottom",
            fontsize=6.1,
            color=PALETTE["blue"],
            fontweight="bold",
        )

    ax_b.annotate(
        "+9.34 nats\nsoftcap bug",
        xy=(0.0, b3_lat[0] + 7.5),
        xytext=(0.0, 52.0),
        arrowprops={"arrowstyle": "->", "lw": 0.75, "color": PALETTE["vermilion"]},
        ha="center",
        fontsize=6.0,
        color=PALETTE["vermilion"],
        fontweight="bold",
    )
    ax_b.annotate(
        "8.86x faster\n(v_tile=128)",
        xy=(1.0 + w, ak_lat[1] + 7.0),
        xytext=(1.55, 62.0),
        arrowprops={"arrowstyle": "->", "lw": 0.75, "color": PALETTE["blue"]},
        ha="center",
        fontsize=6.0,
        color=PALETTE["blue"],
        fontweight="bold",
    )

    _ = ablation["cells"]["gemma4_e2b_train_lora_AK_gated"]["peak_hbm_gib"]

    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(m_titles, fontsize=6.5)
    ax_b.set_ylim(0.0, 126.0)
    ax_b.set_ylabel("Fwd+Bwd Linear+CE (ms, B·S=2,048)")
    ax_b.set_title("(b) B3 (Tokamax) vs. AK_K2 Scan CE")
    ax_b.grid(axis="y", color="#EAEAEA", linewidth=0.6, zorder=0)
    ax_b.legend(loc="upper left", frameon=True, framealpha=0.95, edgecolor="#CCCCCC", fontsize=5.8)

    out_pdf = FIG_DIR / "fig3_lora_convergence_and_hbm.pdf"
    fig.savefig(out_pdf, format="pdf", dpi=600)
    plt.close(fig)
    return {
        "file": str(out_pdf.relative_to(PAPER_DIR)),
        "sources": [
            "benchmarks/phase4b_results/phase4b_parity_convergence.json",
            "benchmarks/phase4b_results/b3_tokamax_realistic_benchmark.json",
            "benchmarks/phase4b_results/phase4b_ablation_results.json",
        ],
        "estimator": "Panel (a): exact per-step training cross-entropy loss over 100 WikiText-2 LoRA steps; Panel (b): steady-state median forward+backward Linear+CE latency (ms) on 2,048 pretrained hidden states from zero baseline.",
        "alt_text": "Panel (a) shows 100-step LoRA loss curves matching B1 within 0.0007 to 0.0060 nats MAE across all three models; Panel (b) shows AK_K2 outperforming OpenXLA Tokamax by 1.57x to 8.86x while avoiding softcapping and prompt-masking loss errors.",
    }


def make_fig4_cascade_and_k01() -> dict[str, Any]:
    """Figure 4: (a) Staged Gemma-4 StaticCache decode cascade; (b) Inner Pallas k01 trajectory."""
    fig, (ax_a, ax_b) = plt.subplots(
        1,
        2,
        figsize=(7.0, 2.75),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.08, 1.08], "wspace": 0.06},
    )

    p3_b1 = float(load_json("benchmarks/phase3_results/gemma4_deckv_B1.json")["median_ms"])
    p4a_b1_patch = float(load_json("benchmarks/phase4a_results/p4a_gemma4_deckv_B1_patched.json")["median_ms"])
    p4a_k3_patch = float(load_json("benchmarks/phase4a_results/p4a_gemma4_deckv_K3_patched.json")["median_ms"])
    p4a_ak_patch = float(load_json("benchmarks/phase4a_results/p4a_gemma4_deckv_AK_patched.json")["median_ms"])

    stages = [
        "Stock B1\n(3,408 mods)",
        "+StaticCache\n0-D Fix",
        "+K3 Unpadded\nGQA Einsum",
        "+K1 1D-w_ref\nPallas Norm",
    ]
    latencies = [p3_b1, p4a_b1_patch, p4a_k3_patch, p4a_ak_patch]
    rooflines = ["2.1% HBM", "26.5%", "36.1%", "37.3%"]
    colors = [PALETTE["lightgray"], PALETTE["gray"], PALETTE["green"], PALETTE["blue"]]
    hatches = ["", "///", "\\\\\\", "..."]

    xs = np.arange(len(stages))
    bars = ax_a.bar(
        xs,
        latencies,
        width=0.52,
        color=colors,
        edgecolor=PALETTE["black"],
        linewidth=0.65,
        zorder=3,
    )
    for bar, h in zip(bars, hatches):
        bar.set_hatch(h)

    for i, (lat, rf) in enumerate(zip(latencies, rooflines)):
        sp = p3_b1 / lat
        lbl = f"{lat:.2f} ms\n({rf})" if i == 0 else f"{lat:.2f} ms\n{sp:.1f}x ({rf})"
        ax_a.text(
            xs[i],
            lat + 1.8,
            lbl,
            ha="center",
            va="bottom",
            fontsize=5.8,
            fontweight="bold" if i == 3 else "normal",
        )

    ax_a.set_xticks(xs)
    ax_a.set_xticklabels(stages, fontsize=6.4)
    ax_a.set_ylim(0.0, 94.0)
    ax_a.set_ylabel("Median Decode Latency (ms, Zero Base)")
    ax_a.set_title("(a) Gemma-4 StaticCache Cascade (21.5x)")
    ax_a.grid(axis="y", color="#EAEAEA", linewidth=0.6, zorder=0)

    iters = [
        "JAX Ref\nBaseline",
        "Iter 1\nSingle-Pass",
        "Iter 2\nemit_pipeline",
        "Iter 3 (Best)\n2-Way VREG",
        "Iter 4\n0-Spill Stream",
    ]
    harness_us = np.array([29.455, 27.283, 29.535, 26.085, 27.365])
    custom_us = np.array([np.nan, 4.1825, 6.2397, 4.0640, 4.5459])
    spills = [None, 750, 359, 535, 0]
    verdicts = ["Ref", "Accept", "Reject", "Best (1.14x)", "Reject"]

    xi = np.arange(len(iters))
    ax_b.plot(
        xi,
        harness_us,
        color=PALETTE["blue"],
        marker="o",
        linewidth=1.3,
        markersize=5.0,
        label="Paired Harness Latency (us)",
        zorder=4,
    )
    ax_b.plot(
        xi[1:],
        custom_us[1:],
        color=PALETTE["purple"],
        marker="s",
        linestyle="--",
        linewidth=1.1,
        markersize=4.5,
        label="Device tpu_custom_call (us, LLO)",
        zorder=4,
    )

    for i, (hu, sp, vd) in enumerate(zip(harness_us, spills, verdicts)):
        sp_txt = f"{hu:.2f} us\n({vd})" if sp is None else f"{hu:.2f} us\n({sp} spills)"
        ax_b.text(
            xi[i],
            hu + 1.5,
            sp_txt,
            ha="center",
            va="bottom",
            fontsize=5.9,
            fontweight="bold" if i == 3 else "normal",
            color=PALETTE["blue"] if i == 3 else PALETTE["black"],
        )

    ax_b.set_xticks(xi)
    ax_b.set_xticklabels(iters, fontsize=6.2)
    ax_b.set_xlim(-0.35, 4.35)
    ax_b.set_ylim(0.0, 36.8)
    ax_b.set_ylabel("Execution Time (us, Zero Base)")
    ax_b.set_title("(b) Inner Pallas k01 Search & VREG Spills")
    ax_b.grid(axis="y", color="#EAEAEA", linewidth=0.6, zorder=0)
    # Center-right sits in empty band between ~26 us harness curve and ~4.5 us custom_call curve
    ax_b.legend(loc="center right", frameon=True, framealpha=0.95, edgecolor="#CCCCCC", fontsize=6.0)

    out_pdf = FIG_DIR / "fig4_bilevel_architecture_and_k01.pdf"
    fig.savefig(out_pdf, format="pdf", dpi=600)
    plt.close(fig)
    return {
        "file": str(out_pdf.relative_to(PAPER_DIR)),
        "sources": [
            "benchmarks/phase3_results/gemma4_deckv_B1.json",
            "benchmarks/phase4a_results/p4a_gemma4_deckv_B1_patched.json",
            "benchmarks/phase4a_results/p4a_gemma4_deckv_K3_patched.json",
            "benchmarks/phase4a_results/p4a_gemma4_deckv_AK_patched.json",
            "PHASE3_RESULTS.md",
        ],
        "estimator": "Panel (a): isolated-subprocess steady-state median step latency (ms) and XProf 2.24.2 HBM roofline utilization; Panel (b): paired standalone harness time (us) and XProf LLO custom-call latency/VREG spill counts from zero baseline.",
        "alt_text": "Panel (a) shows Gemma-4-E2B StaticCache decode latency dropping 21.47x from 77.17 ms to 3.60 ms across three interventions; Panel (b) shows the 4-iteration Pallas RMSNorm trajectory where Iteration 3 (535 VREG spills, 26.09 us) outperforms zero-spill Iteration 4 (27.37 us).",
    }


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    configure_mpl()

    ablation = load_json("benchmarks/phase4b_results/phase4b_ablation_results.json")
    n6 = load_json("benchmarks/phase4b_results/phase4b_interleaved_n6.json")
    parity_conv = load_json("benchmarks/phase4b_results/phase4b_parity_convergence.json")
    b3_tokamax = load_json("benchmarks/phase4b_results/b3_tokamax_realistic_benchmark.json")

    manifest = {
        "schema_version": "1.0",
        "palette": "okabe_ito_on_white",
        "pdf_fonttype": 42,
        "figures": [
            make_fig1_boundary_paradox(ablation),
            make_fig2_n6_and_superadditivity(n6, ablation),
            make_fig3_convergence_and_b3(parity_conv, b3_tokamax, ablation),
            make_fig4_cascade_and_k01(),
        ],
    }

    manifest_path = FIG_DIR / "figure_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Generated {len(manifest['figures'])} vector PDFs and {manifest_path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
