import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# -------------------- Paths --------------------
SPATIAL_CSV = Path("/mnt/workspace/pi05_repro/outputs/stage1_ablation/stage1_summary.csv")
L10_CSV = Path("/mnt/workspace/pi05_repro/outputs/stage1_libero10/libero10_summary.csv")
OUT_DIR = Path("/mnt/workspace/pi05_repro/outputs/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# -------------------- Global Paper Style --------------------
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.labelweight": "bold",
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

# Colorblind-friendly publication palette
C_BLUE = "#1F6AA5"
C_ORANGE = "#E67E22"
C_TEAL = "#16A085"
C_RED = "#C0392B"
C_PURPLE = "#7D3C98"
C_GRAY = "#7F8C8D"
C_DARK = "#2C3E50"


def load_data():
    df_sp = pd.read_csv(SPATIAL_CSV)
    df_l10 = pd.read_csv(L10_CSV)
    for df in (df_sp, df_l10):
        df["compile"] = df["compile"].astype(str).str.lower() == "true"
        df["chunk_ms"] = df["chunk_ms"].astype(float)
        df["ctrl_hz"] = df["ctrl_hz"].astype(float)
        df["peak_vram_gb"] = df["peak_vram_gb"].astype(float)
        df["success_pct"] = df["success_pct"].astype(float)
    return df_sp, df_l10


def save_fig(fig, stem: str):
    png_path = OUT_DIR / f"{stem}.png"
    pdf_path = OUT_DIR / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[Saved] {png_path} ({png_path.stat().st_size / 1024:.1f} KB) + .pdf")


# ==============================================================================
# Figure 1: Latency Decomposition (VLM Prefill vs. Flow Matching Denoising)
# ==============================================================================
def plot_fig1_latency_breakdown(df_sp: pd.DataFrame, df_l10: pd.DataFrame):
    # Eager bf16 (chunk=10) scaling on Spatial & LIBERO-10
    eager_sp = df_sp[
        (df_sp["chunk_steps"] == 10) & (df_sp["precision"] == "bfloat16") & (~df_sp["compile"])
    ].sort_values("denoise_steps")
    eager_l10 = df_l10[
        (df_l10["chunk_steps"] == 10) & (df_l10["precision"] == "bfloat16") & (~df_l10["compile"])
    ].sort_values("denoise_steps")

    # Linear regression: latency = prefill_ms + step_ms * N_denoise
    slope_sp, intercept_sp = np.polyfit(eager_sp["denoise_steps"], eager_sp["chunk_ms"], 1)
    slope_l10, intercept_l10 = np.polyfit(eager_l10["denoise_steps"], eager_l10["chunk_ms"], 1)

    # Compiled bf16 points: L10 d=2, L10 d=3, Spatial d=10
    c_d2 = float(df_l10.loc[df_l10["exp_id"] == "L10_compile_d2", "chunk_ms"].iloc[0])
    c_d3 = float(df_l10.loc[df_l10["exp_id"] == "L10_compile_d3", "chunk_ms"].iloc[0])
    c_d10 = float(df_sp.loc[df_sp["exp_id"] == "C2_bf16_compile", "chunk_ms"].iloc[0])
    comp_steps = np.array([2, 3, 10], dtype=float)
    comp_ms = np.array([c_d2, c_d3, c_d10], dtype=float)
    slope_comp, intercept_comp = np.polyfit(comp_steps, comp_ms, 1)

    print(
        f"[Fig1 Fit] Eager(Spatial): Prefill={intercept_sp:.1f} ms, Step={slope_sp:.2f} ms/step | "
        f"Eager(L10): Prefill={intercept_l10:.1f} ms, Step={slope_l10:.2f} ms/step | "
        f"Compile: Prefill={intercept_comp:.1f} ms, Step={slope_comp:.2f} ms/step"
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # --- Panel A: Linear Scaling ---
    x_line = np.linspace(0, 10.5, 100)
    ax1.plot(x_line, intercept_sp + slope_sp * x_line, color=C_BLUE, lw=2.0, alpha=0.85,
             label=f"Eager BF16 (Spatial): {intercept_sp:.1f} + {slope_sp:.1f}×N ms")
    ax1.scatter(eager_sp["denoise_steps"], eager_sp["chunk_ms"], color=C_BLUE, s=55, zorder=5, edgecolor="white")

    ax1.plot(x_line, intercept_l10 + slope_l10 * x_line, color=C_ORANGE, lw=1.8, ls="--", alpha=0.85,
             label=f"Eager BF16 (LIBERO-10): {intercept_l10:.1f} + {slope_l10:.1f}×N ms")
    ax1.scatter(eager_l10["denoise_steps"], eager_l10["chunk_ms"], color=C_ORANGE, marker="s", s=50, zorder=5, edgecolor="white")

    ax1.plot(x_line, intercept_comp + slope_comp * x_line, color=C_TEAL, lw=2.2, alpha=0.9,
             label=f"torch.compile BF16: {intercept_comp:.1f} + {slope_comp:.1f}×N ms")
    ax1.scatter(comp_steps, comp_ms, color=C_TEAL, marker="*", s=150, zorder=6, edgecolor="white", linewidth=0.7)

    # Mark y-intercepts (VLM Prefill fixed cost)
    ax1.axhline(intercept_sp, color=C_BLUE, lw=1.0, ls=":", alpha=0.6)
    ax1.annotate(
        f"VLM Prefill Floor\n~{intercept_sp:.0f} ms (Eager)\n~{intercept_comp:.0f} ms (Compiled)",
        xy=(0.15, intercept_sp), xytext=(2.2, 42),
        fontsize=8.8, color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.3", fc="#F8F9F9", ec="#BDC3C7"),
        arrowprops=dict(arrowstyle="->", color=C_DARK, lw=1.1, connectionstyle="arc3,rad=-0.15"),
    )

    ax1.set_title("(a) Chunk Latency vs. Flow Matching Steps (N)")
    ax1.set_xlabel("Denoising Integration Steps (N)")
    ax1.set_ylabel("Per-Chunk GPU Latency (ms)")
    ax1.set_xlim(-0.3, 10.8)
    ax1.set_ylim(0, 355)
    ax1.set_xticks([0, 1, 2, 3, 5, 10])
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92)

    # --- Panel B: Stacked Breakdown ---
    sp_d10 = float(eager_sp.loc[eager_sp["denoise_steps"] == 10, "chunk_ms"].iloc[0])
    sp_d5 = float(eager_sp.loc[eager_sp["denoise_steps"] == 5, "chunk_ms"].iloc[0])
    sp_d2 = float(eager_sp.loc[eager_sp["denoise_steps"] == 2, "chunk_ms"].iloc[0])

    labels = [
        "Eager\n(N=10)",
        "Eager\n(N=5)",
        "Eager\n(N=2)",
        "Compile\n(N=10)",
        "Compile\n(N=3)",
        "Compile\n(N=2)",
    ]
    totals = np.array([sp_d10, sp_d5, sp_d2, c_d10, c_d3, c_d2])
    prefills = np.array([intercept_sp, intercept_sp, intercept_sp, intercept_comp, intercept_comp, intercept_comp])
    denoises = np.maximum(totals - prefills, 0.0)

    x = np.arange(len(labels))
    w = 0.56
    ax2.bar(x, prefills, width=w, color=C_BLUE, alpha=0.88, label="VLM Prefill (3B PaliGemma)")
    ax2.bar(x, denoises, width=w, bottom=prefills, color=C_ORANGE, alpha=0.90, label="Action Expert Denoising (300M)")

    for i, (tot, pf, dn) in enumerate(zip(totals, prefills, denoises)):
        speedup = sp_d10 / tot
        tag = f"{tot:.1f} ms\n({speedup:.2f}×)" if i > 0 else f"{tot:.1f} ms\n(1.00×)"
        ax2.text(i, tot + 6, tag, ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=C_DARK)
        if dn > 28:
            ax2.text(i, pf + dn / 2, f"{dn/tot*100:.0f}%", ha="center", va="center", fontsize=8.2, color="white", fontweight="bold")
        ax2.text(i, pf / 2, f"{pf/tot*100:.0f}%", ha="center", va="center", fontsize=8.2, color="white", fontweight="bold")

    ax2.set_title("(b) Latency Breakdown: Prefill vs. Denoising")
    ax2.set_ylabel("Per-Chunk GPU Latency (ms)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylim(0, 355)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92)

    fig.suptitle("π0.5 Inference Latency Decomposition on NVIDIA A10 (BF16, chunk_steps=10)",
                 fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_fig(fig, "fig1_latency_breakdown")


# ==============================================================================
# Figure 2: Short-Horizon (Spatial) vs. Long-Horizon (LIBERO-10) Drop-off
# ==============================================================================
def plot_fig2_spatial_vs_libero10(df_sp: pd.DataFrame, df_l10: pd.DataFrame):
    sp_map = df_sp.set_index("exp_id").to_dict(orient="index")
    l10_map = df_l10.set_index("exp_id").to_dict(orient="index")

    pairs = [
        ("Baseline\n(c10, d10)", "A2_baseline_10", "L10_baseline_c10_d10"),
        ("Chunk=25\n(d10)",      "A3_chunk25",     "L10_chunk25"),
        ("Chunk=50\n(d10)",      "A4_chunk50",     "L10_chunk50"),
        ("Denoise=5\n(c10)",     "B1_denoise5",    "L10_denoise5"),
        ("Denoise=2\n(c10)",     "B3_denoise2",    "L10_denoise2"),
        ("Denoise=1\n(c10)",     "B4_denoise1",    "L10_denoise1"),
        ("INT8 VLM\n(c10, d10)", "C3_int8_vlm",    "L10_int8_vlm"),
    ]

    labels = [p[0] for p in pairs]
    sp_succ = [sp_map[p[1]]["success_pct"] for p in pairs]
    l10_succ = [l10_map[p[2]]["success_pct"] for p in pairs]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.7), gridspec_kw={"width_ratios": [1.25, 1.0]})

    # --- Panel A: Grouped Bar Chart ---
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax1.bar(x - w / 2, sp_succ, width=w, color=C_BLUE, alpha=0.88, label="LIBERO-Spatial (Short-Horizon)")
    b2 = ax1.bar(x + w / 2, l10_succ, width=w, color=C_ORANGE, alpha=0.90, label="LIBERO-10 (Long-Horizon)")

    for i, (s_val, l_val) in enumerate(zip(sp_succ, l10_succ)):
        ax1.text(x[i] - w / 2, s_val + 1.5, f"{s_val:.0f}%", ha="center", va="bottom", fontsize=8.3, color=C_BLUE, fontweight="bold")
        ax1.text(x[i] + w / 2, l_val + 1.5, f"{l_val:.0f}%", ha="center", va="bottom", fontsize=8.3, color=C_ORANGE, fontweight="bold")
        if l_val < s_val:
            delta = l_val - s_val
            ax1.annotate(
                f"{delta:.0f}%",
                xy=(x[i] + w / 2, l_val + 6), xytext=(x[i] + w / 2, l_val + 19),
                ha="center", fontsize=8.8, fontweight="bold", color=C_RED,
                bbox=dict(boxstyle="round,pad=0.2", fc="#FDEDEC", ec=C_RED, lw=0.9),
                arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.1),
            )

    ax1.set_title("(a) Success Rate Drop: Short vs. Long Horizon")
    ax1.set_ylabel("Closed-Loop Success Rate (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.8)
    ax1.set_ylim(0, 118)
    ax1.legend(loc="lower left", frameon=True, framealpha=0.94)

    # --- Panel B: LIBERO-10 Control Frequency vs. Success Rate ---
    # Compute Pareto frontier on LIBERO-10 (maximize ctrl_hz & maximize success_pct)
    pts = df_l10[["exp_id", "ctrl_hz", "success_pct", "compile", "precision"]].copy()
    is_pareto = []
    for idx, row in pts.iterrows():
        dominated = (
            (pts["ctrl_hz"] >= row["ctrl_hz"]) &
            (pts["success_pct"] >= row["success_pct"]) &
            ((pts["ctrl_hz"] > row["ctrl_hz"]) | (pts["success_pct"] > row["success_pct"]))
        ).any()
        is_pareto.append(not dominated)
    pts["is_pareto"] = is_pareto

    # Plot 20 Hz real-time reference line
    ax2.axvline(20.0, color=C_GRAY, ls=":", lw=1.3, label="20 Hz Real-Time Line")

    # Frontier curve
    pf = pts[pts["is_pareto"]].sort_values("ctrl_hz")
    ax2.plot(pf["ctrl_hz"], pf["success_pct"], color=C_TEAL, ls="--", lw=1.8, zorder=3, label="Pareto Frontier (Freq–Acc)")

    # Scatter points
    for _, r in pts.iterrows():
        if r["exp_id"] == "L10_compile_d2":
            ax2.scatter(r["ctrl_hz"], r["success_pct"], color=C_TEAL, marker="*", s=220, zorder=6, edgecolor="white", lw=0.8)
        elif r["is_pareto"]:
            ax2.scatter(r["ctrl_hz"], r["success_pct"], color=C_RED, marker="D", s=75, zorder=5, edgecolor="white", lw=0.8)
        elif "INT8" in str(r["precision"]):
            ax2.scatter(r["ctrl_hz"], r["success_pct"], color=C_PURPLE, marker="s", s=70, zorder=5, edgecolor="white", lw=0.8)
        else:
            ax2.scatter(r["ctrl_hz"], r["success_pct"], color=C_BLUE, s=55, alpha=0.8, zorder=4, edgecolor="white", lw=0.7)

    # Clean non-overlapping label positions for LIBERO-10
    ann_cfg = {
        "L10_int8_vlm":         ("INT8 VLM\n(21.6 Hz, 6.18 GB)", (12, 82),  C_PURPLE),
        "L10_baseline_c10_d10": ("Baseline\n(31.5 Hz)",          (30, 107), C_DARK),
        "L10_denoise2":         ("d=2 Eager\n(66.8 Hz)",         (48, 72),  C_DARK),
        "L10_denoise1":         ("d=1 Eager\n(76.3 Hz, 90%)",    (78, 80),  C_RED),
        "L10_compile_d3":       ("Compile+d3\n(98.2 Hz)",        (86, 108), C_TEAL),
        "L10_compile_d2":       ("Compile+d2 (Sweet Spot)\n103.9 Hz | 100%", (106, 87), C_TEAL),
        "L10_chunk50":          ("Chunk=50\n(162.8 Hz, 60%)",    (124, 53), C_RED),
    }
    for eid, (txt, xytext, col) in ann_cfg.items():
        r = l10_map[eid]
        ax2.annotate(
            txt,
            xy=(r["ctrl_hz"], r["success_pct"]),
            xytext=xytext,
            fontsize=8.1,
            fontweight="bold" if eid in ("L10_compile_d2", "L10_chunk50") else "normal",
            color=col,
            arrowprops=dict(arrowstyle="->", color=col, lw=0.9, shrinkA=2, shrinkB=4),
        )

    ax2.set_title("(b) LIBERO-10: Control Frequency vs. Success Rate")
    ax2.set_xlabel("Effective Control Frequency (Hz)")
    ax2.set_ylabel("Closed-Loop Success Rate (%)")
    ax2.set_xlim(5, 180)
    ax2.set_ylim(45, 118)
    ax2.legend(loc="lower left", frameon=True, framealpha=0.94)

    fig.suptitle("Why Long-Horizon Tasks Reveal Real Trade-offs: LIBERO-Spatial vs. LIBERO-10",
                 fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_fig(fig, "fig2_spatial_vs_libero10_drop")


# ==============================================================================
# Figure 3: Peak VRAM vs. Per-Chunk Latency Pareto Frontier (chunk_steps=10)
# ==============================================================================
def plot_fig3_vram_latency_pareto(df_sp: pd.DataFrame, df_l10: pd.DataFrame):
    # Combine consistent chunk_steps=10 configs from Spatial + Compiled frontier champions from LIBERO-10
    sp_c10 = df_sp[df_sp["chunk_steps"] == 10].copy()
    sp_c10["source"] = "LIBERO-Spatial"

    l10_combo = df_l10[df_l10["exp_id"].isin(["L10_compile_d3", "L10_compile_d2"])].copy()
    l10_combo["source"] = "LIBERO-10 (Compiled)"

    df = pd.concat([sp_c10, l10_combo], ignore_index=True)

    # Compute 2D Pareto frontier (minimize chunk_ms AND minimize peak_vram_gb)
    pareto_flags = []
    for _, row in df.iterrows():
        dominated = (
            (df["chunk_ms"] <= row["chunk_ms"]) &
            (df["peak_vram_gb"] <= row["peak_vram_gb"]) &
            ((df["chunk_ms"] < row["chunk_ms"]) | (df["peak_vram_gb"] < row["peak_vram_gb"]))
        ).any()
        pareto_flags.append(not dominated)
    df["is_pareto"] = pareto_flags

    fig, ax = plt.subplots(figsize=(9.2, 5.4))

    # Reference hardware & real-time lines
    ax.axhline(8.0, color=C_PURPLE, ls="--", lw=1.3, alpha=0.75)
    ax.text(18, 7.55, "8 GB Edge GPU Envelope (e.g., RTX 4060 / Jetson Orin)", fontsize=8.6, color=C_PURPLE, fontweight="bold")

    ax.axvline(500.0, color=C_GRAY, ls=":", lw=1.3, alpha=0.8)
    ax.text(493, 15.8, "20 Hz Real-Time Limit\n(500 ms @ chunk=10)", ha="right", va="top", fontsize=8.4, color=C_GRAY)

    ax.axvline(100.0, color=C_TEAL, ls=":", lw=1.2, alpha=0.7)
    ax.text(104, 15.8, "100 Hz Milestone\n(100 ms)", ha="left", va="top", fontsize=8.4, color=C_TEAL)

    # Shade dominated vs Pareto corner subtly & draw Pareto frontier
    pf = df[df["is_pareto"]].sort_values("chunk_ms")
    ax.plot(pf["chunk_ms"], pf["peak_vram_gb"], color=C_TEAL, ls="--", lw=2.2, zorder=3, label="Pareto Frontier (Min Latency & VRAM)")

    # Plot groups cleanly
    for _, r in df.iterrows():
        eid = r["exp_id"]
        if eid == "L10_compile_d2":
            ax.scatter(r["chunk_ms"], r["peak_vram_gb"], color=C_TEAL, marker="*", s=260, zorder=6,
                       edgecolor="white", lw=0.9, label="Speed Champion (Compile + d=2)")
        elif eid == "C3_int8_vlm":
            ax.scatter(r["chunk_ms"], r["peak_vram_gb"], color=C_PURPLE, marker="D", s=110, zorder=6,
                       edgecolor="white", lw=0.9, label="VRAM Champion (INT8 VLM + BF16 Expert)")
        elif eid == "C1_fp32":
            ax.scatter(r["chunk_ms"], r["peak_vram_gb"], color=C_RED, marker="X", s=105, zorder=5,
                       edgecolor="white", lw=0.8, label="FP32 Baseline (Dominated)")
        elif r["compile"]:
            ax.scatter(r["chunk_ms"], r["peak_vram_gb"], color=C_TEAL, marker="^", s=85, alpha=0.9, zorder=5,
                       edgecolor="white", lw=0.8, label="Compiled BF16 (d=3 / d=10)" if eid == "C2_bf16_compile" else None)
        else:
            ax.scatter(r["chunk_ms"], r["peak_vram_gb"], color=C_BLUE, marker="o", s=70, alpha=0.85, zorder=4,
                       edgecolor="white", lw=0.8, label="Eager BF16 (d=1, 2, 3, 5, 10)" if eid == "A2_baseline_10" else None)

    # Precision non-overlapping annotations
    row_by_id = df.set_index("exp_id").to_dict(orient="index")
    ann_map = {
        "L10_compile_d2":  ("Compile + d=2 (Pareto)\n96.2 ms | 8.83 GB | 103.9 Hz\nLIBERO-10: 100%", (16, 10.6),  C_TEAL,   True),
        "L10_compile_d3":  ("Compile + d=3\n101.9 ms | 98.2 Hz",                                       (120, 12.6), C_TEAL,   False),
        "B4_denoise1":     ("Eager d=1\n124.4 ms (L10: 90%)",                                          (122, 6.2),  C_BLUE,   False),
        "C2_bf16_compile": ("Compile + d=10\n138.1 ms | 72.4 Hz",                                      (188, 11.2), C_TEAL,   False),
        "B1_denoise5":     ("Eager d=5\n200.6 ms",                                                     (215, 7.0),  C_BLUE,   False),
        "A2_baseline_10":  ("Eager BF16 Baseline (d=10)\n294.7 ms | 8.87 GB | 33.9 Hz",                (290, 11.0), C_DARK,   True),
        "C1_fp32":         ("FP32 (d=10)\n350.3 ms | 15.74 GB\n(Dominated)",                           (235, 14.5), C_RED,    False),
        "C3_int8_vlm":     ("INT8 VLM + BF16 Expert (Pareto)\n453.2 ms | 6.18 GB (-30.4% vs BF16)\nSpatial 90% / L10 100%", (255, 4.4), C_PURPLE, True),
    }

    for eid, (txt, xytext, col, bold) in ann_map.items():
        r = row_by_id[eid]
        ax.annotate(
            txt,
            xy=(r["chunk_ms"], r["peak_vram_gb"]),
            xytext=xytext,
            fontsize=8.3,
            fontweight="bold" if bold else "normal",
            color=col,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=col, alpha=0.92, lw=0.9) if bold else None,
            arrowprops=dict(arrowstyle="->", color=col, lw=1.0, shrinkA=2, shrinkB=5),
        )

    # Ideal direction indicator
    ax.annotate(
        "Better\n(Faster & Smaller)",
        xy=(22, 4.3), xytext=(72, 5.2),
        fontsize=8.6, fontweight="bold", color=C_DARK, ha="center",
        arrowprops=dict(arrowstyle="->", color=C_DARK, lw=1.6),
    )

    ax.set_title("π0.5 Deployment Pareto Frontier: Peak VRAM vs. Chunk Latency (chunk_steps=10)")
    ax.set_xlabel("Per-Chunk GPU Inference Latency (ms)  ← Lower is Faster")
    ax.set_ylabel("Inference Peak VRAM (GB)  ← Lower is Smaller")
    ax.set_xlim(0, 515)
    ax.set_ylim(3.5, 17.0)
    ax.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=8.4)

    plt.tight_layout()
    save_fig(fig, "fig3_vram_latency_pareto")


if __name__ == "__main__":
    df_sp, df_l10 = load_data()
    plot_fig1_latency_breakdown(df_sp, df_l10)
    plot_fig2_spatial_vs_libero10(df_sp, df_l10)
    plot_fig3_vram_latency_pareto(df_sp, df_l10)
    print("\nAll 3 figures generated successfully in:", OUT_DIR)
