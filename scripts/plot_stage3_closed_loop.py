from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DETAIL_CSV = Path("/mnt/workspace/pi05_repro/outputs/stage3_b2_eval/stage3_b2_detail_003000.csv")
OUT_DIR = Path("/mnt/workspace/pi05_repro/outputs/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 11.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.8,
    "axes.labelweight": "bold",
    "xtick.labelsize": 9.3,
    "ytick.labelsize": 9.3,
    "legend.fontsize": 8.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

C_GRAY = "#95A5A6"
C_BLUE = "#1F6AA5"
C_PURPLE = "#7D3C98"
C_TEAL = "#16A085"
C_RED = "#C0392B"
C_DARK = "#2C3E50"


def main():
    df = pd.read_csv(DETAIL_CSV)
    suites = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
    suite_labels = [
        "Spatial\n(10 tasks)",
        "Object\n(10 tasks)",
        "Goal\n(10 tasks)",
        "LIBERO-10\n(Long-Horizon)",
        "Macro Avg\n(40 tasks)",
    ]

    def get_scores(tag):
        sub = df[df["model_tag"] == tag].set_index("suite")
        vals = [float(sub.loc[s, "pc_success"]) for s in suites]
        vals.append(float(np.mean(vals)))
        avg_ms = float(sub["avg_chunk_ms"].mean())
        return vals, avg_ms

    lora_vals, lora_ms = get_scores("S3_lora_all")
    fv_vals, fv_ms = get_scores("S3_freeze_vlm")
    base_vals, base_ms = [0.0, 0.0, 0.0, 0.0, 0.0], 300.4
    off_vals, off_ms = [100.0, 90.0, 100.0, 100.0, 97.5], 301.6

    fig, (ax1, ax2) = plt.subplots(
        1, 2,
        figsize=(16.6, 5.5),
        gridspec_kw={"width_ratios": [1.55, 1.0]},
    )

    # ==========================================================================
    # Panel (a): 4-Suite Closed-Loop Success Rate Comparison
    # ==========================================================================
    x = np.arange(len(suite_labels))
    w = 0.20

    series = [
        ("pi05_base (Zero-Shot, 0%)",                      base_vals, C_GRAY,   "///"),
        ("Freeze VLM (693.4M, 3K steps / 24K frames)",     fv_vals,   C_BLUE,   None),
        ("VLM+Expert LoRA (10.3M, 3K steps / 24K frames)", lora_vals, C_PURPLE, None),
        ("Official Full FT Ref (4.14B, 1.54M frames)",     off_vals,  C_TEAL,   None),
    ]

    offsets = np.array([-1.5, -0.5, 0.5, 1.5]) * w
    for idx, (label, vals, col, hatch) in enumerate(series):
        plot_vals = [v if v > 0 else 1.0 for v in vals]
        bars = ax1.bar(
            x + offsets[idx], plot_vals, width=w * 0.92,
            color=col, alpha=0.88 if idx != 3 else 0.78,
            edgecolor="#566573" if hatch else "white",
            hatch=hatch, lw=0.8, zorder=4, label=label,
        )
        for bi, (bar, real_v) in enumerate(zip(bars, vals)):
            if idx == 0 and bi < 4:
                continue
            txt = f"{real_v:.1f}%" if (real_v % 1 != 0) else f"{real_v:.0f}%"
            cx = bar.get_x() + bar.get_width() / 2
            # Stagger Macro Avg 0% and 2.5% slightly so they never touch
            if bi == 4 and idx == 0:
                cx -= 0.03
                y_pos = 1.8
            elif bi == 4 and idx == 1:
                y_pos = 4.6
            else:
                y_pos = real_v + 1.8 if real_v > 0 else 2.0
            ax1.text(
                cx, y_pos, txt,
                ha="center", va="bottom",
                fontsize=7.3 if (bi == 4 and idx == 0) else (7.6 if bi < 4 else 8.3),
                fontweight="bold" if (idx in (2, 3) or (bi == 4 and idx == 1)) else "normal",
                color=col if real_v > 0 else C_GRAY,
            )

    ax1.axvline(3.5, color="#BDC3C7", ls="--", lw=1.2, zorder=2)

    # Top open headroom band (y = 112..138) keeps both boxes 100% clear of 100% bars
    ax1.text(
        0.015, 0.965,
        "Compute Scale Context:\n"
        "• Strategy B2 (1×24G A10): 24K frames (~0.09 epoch)\n"
        "• Official Ref (8×H100): 1.54M frames (~5.6 epochs, 64×)",
        transform=ax1.transAxes, ha="left", va="top", fontsize=7.9, color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.30", fc="#F8F9F9", ec="#BDC3C7", lw=0.85),
        zorder=6,
    )

    ax1.annotate(
        f"Same 24G Budget (24K frames):\n"
        f"LoRA {lora_vals[-1]:.1f}% vs. Freeze VLM {fv_vals[-1]:.1f}%\n"
        f"(8.0× Success, 67.5× Fewer Params)",
        xy=(4 + offsets[2], lora_vals[-1] + 8.5),
        xytext=(3.60, 126.0),
        ha="center", va="center", fontsize=8.0, fontweight="bold", color=C_PURPLE,
        bbox=dict(boxstyle="round,pad=0.30", fc="#F5EEF8", ec=C_PURPLE, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=1.35, connectionstyle="arc3,rad=-0.06"),
        zorder=6,
    )

    ax1.set_title("(a) 4-Suite Closed-Loop Success Rate (Clean, 40 Tasks)")
    ax1.set_ylabel("Closed-Loop Success Rate (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(suite_labels, fontsize=8.8)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_xlim(-0.55, 4.55)
    ax1.set_ylim(0, 140)
    ax1.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.155),
        ncol=2, frameon=True, framealpha=0.95, fontsize=8.2,
    )

    # ==========================================================================
    # Panel (b): Deployment Latency & Unmerged Adapter Overhead
    # ==========================================================================
    m_names = [
        "pi05_base\n(Zero-Shot)",
        "Freeze VLM\n(3K Steps)",
        "VLM+Expert LoRA\n(Unmerged PEFT)",
        "Official Full FT\n(Upper Bound)",
    ]
    latencies = [base_ms, fv_ms, lora_ms, off_ms]
    colors_b = [C_GRAY, C_BLUE, C_PURPLE, C_TEAL]
    x2 = np.arange(len(m_names))

    bars2 = ax2.bar(x2, latencies, width=0.52, color=colors_b, alpha=0.88, edgecolor="white", lw=0.8, zorder=4)
    bars2[2].set_hatch("\\\\")
    bars2[2].set_edgecolor("#4A235A")

    ax2.axhline(off_ms, color=C_TEAL, ls=":", lw=1.35, zorder=2, label=f"Merged / Dense Baseline ({off_ms:.1f} ms)")

    overhead_pct = (lora_ms - off_ms) / off_ms * 100.0
    for i, (bar, ms) in enumerate(zip(bars2, latencies)):
        hz = 10000.0 / ms
        ax2.text(
            bar.get_x() + bar.get_width() / 2, ms + 8,
            f"{ms:.1f} ms\n({hz:.1f} Hz)",
            ha="center", va="bottom", fontsize=8.2, fontweight="bold",
            color=colors_b[i] if i != 0 else C_DARK,
        )

    # Placed cleanly in the empty pocket above Freeze VLM, left of LoRA label, below legend
    ax2.annotate(
        f"+{overhead_pct:.1f}% Unmerged PEFT\nAdapter Overhead\n(Fix: merge_and_unload)",
        xy=(1.74, lora_ms),
        xytext=(0.58, 456),
        ha="center", va="center", fontsize=8.0, fontweight="bold", color=C_RED,
        bbox=dict(boxstyle="round,pad=0.28", fc="#FDEDEC", ec=C_RED, lw=0.95),
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.25, connectionstyle="arc3,rad=0.06"),
        zorder=6,
    )

    # Move footprint box cleanly below x-axis to align symmetrically with Panel (a) legend
    ax2.text(
        0.5, -0.17,
        "24G A10 Training Footprint (Strategy B2, bs=8, 3K steps):\n"
        "• VLM+Expert LoRA: 11.76 GB VRAM  |  223 MB ckpt\n"
        "• Freeze VLM: 13.92 GB VRAM  |  20 GB ckpt",
        transform=ax2.transAxes, ha="center", va="top", fontsize=8.0, color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.35", fc="#F8F9F9", ec="#BDC3C7", lw=0.85),
    )

    ax2.set_title("(b) Inference Latency & Unmerged Adapter Overhead")
    ax2.set_ylabel("Avg Action-Chunk Inference Latency (ms)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(m_names, fontsize=8.4)
    ax2.set_yticks([0, 100, 200, 300, 400, 500])
    ax2.set_xlim(-0.55, 3.55)
    ax2.set_ylim(0, 590)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=8.1)

    fig.suptitle(
        "Stage 3 Strategy B2 Closed-Loop Benchmark: VLM+Expert LoRA vs. Freeze VLM on LIBERO (BF16, chunk=10, d=10)",
        fontsize=12.8, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    for ext in ("png", "pdf"):
        out = OUT_DIR / f"fig10_stage3_b2_closed_loop.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("[Saved] fig10_stage3_b2_closed_loop.png + .pdf")


if __name__ == "__main__":
    main()
