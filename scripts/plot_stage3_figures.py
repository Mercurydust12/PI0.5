from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# -------------------- Paths --------------------
S3_CSV = Path("/mnt/workspace/pi05_repro/outputs/stage3_vram_probe/stage3_vram_summary.csv")
OUT_DIR = Path("/mnt/workspace/pi05_repro/outputs/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# -------------------- Global Paper Style (Matches fig1-fig7) --------------------
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 11.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.8,
    "axes.labelweight": "bold",
    "xtick.labelsize": 9.3,
    "ytick.labelsize": 9.3,
    "legend.fontsize": 8.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

# Unified publication palette
C_BLUE = "#1F6AA5"
C_ORANGE = "#E67E22"
C_TEAL = "#16A085"
C_RED = "#C0392B"
C_PURPLE = "#7D3C98"
C_GRAY = "#7F8C8D"
C_DARK = "#2C3E50"

# Sequential batch-size palette for Panel (b)
BS_COLORS = {
    1: "#85C1E9",
    4: "#2E86C1",
    8: "#1B4F72",
}


def load_data() -> pd.DataFrame:
    df = pd.read_csv(S3_CSV)
    df["trainable_pct_num"] = (
        df["trainable_pct"].astype(str).str.replace("%", "", regex=False).pipe(pd.to_numeric, errors="coerce")
    )
    for col in ("bs", "trainable_M", "loaded_gb", "peak_vram_gb", "avg_step_s", "samples_per_s"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def save_fig(fig, stem: str):
    png_path = OUT_DIR / f"{stem}.png"
    pdf_path = OUT_DIR / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[Saved] {png_path} ({png_path.stat().st_size / 1024:.1f} KB) + .pdf")


def plot_fig8_stage3_vram_throughput(df: pd.DataFrame):
    paradigms = [
        ("Expert-LoRA Default (r=16)", "Expert-LoRA\n(Default)",   C_TEAL),
        ("VLM+Expert LoRA (r=16)",     "VLM+Expert\nLoRA",         C_PURPLE),
        ("Freeze VLM (Expert Only)",   "Freeze VLM\n(Expert Only)", C_BLUE),
        ("Full Fine-Tuning (4.14B)",   "Full FT\n(4.14B)",         C_RED),
    ]

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3,
        figsize=(16.6, 5.0),
        gridspec_kw={"width_ratios": [1.0, 1.38, 1.18]},
    )

    # ==========================================================================
    # Panel (a): Trainable Parameters & Capacity Ratio (Log Scale)
    # ==========================================================================
    x1 = np.arange(len(paradigms))
    param_m, param_pct, bar_cols = [], [], []
    for key, _, col in paradigms:
        sub = df[df["paradigm"] == key]
        param_m.append(float(sub["trainable_M"].iloc[0]))
        param_pct.append(float(sub["trainable_pct_num"].iloc[0]))
        bar_cols.append(col)

    bars1 = ax1.bar(x1, param_m, width=0.54, color=bar_cols, alpha=0.88, edgecolor="white", lw=0.8)
    bars1[-1].set_hatch("///")
    bars1[-1].set_edgecolor("#7B241C")
    bars1[-1].set_alpha(0.82)

    ax1.set_yscale("log")
    ax1.set_ylim(0.45, 32000)
    ax1.set_yticks([1, 10, 100, 1000, 10000])
    ax1.set_yticklabels(["1M", "10M", "100M", "1B", "10B"])

    for i, (pm, pct) in enumerate(zip(param_m, param_pct)):
        p_str = f"{pm / 1000:.2f}B" if pm >= 1000 else f"{pm:.2f}M"
        pct_str = f"{pct:.3f}%" if pct < 0.1 else (f"{pct:.2f}%" if pct < 1.0 else f"{pct:.1f}%")
        ax1.text(
            x1[i], pm * 1.28, f"{p_str}\n({pct_str})",
            ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=bar_cols[i],
        )

    ax1.text(
        0.04, 0.94, "Total Backbone:\n4.14B Parameters\n(BF16 + Grad Ckpt)",
        transform=ax1.transAxes, ha="left", va="top", fontsize=8.3, color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.32", fc="#F8F9F9", ec="#BDC3C7", lw=0.9),
    )

    ax1.set_title("(a) Trainable Capacity Span (Log Scale)")
    ax1.set_ylabel("Trainable Parameters (Log Scale)")
    ax1.set_xticks(x1)
    ax1.set_xticklabels([p[1] for p in paradigms], fontsize=8.7)

    # ==========================================================================
    # Panel (b): 24G A10 Peak VRAM & Hardware Envelopes
    # ==========================================================================
    x2 = np.arange(len(paradigms))
    w = 0.25
    loaded_floor = float(df["loaded_gb"].dropna().iloc[0])

    # Hardware boundary lines
    ax2.axhline(22.30, color=C_RED, ls="--", lw=1.45, zorder=2)
    ax2.text(-0.46, 22.58, "A10 Usable Limit (22.30 GiB)", ha="left", va="bottom",
             fontsize=8.3, fontweight="bold", color=C_RED)

    ax2.axhline(12.00, color=C_PURPLE, ls="--", lw=1.25, alpha=0.85, zorder=2)
    ax2.text(-0.46, 12.28, "12 GB Consumer GPU", ha="left", va="bottom",
             fontsize=8.2, fontweight="bold", color=C_PURPLE)

    ax2.axhline(loaded_floor, color=C_GRAY, ls=":", lw=1.3, zorder=2,
                label=f"BF16 Weights Floor ({loaded_floor:.2f} GB)")

    added_bs_legend = set()
    for i, (key, _, _) in enumerate(paradigms):
        sub = df[df["paradigm"] == key].sort_values("bs")
        n_bars = len(sub)
        offsets = np.linspace(-(n_bars - 1) * w / 2, (n_bars - 1) * w / 2, n_bars)

        for off, (_, r) in zip(offsets, sub.iterrows()):
            bs_val = int(r["bs"])
            vram = float(r["peak_vram_gb"])
            is_oom = str(r["status"]).upper() == "OOM"
            bx = x2[i] + off

            if is_oom:
                ax2.bar(
                    bx, vram, width=w * 1.35, color=C_RED, alpha=0.82,
                    hatch="///", edgecolor="#7B241C", lw=1.0, zorder=4,
                    label="Full FT (bs=1, CUDA OOM)",
                )
                ax2.annotate(
                    f"CUDA OOM @ bs=1\n({vram:.2f} GB Alloc)",
                    xy=(bx, vram + 0.15), xytext=(bx - 0.18, 24.7),
                    ha="center", va="center", fontsize=8.2, fontweight="bold", color=C_RED,
                    bbox=dict(boxstyle="round,pad=0.25", fc="#FDEDEC", ec=C_RED, lw=0.95),
                    arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.2),
                )
            else:
                lbl = f"Batch Size = {bs_val}" if bs_val not in added_bs_legend else None
                added_bs_legend.add(bs_val)
                ax2.bar(
                    bx, vram, width=w * 0.94, color=BS_COLORS[bs_val], alpha=0.92,
                    edgecolor="white", lw=0.7, zorder=4, label=lbl,
                )
                # Slightly lift the 11.76 GB label above the 12 GB line for crispness
                y_txt = vram + 0.42 if abs(vram - 12.0) < 0.45 else vram + 0.25
                ax2.text(
                    bx, y_txt, f"{vram:.1f}",
                    ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=C_DARK,
                )

    ax2.set_title("(b) Training Peak VRAM & 24G A10 Memory Boundary")
    ax2.set_ylabel("Training Peak VRAM Allocated (GB)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([p[1] for p in paradigms], fontsize=8.7)
    ax2.set_xlim(-0.55, 3.55)
    ax2.set_ylim(0, 27.6)
    ax2.legend(loc="upper left", bbox_to_anchor=(0.01, 0.805), frameon=True, framealpha=0.94, fontsize=8.1)

    # ==========================================================================
    # Panel (c): Steady-State Throughput Scaling & VLM Backprop Cost
    # ==========================================================================
    line_specs = [
        ("Freeze VLM (Expert Only)",   "Freeze VLM (693.4M)",       C_BLUE,   "o", "-"),
        ("Expert-LoRA Default (r=16)", "Expert-LoRA (1.35M)",       C_TEAL,   "s", "--"),
        ("VLM+Expert LoRA (r=16)",     "VLM+Expert LoRA (10.27M)",  C_PURPLE, "D", "-"),
    ]

    tp_lookup = {}
    for key, label, col, mk, ls in line_specs:
        sub = df[(df["paradigm"] == key) & (df["status"] == "OK")].sort_values("bs")
        xs = sub["bs"].to_numpy(dtype=float)
        ys = sub["samples_per_s"].to_numpy(dtype=float)
        st = sub["avg_step_s"].to_numpy(dtype=float)
        tp_lookup[key] = dict(zip(xs.astype(int), zip(ys, st)))

        ax3.plot(xs, ys, color=col, ls=ls, lw=2.2, marker=mk, markersize=7.5,
                 markeredgecolor="white", markeredgewidth=0.9, zorder=5, label=label)

    # Clean non-overlapping point annotations
    def ann_pt(key, bs, dy, txt=None, col=C_DARK, va="bottom"):
        y_val, s_val = tp_lookup[key][bs]
        text = txt if txt is not None else f"{y_val:.2f}"
        ax3.text(bs, y_val + dy, text, ha="center", va=va, fontsize=8.2, fontweight="bold", color=col)

    ann_pt("Expert-LoRA Default (r=16)", 1, +0.08, col=C_TEAL, va="bottom")
    ann_pt("Freeze VLM (Expert Only)",   1, -0.09, col=C_BLUE, va="top")
    ann_pt("VLM+Expert LoRA (r=16)",     1, -0.09, col=C_PURPLE, va="top")

    ann_pt("Expert-LoRA Default (r=16)", 4, +0.08, col=C_TEAL, va="bottom")
    ann_pt("Freeze VLM (Expert Only)",   4, -0.09, col=C_BLUE, va="top")
    ann_pt("VLM+Expert LoRA (r=16)",     4, -0.09, col=C_PURPLE, va="top")

    fv8_tp, fv8_s = tp_lookup["Freeze VLM (Expert Only)"][8]
    la8_tp, la8_s = tp_lookup["VLM+Expert LoRA (r=16)"][8]
    ann_pt("Freeze VLM (Expert Only)", 8, +0.08, txt=f"{fv8_tp:.2f}\n({fv8_s:.2f}s/it)", col=C_BLUE, va="bottom")
    ann_pt("VLM+Expert LoRA (r=16)",   8, -0.10, txt=f"{la8_tp:.2f}\n({la8_s:.2f}s/it)", col=C_PURPLE, va="top")

    # Highlight the -24.7% throughput drop from 3B VLM backward + activation recomputation
    drop_pct = (la8_tp - fv8_tp) / fv8_tp * 100.0
    ax3.annotate(
        "",
        xy=(7.72, la8_tp + 0.03), xytext=(7.72, fv8_tp - 0.03),
        arrowprops=dict(arrowstyle="<->", color=C_PURPLE, lw=1.4),
    )
    ax3.text(
        5.88, (fv8_tp + la8_tp) / 2.0,
        f"{drop_pct:.1f}% Throughput\n(3B VLM Backprop Cost)",
        ha="center", va="center", fontsize=8.1, fontweight="bold", color=C_PURPLE,
        bbox=dict(boxstyle="round,pad=0.26", fc="#F5EEF8", ec=C_PURPLE, lw=0.9),
    )

    # Highlight compute saturation knee (bs=4 -> bs=8)
    ax3.annotate(
        "A10 Saturation Knee\n(+1.5%–3.0%, bs=4→8)",
        xy=(6.0, 2.63), xytext=(5.55, 2.98),
        ha="center", va="center", fontsize=8.0, color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.22", fc="#F8F9F9", ec="#BDC3C7", lw=0.85),
        arrowprops=dict(arrowstyle="->", color=C_DARK, lw=1.0),
    )

    ax3.set_title("(c) Steady-State Throughput Scaling (A10)")
    ax3.set_xlabel("Micro-Batch Size (bs)")
    ax3.set_ylabel("Training Throughput (samples / s)")
    ax3.set_xticks([1, 4, 8])
    ax3.set_xticklabels(["bs=1", "bs=4", "bs=8"])
    ax3.set_xlim(0.25, 9.15)
    ax3.set_ylim(0.88, 3.25)
    ax3.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=8.2)

    fig.suptitle(
        "Stage 3 Fine-Tuning Paradigm Trade-offs on 24 GB NVIDIA A10 (π0.5 4.14B, BF16, Grad Checkpointing)",
        fontsize=13.0, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    save_fig(fig, "fig8_stage3_vram_throughput")


if __name__ == "__main__":
    df = load_data()
    plot_fig8_stage3_vram_throughput(df)
    print("\nStage 3 figure generated successfully in:", OUT_DIR)
