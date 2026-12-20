import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TRAIN_ROOT = Path("/mnt/workspace/pi05_repro/outputs/stage3_b2_train")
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
    "legend.fontsize": 8.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

C_BLUE = "#1F6AA5"
C_PURPLE = "#7D3C98"
C_GRAY = "#7F8C8D"
C_DARK = "#2C3E50"


def load_run(name: str) -> pd.DataFrame:
    p = TRAIN_ROOT / name / "train_metrics.jsonl"
    rows = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    by_step = {int(r["step"]): r for r in rows if r.get("step") is not None}
    df = pd.DataFrame([by_step[k] for k in sorted(by_step)])
    df["loss_smooth"] = df["loss"].ewm(span=18, adjust=False).mean()
    df["grad_smooth"] = df["grad_norm"].ewm(span=18, adjust=False).mean()
    # Active GPU wall-clock minutes (robust to any resume pause)
    dts = np.diff(df["ts"].to_numpy(dtype=float), prepend=df["ts"].iloc[0])
    dts = np.clip(dts, 0.0, 120.0)
    df["wall_min"] = np.cumsum(dts) / 60.0
    return df


def main():
    df_fv = load_run("S3_freeze_vlm_full4")
    df_lo = load_run("S3_lora_all_full4")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.8, 4.9))

    specs = [
        (df_fv, "Freeze VLM (693.4M, 16.7% | 20 GB ckpt)", C_BLUE),
        (df_lo, "VLM+Expert LoRA (10.3M, 0.25% | 223 MB ckpt)", C_PURPLE),
    ]

    # ---- Panel (a): Training Loss vs Steps ----
    for df, lbl, col in specs:
        ax1.plot(df["step"], df["loss"], color=col, alpha=0.20, lw=1.0)
        ax1.plot(df["step"], df["loss_smooth"], color=col, lw=2.3, label=lbl)

    ax1.axvline(1500, color=C_GRAY, ls=":", lw=1.15)
    ax1.text(1530, 0.455, "Milestone\n1,500 steps", fontsize=8.0, color=C_GRAY, va="top")

    fv_end = float(df_fv["loss_smooth"].iloc[-1])
    lo_end = float(df_lo["loss_smooth"].iloc[-1])
    ax1.scatter([df_fv["step"].iloc[-1], df_lo["step"].iloc[-1]], [fv_end, lo_end],
                c=[C_BLUE, C_PURPLE], s=42, zorder=6, edgecolor="white", lw=0.8)
    ax1.annotate(f"End EMA: {fv_end:.3f}", xy=(2990, fv_end), xytext=(2150, fv_end + 0.055),
                 fontsize=8.3, fontweight="bold", color=C_BLUE,
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.1))
    ax1.annotate(f"End EMA: {lo_end:.3f}\n({lo_end - fv_end:+.3f} lower)", xy=(2990, lo_end), xytext=(1880, lo_end - 0.068),
                 fontsize=8.3, fontweight="bold", color=C_PURPLE,
                 bbox=dict(boxstyle="round,pad=0.24", fc="#F5EEF8", ec=C_PURPLE, lw=0.85),
                 arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=1.1))

    ax1.set_title("(a) Flow-Matching Loss vs. Training Steps")
    ax1.set_xlabel("Optimization Step (bs=8, Full 4-Suite LIBERO)")
    ax1.set_ylabel("Training Loss (MSE)")
    ax1.set_xlim(0, 3080)
    ax1.set_ylim(0.10, 0.50)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=8.0)

    # ---- Panel (b): Gradient Norm Stability ----
    for df, lbl, col in specs:
        short_lbl = "Freeze VLM (lr=2.5e-5)" if col == C_BLUE else "VLM+Expert LoRA (lr=1.0e-4)"
        ax2.plot(df["step"], df["grad_norm"], color=col, alpha=0.18, lw=0.9)
        ax2.plot(df["step"], df["grad_smooth"], color=col, lw=2.2, label=short_lbl)

    ax2.axhline(1.0, color=C_GRAY, ls="--", lw=1.1, label="Grad Clip Threshold (1.0)")
    ax2.text(
        0.04, 0.94,
        f"Mean Grad Norm:\n• Freeze VLM: {df_fv['grad_norm'].mean():.3f}\n• VLM+Expert LoRA: {df_lo['grad_norm'].mean():.3f}",
        transform=ax2.transAxes, ha="left", va="top", fontsize=8.3, color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.3", fc="#F8F9F9", ec="#BDC3C7", lw=0.85),
    )

    ax2.set_title("(b) Gradient Norm Stability")
    ax2.set_xlabel("Optimization Step")
    ax2.set_ylabel("L2 Gradient Norm")
    ax2.set_xlim(0, 3080)
    ax2.set_ylim(0, max(2.2, float(df_fv["grad_smooth"].max()) * 1.25))
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=8.1)

    # ---- Panel (c): Loss vs Wall-Clock GPU Time ----
    for df, _, col in specs:
        short_lbl = f"Freeze VLM ({df['wall_min'].iloc[-1]:.0f} min, 13.9 GB)" if col == C_BLUE \
            else f"VLM+Expert LoRA ({df['wall_min'].iloc[-1]:.0f} min, 11.8 GB)"
        ax3.plot(df["wall_min"], df["loss_smooth"], color=col, lw=2.3, label=short_lbl)

    ax3.scatter([df_fv["wall_min"].iloc[-1], df_lo["wall_min"].iloc[-1]], [fv_end, lo_end],
                c=[C_BLUE, C_PURPLE], s=46, zorder=6, edgecolor="white", lw=0.8)
    ax3.annotate(
        "LoRA reaches lower Loss\nby ~125 min despite\n-25% step throughput",
        xy=(125, float(df_lo.loc[df_lo["wall_min"] >= 125, "loss_smooth"].iloc[0])),
        xytext=(68, 0.34),
        fontsize=8.1, fontweight="bold", color=C_PURPLE,
        bbox=dict(boxstyle="round,pad=0.25", fc="#F5EEF8", ec=C_PURPLE, lw=0.85),
        arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=1.1),
    )

    ax3.set_title("(c) Wall-Clock Convergence Efficiency (24G A10)")
    ax3.set_xlabel("Active GPU Wall-Clock Time (Minutes)")
    ax3.set_ylabel("Smoothed Training Loss (EMA)")
    ax3.set_xlim(0, max(float(df_lo["wall_min"].iloc[-1]), float(df_fv["wall_min"].iloc[-1])) * 1.05)
    ax3.set_ylim(0.15, 0.46)
    ax3.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=8.0)

    fig.suptitle(
        "Stage 3 Strategy B2 Training Dynamics on 24 GB A10 (3,000 Steps, 24K Samples, Full 4-Suite LIBERO)",
        fontsize=13.0, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    for ext in ("png", "pdf"):
        out = OUT_DIR / f"fig9_stage3_loss_curves.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("[Saved] fig9_stage3_loss_curves.png + .pdf")


if __name__ == "__main__":
    main()
