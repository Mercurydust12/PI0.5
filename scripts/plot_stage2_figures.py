from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

# -------------------- Paths --------------------
S2_ROOT = Path("/mnt/workspace/pi05_repro/outputs/stage2_ood")
S2_CSV = S2_ROOT / "stage2_summary.csv"
OUT_DIR = Path("/mnt/workspace/pi05_repro/outputs/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# -------------------- Global Paper Style (Matches Stage 1) --------------------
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

C_BLUE = "#1F6AA5"
C_ORANGE = "#E67E22"
C_TEAL = "#16A085"
C_RED = "#C0392B"
C_PURPLE = "#7D3C98"
C_GRAY = "#7F8C8D"
C_DARK = "#2C3E50"


def load_data() -> pd.DataFrame:
    df = pd.read_csv(S2_CSV)
    for col in ("success_pct", "vis_l1_diff", "lang_rewrites", "chunk_ms", "peak_vram_gb"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def save_fig(fig, stem: str):
    png_path = OUT_DIR / f"{stem}.png"
    pdf_path = OUT_DIR / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[Saved] {png_path} ({png_path.stat().st_size / 1024:.1f} KB) + .pdf")


# ==============================================================================
# Figure 4: Pre- vs. Post-Finetuning Across 4 LIBERO Suites (B4 vs. B1)
# ==============================================================================
def plot_fig4_base_vs_finetuned(df: pd.DataFrame):
    suites = [
        ("libero_spatial", "LIBERO-Spatial"),
        ("libero_object",  "LIBERO-Object"),
        ("libero_goal",    "LIBERO-Goal"),
        ("libero_10",      "LIBERO-10\n(Long-Horizon)"),
    ]
    clean_df = df[df["ood_mode"] == "clean"]

    base_succ, ft_succ = [], []
    base_ms, ft_ms = [], []
    for s_key, _ in suites:
        r_b = clean_df[(clean_df["model"] == "base") & (clean_df["suite"] == s_key)].iloc[0]
        r_f = clean_df[(clean_df["model"] == "finetuned") & (clean_df["suite"] == s_key)].iloc[0]
        base_succ.append(float(r_b["success_pct"]))
        ft_succ.append(float(r_f["success_pct"]))
        base_ms.append(float(r_b["chunk_ms"]))
        ft_ms.append(float(r_f["chunk_ms"]))

    # Append 4-suite macro average
    labels_a = [s[1] for s in suites] + ["4-Suite\nMean"]
    base_succ_a = base_succ + [float(np.mean(base_succ))]
    ft_succ_a = ft_succ + [float(np.mean(ft_succ))]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.7), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # --- Panel A: Success Rate Jump ---
    x = np.arange(len(labels_a))
    w = 0.36
    # Draw subtle floor stub (1.5%) for 0% base bars so they remain visually anchored
    base_visual = [max(v, 1.5) if v == 0 else v for v in base_succ_a]
    ax1.bar(x - w / 2, base_visual, width=w, color="#D5DBDB", edgecolor=C_GRAY, hatch="///",
            linewidth=0.9, label="pi05_base (Zero-Shot Pre-FT)")
    bars_ft = ax1.bar(x + w / 2, ft_succ_a, width=w, color=C_BLUE, alpha=0.90,
                      label="pi05_libero_finetuned (Post-FT)")
    bars_ft[-1].set_color(C_TEAL)

    ax1.axvline(3.5, color=C_GRAY, ls=":", lw=1.2, alpha=0.8)

    for i, (bv, fv) in enumerate(zip(base_succ_a, ft_succ_a)):
        ax1.text(x[i] - w / 2, 3.0, f"{bv:.1f}%", ha="center", va="bottom",
                 fontsize=8.3, color=C_GRAY, fontweight="bold")
        txt_col = C_TEAL if i == len(labels_a) - 1 else C_BLUE
        ax1.text(x[i] + w / 2, fv + 2.0, f"{fv:.1f}%", ha="center", va="bottom",
                 fontsize=8.8, color=txt_col, fontweight="bold")
        gain = fv - bv
        ax1.annotate(
            f"+{gain:.1f}%",
            xy=(x[i] + w / 2, fv * 0.52),
            ha="center", va="center",
            fontsize=8.2, fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.22", fc=C_DARK, ec="none", alpha=0.72),
        )

    ax1.set_title("(a) Closed-Loop Success Rate: Zero-Shot Base vs. Finetuned")
    ax1.set_ylabel("Closed-Loop Success Rate (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_a, fontsize=9.0)
    ax1.set_ylim(0, 118)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.94)

    # --- Panel B: Inference Cost Parity (Same Latency & VRAM) ---
    x2 = np.arange(len(suites))
    w2 = 0.35
    ax2.bar(x2 - w2 / 2, base_ms, width=w2, color=C_GRAY, alpha=0.78, label="pi05_base (BF16, 8.87 GB)")
    ax2.bar(x2 + w2 / 2, ft_ms, width=w2, color=C_BLUE, alpha=0.88, label="pi05_finetuned (BF16, 8.87 GB)")

    for i, (bm, fm) in enumerate(zip(base_ms, ft_ms)):
        ax2.text(x2[i] - w2 / 2, bm + 5, f"{bm:.0f}", ha="center", va="bottom", fontsize=8.2, color=C_DARK)
        ax2.text(x2[i] + w2 / 2, fm + 5, f"{fm:.0f}", ha="center", va="bottom", fontsize=8.2, color=C_BLUE, fontweight="bold")

    ax2.annotate(
        f"Identical Inference Footprint\n"
        f"Base Mean: {np.mean(base_ms):.1f} ms | 8.87 GB\n"
        f"FT Mean:   {np.mean(ft_ms):.1f} ms | 8.87 GB\n"
        f"→ +97.5% Gain at Zero Extra Cost",
        xy=(1.5, 220), xytext=(1.5, 115),
        ha="center", va="center", fontsize=8.6, color=C_DARK, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.4", fc="#EBF5FB", ec=C_BLUE, lw=1.0),
    )

    ax2.set_title("(b) Inference Latency & VRAM Parity (chunk=10, d=10)")
    ax2.set_ylabel("Per-Chunk GPU Latency (ms)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([s[1] for s in suites], fontsize=8.8)
    ax2.set_ylim(0, 385)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.94)

    fig.suptitle("Embodiment Adaptation Gap on LIBERO: pi05_base vs. pi05_libero_finetuned (BF16)",
                 fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_fig(fig, "fig4_base_vs_finetuned")


# ==============================================================================
# Figure 5: Multimodal OOD Robustness (LIBERO-Spatial vs. LIBERO-10)
# ==============================================================================
def plot_fig5_ood_robustness(df: pd.DataFrame):
    ft = df[df["model"] == "finetuned"].copy()
    rec = ft.set_index("exp_id").to_dict(orient="index")

    modes = [
        ("Clean\n(ID Ref)",       "S2_ft_spatial_clean",   "S2_ft_libero10_clean"),
        ("Dim & Warm\n(vis_light)", "S2_ood_sp_vis_light",   "S2_ood_l10_vis_light"),
        ("Gauss Noise\n(vis_noise)", "S2_ood_sp_vis_noise",  "S2_ood_l10_vis_noise"),
        ("Occlusion\n(vis_occlude)", "S2_ood_sp_vis_occlude", "S2_ood_l10_vis_occlude"),
        ("Paraphrase\n(lang_para)",  "S2_ood_sp_lang_para",  "S2_ood_l10_lang_para"),
        ("Compound\n(vis_lang)",     "S2_ood_sp_vis_lang",   None),
    ]

    labels = [m[0] for m in modes]
    sp_vals = [float(rec[m[1]]["success_pct"]) for m in modes]
    l10_vals = [float(rec[m[2]]["success_pct"]) if m[2] is not None else np.nan for m in modes]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.9), gridspec_kw={"width_ratios": [1.32, 1.0]})

    # --- Panel A: Grouped Bar Comparison ---
    x = np.arange(len(labels))
    w = 0.36
    ax1.bar(x - w / 2, sp_vals, width=w, color=C_BLUE, alpha=0.88, label="LIBERO-Spatial (Short-Horizon)")

    l10_x = [x[i] + w / 2 for i, v in enumerate(l10_vals) if not np.isnan(v)]
    l10_y = [v for v in l10_vals if not np.isnan(v)]
    bars_l10 = ax1.bar(l10_x, l10_y, width=w, color=C_ORANGE, alpha=0.90, label="LIBERO-10 (Long-Horizon)")
    # Highlight the catastrophic occlusion collapse bar
    bars_l10[3].set_color(C_RED)

    for i, sv in enumerate(sp_vals):
        ax1.text(x[i] - w / 2, sv + 1.8, f"{sv:.0f}%", ha="center", va="bottom",
                 fontsize=8.3, color=C_BLUE, fontweight="bold")
    for i, lv in enumerate(l10_vals):
        if np.isnan(lv):
            ax1.text(x[i] + w / 2, 4.0, "N/A", ha="center", va="bottom", fontsize=8.0, color=C_GRAY, style="italic")
        else:
            col = C_RED if lv <= 40 else C_ORANGE
            ax1.text(x[i] + w / 2, lv + 1.8, f"{lv:.0f}%", ha="center", va="bottom",
                     fontsize=8.5, color=col, fontweight="bold")

    # Highlight key callouts
    ax1.annotate(
        "Catastrophic Drop\n-70% (3/10)",
        xy=(3 + w / 2, 36), xytext=(3 + w / 2, 66),
        ha="center", fontsize=8.6, fontweight="bold", color=C_RED,
        bbox=dict(boxstyle="round,pad=0.25", fc="#FDEDEC", ec=C_RED, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.3),
    )
    ax1.annotate(
        "Zero Drop (20/20)\n3,563 Rewrites",
        xy=(4, 104), xytext=(4, 113),
        ha="center", fontsize=8.1, fontweight="bold", color=C_TEAL,
        bbox=dict(boxstyle="round,pad=0.2", fc="#E8F8F5", ec=C_TEAL, lw=0.9),
    )

    ax1.set_title("(a) Closed-Loop Success Rate Under Multimodal OOD")
    ax1.set_ylabel("Closed-Loop Success Rate (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.6)
    ax1.set_ylim(0, 123)
    ax1.legend(loc="lower left", frameon=True, framealpha=0.94)

    # --- Panel B: Sorted Drop-Off Ranking (Delta vs. Clean) ---
    ood_items = [
        ("L10 · Local Occlusion",    rec["S2_ood_l10_vis_occlude"]["success_pct"] - 100.0, C_RED),
        ("Spatial · Compound (V+L)", rec["S2_ood_sp_vis_lang"]["success_pct"] - 100.0,     C_PURPLE),
        ("L10 · Dim & Warm Cast",    rec["S2_ood_l10_vis_light"]["success_pct"] - 100.0,   C_ORANGE),
        ("Spatial · Local Occlusion", rec["S2_ood_sp_vis_occlude"]["success_pct"] - 100.0, C_ORANGE),
        ("L10 · Language Paraphrase", rec["S2_ood_l10_lang_para"]["success_pct"] - 100.0,  C_TEAL),
        ("Spatial · Language Para.",  rec["S2_ood_sp_lang_para"]["success_pct"] - 100.0,   C_TEAL),
        ("L10 · Gaussian Noise",     rec["S2_ood_l10_vis_noise"]["success_pct"] - 100.0,   C_TEAL),
        ("Spatial · Gaussian Noise", rec["S2_ood_sp_vis_noise"]["success_pct"] - 100.0,    C_TEAL),
        ("Spatial · Dim & Warm Cast", rec["S2_ood_sp_vis_light"]["success_pct"] - 100.0,   C_TEAL),
    ]
    y_pos = np.arange(len(ood_items))
    deltas = [it[1] for it in ood_items]
    cols = [it[2] for it in ood_items]
    y_labels = [it[0] for it in ood_items]

    ax2.axvline(0.0, color=C_DARK, lw=1.2)
    ax2.barh(y_pos, deltas, height=0.62, color=cols, alpha=0.88)

    for i, d in enumerate(deltas):
        if d < 0:
            ax2.text(d - 1.5, i, f"{d:.0f}%", ha="right", va="center", fontsize=8.6, fontweight="bold", color=cols[i])
        else:
            ax2.text(-1.5, i, "0% (No Drop)", ha="right", va="center", fontsize=8.2, fontweight="bold", color=C_TEAL)

    ax2.set_title("(b) Robustness Hierarchy (Δ Success vs. Clean)")
    ax2.set_xlabel("Success Rate Drop Relative to Clean Baseline (%)")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(y_labels, fontsize=8.7)
    ax2.invert_yaxis()
    ax2.set_xlim(-86, 6)

    fig.suptitle("Stage 2 Multimodal OOD Evaluation: Language Invariance vs. Occlusion Vulnerability",
                 fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_fig(fig, "fig5_stage2_ood_robustness")


# ==============================================================================
# Figure 6: The Pixel-L1 vs. Success Rate Paradox
# ==============================================================================
def plot_fig6_l1_paradox(df: pd.DataFrame):
    vis_ids = [
        "S2_ft_spatial_clean",
        "S2_ood_sp_vis_light",
        "S2_ood_sp_vis_noise",
        "S2_ood_sp_vis_occlude",
        "S2_ood_sp_vis_lang",
        "S2_ood_l10_vis_light",
        "S2_ood_l10_vis_noise",
        "S2_ood_l10_vis_occlude",
    ]
    sub = df[df["exp_id"].isin(vis_ids)].copy()
    rec = sub.set_index("exp_id").to_dict(orient="index")

    fig, ax = plt.subplots(figsize=(9.5, 5.4))

    # Subtle shaded region illustrating the paradox zone (Low L1, Severe Failure)
    ax.axvspan(-0.005, 0.065, ymin=0.0, ymax=0.45, color="#FDEDEC", alpha=0.55, zorder=0)
    ax.text(0.030, 19.5, "Paradox Zone:\nTiny Pixel L1, Catastrophic Failure",
            ha="center", va="bottom", fontsize=8.3, color=C_RED, fontweight="bold", style="italic")

    ax.axhline(100.0, color=C_GRAY, ls=":", lw=1.1, alpha=0.7)

    # Plot Clean anchor
    ax.scatter(0.0, 100.0, color=C_TEAL, marker="*", s=220, zorder=6, edgecolor="white", lw=0.8,
               label="Clean Baseline (Spatial & LIBERO-10)")

    # Plot LIBERO-Spatial visual OOD
    sp_pts = sub[(sub["suite"] == "libero_spatial") & (sub["ood_mode"] != "clean")]
    ax.scatter(sp_pts["vis_l1_diff"], sp_pts["success_pct"], color=C_BLUE, marker="o", s=95, zorder=5,
               edgecolor="white", lw=0.9, label="LIBERO-Spatial (Short-Horizon Visual OOD)")

    # Plot LIBERO-10 visual OOD (distinguish occlusion)
    l10_non_occ = sub[(sub["suite"] == "libero_10") & (sub["ood_mode"] != "vis_occlude")]
    ax.scatter(l10_non_occ["vis_l1_diff"], l10_non_occ["success_pct"], color=C_ORANGE, marker="s", s=95, zorder=5,
               edgecolor="white", lw=0.9, label="LIBERO-10 (Photometric / Noise OOD)")

    r_occ = rec["S2_ood_l10_vis_occlude"]
    ax.scatter(r_occ["vis_l1_diff"], r_occ["success_pct"], color=C_RED, marker="D", s=135, zorder=6,
               edgecolor="white", lw=1.0, label="LIBERO-10 (Local Occlusion — Critical Failure)")

    # Dashed contrast line connecting L10 vis_light -> L10 vis_occlude
    r_l10_light = rec["S2_ood_l10_vis_light"]
    ax.annotate(
        "",
        xy=(r_occ["vis_l1_diff"], r_occ["success_pct"]),
        xytext=(r_l10_light["vis_l1_diff"], r_l10_light["success_pct"]),
        arrowprops=dict(arrowstyle="->", color=C_RED, ls="--", lw=1.4, connectionstyle="arc3,rad=0.22"),
    )
    ax.text(0.095, 56, "5.2× smaller pixel L1\nbut 7× worse drop\n(-70% vs. -10%)",
            ha="center", va="center", fontsize=8.4, fontweight="bold", color=C_RED,
            bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=C_RED, lw=0.9, alpha=0.94))

    # Non-overlapping per-point labels
    ann_cfg = {
        "S2_ft_spatial_clean":    ("Clean Ref\nL1=0.000 | 100%",               (0.008, 108.5), C_TEAL,   False),
        "S2_ood_sp_vis_noise":    ("Spatial Noise\nL1=0.063 | 100%",           (0.042, 109.5), C_BLUE,   False),
        "S2_ood_l10_vis_noise":   ("L10 Noise\nL1=0.062 | 100%",               (0.100, 109.5), C_ORANGE, False),
        "S2_ood_sp_vis_occlude":  ("Spatial Occlusion\nL1=0.052 | 90%",        (0.005, 76.0),  C_BLUE,   False),
        "S2_ood_l10_vis_light":   ("L10 Dim & Warm\nL1=0.117 | 90%",           (0.135, 95.5),  C_ORANGE, True),
        "S2_ood_sp_vis_lang":     ("Spatial Compound (V+L)\nL1=0.180 | 80%",   (0.165, 63.0),  C_PURPLE, False),
        "S2_ood_sp_vis_light":    ("Spatial Dim & Warm\nL1=0.235 | 100%\n(Largest Pixel Shift, 0% Drop)", (0.165, 106.5), C_BLUE, True),
        "S2_ood_l10_vis_occlude": ("L10 Local Occlusion\nL1=0.0227 | 30% (-70%)\nMarkov Policy (n_obs=1) Blindsided", (0.088, 28.0), C_RED, True),
    }

    for eid, (txt, xytext, col, bold) in ann_cfg.items():
        r = rec[eid]
        ax.annotate(
            txt,
            xy=(r["vis_l1_diff"], r["success_pct"]),
            xytext=xytext,
            fontsize=8.2,
            fontweight="bold" if bold else "normal",
            color=col,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=col, alpha=0.92, lw=0.9) if bold else None,
            arrowprops=dict(arrowstyle="->", color=col, lw=1.0, shrinkA=2, shrinkB=5),
        )

    ax.set_title("Pixel Perturbation Magnitude (L1) Does Not Predict Policy Failure")
    ax.set_xlabel("Mean Visual Pixel L1 Difference (|I_pert − I_clean|, scale [0, 1])")
    ax.set_ylabel("Closed-Loop Success Rate (%)")
    ax.set_xlim(-0.015, 0.265)
    ax.set_ylim(15, 120)
    ax.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=8.4)

    plt.tight_layout()
    save_fig(fig, "fig6_l1_vs_success_paradox")


# ==============================================================================
# Figure 7: Visual OOD Before/After Preview Gallery (3 Rows × 5 Cols)
# ==============================================================================
def split_preview_pair(img_path: Path):
    """Split horizontally stitched [original | 4px white divider | perturbed] preview."""
    arr = np.array(Image.open(img_path).convert("RGB"))
    w = arr.shape[1]
    half = (w - 4) // 2
    orig = arr[:, :half, :]
    pert = arr[:, w - half :, :]
    return orig, pert


def plot_fig7_visual_ood_gallery(df: pd.DataFrame):
    rec = df.set_index("exp_id").to_dict(orient="index")

    def get_pair(exp_id: str, cam: str):
        p = S2_ROOT / exp_id / f"ood_preview_{cam}.png"
        if not p.exists():
            raise FileNotFoundError(f"Preview image not found: {p}")
        return split_preview_pair(p)

    # Row 1: LIBERO-Spatial Third-Person (image)
    sp_clean_img, sp_light_img = get_pair("S2_ood_sp_vis_light", "image")
    _, sp_noise_img = get_pair("S2_ood_sp_vis_noise", "image")
    _, sp_occ_img = get_pair("S2_ood_sp_vis_occlude", "image")
    _, sp_vl_img = get_pair("S2_ood_sp_vis_lang", "image")

    # Row 2: LIBERO-Spatial Wrist Camera (image2)
    sp_clean_w, sp_light_w = get_pair("S2_ood_sp_vis_light", "image2")
    _, sp_noise_w = get_pair("S2_ood_sp_vis_noise", "image2")
    _, sp_occ_w = get_pair("S2_ood_sp_vis_occlude", "image2")
    _, sp_vl_w = get_pair("S2_ood_sp_vis_lang", "image2")

    # Row 3: LIBERO-10 Long-Horizon (3rd-Person + Wrist Occlusion)
    l10_clean_img, l10_light_img = get_pair("S2_ood_l10_vis_light", "image")
    _, l10_noise_img = get_pair("S2_ood_l10_vis_noise", "image")
    _, l10_occ_img = get_pair("S2_ood_l10_vis_occlude", "image")
    _, l10_occ_w = get_pair("S2_ood_l10_vis_occlude", "image2")

    grid_specs = [
        [
            (sp_clean_img, f"Clean (ID)\nSucc: {rec['S2_ft_spatial_clean']['success_pct']:.0f}% | L1: 0.000", False),
            (sp_light_img, f"Dim & Warm Cast\nSucc: {rec['S2_ood_sp_vis_light']['success_pct']:.0f}% | L1: {rec['S2_ood_sp_vis_light']['vis_l1_diff']:.3f}", False),
            (sp_noise_img, f"Gaussian Noise\nSucc: {rec['S2_ood_sp_vis_noise']['success_pct']:.0f}% | L1: {rec['S2_ood_sp_vis_noise']['vis_l1_diff']:.3f}", False),
            (sp_occ_img,   f"Local Occlusion\nSucc: {rec['S2_ood_sp_vis_occlude']['success_pct']:.0f}% | L1: {rec['S2_ood_sp_vis_occlude']['vis_l1_diff']:.3f}", False),
            (sp_vl_img,    f"Compound (Vis+Lang)\nSucc: {rec['S2_ood_sp_vis_lang']['success_pct']:.0f}% | L1: {rec['S2_ood_sp_vis_lang']['vis_l1_diff']:.3f}", False),
        ],
        [
            (sp_clean_w,   "Clean (Wrist View)", False),
            (sp_light_w,   "Dim & Warm (Wrist)", False),
            (sp_noise_w,   "Gauss Noise (Wrist)", False),
            (sp_occ_w,     "Occlusion (Wrist)", False),
            (sp_vl_w,      "Compound (Wrist)", False),
        ],
        [
            (l10_clean_img, f"L10 Clean (3rd-Person)\nSucc: {rec['S2_ft_libero10_clean']['success_pct']:.0f}% | L1: 0.000", False),
            (l10_light_img, f"L10 Dim & Warm\nSucc: {rec['S2_ood_l10_vis_light']['success_pct']:.0f}% | L1: {rec['S2_ood_l10_vis_light']['vis_l1_diff']:.3f}", False),
            (l10_noise_img, f"L10 Gaussian Noise\nSucc: {rec['S2_ood_l10_vis_noise']['success_pct']:.0f}% | L1: {rec['S2_ood_l10_vis_noise']['vis_l1_diff']:.3f}", False),
            (l10_occ_img,   f"L10 Occlusion (3rd-Person)\nSucc: {rec['S2_ood_l10_vis_occlude']['success_pct']:.0f}% (-70%) | L1: {rec['S2_ood_l10_vis_occlude']['vis_l1_diff']:.3f}", True),
            (l10_occ_w,     f"L10 Occlusion (Wrist)\nSucc: {rec['S2_ood_l10_vis_occlude']['success_pct']:.0f}% (-70%)", True),
        ],
    ]

    row_labels = [
        "LIBERO-Spatial\nThird-Person\n(agentview)",
        "LIBERO-Spatial\nWrist Camera\n(eye_in_hand)",
        "LIBERO-10\nLong-Horizon\n(Critical OOD)",
    ]

    fig, axes = plt.subplots(3, 5, figsize=(13.8, 8.6))
    for r_idx in range(3):
        for c_idx in range(5):
            ax = axes[r_idx, c_idx]
            img, title, is_alert = grid_specs[r_idx][c_idx]
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            ax.set_title(
                title,
                fontsize=8.6,
                fontweight="bold" if is_alert or r_idx != 1 else "normal",
                color=C_RED if is_alert else C_DARK,
                pad=5,
            )
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor(C_RED if is_alert else "#BDC3C7")
                sp.set_linewidth(2.6 if is_alert else 0.8)
            if c_idx == 0:
                ax.set_ylabel(row_labels[r_idx], fontsize=9.2, fontweight="bold", color=C_DARK, labelpad=8)

    fig.suptitle("Visual OOD Perturbation Gallery (Actual Policy Inputs Saved Before Tokenization)",
                 fontsize=13.2, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.975])
    save_fig(fig, "fig7_visual_ood_gallery")


if __name__ == "__main__":
    df = load_data()
    plot_fig4_base_vs_finetuned(df)
    plot_fig5_ood_robustness(df)
    plot_fig6_l1_paradox(df)
    plot_fig7_visual_ood_gallery(df)
    print("\nAll 4 Stage 2 figures generated successfully in:", OUT_DIR)
