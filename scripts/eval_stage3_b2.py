import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

EVAL_SCRIPT = "/mnt/workspace/pi05_repro/scripts/eval_stage2_ood.py"
TOKENIZER_PATH = "/mnt/workspace/pi05_repro/models/paligemma_tokenizer"
TRAIN_ROOT = Path("/mnt/workspace/pi05_repro/outputs/stage3_b2_train")
OUT_ROOT = Path("/mnt/workspace/pi05_repro/outputs/stage3_b2_eval")

SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]

MODELS = [
    ("S3_lora_all",   "VLM+Expert LoRA (10.3M, 0.25%)", "S3_lora_all_full4"),
    ("S3_freeze_vlm", "Freeze VLM (693.4M, 16.74%)",    "S3_freeze_vlm_full4"),
]

# Verified Stage 2 anchor baselines (Clean, 10 tasks x 1 ep per suite)
ANCHORS = [
    {
        "model": "pi05_base (Zero-Shot Anchor)",
        "ckpt": "pretrained",
        "libero_spatial": "0.0% (0/10)",
        "libero_object":  "0.0% (0/10)",
        "libero_goal":    "0.0% (0/10)",
        "libero_10":      "0.0% (0/10)",
        "macro_avg":      "0.0% (0/40)",
        "avg_chunk_ms":   "300.4",
        "peak_vram_gb":   "8.87",
    },
    {
        "model": "pi05_libero_finetuned (Official Full FT Upper Bound)",
        "ckpt": "official",
        "libero_spatial": "100.0% (10/10)",
        "libero_object":  "90.0% (9/10)",
        "libero_goal":    "100.0% (10/10)",
        "libero_10":      "100.0% (10/10)",
        "macro_avg":      "97.5% (39/40)",
        "avg_chunk_ms":   "301.6",
        "peak_vram_gb":   "8.87",
    },
]


def parse_run_metrics(run_dir: Path):
    eval_f = run_dir / "eval_info.json"
    ood_f = run_dir / "ood_stats.json"
    if not eval_f.exists():
        return None
    ei = json.loads(eval_f.read_text())
    ov = ei.get("overall", ei)
    pc = float(ov.get("pc_success", 0.0))
    ns = int(ov.get("n_success", 0))
    ne = int(ov.get("n_episodes", 0))

    chunk_ms, vram_gb = None, None
    if ood_f.exists():
        od = json.loads(ood_f.read_text())
        chunk_ms = od.get("avg_chunk_ms")
        vram_gb = od.get("peak_vram_gb")
    return {
        "pc_success": pc,
        "n_success": ns,
        "n_episodes": ne,
        "avg_chunk_ms": chunk_ms,
        "peak_vram_gb": vram_gb,
    }


def rebuild_summary(out_root: Path, ckpt_step: str):
    detail_rows = []
    pivot_rows = [ANCHORS[0]]

    for tag, label, train_dir in MODELS:
        row = {"model": label, "ckpt": ckpt_step}
        tot_s, tot_e = 0, 0
        ms_list, vram_list = [], []
        any_done = False

        for suite in SUITES:
            run_dir = out_root / f"{tag}_{ckpt_step}_{suite}_clean"
            m = parse_run_metrics(run_dir)
            if m is None:
                row[suite] = "PENDING"
                continue
            any_done = True
            tot_s += m["n_success"]
            tot_e += m["n_episodes"]
            if m["avg_chunk_ms"] is not None:
                ms_list.append(float(m["avg_chunk_ms"]))
            if m["peak_vram_gb"] is not None:
                vram_list.append(float(m["peak_vram_gb"]))
            row[suite] = f"{m['pc_success']:.1f}% ({m['n_success']}/{m['n_episodes']})"

            detail_rows.append({
                "model_tag": tag,
                "model_label": label,
                "ckpt": ckpt_step,
                "suite": suite,
                "ood_mode": "clean",
                "pc_success": m["pc_success"],
                "n_success": m["n_success"],
                "n_episodes": m["n_episodes"],
                "avg_chunk_ms": m["avg_chunk_ms"],
                "peak_vram_gb": m["peak_vram_gb"],
            })

        if any_done:
            avg_pc = (tot_s / tot_e * 100.0) if tot_e > 0 else 0.0
            row["macro_avg"] = f"{avg_pc:.1f}% ({tot_s}/{tot_e})"
            row["avg_chunk_ms"] = f"{sum(ms_list)/len(ms_list):.1f}" if ms_list else "N/A"
            row["peak_vram_gb"] = f"{max(vram_list):.2f}" if vram_list else "N/A"
            pivot_rows.append(row)

    pivot_rows.append(ANCHORS[1])

    if detail_rows:
        with open(out_root / f"stage3_b2_detail_{ckpt_step}.csv", "w", newline="") as fp:
            w = csv.DictWriter(fp, fieldnames=list(detail_rows[0].keys()))
            w.writeheader()
            w.writerows(detail_rows)

    headers = ["model", "ckpt", *SUITES, "macro_avg", "avg_chunk_ms", "peak_vram_gb"]
    with open(out_root / f"stage3_b2_summary_{ckpt_step}.csv", "w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=headers)
        w.writeheader()
        w.writerows(pivot_rows)

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in pivot_rows:
        lines.append("| " + " | ".join(str(r[h]) for h in headers) + " |")
    md = "\n".join(lines)
    (out_root / f"stage3_b2_summary_{ckpt_step}.md").write_text(md)
    return md


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="003000", help="Checkpoint step dir, e.g. 003000 or 001500")
    parser.add_argument("--models", default="", help="Comma-separated model tags (S3_lora_all,S3_freeze_vlm)")
    parser.add_argument("--suites", default="", help="Comma-separated suites")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    m_filter = {x.strip() for x in args.models.split(",") if x.strip()}
    s_filter = {x.strip() for x in args.suites.split(",") if x.strip()}

    for tag, label, train_dir in MODELS:
        if m_filter and tag not in m_filter:
            continue
        ckpt_path = TRAIN_ROOT / train_dir / "checkpoints" / args.ckpt / "pretrained_model"
        if not ckpt_path.exists():
            print(f"[ERROR] Missing checkpoint: {ckpt_path}", file=sys.stderr)
            continue

        for suite in SUITES:
            if s_filter and suite not in s_filter:
                continue
            run_dir = OUT_ROOT / f"{tag}_{args.ckpt}_{suite}_clean"
            if (run_dir / "eval_info.json").exists() and not args.force:
                print(f"[SKIP] {run_dir.name} already completed.", flush=True)
                continue

            if run_dir.exists():
                import shutil
                shutil.rmtree(run_dir)

            cmd = [
                sys.executable, "-u", EVAL_SCRIPT,
                f"--policy.path={ckpt_path}",
                f"--policy.text_tokenizer_name={TOKENIZER_PATH}",
                "--policy.device=cuda",
                "--policy.dtype=bfloat16",
                "--policy.n_action_steps=10",
                "--policy.num_inference_steps=10",
                "--env.type=libero",
                f"--env.task={suite}",
                "--eval.batch_size=1",
                "--eval.n_episodes=1",
                f"--output_dir={run_dir}",
            ]
            print(f"\n================ Evaluating {tag} ({args.ckpt}) on {suite} (Clean, 10 tasks) ================", flush=True)
            subprocess.run(cmd, check=False)

            md = rebuild_summary(OUT_ROOT, args.ckpt)
            print("\n--- Current Stage 3 B2 Progress ---\n" + md + "\n", flush=True)

    md = rebuild_summary(OUT_ROOT, args.ckpt)
    print("\n================ FINAL STAGE 3 B2 (4-SUITE CLEAN) SUMMARY ================\n")
    print(md)
    print(f"\nSaved CSV: {OUT_ROOT / f'stage3_b2_summary_{args.ckpt}.csv'}")


if __name__ == "__main__":
    main()
