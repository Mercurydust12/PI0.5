import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

FT_MODEL = "/mnt/workspace/pi05_repro/models/pi05_libero_finetuned"
BASE_MODEL = "/mnt/workspace/pi05_repro/models/pi05_base"
TOKENIZER_PATH = "/mnt/workspace/pi05_repro/models/paligemma_tokenizer"
OOD_SCRIPT = "/mnt/workspace/pi05_repro/scripts/eval_stage2_ood.py"

STAGE1_REUSE_MAP = {
    "S2_ft_spatial_clean": Path("/mnt/workspace/pi05_repro/outputs/stage1_ablation/A2_baseline_10"),
    "S2_ft_libero10_clean": Path("/mnt/workspace/pi05_repro/outputs/stage1_libero10/L10_baseline_c10_d10"),
}

EXPERIMENTS = [
    # Batch B1: Finetuned standard 4-suite baseline (Clean ID)
    {"id": "S2_ft_spatial_clean",   "batch": "B1", "model": "finetuned", "task": "libero_spatial", "ood": "clean"},
    {"id": "S2_ft_object_clean",    "batch": "B1", "model": "finetuned", "task": "libero_object",  "ood": "clean"},
    {"id": "S2_ft_goal_clean",      "batch": "B1", "model": "finetuned", "task": "libero_goal",    "ood": "clean"},
    {"id": "S2_ft_libero10_clean",  "batch": "B1", "model": "finetuned", "task": "libero_10",      "ood": "clean"},

    # Batch B2: Short-horizon OOD on libero_spatial (5 groups, ~28 min)
    {"id": "S2_ood_sp_vis_light",   "batch": "B2", "model": "finetuned", "task": "libero_spatial", "ood": "vis_light"},
    {"id": "S2_ood_sp_vis_noise",   "batch": "B2", "model": "finetuned", "task": "libero_spatial", "ood": "vis_noise"},
    {"id": "S2_ood_sp_vis_occlude", "batch": "B2", "model": "finetuned", "task": "libero_spatial", "ood": "vis_occlude"},
    {"id": "S2_ood_sp_lang_para",   "batch": "B2", "model": "finetuned", "task": "libero_spatial", "ood": "lang_para"},
    {"id": "S2_ood_sp_vis_lang",    "batch": "B2", "model": "finetuned", "task": "libero_spatial", "ood": "vis_lang"},

    # Batch B3: Long-horizon OOD on libero_10 (4 groups, ~38 min)
    {"id": "S2_ood_l10_vis_light",   "batch": "B3", "model": "finetuned", "task": "libero_10",     "ood": "vis_light"},
    {"id": "S2_ood_l10_vis_noise",   "batch": "B3", "model": "finetuned", "task": "libero_10",     "ood": "vis_noise"},
    {"id": "S2_ood_l10_vis_occlude", "batch": "B3", "model": "finetuned", "task": "libero_10",     "ood": "vis_occlude"},
    {"id": "S2_ood_l10_lang_para",   "batch": "B3", "model": "finetuned", "task": "libero_10",     "ood": "lang_para"},

    # Batch B4: Pre-finetuned pi05_base 4-suite baseline (~25-30 min)
    {"id": "S2_base_spatial_clean",  "batch": "B4", "model": "base",      "task": "libero_spatial", "ood": "clean"},
    {"id": "S2_base_object_clean",   "batch": "B4", "model": "base",      "task": "libero_object",  "ood": "clean"},
    {"id": "S2_base_goal_clean",     "batch": "B4", "model": "base",      "task": "libero_goal",    "ood": "clean"},
    {"id": "S2_base_libero10_clean", "batch": "B4", "model": "base",      "task": "libero_10",      "ood": "clean"},
]


def load_eval_success(exp_dir: Path):
    for p in [exp_dir / "eval_info.json"] + list(exp_dir.rglob("eval_info.json")):
        if p.exists():
            data = json.loads(p.read_text())
            overall = data.get("overall", data)
            return overall.get("pc_success"), overall.get("n_success"), overall.get("n_episodes")
    return None, None, None


def try_reuse_stage1(exp_id: str, exp_dir: Path) -> bool:
    if (exp_dir / "eval_info.json").exists() and (exp_dir / "ood_stats.json").exists():
        return True
    src_dir = STAGE1_REUSE_MAP.get(exp_id)
    if not src_dir or not (src_dir / "eval_info.json").exists() or not (src_dir / "bench_stats.json").exists():
        return False
    exp_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_dir / "eval_info.json", exp_dir / "eval_info.json")
    b = json.loads((src_dir / "bench_stats.json").read_text())
    ood_stats = {
        "ood_mode": "clean",
        "reused_from": str(src_dir),
        "hook_verified": True,
        "avg_chunk_ms": b.get("avg_chunk_ms", 0.0),
        "effective_ctrl_hz": b.get("effective_ctrl_hz", 0.0),
        "peak_vram_gb": b.get("peak_vram_gb", 0.0),
        "visual_l1_diff_mean": 0.0,
        "lang_prompts_perturbed": 0,
    }
    (exp_dir / "ood_stats.json").write_text(json.dumps(ood_stats, indent=2, ensure_ascii=False))
    print(f"[REUSE] {exp_id} imported from Stage 1 ({src_dir}).", flush=True)
    return True


def rebuild_full_summary(out_root: Path):
    """Scan ALL defined experiments on disk so --only/--batch never truncates the summary table."""
    clean_ref = {}
    raw_records = []

    for exp in EXPERIMENTS:
        exp_dir = out_root / exp["id"]
        eval_file = exp_dir / "eval_info.json"
        stats_file = exp_dir / "ood_stats.json"
        if not eval_file.exists():
            continue
        pc_succ, n_succ, n_ep = load_eval_success(exp_dir)
        s = json.loads(stats_file.read_text()) if stats_file.exists() else {}
        if exp["model"] == "finetuned" and exp["ood"] == "clean" and pc_succ is not None:
            clean_ref[exp["task"]] = float(pc_succ)
        raw_records.append((exp, pc_succ, n_succ, n_ep, s))

    if not raw_records:
        return ""

    rows = []
    for exp, pc_succ, n_succ, n_ep, s in raw_records:
        ref = clean_ref.get(exp["task"])
        if pc_succ is not None and ref is not None and not (exp["model"] == "finetuned" and exp["ood"] == "clean"):
            delta = f"{float(pc_succ) - ref:+.1f}%"
        elif exp["model"] == "finetuned" and exp["ood"] == "clean":
            delta = "0.0% (Ref)"
        else:
            delta = "N/A"

        rows.append({
            "exp_id": exp["id"],
            "batch": exp["batch"],
            "model": exp["model"],
            "suite": exp["task"],
            "ood_mode": exp["ood"],
            "success_pct": round(pc_succ, 1) if pc_succ is not None else "N/A",
            "n_success": f"{n_succ}/{n_ep}" if n_succ is not None else "N/A",
            "delta_vs_clean": delta,
            "vis_l1_diff": s.get("visual_l1_diff_mean", 0.0),
            "lang_rewrites": s.get("lang_prompts_perturbed", 0),
            "chunk_ms": s.get("avg_chunk_ms", "N/A"),
            "peak_vram_gb": s.get("peak_vram_gb", "N/A"),
        })

    headers = list(rows[0].keys())
    csv_path = out_root / "stage2_summary.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)

    md_lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        md_lines.append("| " + " | ".join(str(r[h]) for h in headers) + " |")
    md_text = "\n".join(md_lines)
    (out_root / "stage2_summary.md").write_text(md_text)
    return md_text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_episodes", type=int, default=1, help="Episodes per task (10 tasks * n_episodes)")
    parser.add_argument("--out_root", default="/mnt/workspace/pi05_repro/outputs/stage2_ood")
    parser.add_argument("--batch", default="", help="Comma-separated batch names: B1,B2,B3,B4")
    parser.add_argument("--only", default="", help="Comma-separated exp_ids to run")
    parser.add_argument("--base_model", default=BASE_MODEL, help="Local path to pi05_base checkpoint")
    parser.add_argument("--no_reuse_stage1", action="store_true", help="Do not import Stage 1 clean baselines")
    args = parser.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    batch_set = {x.strip().upper() for x in args.batch.split(",") if x.strip()}
    only_set = {x.strip() for x in args.only.split(",") if x.strip()}

    for exp in EXPERIMENTS:
        if batch_set and exp["batch"] not in batch_set:
            continue
        if only_set and exp["id"] not in only_set:
            continue

        exp_dir = out_root / exp["id"]
        if not args.no_reuse_stage1 and exp["id"] in STAGE1_REUSE_MAP and args.n_episodes == 1:
            if try_reuse_stage1(exp["id"], exp_dir):
                rebuild_full_summary(out_root)
                continue

        eval_file = exp_dir / "eval_info.json"
        stats_file = exp_dir / "ood_stats.json"
        if eval_file.exists() and stats_file.exists():
            print(f"[SKIP] {exp['id']} already finished.", flush=True)
            continue

        # Clean up any partial directory left by an interrupted run
        if exp_dir.exists():
            print(f"[CLEAN] Removing incomplete directory {exp_dir}", flush=True)
            shutil.rmtree(exp_dir)

        model_path = FT_MODEL if exp["model"] == "finetuned" else args.base_model
        if not Path(model_path).exists():
            print(f"[ERROR] Model path not found: {model_path} (skipping {exp['id']})", flush=True)
            continue

        print(f"\n================ Running {exp['id']} ({exp['batch']} | {exp['model']} | {exp['task']} | {exp['ood']}) ================", flush=True)
        cmd = [
            sys.executable, OOD_SCRIPT,
            f"--policy.path={model_path}",
            f"--policy.text_tokenizer_name={TOKENIZER_PATH}",
            "--policy.n_action_steps=10",
            "--policy.num_inference_steps=10",
            "--policy.device=cuda",
            "--policy.dtype=bfloat16",
            "--policy.compile_model=false",
            "--env.type=libero",
            f"--env.task={exp['task']}",
            f"--eval.n_episodes={args.n_episodes}",
            "--eval.batch_size=1",
            f"--output_dir={exp_dir}",
        ]
        env = os.environ.copy()
        env["PI05_OOD_MODE"] = exp["ood"]
        env["PI05_BASE_ADAPT"] = "1" if exp["model"] == "base" else "0"
        ret = subprocess.run(cmd, env=env)
        if ret.returncode != 0:
            print(f"[ERROR] {exp['id']} failed with code {ret.returncode}", flush=True)
            continue

        # Verify OOD hook actually fired
        if stats_file.exists():
            s = json.loads(stats_file.read_text())
            if not s.get("hook_verified", True):
                print(f"[ABORT] OOD hook failed verification for {exp['id']}!", flush=True)
                sys.exit(1)

        rebuild_full_summary(out_root)

    md_text = rebuild_full_summary(out_root)
    if md_text:
        print("\n================ STAGE 2 OOD SUMMARY TABLE ================\n")
        print(md_text)
        print(f"\nSaved to: {out_root / 'stage2_summary.csv'} and {out_root / 'stage2_summary.md'}")
    else:
        print("No completed Stage 2 experiments yet.")


if __name__ == "__main__":
    main()
