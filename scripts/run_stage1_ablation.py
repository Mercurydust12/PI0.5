import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

MODEL_PATH = "/mnt/workspace/pi05_repro/models/pi05_libero_finetuned"
TOKENIZER_PATH = "/mnt/workspace/pi05_repro/models/paligemma_tokenizer"
PROFILER_SCRIPT = "/mnt/workspace/pi05_repro/scripts/eval_with_profiler.py"

# 11 组完整消融实验矩阵（基准组 A2 同时作为三组对比的公共锚点）
EXPERIMENTS = [
    # Group A: Action Chunking 执行长度调优 (固定 bf16, 10步去噪, 不编译)
    {"id": "A1_chunk5",      "group": "Chunking",  "n_action_steps": 5,  "num_steps": 10, "dtype": "bfloat16", "compile": False, "int8": False},
    {"id": "A2_baseline_10", "group": "Baseline",  "n_action_steps": 10, "num_steps": 10, "dtype": "bfloat16", "compile": False, "int8": False},
    {"id": "A3_chunk25",     "group": "Chunking",  "n_action_steps": 25, "num_steps": 10, "dtype": "bfloat16", "compile": False, "int8": False},
    {"id": "A4_chunk50",     "group": "Chunking",  "n_action_steps": 50, "num_steps": 10, "dtype": "bfloat16", "compile": False, "int8": False},

    # Group B: Flow Matching 去噪步数消融 (固定 bf16, chunk=10, 不编译)
    {"id": "B1_denoise5",    "group": "Denoising", "n_action_steps": 10, "num_steps": 5,  "dtype": "bfloat16", "compile": False, "int8": False},
    {"id": "B2_denoise3",    "group": "Denoising", "n_action_steps": 10, "num_steps": 3,  "dtype": "bfloat16", "compile": False, "int8": False},
    {"id": "B3_denoise2",    "group": "Denoising", "n_action_steps": 10, "num_steps": 2,  "dtype": "bfloat16", "compile": False, "int8": False},
    {"id": "B4_denoise1",    "group": "Denoising", "n_action_steps": 10, "num_steps": 1,  "dtype": "bfloat16", "compile": False, "int8": False},

    # Group C: 精度 / 编译 / 量化加速对比 (固定 chunk=10, 10步去噪)
    {"id": "C1_fp32",        "group": "Accel",     "n_action_steps": 10, "num_steps": 10, "dtype": "float32",  "compile": False, "int8": False},
    {"id": "C2_bf16_compile","group": "Accel",     "n_action_steps": 10, "num_steps": 10, "dtype": "bfloat16", "compile": True,  "int8": False},
    {"id": "C3_int8_vlm",    "group": "Accel",     "n_action_steps": 10, "num_steps": 10, "dtype": "bfloat16", "compile": False, "int8": True},
]


def load_eval_success(exp_dir: Path):
    candidates = [exp_dir / "eval_info.json"] + list(exp_dir.rglob("eval_info.json"))
    for p in candidates:
        if p.exists():
            data = json.loads(p.read_text())
            overall = data.get("overall", data)
            return overall.get("pc_success"), overall.get("n_success"), overall.get("n_episodes")
    return None, None, None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="libero_spatial", help="LIBERO suite name")
    parser.add_argument("--n_episodes", type=int, default=2, help="Episodes per task (10 tasks * n_episodes)")
    parser.add_argument("--out_root", default="/mnt/workspace/pi05_repro/outputs/stage1_ablation")
    parser.add_argument("--only", default="", help="Comma-separated experiment IDs to run (optional)")
    args = parser.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    only_set = {x.strip() for x in args.only.split(",") if x.strip()}

    rows = []
    for exp in EXPERIMENTS:
        if only_set and exp["id"] not in only_set:
            continue

        exp_dir = out_root / exp["id"]
        bench_file = exp_dir / "bench_stats.json"
        eval_file = exp_dir / "eval_info.json"

        if bench_file.exists() and eval_file.exists():
            print(f"[SKIP] {exp['id']} already finished.", flush=True)
        else:
            print(f"\n================ Running {exp['id']} ================", flush=True)
            cmd = [
                sys.executable, PROFILER_SCRIPT,
                f"--policy.path={MODEL_PATH}",
                f"--policy.text_tokenizer_name={TOKENIZER_PATH}",
                f"--policy.n_action_steps={exp['n_action_steps']}",
                f"--policy.num_inference_steps={exp['num_steps']}",
                f"--policy.dtype={exp['dtype']}",
                f"--policy.compile_model={'true' if exp['compile'] else 'false'}",
                "--policy.compile_mode=default",
                "--env.type=libero",
                f"--env.task={args.task}",
                f"--eval.n_episodes={args.n_episodes}",
                "--eval.batch_size=1",
                f"--output_dir={exp_dir}",
            ]
            env = os.environ.copy()
            env["PI05_INT8_VLM"] = "1" if exp["int8"] else "0"
            ret = subprocess.run(cmd, env=env)
            if ret.returncode != 0:
                print(f"[ERROR] {exp['id']} failed with code {ret.returncode}", flush=True)
                continue

        if bench_file.exists():
            b = json.loads(bench_file.read_text())
            pc_succ, n_succ, n_ep = load_eval_success(exp_dir)
            rows.append({
                "exp_id": exp["id"],
                "group": exp["group"],
                "chunk_steps": exp["n_action_steps"],
                "denoise_steps": exp["num_steps"],
                "precision": "INT8(VLM)+bf16" if exp["int8"] else exp["dtype"],
                "compile": exp["compile"],
                "chunk_ms": b["avg_chunk_ms"],
                "p95_ms": b["p95_chunk_ms"],
                "step_ms": b["amortized_step_ms"],
                "ctrl_hz": b["effective_ctrl_hz"],
                "peak_vram_gb": b["peak_vram_gb"],
                "success_pct": round(pc_succ, 1) if pc_succ is not None else "N/A",
                "n_success": f"{n_succ}/{n_ep}" if n_succ is not None else "N/A",
            })

    if not rows:
        print("No completed experiments to summarize.")
        return

    csv_path = out_root / "stage1_summary.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    headers = list(rows[0].keys())
    md_lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        md_lines.append("| " + " | ".join(str(r[h]) for h in headers) + " |")
    md_text = "\n".join(md_lines)
    (out_root / "stage1_summary.md").write_text(md_text)

    print("\n================ STAGE 1 SUMMARY TABLE ================\n")
    print(md_text)
    print(f"\nSaved to: {csv_path} and {out_root / 'stage1_summary.md'}")


if __name__ == "__main__":
    main()
