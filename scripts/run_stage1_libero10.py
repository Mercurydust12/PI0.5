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

EXPERIMENTS = [
    {"id": "L10_baseline_c10_d10", "group": "Baseline",  "n_action_steps": 10, "num_steps": 10, "dtype": "bfloat16", "compile": False, "int8": False},
    {"id": "L10_chunk25",          "group": "Chunking",  "n_action_steps": 25, "num_steps": 10, "dtype": "bfloat16", "compile": False, "int8": False},
    {"id": "L10_chunk50",          "group": "Chunking",  "n_action_steps": 50, "num_steps": 10, "dtype": "bfloat16", "compile": False, "int8": False},
    {"id": "L10_denoise5",         "group": "Denoising", "n_action_steps": 10, "num_steps": 5,  "dtype": "bfloat16", "compile": False, "int8": False},
    {"id": "L10_denoise2",         "group": "Denoising", "n_action_steps": 10, "num_steps": 2,  "dtype": "bfloat16", "compile": False, "int8": False},
    {"id": "L10_denoise1",         "group": "Denoising", "n_action_steps": 10, "num_steps": 1,  "dtype": "bfloat16", "compile": False, "int8": False},
    {"id": "L10_int8_vlm",         "group": "Accel",     "n_action_steps": 10, "num_steps": 10, "dtype": "bfloat16", "compile": False, "int8": True},
    {"id": "L10_compile_d3",       "group": "Combo",     "n_action_steps": 10, "num_steps": 3,  "dtype": "bfloat16", "compile": True,  "int8": False},
    {"id": "L10_compile_d2",       "group": "Combo",     "n_action_steps": 10, "num_steps": 2,  "dtype": "bfloat16", "compile": True,  "int8": False},
]


def load_eval_success(exp_dir: Path):
    candidates = [exp_dir / "eval_info.json"] + list(exp_dir.rglob("eval_info.json"))
    for p in candidates:
        if p.exists():
            data = json.loads(p.read_text())
            overall = data.get("overall", data)
            return overall.get("pc_success"), overall.get("n_success"), overall.get("n_episodes")
    return None, None, None


def write_summary(rows: list, out_root: Path):
    if not rows:
        return ""
    headers = list(rows[0].keys())
    csv_path = out_root / "libero10_summary.csv"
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
    (out_root / "libero10_summary.md").write_text(md_text)
    return md_text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_episodes", type=int, default=1, help="Episodes per task (10 tasks * n_episodes)")
    parser.add_argument("--out_root", default="/mnt/workspace/pi05_repro/outputs/stage1_libero10")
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
            print(f"\n================ Running {exp['id']} (libero_10) ================", flush=True)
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
                "--env.task=libero_10",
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
            # 每完成一组即刻落盘，防止中途中断丢进度
            write_summary(rows, out_root)

    md_text = write_summary(rows, out_root)
    if md_text:
        print("\n================ LIBERO_10 SUMMARY TABLE ================\n")
        print(md_text)
        print(f"\nSaved to: {out_root / 'libero10_summary.csv'}")
    else:
        print("No completed experiments to summarize.")


if __name__ == "__main__":
    main()
