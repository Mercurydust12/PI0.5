import argparse
import csv
import dataclasses
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from lerobot.configs.default import TrackioConfig

BASE_MODEL = "/mnt/workspace/pi05_repro/models/pi05_base"
TOKENIZER_PATH = "/mnt/workspace/pi05_repro/models/paligemma_tokenizer"
DATASET_ROOT_DEFAULT = "/mnt/workspace/pi05_repro/datasets/libero"
PROBE_SCRIPT = "/mnt/workspace/pi05_repro/scripts/train_with_vram_probe.py"

# Full-model LoRA regex: SigLIP + PaliGemma + Gemma Expert self-attn (q/k/v/o/out) + action/time heads
FULL_LORA_REGEX = r"(.*\.self_attn\.(q|k|v|o|out)_proj|model\.(action_in_proj|action_out_proj|time_mlp_in|time_mlp_out))"

PROBES = [
    {"id": "P1_freeze_vlm_bs1", "paradigm": "Freeze VLM (Expert Only)",   "mode": "freeze_vlm", "bs": 1},
    {"id": "P2_freeze_vlm_bs4", "paradigm": "Freeze VLM (Expert Only)",   "mode": "freeze_vlm", "bs": 4},
    {"id": "P8_freeze_vlm_bs8", "paradigm": "Freeze VLM (Expert Only)",   "mode": "freeze_vlm", "bs": 8},
    {"id": "P3_lora_r16_bs1",   "paradigm": "Expert-LoRA Default (r=16)", "mode": "lora_def",   "bs": 1},
    {"id": "P4_lora_r16_bs4",   "paradigm": "Expert-LoRA Default (r=16)", "mode": "lora_def",   "bs": 4},
    {"id": "P6_lora_all_bs1",   "paradigm": "VLM+Expert LoRA (r=16)",     "mode": "lora_all",   "bs": 1},
    {"id": "P7_lora_all_bs4",   "paradigm": "VLM+Expert LoRA (r=16)",     "mode": "lora_all",   "bs": 4},
    {"id": "P9_lora_all_bs8",   "paradigm": "VLM+Expert LoRA (r=16)",     "mode": "lora_all",   "bs": 8},
    {"id": "P5_full_ft_bs1",    "paradigm": "Full Fine-Tuning (4.14B)",   "mode": "full_ft",    "bs": 1},
]


def has_quantile_stats(ds_root: str) -> bool:
    p = Path(ds_root) / "meta" / "stats.json"
    if not p.exists():
        return False
    st = json.loads(p.read_text())
    return "q01" in st.get("action", {}) and "q99" in st.get("action", {})


def rebuild_summary(out_root: Path):
    rows = []
    for p in PROBES:
        f = out_root / p["id"] / "vram_probe.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        rows.append({
            "exp_id": p["id"],
            "paradigm": p["paradigm"],
            "bs": p["bs"],
            "status": d.get("status"),
            "trainable_M": d.get("trainable_params_m"),
            "trainable_pct": f"{d.get('trainable_pct')}%" if d.get("trainable_pct") is not None else "N/A",
            "loaded_gb": d.get("loaded_vram_gb"),
            "peak_vram_gb": d.get("peak_vram_gb"),
            "avg_step_s": d.get("avg_step_s"),
            "samples_per_s": d.get("samples_per_s"),
            "loss_start": d.get("loss_first"),
            "loss_end": d.get("loss_last"),
        })
    if not rows:
        return ""
    headers = list(rows[0].keys())
    with open(out_root / "stage3_vram_summary.csv", "w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=headers)
        w.writeheader()
        w.writerows(rows)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join(str(r[h]) for h in headers) + " |")
    md = "\n".join(lines)
    (out_root / "stage3_vram_summary.md").write_text(md)
    return md


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_repo_id", default="lerobot/libero")
    parser.add_argument("--dataset_root", default=DATASET_ROOT_DEFAULT)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--out_root", default="/mnt/workspace/pi05_repro/outputs/stage3_vram_probe")
    parser.add_argument("--only", default="")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    only_set = {x.strip() for x in args.only.split(",") if x.strip()}

    trackio_fields = {f.name for f in dataclasses.fields(TrackioConfig)}
    use_quantiles = has_quantile_stats(args.dataset_root)

    for p in PROBES:
        if only_set and p["id"] not in only_set:
            continue

        exp_dir = out_root / p["id"]
        probe_json = exp_dir / "vram_probe.json"
        if probe_json.exists() and not args.force:
            print(f"[SKIP] {p['id']} already finished.", flush=True)
            continue
        if exp_dir.exists():
            shutil.rmtree(exp_dir)

        cmd = [
            sys.executable, PROBE_SCRIPT,
            f"--dataset.repo_id={args.dataset_repo_id}",
            f"--dataset.root={args.dataset_root}",
            "--policy.type=pi05",
            f"--policy.pretrained_path={BASE_MODEL}",
            f"--policy.text_tokenizer_name={TOKENIZER_PATH}",
            "--policy.empty_cameras=1",
            "--policy.device=cuda",
            "--policy.dtype=bfloat16",
            "--policy.gradient_checkpointing=true",
            "--policy.compile_model=false",
            "--policy.push_to_hub=false",
            f"--batch_size={p['bs']}",
            f"--steps={args.steps}",
            "--log_freq=5",
            "--env_eval_freq=0",
            "--save_checkpoint=false",
            "--num_workers=2",
            f"--output_dir={exp_dir}",
        ]
        if not use_quantiles:
            cmd.append('--policy.normalization_mapping={"ACTION":"MEAN_STD","STATE":"MEAN_STD","VISUAL":"IDENTITY"}')
        if "enable" in trackio_fields:
            cmd.append("--trackio.enable=false")

        if p["mode"] == "freeze_vlm":
            cmd.append("--policy.train_expert_only=true")
        elif p["mode"] == "lora_def":
            cmd.extend([
                "--policy.train_expert_only=false",
                "--peft.method_type=LORA",
                f"--peft.r={args.lora_r}",
                f"--peft.lora_alpha={args.lora_alpha}",
            ])
        elif p["mode"] == "lora_all":
            cmd.extend([
                "--policy.train_expert_only=false",
                "--peft.method_type=LORA",
                f"--peft.r={args.lora_r}",
                f"--peft.lora_alpha={args.lora_alpha}",
                f"--peft.target_modules={FULL_LORA_REGEX}",
            ])
        elif p["mode"] == "full_ft":
            cmd.append("--policy.train_expert_only=false")

        print(f"\n================ Running {p['id']} ({p['paradigm']}, bs={p['bs']}, steps={args.steps}) ================", flush=True)
        env = os.environ.copy()
        env["STAGE3_PROBE_JSON"] = str(probe_json)
        env["STAGE3_EXP_NAME"] = p["id"]
        env["STAGE3_BATCH_SIZE"] = str(p["bs"])
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

        subprocess.run(cmd, env=env)
        rebuild_summary(out_root)

    md = rebuild_summary(out_root)
    if md:
        print("\n================ COMPLETE STAGE 3 (24G A10) 9-RUN VRAM & SPEED MATRIX ================\n")
        print(md)
        print(f"\nSaved to: {out_root / 'stage3_vram_summary.csv'}")


if __name__ == "__main__":
    main()
