import argparse
import os
import subprocess
import sys
from pathlib import Path

BASE_MODEL = "/mnt/workspace/pi05_repro/models/pi05_base"
TOKENIZER_PATH = "/mnt/workspace/pi05_repro/models/paligemma_tokenizer"
DATASET_ROOT = "/mnt/workspace/pi05_repro/datasets/libero"
RUNNER_SCRIPT = "/mnt/workspace/pi05_repro/scripts/train_stage3_logged.py"
OUT_ROOT = Path("/mnt/workspace/pi05_repro/outputs/stage3_b2_train")

FULL_LORA_REGEX = r"(.*\.self_attn\.(q|k|v|o|out)_proj|model\.(action_in_proj|action_out_proj|time_mlp_in|time_mlp_out))"

RUN_CONFIGS = {
    "freeze_vlm": {
        "dir_name": "S3_freeze_vlm_full4",
        "peak_lr": 2.5e-5,
        "decay_lr": 2.5e-6,
        "extra_args": ["--policy.train_expert_only=true"],
    },
    "lora_all": {
        "dir_name": "S3_lora_all_full4",
        "peak_lr": 1.0e-4,
        "decay_lr": 1.0e-5,
        "extra_args": [
            "--policy.train_expert_only=false",
            "--peft.method_type=LORA",
            "--peft.r=16",
            "--peft.lora_alpha=32",
            f"--peft.target_modules={FULL_LORA_REGEX}",
        ],
    },
}


def find_latest_train_config(exp_dir: Path) -> Path | None:
    last_cfg = exp_dir / "checkpoints" / "last" / "pretrained_model" / "train_config.json"
    if last_cfg.exists():
        return last_cfg
    ckpt_root = exp_dir / "checkpoints"
    if not ckpt_root.exists():
        return None
    step_dirs = sorted(
        [p for p in ckpt_root.iterdir() if p.is_dir() and not p.is_symlink() and p.name.isdigit()],
        key=lambda p: int(p.name),
    )
    for p in reversed(step_dirs):
        c = p / "pretrained_model" / "train_config.json"
        if c.exists():
            return c
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--paradigm", required=True, choices=["freeze_vlm", "lora_all"])
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--bs", type=int, default=8)
    parser.add_argument("--save_freq", type=int, default=500)
    parser.add_argument("--warmup_steps", type=int, default=200)
    parser.add_argument("--lr", type=float, default=None, help="Override peak learning rate")
    parser.add_argument("--resume", action="store_true", help="Resume from latest checkpoint")
    parser.add_argument("--smoke", action="store_true", help="Quick 10-step save test in smoke dir")
    args = parser.parse_args()

    cfg = RUN_CONFIGS[args.paradigm]
    dir_name = f"smoke_{cfg['dir_name']}" if args.smoke else cfg["dir_name"]
    exp_dir = OUT_ROOT / dir_name
    steps = 10 if args.smoke else args.steps
    save_freq = 5 if args.smoke else args.save_freq
    warmup = 2 if args.smoke else args.warmup_steps
    peak_lr = args.lr if args.lr is not None else cfg["peak_lr"]
    decay_lr = peak_lr / 10.0 if args.lr is not None else cfg["decay_lr"]

    env = os.environ.copy()
    env["STAGE3_METRICS_JSONL"] = str(exp_dir / "train_metrics.jsonl")
    env["STAGE3_KEEP_MILESTONES"] = "5,10" if args.smoke else "1500,3000"
    env["STAGE3_LOG_EVERY"] = "2" if args.smoke else "10"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    if args.resume:
        train_cfg = find_latest_train_config(exp_dir)
        if train_cfg is None:
            print(f"[ERROR] No checkpoint train_config.json found under {exp_dir}/checkpoints", file=sys.stderr)
            sys.exit(1)
        cmd = [
            sys.executable, RUNNER_SCRIPT,
            f"--config_path={train_cfg}",
            "--resume=true",
        ]
        print(f"================ RESUMING {dir_name} from {train_cfg} ================", flush=True)
    else:
        if exp_dir.exists() and not args.smoke:
            print(f"[ERROR] {exp_dir} already exists! Pass --resume to continue or delete it first.", file=sys.stderr)
            sys.exit(1)
        cmd = [
            sys.executable, RUNNER_SCRIPT,
            "--dataset.repo_id=lerobot/libero",
            f"--dataset.root={DATASET_ROOT}",
            "--policy.type=pi05",
            f"--policy.pretrained_path={BASE_MODEL}",
            f"--policy.text_tokenizer_name={TOKENIZER_PATH}",
            "--policy.empty_cameras=1",
            "--policy.device=cuda",
            "--policy.dtype=bfloat16",
            "--policy.gradient_checkpointing=true",
            "--policy.compile_model=false",
            "--policy.push_to_hub=false",
            f"--policy.optimizer_lr={peak_lr}",
            f"--policy.scheduler_warmup_steps={warmup}",
            f"--policy.scheduler_decay_steps={steps}",
            f"--policy.scheduler_decay_lr={decay_lr}",
            f"--batch_size={args.bs}",
            f"--steps={steps}",
            "--log_freq=50" if not args.smoke else "--log_freq=5",
            "--env_eval_freq=0",
            "--save_checkpoint=true",
            f"--save_freq={save_freq}",
            "--trackio.enable=false",
            "--num_workers=2",
            f"--output_dir={exp_dir}",
            *cfg["extra_args"],
        ]
        print(f"================ STARTING {dir_name} (bs={args.bs}, steps={steps}, lr={peak_lr}) ================", flush=True)

    print("CMD:", " ".join(cmd), flush=True)
    ret = subprocess.run(cmd, env=env)
    sys.exit(ret.returncode)


if __name__ == "__main__":
    main()
