import json
import os
import shutil
import sys
import time
from pathlib import Path

import torch
import lerobot.scripts.lerobot_train as lerobot_train_mod

LOG_PATH = Path(os.environ["STAGE3_METRICS_JSONL"])
KEEP_MILESTONES = {int(x) for x in os.environ.get("STAGE3_KEEP_MILESTONES", "1500,3000").split(",") if x.strip()}
LOG_EVERY = int(os.environ.get("STAGE3_LOG_EVERY", "10"))

STATE = {"local_step": 0, "t_prev": None}

_orig_update_policy = lerobot_train_mod.update_policy
_orig_save_checkpoint = getattr(lerobot_train_mod, "save_checkpoint", None)


def _extract_scalar(obj, keys):
    for item in (obj if isinstance(obj, tuple) else (obj,)):
        if isinstance(item, dict):
            for k in keys:
                if k in item and item[k] is not None:
                    v = item[k]
                    return float(v.item() if torch.is_tensor(v) else v)
        if hasattr(item, "metrics") and isinstance(item.metrics, dict):
            for k in keys:
                if k in item.metrics and hasattr(item.metrics[k], "val"):
                    return float(item.metrics[k].val)
        for k in keys:
            if hasattr(item, k):
                m = getattr(item, k)
                if hasattr(m, "val"):
                    return float(m.val)
                if torch.is_tensor(m):
                    return float(m.item())
    return None


def _prune_checkpoints(ckpt_root: Path):
    """Keep training_state only on latest checkpoint; keep pretrained_model on latest + milestones."""
    if not ckpt_root.exists():
        return
    step_dirs = []
    for p in ckpt_root.iterdir():
        if p.is_dir() and not p.is_symlink() and p.name.isdigit():
            step_dirs.append((int(p.name), p))
    if len(step_dirs) <= 1:
        return
    step_dirs.sort(key=lambda x: x[0])
    latest_step = step_dirs[-1][0]

    for step_num, p in step_dirs[:-1]:
        if step_num in KEEP_MILESTONES:
            # Keep pretrained_model for milestone eval, drop heavy optimizer training_state
            ts_dir = p / "training_state"
            if ts_dir.exists():
                shutil.rmtree(ts_dir, ignore_errors=True)
                print(f"[Stage3-DiskGuard] Pruned training_state from milestone step {step_num}", flush=True)
        else:
            shutil.rmtree(p, ignore_errors=True)
            print(f"[Stage3-DiskGuard] Removed intermediate checkpoint step {step_num} (latest={latest_step})", flush=True)


def _patched_update_policy(*args, **kwargs):
    t0 = time.perf_counter()
    ret = _orig_update_policy(*args, **kwargs)
    dt = time.perf_counter() - t0
    STATE["local_step"] += 1

    train_metrics = kwargs.get("train_metrics", args[0] if len(args) > 0 else None)
    optimizer = kwargs.get("optimizer", args[3] if len(args) > 3 else None)

    global_step = None
    if train_metrics is not None and hasattr(train_metrics, "steps"):
        try:
            global_step = int(train_metrics.steps)
        except Exception:
            global_step = None
    step_num = global_step if global_step is not None else STATE["local_step"]

    if step_num == 1 or (step_num % LOG_EVERY == 0):
        loss_val = _extract_scalar(ret, ("loss", "train/loss"))
        grad_val = _extract_scalar(ret, ("grad_norm", "grdn", "train/grad_norm"))
        lr_val = None
        if optimizer is not None and getattr(optimizer, "param_groups", None):
            lr_val = float(optimizer.param_groups[0].get("lr", 0.0))
        peak_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 3) if torch.cuda.is_available() else 0.0

        rec = {
            "step": step_num,
            "loss": round(loss_val, 5) if loss_val is not None else None,
            "grad_norm": round(grad_val, 4) if grad_val is not None else None,
            "lr": lr_val,
            "update_s": round(dt, 3),
            "peak_vram_gb": peak_gb,
            "ts": round(time.time(), 1),
        }
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(LOG_PATH, "a") as fp:
            fp.write(json.dumps(rec) + "\n")
    return ret


lerobot_train_mod.update_policy = _patched_update_policy

if _orig_save_checkpoint is not None:
    def _patched_save_checkpoint(*args, **kwargs):
        res = _orig_save_checkpoint(*args, **kwargs)
        try:
            ckpt_dir = kwargs.get("checkpoint_dir", args[0] if len(args) > 0 else None)
            if ckpt_dir is not None:
                _prune_checkpoints(Path(ckpt_dir).parent)
        except Exception as e:
            print(f"[Stage3-DiskGuard WARN] {e}", flush=True)
        return res

    lerobot_train_mod.save_checkpoint = _patched_save_checkpoint


if __name__ == "__main__":
    lerobot_train_mod.main()
