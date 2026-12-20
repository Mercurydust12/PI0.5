import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

import lerobot.scripts.lerobot_train as lerobot_train_mod

PROBE_OUT = os.environ.get("STAGE3_PROBE_JSON", "").strip()
EXP_NAME = os.environ.get("STAGE3_EXP_NAME", "unknown").strip()
BATCH_SIZE = int(os.environ.get("STAGE3_BATCH_SIZE", "1"))

STATE = {
    "exp_name": EXP_NAME,
    "status": "INIT",
    "error": "",
    "batch_size": BATCH_SIZE,
    "total_params_m": None,
    "trainable_params_m": None,
    "trainable_pct": None,
    "loaded_vram_gb": None,
    "peak_vram_gb": 0.0,
    "peak_reserved_gb": 0.0,
    "step_times_s": [],
    "losses": [],
}

_orig_make_policy = lerobot_train_mod.make_policy
_orig_update_policy = lerobot_train_mod.update_policy


def _extract_loss(ret):
    """Defensively extract scalar loss from update_policy return tuple."""
    candidates = ret if isinstance(ret, tuple) else (ret,)
    for item in candidates:
        if isinstance(item, dict):
            for k in ("loss", "train/loss"):
                if k in item and item[k] is not None:
                    v = item[k]
                    return float(v.item() if torch.is_tensor(v) else v)
        if hasattr(item, "metrics") and isinstance(item.metrics, dict) and "loss" in item.metrics:
            m = item.metrics["loss"]
            if hasattr(m, "val"):
                return float(m.val)
        if hasattr(item, "loss"):
            m = item.loss
            if hasattr(m, "val"):
                return float(m.val)
            if torch.is_tensor(m):
                return float(m.item())
    return None


def _patched_make_policy(*args, **kwargs):
    policy = _orig_make_policy(*args, **kwargs)
    total_p = sum(p.numel() for p in policy.parameters())
    train_p = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    STATE["total_params_m"] = round(total_p / 1e6, 2)
    STATE["trainable_params_m"] = round(train_p / 1e6, 2)
    STATE["trainable_pct"] = round((train_p / max(total_p, 1)) * 100.0, 2)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        STATE["loaded_vram_gb"] = round(torch.cuda.memory_allocated() / (1024**3), 3)
        torch.cuda.reset_peak_memory_stats()
    print(
        f"[Stage3-Probe] Policy ready | total={STATE['total_params_m']}M | "
        f"trainable={STATE['trainable_params_m']}M ({STATE['trainable_pct']}%) | "
        f"loaded_vram={STATE['loaded_vram_gb']} GB",
        flush=True,
    )
    return policy


def _patched_update_policy(*args, **kwargs):
    # Refresh params after PEFT wrap on step 1
    if len(STATE["step_times_s"]) == 0:
        pol = kwargs.get("policy", args[1] if len(args) > 1 else None)
        if pol is not None:
            tp = sum(p.numel() for p in pol.parameters())
            trp = sum(p.numel() for p in pol.parameters() if p.requires_grad)
            STATE["total_params_m"] = round(tp / 1e6, 2)
            STATE["trainable_params_m"] = round(trp / 1e6, 2)
            STATE["trainable_pct"] = round((trp / max(tp, 1)) * 100.0, 4)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    ret = _orig_update_policy(*args, **kwargs)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        cur_peak = torch.cuda.max_memory_allocated() / (1024**3)
        cur_res = torch.cuda.max_memory_reserved() / (1024**3)
        STATE["peak_vram_gb"] = max(STATE["peak_vram_gb"], round(cur_peak, 3))
        STATE["peak_reserved_gb"] = max(STATE["peak_reserved_gb"], round(cur_res, 3))
    dt = time.perf_counter() - t0
    STATE["step_times_s"].append(dt)
    loss_val = _extract_loss(ret)
    if loss_val is not None:
        STATE["losses"].append(loss_val)
    return ret


lerobot_train_mod.make_policy = _patched_make_policy
lerobot_train_mod.update_policy = _patched_update_policy


def _write_probe_result():
    if not PROBE_OUT:
        return
    times = STATE["step_times_s"]
    warmup = 2 if len(times) > 4 else (1 if len(times) > 1 else 0)
    valid = np.array(times[warmup:], dtype=np.float64) if times else np.array([], dtype=np.float64)
    avg_step_s = round(float(valid.mean()), 3) if valid.size > 0 else None
    p95_step_s = round(float(np.percentile(valid, 95)), 3) if valid.size > 0 else None
    samples_per_s = round(BATCH_SIZE / avg_step_s, 3) if (avg_step_s and avg_step_s > 0) else None

    out = {
        "exp_name": STATE["exp_name"],
        "status": STATE["status"],
        "error": STATE["error"],
        "batch_size": BATCH_SIZE,
        "steps_completed": len(times),
        "total_params_m": STATE["total_params_m"],
        "trainable_params_m": STATE["trainable_params_m"],
        "trainable_pct": STATE["trainable_pct"],
        "loaded_vram_gb": STATE["loaded_vram_gb"],
        "peak_vram_gb": round(STATE["peak_vram_gb"], 3),
        "peak_reserved_gb": round(STATE["peak_reserved_gb"], 3),
        "avg_step_s": avg_step_s,
        "p95_step_s": p95_step_s,
        "samples_per_s": samples_per_s,
        "loss_first": round(STATE["losses"][0], 4) if STATE["losses"] else None,
        "loss_last": round(STATE["losses"][-1], 4) if STATE["losses"] else None,
    }
    p = Path(PROBE_OUT)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\n[Stage3-Probe] Saved probe summary to {p}:", flush=True)
    print(json.dumps(out, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    exit_code = 0
    try:
        lerobot_train_mod.main()
        STATE["status"] = "OK"
    except torch.cuda.OutOfMemoryError as e:
        STATE["status"] = "OOM"
        STATE["error"] = f"CUDA OOM: {str(e)[:240]}"
        if torch.cuda.is_available():
            STATE["peak_vram_gb"] = max(STATE["peak_vram_gb"], round(torch.cuda.max_memory_allocated() / (1024**3), 3))
            STATE["peak_reserved_gb"] = max(STATE["peak_reserved_gb"], round(torch.cuda.max_memory_reserved() / (1024**3), 3))
        print(f"\n[Stage3-Probe] Caught expected CUDA OOM for {EXP_NAME} (peak={STATE['peak_vram_gb']} GB)", flush=True)
        exit_code = 0
    except RuntimeError as e:
        msg = str(e)
        if "out of memory" in msg.lower():
            STATE["status"] = "OOM"
            STATE["error"] = f"Runtime OOM: {msg[:240]}"
            if torch.cuda.is_available():
                STATE["peak_vram_gb"] = max(STATE["peak_vram_gb"], round(torch.cuda.max_memory_allocated() / (1024**3), 3))
                STATE["peak_reserved_gb"] = max(STATE["peak_reserved_gb"], round(torch.cuda.max_memory_reserved() / (1024**3), 3))
            print(f"\n[Stage3-Probe] Caught Runtime OOM for {EXP_NAME} (peak={STATE['peak_vram_gb']} GB)", flush=True)
            exit_code = 0
        else:
            STATE["status"] = "ERROR"
            STATE["error"] = msg[:300]
            print(f"\n[Stage3-Probe ERROR] {msg}", file=sys.stderr, flush=True)
            exit_code = 1
    except BaseException as e:
        STATE["status"] = "ERROR"
        STATE["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        print(f"\n[Stage3-Probe ERROR] {STATE['error']}", file=sys.stderr, flush=True)
        exit_code = 1
    finally:
        _write_probe_result()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    sys.exit(exit_code)
