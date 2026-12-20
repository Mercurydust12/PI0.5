import atexit
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.scripts.lerobot_eval import main as lerobot_eval_main


class BnbInt8LinearWrapper(nn.Module):
    """Wrap bitsandbytes Linear8bitLt so bf16 activations flow cleanly without dtype errors."""

    def __init__(self, orig_linear: nn.Linear, device: torch.device):
        super().__init__()
        import bitsandbytes as bnb

        self.in_features = orig_linear.in_features
        self.out_features = orig_linear.out_features
        self.target_dtype = orig_linear.weight.dtype
        q_lin = bnb.nn.Linear8bitLt(
            orig_linear.in_features,
            orig_linear.out_features,
            bias=orig_linear.bias is not None,
            has_fp16_weights=False,
            threshold=6.0,
        )
        q_lin.weight = bnb.nn.Int8Params(
            orig_linear.weight.detach().to(dtype=torch.float16, device="cpu"),
            requires_grad=False,
            has_fp16_weights=False,
        )
        if orig_linear.bias is not None:
            q_lin.bias = nn.Parameter(
                orig_linear.bias.detach().to(dtype=torch.float16, device="cpu"),
                requires_grad=False,
            )
        self.q_linear = q_lin.to(device)

    @property
    def weight(self):
        return self.q_linear.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out_dtype = (
            torch.get_autocast_dtype("cuda")
            if torch.is_autocast_enabled("cuda")
            else self.target_dtype
        )
        out = self.q_linear(x.to(torch.float16))
        return out.to(out_dtype)


def quantize_vlm_backbone_int8(policy: nn.Module) -> int:
    """Quantize only Transformer Linear layers inside PaliGemma (3B VLM); keep Action Expert in bf16."""
    vlm = policy.model.paligemma_with_expert.paligemma
    device = next(policy.parameters()).device
    replaced = 0

    targets = []
    for name, module in vlm.named_modules():
        if isinstance(module, nn.Linear) and "layers." in name:
            targets.append((name, module))

    for name, module in targets:
        parent_name, child_name = name.rsplit(".", 1)
        parent = vlm.get_submodule(parent_name)
        setattr(parent, child_name, BnbInt8LinearWrapper(module, device))
        replaced += 1

    return replaced



def _cast_past_kv(pkv, target_dtype: torch.dtype):
    """Ensure cached VLM K/V match Action Expert dtype across transformers 4.x/5.x."""
    if pkv is None:
        return pkv
    # transformers 5.x DynamicCache (cache.layers[i].keys / .values)
    if hasattr(pkv, "layers"):
        for layer in pkv.layers:
            if getattr(layer, "keys", None) is not None and layer.keys.dtype != target_dtype:
                layer.keys = layer.keys.to(target_dtype)
            if getattr(layer, "values", None) is not None and layer.values.dtype != target_dtype:
                layer.values = layer.values.to(target_dtype)
        return pkv
    # transformers 4.x DynamicCache (key_cache / value_cache)
    if hasattr(pkv, "key_cache") and hasattr(pkv, "value_cache"):
        pkv.key_cache = [k.to(target_dtype) if k is not None else k for k in pkv.key_cache]
        pkv.value_cache = [v.to(target_dtype) if v is not None else v for v in pkv.value_cache]
        return pkv
    # Legacy list/tuple of (k, v)
    if isinstance(pkv, (list, tuple)):
        return type(pkv)(
            (k.to(target_dtype) if torch.is_tensor(k) else k,
             v.to(target_dtype) if torch.is_tensor(v) else v)
            for k, v in pkv
        )
    return pkv


def patch_int8_prefix_dtype(policy: nn.Module):
    """Align VLM prefix inputs & KV cache to Action Expert dtype when VLM is INT8-quantized."""
    pwe = policy.model.paligemma_with_expert
    target_dtype = pwe.gemma_expert.model.layers[0].self_attn.q_proj.weight.dtype
    orig_fwd = pwe.forward

    def _wrapped_fwd(*args, **kwargs):
        inputs_embeds = kwargs.get("inputs_embeds", None)
        if inputs_embeds is not None and inputs_embeds[0] is not None and inputs_embeds[1] is None:
            kwargs["inputs_embeds"] = [inputs_embeds[0].to(target_dtype), None]
            with torch.amp.autocast("cuda", dtype=target_dtype):
                out, pkv = orig_fwd(*args, **kwargs)
            pkv = _cast_past_kv(pkv, target_dtype)
            return out, pkv
        return orig_fwd(*args, **kwargs)

    pwe.forward = _wrapped_fwd

STATE = {
    "latencies_ms": [],
    "n_action_steps": None,
    "num_inference_steps": None,
    "dtype": None,
    "compile_model": None,
    "int8_vlm": os.environ.get("PI05_INT8_VLM", "0") == "1",
    "quantized_layers": 0,
    "output_dir": None,
    "model_loaded_vram_gb": None,
}

for arg in sys.argv[1:]:
    if arg.startswith("--output_dir="):
        STATE["output_dir"] = arg.split("=", 1)[1]

_orig_from_pretrained = PI05Policy.from_pretrained.__func__
_orig_predict_chunk = PI05Policy.predict_action_chunk


@classmethod
def _patched_from_pretrained(cls, *args, **kwargs):
    policy = _orig_from_pretrained(cls, *args, **kwargs)
    cfg = policy.config
    STATE["n_action_steps"] = int(cfg.n_action_steps)
    STATE["num_inference_steps"] = int(cfg.num_inference_steps)
    STATE["dtype"] = str(cfg.dtype)
    STATE["compile_model"] = bool(cfg.compile_model)

    if STATE["int8_vlm"]:
        n_rep = quantize_vlm_backbone_int8(policy)
        patch_int8_prefix_dtype(policy)
        STATE["quantized_layers"] = n_rep
        print(f"[Profiler] Quantized {n_rep} VLM Linear layers to INT8 (Action Expert stays {cfg.dtype}).", flush=True)

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        STATE["model_loaded_vram_gb"] = round(torch.cuda.memory_allocated() / (1024**3), 3)
        print(
            f"[Profiler] Model ready | dtype={cfg.dtype} | compile={cfg.compile_model} "
            f"| int8_vlm={STATE['int8_vlm']} | loaded_vram={STATE['model_loaded_vram_gb']} GB",
            flush=True,
        )
    return policy


def _patched_predict_chunk(self, *args, **kwargs):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = _orig_predict_chunk(self, *args, **kwargs)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    STATE["latencies_ms"].append(dt_ms)
    return out


PI05Policy.from_pretrained = _patched_from_pretrained
PI05Policy.predict_action_chunk = _patched_predict_chunk


def _save_bench_stats():
    out_dir = STATE["output_dir"]
    if not out_dir:
        return
    lats = STATE["latencies_ms"]
    if not lats:
        return
    # Skip warmup calls (first 2 calls if enough samples; critical for torch.compile)
    warmup = 2 if len(lats) > 4 else (1 if len(lats) > 1 else 0)
    valid = np.array(lats[warmup:], dtype=np.float64)

    avg_chunk_ms = float(valid.mean())
    p95_chunk_ms = float(np.percentile(valid, 95))
    n_steps = STATE["n_action_steps"] or 10
    amortized_step_ms = avg_chunk_ms / n_steps
    eff_ctrl_hz = 1000.0 / amortized_step_ms
    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated() / (1024**3), 3)
        if torch.cuda.is_available()
        else 0.0
    )

    stats = {
        "n_action_steps": n_steps,
        "num_inference_steps": STATE["num_inference_steps"],
        "dtype": STATE["dtype"],
        "compile_model": STATE["compile_model"],
        "int8_vlm": STATE["int8_vlm"],
        "quantized_layers": STATE["quantized_layers"],
        "num_chunk_calls_total": len(lats),
        "num_chunk_calls_measured": int(len(valid)),
        "avg_chunk_ms": round(avg_chunk_ms, 2),
        "p95_chunk_ms": round(p95_chunk_ms, 2),
        "amortized_step_ms": round(amortized_step_ms, 2),
        "effective_ctrl_hz": round(eff_ctrl_hz, 2),
        "loaded_vram_gb": STATE["model_loaded_vram_gb"],
        "peak_vram_gb": peak_vram_gb,
    }
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    save_path = Path(out_dir) / "bench_stats.json"
    save_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    print(f"\n[Profiler] Saved benchmark stats to {save_path}:\n{json.dumps(stats, indent=2)}\n", flush=True)


atexit.register(_save_bench_stats)

if __name__ == "__main__":
    sys.exit(lerobot_eval_main())
