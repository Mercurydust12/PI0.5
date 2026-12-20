import atexit
import gc
import inspect
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import lerobot.scripts.lerobot_eval as lerobot_eval_mod
from lerobot.policies.pi05.modeling_pi05 import PI05Policy


# -------------------- Deterministic Language Paraphrase Engine --------------------
# Single-pass longest-match regex prevents circular/cascading replacements.
LANG_REPLACEMENTS = {
    # Action / structural templates
    "pick up the": "grasp the",
    "and place it on the": "and set it onto the",
    "and place it in the": "and drop it into the",
    "and put it in the": "and place it inside the",
    "and put it on the": "and set it onto the",
    "put both the": "move both the",
    "put the": "place the",
    "and close it": "and shut it",
    "and close the": "and shut the",
    "open the": "pull open the",
    "turn on the": "switch on the",
    "turn off the": "switch off the",
    "push the": "slide the",
    # Spatial relations
    "from table center": "from the middle of the desk",
    "in the center of the table": "at the middle of the desk",
    "on top of the": "atop the",
    "next to the": "beside the",
    "between the": "in the middle of the",
    "in front of the": "ahead of the",
    "on the left of the": "to the left side of the",
    "on the right of the": "to the right side of the",
    "in the back of the": "at the rear of the",
    "near the": "close to the",
    # Objects & furniture
    "black bowl": "dark cereal bowl",
    "white bowl": "pale cereal bowl",
    "yellow and white mug": "yellow-and-white coffee cup",
    "white mug": "white coffee cup",
    "red mug": "red coffee cup",
    "wooden cabinet": "timber cupboard",
    "top drawer": "upper drawer",
    "middle drawer": "center drawer",
    "bottom drawer": "lowest drawer",
    "cabinet": "cupboard",
    "plate": "dinner platter",
    "ramekin": "small ceramic dish",
    "cookie box": "biscuit carton",
    "wooden rim": "wood border",
    "stove": "cooktop",
    "moka pot": "espresso maker",
    "wine bottle": "glass bottle of wine",
    "wine rack": "bottle stand",
    "basket": "woven bin",
    "alphabet soup": "soup can",
    "tomato sauce": "marinara sauce jar",
    "cream cheese": "cheese block",
    "butter": "stick of butter",
    "orange juice": "juice carton",
    "ketchup": "ketchup bottle",
    "milk": "milk carton",
    "salad dressing": "dressing bottle",
    "bbq sauce": "barbecue sauce bottle",
    "chocolate pudding": "pudding box",
    "frying pan": "skillet",
    "microwave": "microwave oven",
    "book": "hardcover book",
    "caddy": "desk organizer",
    "cream": "cream pack",
    "mug": "coffee cup",
    "bowl": "deep dish",
}

_LANG_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in sorted(LANG_REPLACEMENTS, key=len, reverse=True)) + r")\b",
    flags=re.IGNORECASE,
)


def paraphrase_instruction(text: str) -> str:
    rewritten = _LANG_PATTERN.sub(lambda m: LANG_REPLACEMENTS[m.group(0).lower()], text.strip())
    if not rewritten.lower().startswith("please "):
        rewritten = f"Please {rewritten[0].lower() + rewritten[1:]}" if len(rewritten) > 1 else f"Please {rewritten}"
    return rewritten


# -------------------- Global State --------------------
OOD_MODE = os.environ.get("PI05_OOD_MODE", "clean").strip().lower()
OOD_SEED = int(os.environ.get("PI05_OOD_SEED", "2026"))
BASE_ADAPT = os.environ.get("PI05_BASE_ADAPT", "0") == "1"

VALID_MODES = {"clean", "vis_light", "vis_noise", "vis_occlude", "lang_para", "vis_lang"}
if OOD_MODE not in VALID_MODES:
    raise ValueError(f"Unsupported PI05_OOD_MODE={OOD_MODE!r}, choose from {sorted(VALID_MODES)}")

STATE = {
    "ood_mode": OOD_MODE,
    "ood_seed": OOD_SEED,
    "output_dir": None,
    "episode_idx": 0,
    "step_idx": 0,
    "latencies_ms": [],
    "n_action_steps": None,
    "num_inference_steps": None,
    "dtype": None,
    "loaded_vram_gb": None,
    "visual_frames_perturbed": 0,
    "visual_l1_diffs": [],
    "lang_prompts_perturbed": 0,
    "lang_rewrite_samples": {},
    "saved_previews": set(),
}

for arg in sys.argv[1:]:
    if arg.startswith("--output_dir="):
        STATE["output_dir"] = arg.split("=", 1)[1]


# -------------------- Visual Perturbation Helpers --------------------
def _to_bchw_float01(t: torch.Tensor):
    orig_dtype = t.dtype
    orig_ndim = t.ndim
    was_hwc = False
    scale_255 = False

    x = t
    if x.ndim == 3:
        x = x.unsqueeze(0)
    if x.shape[1] != 3 and x.shape[-1] == 3:
        was_hwc = True
        x = x.permute(0, 3, 1, 2)

    if not x.is_floating_point() or float(x.detach().max().item()) > 1.5:
        scale_255 = True
        x = x.float() / 255.0
    else:
        x = x.float()

    meta = (orig_dtype, orig_ndim, was_hwc, scale_255)
    return x, meta


def _from_bchw_float01(x: torch.Tensor, meta):
    orig_dtype, orig_ndim, was_hwc, scale_255 = meta
    out = x.clamp(0.0, 1.0)
    if scale_255:
        out = out * 255.0
        if not orig_dtype.is_floating_point:
            out = out.round()
    out = out.to(orig_dtype)
    if was_hwc:
        out = out.permute(0, 2, 3, 1)
    if orig_ndim == 3:
        out = out.squeeze(0)
    return out


def _save_preview_pair(orig_bchw: torch.Tensor, pert_bchw: torch.Tensor, cam_key: str):
    out_dir = STATE["output_dir"]
    if not out_dir or cam_key in STATE["saved_previews"]:
        return
    STATE["saved_previews"].add(cam_key)
    short = cam_key.split(".")[-1]
    a = (orig_bchw[0].detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    b = (pert_bchw[0].detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    divider = np.full((a.shape[0], 4, 3), 255, dtype=np.uint8)
    pair = np.concatenate([a, divider, b], axis=1)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    Image.fromarray(pair).save(Path(out_dir) / f"ood_preview_{short}.png")


def perturb_visual_tensor(t: torch.Tensor, cam_key: str, mode: str) -> torch.Tensor:
    orig_bchw, meta = _to_bchw_float01(t)
    x = orig_bchw.clone()
    B, C, H, W = x.shape

    apply_light = mode in ("vis_light", "vis_lang")
    apply_noise = mode in ("vis_noise", "vis_lang")
    apply_occlude = mode in ("vis_occlude", "vis_lang")

    if apply_light:
        # Dim workshop lighting + contrast drop + warm color cast
        brightness = 0.55 if mode == "vis_light" else 0.70
        contrast = 0.70 if mode == "vis_light" else 0.80
        rgb_gain = torch.tensor(
            [1.22, 0.92, 0.74] if mode == "vis_light" else [1.14, 0.96, 0.84],
            device=x.device,
            dtype=x.dtype,
        ).view(1, 3, 1, 1)
        mean = x.mean(dim=(2, 3), keepdim=True)
        x = (x - mean) * contrast + mean * brightness
        x = x * rgb_gain

    if apply_noise:
        sigma = 0.08 if mode == "vis_noise" else 0.05
        gen = torch.Generator(device=x.device)
        gen.manual_seed(OOD_SEED + STATE["episode_idx"] * 10000 + STATE["step_idx"] * 17 + (hash(cam_key) & 0xFFFF))
        noise = torch.randn(x.shape, generator=gen, device=x.device, dtype=x.dtype) * sigma
        x = x + noise

    if apply_occlude:
        # Fixed patch per episode in operational region (realistic camera smudge/obstacle)
        is_wrist = "image2" in cam_key or "wrist" in cam_key
        frac = (0.30 if is_wrist else 0.42) if mode == "vis_occlude" else (0.24 if is_wrist else 0.34)
        bh, bw = max(8, int(H * frac)), max(8, int(W * frac))
        rng = np.random.RandomState(OOD_SEED + STATE["episode_idx"] * 997 + (hash(cam_key) & 0xFFFF))
        y_min, y_max = int(H * 0.15), max(int(H * 0.15) + 1, int(H * 0.85) - bh)
        x_min, x_max = int(W * 0.15), max(int(W * 0.15) + 1, int(W * 0.85) - bw)
        y0 = int(rng.randint(y_min, y_max + 1))
        x0 = int(rng.randint(x_min, x_max + 1))
        x[:, :, y0 : y0 + bh, x0 : x0 + bw] = 0.08

    x = x.clamp(0.0, 1.0)
    STATE["visual_frames_perturbed"] += int(B)
    if len(STATE["visual_l1_diffs"]) < 200:
        STATE["visual_l1_diffs"].append(float((x - orig_bchw).abs().mean().item()))
    _save_preview_pair(orig_bchw, x, cam_key)
    return _from_bchw_float01(x, meta)


def _find_dict_key(d: dict, target: str):
    for k in d.keys():
        if k == target or getattr(k, "value", None) == target:
            return k
    return None


def _rewrite_task_value(val):
    if isinstance(val, str):
        new_val = paraphrase_instruction(val)
        STATE["lang_prompts_perturbed"] += 1
        STATE["lang_rewrite_samples"][val] = new_val
        return new_val
    if isinstance(val, list) and val and all(isinstance(v, str) for v in val):
        out = []
        for s in val:
            ns = paraphrase_instruction(s)
            STATE["lang_prompts_perturbed"] += 1
            STATE["lang_rewrite_samples"][s] = ns
            out.append(ns)
        return out
    return val


class OODPreprocessorWrapper:
    """Transparent wrapper around PolicyProcessorPipeline injecting visual/language OOD."""

    def __init__(self, orig_proc):
        self._orig = orig_proc

    def __getattr__(self, name):
        return getattr(self._orig, name)

    def __call__(self, transition):
        if (OOD_MODE == "clean" and not BASE_ADAPT) or not isinstance(transition, dict):
            return self._orig(transition)

        STATE["step_idx"] += 1
        tr = dict(transition)

        # Adapt LIBERO camera keys to pi05_base expected keys (base_0_rgb, left_wrist_0_rgb, right_wrist_0_rgb)
        if BASE_ADAPT:
            obs_k0 = _find_dict_key(tr, "observation")
            oc0 = dict(tr[obs_k0]) if (obs_k0 is not None and isinstance(tr[obs_k0], dict)) else tr
            if "observation.images.image" in oc0 and "observation.images.base_0_rgb" not in oc0:
                oc0["observation.images.base_0_rgb"] = oc0.pop("observation.images.image")
            if "observation.images.image2" in oc0 and "observation.images.left_wrist_0_rgb" not in oc0:
                oc0["observation.images.left_wrist_0_rgb"] = oc0.pop("observation.images.image2")
            if "observation.images.right_wrist_0_rgb" not in oc0:
                ref_img = oc0.get("observation.images.left_wrist_0_rgb")
                if ref_img is None:
                    ref_img = oc0.get("observation.images.base_0_rgb")
                if torch.is_tensor(ref_img):
                    oc0["observation.images.right_wrist_0_rgb"] = torch.zeros_like(ref_img)
            if obs_k0 is not None:
                tr[obs_k0] = oc0
            else:
                tr = oc0
            if OOD_MODE == "clean":
                return self._orig(tr)

        need_vis = OOD_MODE in ("vis_light", "vis_noise", "vis_occlude", "vis_lang")
        need_lang = OOD_MODE in ("lang_para", "vis_lang")

        # 1) Visual OOD on observation images (skip empty_camera)
        obs_k = _find_dict_key(tr, "observation")
        obs_container = dict(tr[obs_k]) if (obs_k is not None and isinstance(tr[obs_k], dict)) else tr
        if need_vis:
            for k, v in list(obs_container.items()):
                ks = str(k)
                if "images" in ks and "empty_camera" not in ks and torch.is_tensor(v) and v.ndim in (3, 4):
                    obs_container[k] = perturb_visual_tensor(v, ks, OOD_MODE)

        # 2) Language OOD on task strings before tokenization
        if need_lang:
            rewrote = False
            comp_k = _find_dict_key(tr, "complementary_data")
            if comp_k is not None and isinstance(tr[comp_k], dict):
                comp = dict(tr[comp_k])
                tk = _find_dict_key(comp, "task")
                if tk is not None:
                    comp[tk] = _rewrite_task_value(comp[tk])
                    tr[comp_k] = comp
                    rewrote = True
            if not rewrote:
                tk = _find_dict_key(obs_container, "task")
                if tk is not None:
                    obs_container[tk] = _rewrite_task_value(obs_container[tk])
                    rewrote = True
            if not rewrote:
                tk = _find_dict_key(tr, "task")
                if tk is not None:
                    tr[tk] = _rewrite_task_value(tr[tk])

        if obs_k is not None:
            tr[obs_k] = obs_container
        else:
            tr = obs_container

        return self._orig(tr)


# -------------------- Monkey Patches --------------------
_orig_from_pretrained = PI05Policy.from_pretrained.__func__
_orig_predict_chunk = PI05Policy.predict_action_chunk
_orig_reset = PI05Policy.reset
_orig_rollout = lerobot_eval_mod.rollout
_rollout_sig = inspect.signature(_orig_rollout)


@classmethod
def _patched_from_pretrained(cls, *args, **kwargs):
    policy = _orig_from_pretrained(cls, *args, **kwargs)
    cfg = policy.config
    STATE["n_action_steps"] = int(cfg.n_action_steps)
    STATE["num_inference_steps"] = int(cfg.num_inference_steps)
    STATE["dtype"] = str(cfg.dtype)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        STATE["loaded_vram_gb"] = round(torch.cuda.memory_allocated() / (1024**3), 3)
    print(
        f"[Stage2-OOD] Ready | mode={OOD_MODE} | dtype={cfg.dtype} | chunk={cfg.n_action_steps} "
        f"| denoise={cfg.num_inference_steps} | loaded_vram={STATE['loaded_vram_gb']} GB",
        flush=True,
    )
    return policy


def _patched_reset(self, *args, **kwargs):
    STATE["episode_idx"] += 1
    STATE["step_idx"] = 0
    return _orig_reset(self, *args, **kwargs)


def _patched_predict_chunk(self, *args, **kwargs):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = _orig_predict_chunk(self, *args, **kwargs)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    STATE["latencies_ms"].append((time.perf_counter() - t0) * 1000.0)
    return out


class BaseActionSlicePostprocessor:
    """Slice 32-dim padded pi05_base action down to LIBERO 7-DoF action."""
    def __init__(self, orig_post):
        self._orig = orig_post
    def __getattr__(self, name):
        return getattr(self._orig, name)
    def __call__(self, transition):
        out = self._orig(transition)
        if isinstance(out, dict):
            ak = _find_dict_key(out, "action")
            if ak is not None and torch.is_tensor(out[ak]) and out[ak].shape[-1] > 7:
                out = dict(out)
                out[ak] = out[ak][..., :7]
        elif torch.is_tensor(out) and out.shape[-1] > 7:
            out = out[..., :7]
        return out


def _patched_rollout(*args, **kwargs):
    bound = _rollout_sig.bind(*args, **kwargs)
    if "preprocessor" in bound.arguments and bound.arguments["preprocessor"] is not None:
        proc = bound.arguments["preprocessor"]
        if not isinstance(proc, OODPreprocessorWrapper):
            bound.arguments["preprocessor"] = OODPreprocessorWrapper(proc)
    if BASE_ADAPT and "postprocessor" in bound.arguments and bound.arguments["postprocessor"] is not None:
        post = bound.arguments["postprocessor"]
        if not isinstance(post, BaseActionSlicePostprocessor):
            bound.arguments["postprocessor"] = BaseActionSlicePostprocessor(post)
    return _orig_rollout(*bound.args, **bound.kwargs)


PI05Policy.from_pretrained = _patched_from_pretrained
PI05Policy.reset = _patched_reset
PI05Policy.predict_action_chunk = _patched_predict_chunk
lerobot_eval_mod.rollout = _patched_rollout


def _save_ood_stats():
    out_dir = STATE["output_dir"]
    lats = STATE["latencies_ms"]
    if not out_dir or not lats:
        return

    # Fail-fast verification against silent hook misses
    need_vis = OOD_MODE in ("vis_light", "vis_noise", "vis_occlude", "vis_lang")
    need_lang = OOD_MODE in ("lang_para", "vis_lang")
    hook_ok = True
    if need_vis and STATE["visual_frames_perturbed"] == 0:
        hook_ok = False
        print("[Stage2-OOD ERROR] Visual OOD requested but 0 image frames were perturbed!", file=sys.stderr, flush=True)
    if need_lang and STATE["lang_prompts_perturbed"] == 0:
        hook_ok = False
        print("[Stage2-OOD ERROR] Language OOD requested but 0 task prompts were rewritten!", file=sys.stderr, flush=True)

    warmup = 2 if len(lats) > 4 else (1 if len(lats) > 1 else 0)
    valid = np.array(lats[warmup:], dtype=np.float64)
    avg_chunk_ms = float(valid.mean())
    n_steps = STATE["n_action_steps"] or 10
    eff_hz = 1000.0 / (avg_chunk_ms / n_steps)
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024**3), 3) if torch.cuda.is_available() else 0.0

    stats = {
        "ood_mode": OOD_MODE,
        "ood_seed": OOD_SEED,
        "hook_verified": hook_ok,
        "n_action_steps": n_steps,
        "num_inference_steps": STATE["num_inference_steps"],
        "dtype": STATE["dtype"],
        "avg_chunk_ms": round(avg_chunk_ms, 2),
        "effective_ctrl_hz": round(eff_hz, 2),
        "peak_vram_gb": peak_vram,
        "visual_frames_perturbed": STATE["visual_frames_perturbed"],
        "visual_l1_diff_mean": round(float(np.mean(STATE["visual_l1_diffs"])), 4) if STATE["visual_l1_diffs"] else 0.0,
        "lang_prompts_perturbed": STATE["lang_prompts_perturbed"],
        "lang_rewrite_samples": STATE["lang_rewrite_samples"],
    }
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    save_path = Path(out_dir) / "ood_stats.json"
    save_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    print(f"\n[Stage2-OOD] Saved audit & stats to {save_path}:", flush=True)
    print(json.dumps({k: v for k, v in stats.items() if k != "lang_rewrite_samples"}, indent=2, ensure_ascii=False), flush=True)
    if stats["lang_rewrite_samples"]:
        print("[Stage2-OOD] Language paraphrase examples:", flush=True)
        for src, dst in list(stats["lang_rewrite_samples"].items())[:3]:
            print(f"  - ORIG: {src}\n    PARA: {dst}", flush=True)


atexit.register(_save_ood_stats)


if os.environ.get("PI05_BASE_ADAPT", "0") == "1":
    import lerobot.policies.factory as _policy_factory_mod
    import lerobot.policies.utils as _policy_utils_mod

    def _patched_validate_vis(cfg, features):
        print("[PI05_BASE_ADAPT] Skipping validate_visual_features_consistency for pi05_base", flush=True)
        return

    _policy_factory_mod.validate_visual_features_consistency = _patched_validate_vis
    _policy_utils_mod.validate_visual_features_consistency = _patched_validate_vis

if __name__ == "__main__":
    if BASE_ADAPT:
        import lerobot.envs.utils as _env_utils
        def _noop_validate_checkpoint(*args, **kwargs):
            print('[PI05_BASE_ADAPT] Skipping validate_checkpoint for pi05_base')
        lerobot_eval_mod.validate_checkpoint = _noop_validate_checkpoint
        _env_utils.validate_checkpoint = _noop_validate_checkpoint
    sys.exit(lerobot_eval_mod.main())
