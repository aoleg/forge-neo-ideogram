# Ideogram 4 support for Forge Neo
# What the loader hook checks and converts in the selected files before Forge builds the components.
#
# The DiT runs in ComfyUI's key layout, the one the Comfy-Org files and their LoRAs use: one qkv projection per block
# (rows q, k, v) and "o" after the attention. A file in the diffusers layout (to_q, to_k, to_v, to_out.0) is brought to
# it here, in memory, when its weights can be stacked: plain floating-point weights, or INT8 weights with one scale per
# row, whose rows stack without requantizing. Other formats (GGUF, a single scale per layer) keep the three
# projections, which the DiT also runs.
#
# INT8 ConvRot files also get the two input projections of the SwiGLU MLP stacked into one, w13 (rows w1, w3): one
# GEMM instead of two, and what lets the fused path fold SwiGLU into the next GEMM's quantizer (kernels.py). Other
# weights keep w1 and w3: stacking them would copy a third of the model for nothing.

import json
import re

import torch

from .detect import shape_of

ATTENTION = re.compile(r"^(?P<base>(?:.*\.)?layers\.\d+\.attention)\.(?P<part>to_q|to_k|to_v)\.(?P<suffix>.+)$")
ATTENTION_OUT = re.compile(r"^(?P<base>(?:.*\.)?layers\.\d+\.attention)\.to_out\.0\.(?P<suffix>.+)$")
FFN = re.compile(r"^(?P<base>(?:.*\.)?layers\.\d+\.feed_forward)\.(?P<part>w1|w3)\.(?P<suffix>.+)$")
QKV_PARTS = ("to_q", "to_k", "to_v")
FFN_PARTS = ("w1", "w3")
FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
INT8_FORMAT = "int8_tensorwise"

# a Qwen3-VL 8B: 36 language layers of 4096. Forge renames the keys inside its own branch, so the hook sees them as
# the file stores them: model.language_model.* or model.* (Comfy-Org's qwen3vl_8b_*)
TE_PREFIXES = ("model.language_model.", "model.")
TE_KEY = "layers.35.self_attn.q_proj.weight"
TE_NORM = "layers.0.input_layernorm.weight"
TE_HIDDEN = 4096
MISSING_TE = ("Ideogram 4 needs its Qwen3-VL 8B text encoder: select qwen3vl_8b_fp8_scaled.safetensors from "
              "Comfy-Org/Ideogram-4 (or another Qwen3-VL 8B build) under VAE / Text Encoder")
WRONG_TE = ("Ideogram 4 needs the Qwen3-VL 8B text encoder, and the one selected under VAE / Text Encoder is another "
            "size: select qwen3vl_8b_fp8_scaled.safetensors from Comfy-Org/Ideogram-4 (or another Qwen3-VL 8B build)")
MISSING_VAE = "Ideogram 4 needs the FLUX.2 autoencoder: select flux2-vae.safetensors under VAE / Text Encoder"

# per-block attention settings ComfyUI may store next to the INT8 weights: a ComfyUI kernel choice, not a weight
DROPPED_SUFFIXES = (".comfy_attention.config",)


def check_text_encoder(state_dict) -> None:
    """Raise the user-facing message when the selected text encoder cannot be the Qwen3-VL 8B."""
    if not isinstance(state_dict, dict) or len(state_dict) <= 16:
        raise ValueError(MISSING_TE)
    prefix = next((p for p in TE_PREFIXES if f"{p}{TE_KEY}" in state_dict), None)
    if prefix is None:
        raise ValueError(MISSING_TE)
    if shape_of(state_dict[f"{prefix}{TE_NORM}"])[0] != TE_HIDDEN:
        raise ValueError(WRONG_TE)


def check_vae(state_dict) -> None:
    if not isinstance(state_dict, dict) or len(state_dict) <= 16:
        raise ValueError(MISSING_VAE)


def _quant_format(tensor) -> dict | None:
    try:
        return json.loads(bytes(tensor.flatten().tolist()))
    except (ValueError, TypeError, RuntimeError):
        return None


def _stackable(parts, int8_only) -> bool:
    """Whether the layers in parts (each {suffix: tensor}) can become one layer with their rows stacked."""
    suffixes = set(parts[0])
    if "weight" not in suffixes or any(set(p) != suffixes for p in parts):
        return False
    # a GGUF parameter or another wrapped weight is not a plain tensor, and has no rows to stack
    if any(type(t) is not torch.Tensor for p in parts for t in p.values()):
        return False
    weights = [p["weight"] for p in parts]
    first = weights[0]
    if any(w.ndim != 2 or w.dtype != first.dtype or w.shape[1] != first.shape[1] for w in weights):
        return False
    quantized = "comfy_quant" in suffixes
    if quantized:
        conf = _quant_format(parts[0]["comfy_quant"])
        if conf is None or conf.get("format") != INT8_FORMAT or first.dtype != torch.int8:
            return False
        if "weight_scale" not in suffixes or any(not torch.equal(p["comfy_quant"], parts[0]["comfy_quant"])
                                                 for p in parts):
            return False
        # one scale per row; a single scale for the whole layer would need the rows requantized
        if any(p["weight_scale"].numel() != p["weight"].shape[0] or p["weight"].shape[0] == 1 for p in parts):
            return False
        if int8_only and not conf.get("convrot", (conf.get("params") or {}).get("convrot", False)):
            return False
    elif int8_only or first.dtype not in FLOAT_DTYPES:
        return False
    allowed = {"weight", "bias"} | ({"comfy_quant", "weight_scale"} if quantized else set())
    return suffixes <= allowed and all(p["bias"].ndim == 1 for p in parts if "bias" in p)


def _stack(parts) -> dict:
    out = {}
    for suffix in parts[0]:
        if suffix == "comfy_quant":
            out[suffix] = parts[0][suffix]
        elif suffix == "weight_scale":
            out[suffix] = torch.cat([p[suffix].reshape(-1, 1) for p in parts], dim=0)
        else:
            out[suffix] = torch.cat([p[suffix] for p in parts], dim=0)
    return out


def _fuse(state_dict, pattern, names, target, int8_only=False) -> bool:
    """Stack the layers `names` of every block into one layer `target`, when every block allows it."""
    groups = {}
    for key in state_dict:
        if (m := pattern.match(key)):
            groups.setdefault(m["base"], {}).setdefault(m["part"], {})[m["suffix"]] = key
    if not groups:
        return False
    for group in groups.values():
        if set(group) != set(names):
            return False
        if not _stackable([{s: state_dict[k] for s, k in group[n].items()} for n in names], int8_only):
            return False
    for base, group in groups.items():
        stacked = _stack([{s: state_dict.pop(k) for s, k in group[n].items()} for n in names])
        for suffix, tensor in stacked.items():
            state_dict[f"{base}.{target}.{suffix}"] = tensor
    return True


def to_native_layout(state_dict) -> dict:
    """Bring a transformer state dict to the layout the DiT runs, in place. Returns the layout it ended up in:
    {"fused_qkv": bool, "fused_ffn": bool}, the two flags of the DiT's configuration."""
    for key in [k for k in state_dict if k.endswith(DROPPED_SUFFIXES)]:
        del state_dict[key]
    for key in [k for k in state_dict if ATTENTION_OUT.match(k)]:
        m = ATTENTION_OUT.match(key)
        state_dict[f"{m['base']}.o.{m['suffix']}"] = state_dict.pop(key)

    fused_qkv = any(k.endswith(".attention.qkv.weight") for k in state_dict)
    if not fused_qkv:
        fused_qkv = _fuse(state_dict, ATTENTION, QKV_PARTS, "qkv")
    fused_ffn = any(k.endswith(".feed_forward.w13.weight") for k in state_dict)
    if not fused_ffn:
        fused_ffn = _fuse(state_dict, FFN, FFN_PARTS, "w13", int8_only=True)
    return {"fused_qkv": fused_qkv, "fused_ffn": fused_ffn}
