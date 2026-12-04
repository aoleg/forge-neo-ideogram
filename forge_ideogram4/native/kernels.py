# Ideogram 4 support for Forge Neo
# The few Forge Neo runtime pieces the DiT calls, with plain torch fallbacks outside Forge (CPU tests), and the fused
# comfy-kitchen paths of the DiT block.
#
# What the fused path fuses, and why not more:
#   - the q and k RMS norms and the rotary embedding run as one kernel pass (rms_rope_split_half), the one fusion
#     ComfyUI's own Ideogram 4 has;
#   - an RMS norm in front of an INT8 ConvRot projection (qkv, and the SwiGLU input projection w13) is folded, with
#     the block's modulation, into that GEMM's activation quantizer: the normalized tokens are never written out;
#   - SwiGLU is folded into the quantizer of the MLP's output projection the same way;
#   - every other RMS norm is one pass (rms_adaln with a zero scale) and its weight is applied by the pass that was
#     there anyway: the modulation's in-place multiply, or the gated residual's in-place addcmul.
# comfy-kitchen's rms_adaln computes rmsnorm(x) * (1 + scale), so a norm's weight would go in as scale = w - 1. That
# is fine for weights near 1 and wrong here: Ideogram 4's norm weights are small (0.02 on average in the blocks'
# first norms), and w - 1 rounded to bfloat16 keeps two digits of 1 - w, not of w. So the kernel only normalizes, and
# the weight, folded with the modulation in float32, multiplies in afterwards with its full relative precision.
#
# The fused path runs inside Forge, on CUDA, during inference, with a bfloat16 or float32 compute dtype.
# Weight formats: INT8 ConvRot safetensors get everything; bf16 safetensors get the norm, RoPE and residual passes;
# GGUF loads as before and is not tuned for.

import torch
import torch.nn.functional as F

try:
    from backend import attention as _forge_attention
    from backend.memory_management import cast_to as _forge_cast_to
except ImportError:  # outside Forge Neo: eager backend on CPU
    _forge_attention = None
    _forge_cast_to = None

try:
    # operations first: operations_mixed_precision is half of it and imports it back
    import backend.operations  # noqa: F401
    from backend.operations_mixed_precision import linear_input_act as _forge_linear_input_act
except ImportError:  # outside Forge Neo, or a Forge Neo without fused input activations
    _forge_linear_input_act = None

try:
    import comfy_kitchen as _ck
except ImportError:
    _ck = None

__all__ = ["attention", "available", "cast_to", "fused", "int8_fold", "layer_modulated", "linear_rms",
           "linear_swiglu", "norm_rope", "norm_weight", "report", "rms", "why_not"]

# the compute dtypes of the fused path
FUSED_DTYPES = (torch.bfloat16, torch.float32)
_KERNELS = ("rms_adaln", "adaln", "rms_rope_split_half")


def cast_to(weight, dtype=None, device=None):
    if _forge_cast_to is not None:
        return _forge_cast_to(weight, dtype=dtype, device=device)
    return weight.to(dtype=dtype, device=device)


def available() -> bool:
    """Inside Forge, with a comfy-kitchen that has the kernels the fused path calls."""
    return _forge_attention is not None and _ck is not None and all(hasattr(_ck, k) for k in _KERNELS)


def why_not(x, dtype) -> str | None:
    """Why a forward on x, computing in dtype, takes the eager path; None when it takes the fused one. The kernels
    have no autograd (inference only)."""
    if _forge_attention is None:
        return "outside Forge"
    if not available():
        return "comfy-kitchen with rms_adaln and rms_rope_split_half is not installed"
    if not x.is_cuda:
        return "not on CUDA"
    if torch.is_grad_enabled():
        return "gradients are enabled"
    if dtype not in FUSED_DTYPES:
        return f"{str(dtype).removeprefix('torch.')} compute keeps the eager path"
    if not _setting_on():
        return "the [Ideogram 4] Fused kernels setting is off"
    return None


def fused(x, dtype) -> bool:
    """Whether a forward on x, computing in dtype, takes the fused path (why_not)."""
    return why_not(x, dtype) is None


def _setting_on() -> bool:
    from . import settings

    return settings.fused_enabled()


def report(model, x, dtype, is_fused, previous):
    """One console line each time the DiT's path changes: fused or eager, and why, and whether the norms and SwiGLU
    fold into the INT8 GEMMs on this model's weights. Returns the state to hand back on the next forward. Quiet
    outside Forge."""
    if is_fused:
        block = model.layers[0]
        fold = bool(block.attention.fused and int8_fold(block.attention.qkv)
                    and block.feed_forward.fused and int8_fold(block.feed_forward.w2))
        state = ("on", str(dtype).removeprefix("torch."), fold)
        folded = "SwiGLU, and the blocks' first norms at batch size 1" if fold else "none (not INT8 ConvRot weights)"
        line = f"fused comfy-kitchen kernels: on ({state[1]}); folded into the INT8 ConvRot GEMMs: {folded}"
    else:
        state = ("off", why_not(x, dtype))
        line = f"fused comfy-kitchen kernels: off ({state[1]})"
    if state != previous and _forge_attention is not None:
        print(f"[Ideogram 4] {line}")
    return state


def int8_fold(linear) -> bool:
    """Whether Forge folds an input activation or norm into this linear's GEMM: an INT8 ConvRot weight under
    linear_input_act. Other weights (bf16, GGUF, a weight under an on-the-fly LoRA) run it eagerly inside the same
    call."""
    weight = getattr(linear, "weight", None)
    params = getattr(weight, "_params", None)
    return (_forge_linear_input_act is not None and params is not None
            and getattr(weight, "_layout_cls", None) == "TensorWiseINT8Layout" and getattr(params, "convrot", False)
            and getattr(params, "convrot_groupsize", 256) == 256 and not getattr(params, "transposed", False)
            and not getattr(linear, "_full_precision_mm", False) and len(getattr(linear, "weight_function", ())) == 0)


def norm_weight(norm, device, dtype=torch.float32):
    """A norm's weight with Forge's on-the-fly LoRA patches applied (the module's weight_function list), in dtype.

    Read on every forward: Forge patches LoRAs in place when asked to, its weights are inference tensors without a
    version counter, and LoRA control extensions rewrite weights mid-sampling, none of which a cache could see.
    """
    weight = cast_to(norm.weight, dtype, device)
    for patch in getattr(norm, "weight_function", ()):
        weight = patch(weight)
    return weight


_zeros = {}


def _zero(d, dtype, device):
    # rms_adaln wants a scale and a shift; one zeros vector per (D, dtype, device) serves as both
    key = (d, dtype, device)
    zeros = _zeros.get(key)
    if zeros is None:
        zeros = _zeros[key] = torch.zeros(d, dtype=dtype, device=device)
    return zeros


def rms(x, eps):
    """x * rsqrt(mean(x ** 2) + eps) over the last dim in one pass, in x's dtype: an RMS norm without its weight
    (see the module comment for where the weight goes). A new tensor, so the caller may write into it."""
    zero = _zero(x.shape[-1], x.dtype, x.device)
    return _ck.rms_adaln(x, zero, zero, eps)


def layer_modulated(x, scale, eps):
    """layernorm(x) * (1 + scale) in one pass, in x's dtype; no affine weight. scale (B, 1, D)."""
    return _ck.adaln(x, scale.to(x.dtype), _zero(x.shape[-1], x.dtype, x.device), eps)


def linear_rms(linear, x, weight, eps):
    """linear(rmsnorm(x) * weight) for one row of weights (D,): the norm, with the modulation folded into its
    weight, runs inside the INT8 ConvRot activation quantizer where the weight allows (int8_fold), and eagerly
    before the linear otherwise."""
    return _forge_linear_input_act(linear, x, "rms_norm", weight, eps)


def linear_swiglu(linear, x):
    """linear(silu(gate) * up) for x = [gate | up] (the w13 layout).

    Inside Forge the call is ComfyUI's: linear_input_act folds SwiGLU into comfy-kitchen's INT8 ConvRot activation
    quantization when the weight allows (int8_fold), and runs it eagerly before the linear otherwise. Outside Forge
    the plain chunk, silu, mul and linear.
    """
    if _forge_linear_input_act is not None:
        return _forge_linear_input_act(linear, x, "swiglu")
    gate, up = x.chunk(2, dim=-1)
    return linear(F.silu(gate) * up)


def norm_rope(q, k, q_norm, k_norm, freqs):
    """q, k (B, L, H, D) -> per-head RMSNorm, then split-half RoPE, in one pass; freqs (L, D / 2, 2, 2).

    Ideogram 4's rope pairs element i with element i + D / 2 (Qwen3-VL's rotate_half), comfy-kitchen's split-half
    kernel. The norm weights go in as they are, so their size does not matter here.
    """
    q_weight = norm_weight(q_norm, q.device, q.dtype)
    k_weight = norm_weight(k_norm, k.device, k.dtype)
    return _ck.rms_rope_split_half(q, k, freqs[None, :, None], q_weight, k_weight, q_norm.eps)


def attention(q, k, v, transformer_options=None):
    """q [B, H, Sq, D], k and v [B, H, Sk, D] -> [B, Sq, H * D], no mask.

    transformer_options reach Forge's attention wrapper, which applies attention overrides such as the Sparse
    Attention Integrated extension. The torch fallback (CPU tests) pins the MATH backend, the plain reference
    implementation.
    """
    if _forge_attention is not None:
        # looked up per call: Forge picks its attention function at import time and other extensions may wrap it
        return _forge_attention.attention_function(q, k, v, q.shape[1], skip_reshape=True,
                                                   transformer_options=transformer_options or {})
    from torch.nn.attention import SDPBackend, sdpa_kernel

    with sdpa_kernel(SDPBackend.MATH):
        out = F.scaled_dot_product_attention(q, k, v)
    return out.transpose(1, 2).reshape(q.shape[0], q.shape[2], -1)
