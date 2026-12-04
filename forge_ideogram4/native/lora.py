# Ideogram 4 support for Forge Neo
# Ideogram 4 LoRAs on Forge's own LoRA path. The DiT keeps ComfyUI's module names, so Forge's generic key map already
# matches "diffusion_model.<layer>" and "lora_unet_<layer>"; this adds the "transformer." prefix and bare layer names
# other trainers write, and the names of the layers this extension stacks: a LoRA trained on the diffusers layout
# (attention.to_q, to_k, to_v, to_out.0) goes to its third of qkv and to "o", and a LoRA of w1 or w3 to its half of a
# stacked w13.
#
# The hook wraps model_lora_keys_unet where sd_forge_lora (Forge's built-in LoRA extension) and backend.patcher.lora
# hold it, and only adds keys for an Ideogram 4 DiT; everything else gets Forge's map untouched.

import sys

# stacked layer -> the layers whose rows it holds, in order
STACKS = {
    "attention.qkv": ("attention.to_q", "attention.to_k", "attention.to_v"),
    "feed_forward.w13": ("feed_forward.w1", "feed_forward.w3"),
}
# layer -> the name it has in the diffusers layout
RENAMED = {"attention.o": "attention.to_out.0"}
_hooked = False


def ideogram4_lora_keys(state_dict) -> dict:
    """LoRA key -> model key, or (model key, (dim, offset, size)) for a part of a stacked weight."""
    key_map = {}
    for key in state_dict:
        if not key.startswith("diffusion_model."):
            continue
        layer = key[len("diffusion_model."):]
        if layer.endswith(".weight"):
            layer = layer[: -len(".weight")]
        targets = [(layer, key)]
        for suffix, other in RENAMED.items():
            if layer.endswith(f".{suffix}"):
                targets.append((f"{layer[: -len(suffix)]}{other}", key))
        for suffix, parts in STACKS.items():
            if layer.endswith(f".{suffix}") and key.endswith(".weight"):
                size = state_dict[key].shape[0] // len(parts)
                base = layer[: -len(suffix)]
                targets += [(f"{base}{name}", (key, (0, i * size, size))) for i, name in enumerate(parts)]
        for name, to in targets:
            for alias in (f"transformer.{name}", name, f"lycoris_{name.replace('.', '_')}"):
                key_map.setdefault(alias, to)
            key_map.setdefault(f"diffusion_model.{name}", to)
            key_map.setdefault(f"lora_unet_{name.replace('.', '_')}", to)
    return key_map


def _is_ideogram4(model) -> bool:
    from .transformer import Ideogram4DiT

    return isinstance(getattr(model, "diffusion_model", None), Ideogram4DiT)


def _wrap(original):
    if getattr(original, "_ideogram4", False):
        return original

    def model_lora_keys_unet(model, key_map=None):
        key_map = original(model, {} if key_map is None else key_map)
        if _is_ideogram4(model):
            for alias, to in ideogram4_lora_keys(model.state_dict()).items():
                key_map.setdefault(alias, to)
        return key_map

    model_lora_keys_unet._ideogram4 = True
    return model_lora_keys_unet


def install() -> bool:
    """Wrap the key map in backend.patcher.lora and, once it is imported, in sd_forge_lora's networks."""
    global _hooked
    from backend.patcher import lora as forge_lora

    forge_lora.model_lora_keys_unet = _wrap(forge_lora.model_lora_keys_unet)
    networks = sys.modules.get("networks")
    if networks is None or not hasattr(networks, "model_lora_keys_unet"):
        return False
    networks.model_lora_keys_unet = _wrap(networks.model_lora_keys_unet)
    _hooked = True
    return True


def ensure_installed() -> None:
    if not _hooked:
        install()
