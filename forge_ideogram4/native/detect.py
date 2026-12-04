# Ideogram 4 support for Forge Neo
# Recognize an Ideogram 4 DiT and read its configuration from tensor shapes.
#
# Works on a loaded state dict or on a safetensors header: shapes are read through shape_of, so no tensor has to be
# materialized. Rows are read where a choice exists: a quantized build may pack a weight's columns, never its rows.
#
# Two key layouts are recognized. ComfyUI's (the Comfy-Org files) has one qkv projection per block and "o" after the
# attention; the diffusers one has to_q, to_k, to_v and to_out.0. The loader brings the second to the first where the
# weights allow it (checkpoints.py), so the configuration says which layout the file has, not which one runs.

import re

IDENTITY_KEYS = ("embed_image_indicator.weight", "llm_cond_proj.weight", "t_embedding.mlp_in.weight",
                 "layers.0.adaln_modulation.weight", "final_layer.linear.weight")
QKV_KEY = "layers.0.attention.qkv.weight"
SPLIT_QKV_KEY = "layers.0.attention.to_q.weight"
W13_KEY = "layers.0.feed_forward.w13.weight"
W1_KEY = "layers.0.feed_forward.w1.weight"
# the input projection of the reference-image tokens, in the checkpoints that take reference images
REFERENCE_KEY = "ref_latent_proj.weight"
HEAD_DIM = 256
IMAGE_MODEL = "ideogram4"


def shape_of(value):
    # a torch tensor, or a safetensors header entry {"dtype", "shape", "data_offsets"}
    if isinstance(value, dict):
        return tuple(value["shape"])
    return tuple(value.shape)


def count_blocks(keys, prefix):
    pattern = re.compile(re.escape(prefix) + r"(\d+)\.")
    found = {int(m.group(1)) for k in keys if (m := pattern.match(k))}
    return max(found) + 1 if found else 0


def is_ideogram4(state_dict, key_prefix=""):
    return (all(f"{key_prefix}{k}" in state_dict for k in IDENTITY_KEYS)
            and any(f"{key_prefix}{k}" in state_dict for k in (QKV_KEY, SPLIT_QKV_KEY))
            and any(f"{key_prefix}{k}" in state_dict for k in (W13_KEY, W1_KEY)))


def detect(state_dict, key_prefix=""):
    """The Ideogram4DiT keyword arguments for this checkpoint, or None when it is not an Ideogram 4 DiT."""
    if not is_ideogram4(state_dict, key_prefix):
        return None

    def has(key):
        return f"{key_prefix}{key}" in state_dict

    def shape(key):
        return shape_of(state_dict[f"{key_prefix}{key}"])

    dim = shape("embed_image_indicator.weight")[1]
    fused_ffn = has(W13_KEY)
    return {
        "image_model": IMAGE_MODEL,
        "in_channels": shape("final_layer.linear.weight")[0],
        "num_layers": count_blocks(list(state_dict.keys()), f"{key_prefix}layers."),
        "num_attention_heads": dim // HEAD_DIM,
        "attention_head_dim": HEAD_DIM,
        "intermediate_size": shape(W13_KEY)[0] // 2 if fused_ffn else shape(W1_KEY)[0],
        "adaln_dim": shape("adaln_proj.weight")[0],
        "llm_features_dim": shape("llm_cond_norm.weight")[0],
        # 4 x 4 latent patches of the 32-channel autoencoder: 512 values per reference token; 0 without the input
        "ref_in_channels": shape(REFERENCE_KEY)[1] if has(REFERENCE_KEY) else 0,
        "fused_qkv": has(QKV_KEY),
        "fused_ffn": fused_ffn,
    }
