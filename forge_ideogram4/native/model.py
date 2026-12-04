# Ideogram 4 support for Forge Neo
# huggingface_guess registration.

import os

import torch
from huggingface_guess import latent
from huggingface_guess.model_list import BASE, ModelType

from . import detect as detection

# absolute path: the loader joins it with its own huggingface folder, and os.path.join keeps an absolute second part.
# The engine clears the loader's model flags, which it sets from substrings of this path ("klein", "Wan", "Anima"...)
CONFIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "huggingface", "ideogram4")
TEXT_ENCODER = "qwen3vl_8b"


class Ideogram4(BASE):
    huggingface_repo = CONFIG_DIR

    unet_config = {"image_model": detection.IMAGE_MODEL}

    # rectified flow on a linear time grid: sigma is the model's 1 - t as it is (the DiT flips it). The shift is
    # set per sampling pass from the image size (schedule.py)
    sampling_settings = {"shift": 1.0, "multiplier": 1.0}

    # ComfyUI's
    memory_usage_factor = 11.6
    supported_inference_dtypes = [torch.bfloat16, torch.float32]

    unet_extra_config = {}
    latent_format = latent.Flux2

    vae_key_prefix = ["vae."]
    text_encoder_key_prefix = ["text_encoders."]

    unet_target = "transformer"

    def clip_target(self, state_dict={}):
        # the same Qwen3-VL 8B Forge Neo loads natively for Qwen-Image 2.1
        return {f"{TEXT_ENCODER}.transformer": "text_encoder"}

    def model_type(self, state_dict):
        return ModelType.FLOW


def detect(state_dict: dict, key_prefix: str) -> dict | None:
    return detection.detect(state_dict, key_prefix)
