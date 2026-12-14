# Ideogram 4 support for Forge Neo
# Runtime hooks into Forge Neo's loader and sampler. Every hook hands anything that is not Ideogram 4 to the original
# function untouched; Forge Neo itself stays unchanged.

import functools
import logging

import torch
from backend import loader
from backend.nn import krea
from huggingface_guess import detection, model_list

from .. import __version__
from . import model
from .checkpoints import check_text_encoder, check_vae, to_native_layout
from .engine import Ideogram4Engine
from .text_engine import TEXT_DIM
from .transformer import Ideogram4DiT

logger = logging.getLogger("forge_ideogram4")

_applied = False


def _hook_detection() -> None:
    original = detection.detect_unet_config

    def detect_unet_config(state_dict, key_prefix, *args, **kwargs):
        dit_config = model.detect(state_dict, key_prefix)
        if dit_config is not None:
            return dit_config
        return original(state_dict, key_prefix, *args, **kwargs)

    detection.detect_unet_config = detect_unet_config


def _hook_components() -> None:
    original = loader.load_huggingface_component

    # wraps leaves __wrapped__ behind, which inspect.getsource follows: the compat checks of the other extensions
    # that read Forge's loader source still reach it through this hook
    @functools.wraps(original)
    def load_huggingface_component(guess, component_name, lib_name, cls_name, repo_path, state_dict):
        if not isinstance(guess, model.Ideogram4):
            return original(guess, component_name, lib_name, cls_name, repo_path, state_dict)

        if cls_name == "Ideogram4Transformer2DModel":
            if isinstance(state_dict, dict):
                # the layout the file ends up in decides which projections the DiT is built with
                guess.unet_config.update(to_native_layout(state_dict))
            # the Krea 2 branch is Forge's generic DiT load: dtype, quantization (INT8 ConvRot, GGUF) and device
            # handling; it imports backend.nn.krea.SingleStreamDiT inside the function, so the swap routes the
            # build to us
            original_krea = krea.SingleStreamDiT
            krea.SingleStreamDiT = Ideogram4DiT
            try:
                return original(guess, component_name, lib_name, "Krea2Transformer2DModel", repo_path, state_dict)
            finally:
                krea.SingleStreamDiT = original_krea
        if cls_name == "Qwen3VLForConditionalGeneration":
            # Forge loads the 8B natively for Qwen-Image 2.1; the hook only explains a missing or wrong text encoder
            check_text_encoder(state_dict)
        if cls_name == "AutoencoderKLFlux2":
            check_vae(state_dict)

        return original(guess, component_name, lib_name, cls_name, repo_path, state_dict)

    loader.load_huggingface_component = load_huggingface_component


def _hook_cond_concat() -> None:
    # Forge batches the positive and negative prompts together by repeating the shorter text up to a common length;
    # the DiT reads every text token at its own position, so a repeated prompt is a different prompt. Conditionings
    # of different lengths run separately instead (ComfyUI does the same). Only Ideogram 4 conditionings are this
    # wide.
    from backend.sampling.condition import ConditionCrossAttn

    original = ConditionCrossAttn.can_concat

    def can_concat(self, other):
        a, b = self.cond.shape, other.cond.shape
        if a[-1] == TEXT_DIM and a != b:
            return False
        return original(self, other)

    ConditionCrossAttn.can_concat = can_concat


def _hook_references() -> None:
    # ImageStitch (Forge's multi-reference input) only runs for the models dynamic_args.can_reference names, keyed on
    # loader flags; Ideogram 4 has none
    from backend.args import dynamic_args

    original = dynamic_args.can_reference

    def can_reference(cls) -> bool:
        if original():
            return True
        from modules import shared

        return bool(getattr(shared.sd_model, "ideogram4_references", False))

    dynamic_args.can_reference = classmethod(can_reference)


def _hook_sigmas() -> None:
    # Ideogram 4's polish steps need the schedule of the pass being sampled (guidance.py)
    from modules import sd_samplers_kdiffusion

    from . import guidance

    sampler = sd_samplers_kdiffusion.KDiffusionSampler
    original = sampler.get_sigmas
    if getattr(original, "_ideogram4", False):
        return

    @functools.wraps(original)
    def get_sigmas(self, p, steps):
        sigmas = original(self, p, steps)
        if getattr(getattr(p, "sd_model", None), "is_ideogram4", False):
            guidance.record_sigmas(sigmas)
        return sigmas

    get_sigmas._ideogram4 = True
    sampler.get_sigmas = get_sigmas


def _optional(what: str, register) -> None:
    try:
        register()
    except Exception as e:
        logger.warning(f"[Ideogram 4] could not add {what}: {e}")


def apply() -> None:
    global _applied
    if _applied:
        # Reload UI runs the script again after dropping every callback, the preset's among them
        from . import presets

        _optional("the Ideogram 4 UI preset", presets.register)
        return

    _hook_detection()
    if model.Ideogram4 not in model_list.models:
        model_list.models.append(model.Ideogram4)
    if Ideogram4Engine not in loader.possible_models:
        loader.possible_models = (*loader.possible_models, Ideogram4Engine)
    _hook_components()
    _hook_cond_concat()

    from . import lora, presets, schedule, settings, unload

    # without any of these the model still works: fused kernels on, and Euler with Simple, the steps and CFG by hand
    _optional("ImageStitch's reference images", _hook_references)
    _optional("a clean unload at a checkpoint change", unload.install)
    _optional("Ideogram 4's polish steps", _hook_sigmas)
    _optional("its settings", settings.register)
    _optional("the Ideogram 4 schedule types", schedule.register)
    _optional("the Ideogram 4 UI preset", presets.register)
    # Forge's built-in LoRA extension loads before this one; when it does not, the engine retries at model load
    lora.install()

    _applied = True
    print(f"[Ideogram 4] native backend {__version__} enabled (torch {torch.__version__})")
