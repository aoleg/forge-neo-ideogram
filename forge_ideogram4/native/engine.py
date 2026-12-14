# Ideogram 4 support for Forge Neo
# The Ideogram 4 diffusion engine: text-to-image, plain image-to-image on Forge's own path, and, for Ideogram 4.6 dev
# (the checkpoint with reference-image inputs), reference images: the img2img image and ImageStitch's, kept as
# latents the way Forge's FLUX.2 engine keeps them (backend/diffusion_engine/flux2.py) and handed to the DiT in
# dynamic_args.ref_latents.

import contextlib

import torch
from backend import memory_management
from backend.args import dynamic_args
from backend.diffusion_engine.base import ForgeDiffusionEngine, ForgeObjects
from backend.misc.image_resize import resize_reference
from backend.patcher.clip import CLIP
from backend.patcher.unet import UnetPatcher
from backend.patcher.vae import VAE

from . import latent_norm, lora, schedule, settings, sizes, unload
from .model import TEXT_ENCODER, Ideogram4
from .text_engine import Ideogram4TextEngine

# the loader's model flags, set from substrings of the checkpoint path and of the configuration folder's path; none
# of them is Ideogram 4, and "klein" would swap the Automatic schedule for FLUX.2's
LOADER_FLAGS = ("kontext", "edit", "qwen21", "klein", "wan", "pid", "anima", "krea2", "moss")

DISTILLED_HINT = ("[Ideogram 4] this checkpoint is Ideogram 4.6 dev (it has reference-image inputs), a distilled model "
                  f"made for 12 steps at CFG 1 on {schedule.EDIT_LABEL}; a job still on the preset's 20 steps at CFG 7 "
                  f"is switched to those ({settings.PAGE})")


# a reference token is 32 x 32 pixels (transformer.to_reference_tokens)
REFERENCE_MULTIPLE = 32
# the model's limit on the reference tokens of one generation, all references together (20 references of 1024x1024)
REFERENCE_TOKENS = 20480
# the largest reference the reference code takes at its own size
REFERENCE_PIXELS = 4096 * 4096


def edited_picture(x: torch.Tensor) -> torch.Tensor:
    """The img2img picture as a reference, at the size of the output. It is the picture an edit works on, and the
    model keeps what it is not asked to change only when the reference and the output are the same picture cell for
    cell: Forge's Maximum Side Length for Reference Images would hand it over smaller than the output. A side that
    is not whole reference tokens (32 pixels) is padded with its edge pixels up to the next whole token, so every
    pixel keeps its place; the reference code shrinks the picture to whole tokens instead, which it can afford
    because it generates at that size and resizes afterwards. Only a picture past the model's limit is shrunk."""
    height, width = x.shape[-2:]
    scale = (REFERENCE_PIXELS / float(width * height)) ** 0.5
    if scale < 1.0:
        size = tuple(max(REFERENCE_MULTIPLE, int(side * scale) // REFERENCE_MULTIPLE * REFERENCE_MULTIPLE)
                     for side in (height, width))
        return torch.nn.functional.interpolate(x, size=size, mode="bicubic", antialias=True).clamp(-1.0, 1.0)
    pad_h, pad_w = (-height) % REFERENCE_MULTIPLE, (-width) % REFERENCE_MULTIPLE
    if not (pad_h or pad_w):
        return x
    return torch.nn.functional.pad(x, (0, pad_w, 0, pad_h), mode="replicate")


def within_budget(references: list) -> list:
    """The leading references whose tokens fit the model's budget; says so when some do not."""
    kept, tokens = [], 0
    for latent in references:
        tokens += (latent.shape[-2] // 2) * (latent.shape[-1] // 2)
        if tokens > REFERENCE_TOKENS:
            if settings.stitch_size_enabled():
                advice = f"use smaller ImageStitch pictures, or turn off {settings.STITCH_SIZE_LABEL} ({settings.PAGE})"
            else:
                advice = "lower Maximum Side Length for Reference Images"
            print(f"[Ideogram 4] the reference images exceed the model's {REFERENCE_TOKENS} reference tokens (one token "
                  f"is 32 x 32 pixels): the first {len(kept)} of {len(references)} are used ({advice})")
            break
        kept.append(latent)
    return kept


@contextlib.contextmanager
def posterior_mean():
    """While open, Forge's VAE encodes to the mean of its posterior instead of a sample of it. Without the class it
    patches (another Forge Neo), encoding samples as before."""
    try:
        from backend.nn import vae as forge_vae
    except ImportError:
        forge_vae = None
    distribution = getattr(forge_vae, "DiagonalGaussianDistribution", None)
    if distribution is None or not hasattr(distribution, "mode"):
        yield
        return
    sample = distribution.sample
    distribution.sample = distribution.mode
    try:
        yield
    finally:
        distribution.sample = sample


class Ideogram4Engine(ForgeDiffusionEngine):
    matched_guesses = [Ideogram4]

    def __init__(self, estimated_config, huggingface_components):
        super().__init__(estimated_config, huggingface_components)

        clip = CLIP(model_dict={TEXT_ENCODER: huggingface_components["text_encoder"]},
                    tokenizer_dict={TEXT_ENCODER: huggingface_components["tokenizer"]})

        vae = VAE(model=huggingface_components["vae"], is_flux2=True)

        unet = UnetPatcher.from_model(model=huggingface_components["transformer"], diffusers_scheduler=None,
                                      k_predictor=self._get_predictor(), config=estimated_config)

        self.text_engine_ideogram4 = Ideogram4TextEngine(text_encoder=getattr(clip.cond_stage_model, TEXT_ENCODER),
                                                         tokenizer=getattr(clip.tokenizer, TEXT_ENCODER))

        self.forge_objects = ForgeObjects(unet=unet, clip=clip, vae=vae, clipvision=None)
        self.forge_objects_original = self.forge_objects.shallow_copy()
        self.forge_objects_after_applying_lora = self.forge_objects.shallow_copy()

        for flag in LOADER_FLAGS:
            if hasattr(dynamic_args, flag):
                setattr(dynamic_args, flag, False)
        self.is_ideogram4 = True
        # Forge's LoRA extension is imported by now, whatever the extensions' load order was
        lora.ensure_installed()

        # reference-image inputs: Ideogram 4.6 dev has them, Ideogram 4 does not
        self.ideogram4_references = hasattr(huggingface_components["transformer"], "ref_latent_proj")
        # for other extensions: this checkpoint is Ideogram 4.6 dev. Extra Schedulers' "Adaptive Smooth" schedule
        # reads it to pick its Ideogram 4.6 profile, and takes the size from the time shift set_size sets below
        self.is_ideogram46 = self.ideogram4_references
        if not self.ideogram4_references:
            # Ideogram 4's polish steps, step by step (guidance.py)
            from . import guidance

            modifiers = unet.model_options.setdefault("conditioning_modifiers", [])
            if guidance.conditioning_modifier not in modifiers:
                modifiers.append(guidance.conditioning_modifier)
        if self.ideogram4_references:
            print(DISTILLED_HINT)

        # held until Forge has unloaded it (unload.py); last, so that an engine that failed to build is not kept
        unload.hold(self)

    @torch.inference_mode()
    def get_learned_conditioning(self, prompt):
        memory_management.load_model_gpu(self.forge_objects.clip.patcher)

        if not getattr(prompt, "is_negative_prompt", False):
            # the references of this generation, as Forge's FLUX.2 engine hands them to its DiT: the img2img image
            # first, then ImageStitch's. Kept whatever "[Ideogram 4] Enable Reference" says: the DiT reads the
            # setting itself, so switching it needs no new conditioning
            references = []
            if self.ideogram4_references:
                references = [*self.ref_latents]
                if self.ini_latent is not None:
                    references.insert(0, self.ini_latent)
            self.ini_latent = None
            dynamic_args.ref_latents = within_budget(references)

        return self.text_engine_ideogram4(prompt)

    @torch.inference_mode()
    def encode_first_stage(self, x: torch.Tensor):
        if not self.ideogram4_references:
            return super().encode_first_stage(x)
        # a reference is the mean of the autoencoder's posterior, at a size whose sides are whole reference tokens;
        # Forge samples the posterior with an unseeded generator, which would make an edit depend on what ran before.
        # ImageStitch's pictures go in at their own size as in the reference code (sizes.py), or by Forge's own rule
        # with the setting off; the img2img picture is never resized
        if dynamic_args.is_referencing:
            own_size = settings.stitch_size_enabled()
            setattr(self, sizes.STITCHED_WITH, own_size)
            if own_size:
                reference = sizes.reference_at_own_size(x[:1])
            else:
                reference = resize_reference(x[:1], REFERENCE_MULTIPLE)
        else:
            reference = edited_picture(x[:1])
        with posterior_mean():
            self.store_reference(self._encode_first_stage(reference).cpu())
        if dynamic_args.is_referencing:
            return None
        return self._encode_first_stage(x)

    def _encode_first_stage(self, x: torch.Tensor):
        # the autoencoder hands its latents out in its own statistics; the model has its own (latent_norm.py)
        return latent_norm.from_autoencoder(super()._encode_first_stage(x), self.forge_objects.vae.first_stage_model)

    @torch.inference_mode()
    def decode_first_stage(self, x: torch.Tensor):
        return super().decode_first_stage(latent_norm.to_autoencoder(x, self.forge_objects.vae.first_stage_model))

    def set_shift(self, shift: float = None, width: int = None, height: int = None, *args, **kwargs):
        # Forge calls this before every sampling pass, Hires fix too. Until 2026-12-13 it passed the pass's size; now
        # it passes the Shift slider's value only, and the Ideogram 4 script hands the size over just before the pass
        # samples (set_size). Both ways are taken, so either Forge Neo works. The slider's value is not used: the
        # schedule follows the image size, as in the reference. Returns None, so the infotext has no Shift.
        self.ideogram4_pass_size = None
        if width and height:
            self.set_size(width, height)
        else:
            # the last pass's size until the script says, so the predictor and the schedule agree meanwhile
            self.set_size(*schedule.size())

    def set_size(self, width: int, height: int):
        """The size of the sampling pass about to run. The Ideogram 4 schedule types read it from schedule.py; every
        other one runs on the predictor's time shift, set to the same mean: the default preset's, or, for Ideogram
        4.6 dev, its own preset's. A second call with the same size in one pass changes nothing."""
        width, height = int(width), int(height)
        if getattr(self, "ideogram4_pass_size", None) == (width, height):
            return
        self.ideogram4_pass_size = (width, height)
        schedule.set_size(width, height)
        if getattr(self, "ideogram4_references", False):
            shift = schedule.shift_of(width, height, schedule.EDIT_MU, schedule.EDIT_ALPHA)
        else:
            shift = schedule.shift_of(width, height)
        self.forge_objects.unet.model.predictor.set_parameters(shift=shift)
        memory_management.logger.debug(f"[Ideogram 4] shift {shift:.4f} for {width}x{height}")

    def snapback_info(self, p, image):
        """For the stand-alone Snapback extension: whether the picture just made is an edit, and what to restore it
        from (snapback.edit_info); None when it is not."""
        from . import snapback

        return snapback.edit_info(p, image)

    @torch.inference_mode()
    def get_prompt_lengths_on_ui(self, prompt: str) -> tuple[int, int]:
        token_count = self.text_engine_ideogram4.tokenize(prompt)
        return token_count, max(999, token_count)
