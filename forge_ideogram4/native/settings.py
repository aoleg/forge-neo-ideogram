# Ideogram 4 support for Forge Neo
# The extension's options, on an "Ideogram 4" page of their own under Settings -> Extensions.
# "[Ideogram 4] Fused kernels": on, the DiT runs on comfy-kitchen's fused kernels where it can (kernels.py); off, the
# eager path, the reference's arithmetic, for A/B pictures and timings and for bug reports.

# "[Ideogram 4] Enable Reference", as Forge Neo's own "[Klein] / [Qwen 2.1] Enable Reference", for Ideogram 4.6 dev,
# the checkpoint with reference-image inputs: on, the img2img image (and the ones ImageStitch adds) are reference
# images, and the prompt says what to make of them; off, img2img is plain image-to-image. The DiT reads it at every
# step (transformer.py), so it also works as an override of a single generation.
#
# "[Ideogram 4] Snapback" and its two sliders: after an edit, the pixels the edit did not change are put back from
# the picture that was edited (snapback.py).

OPTION = "ideogram4_do_reference"
DEFAULT = True
LABEL = "[Ideogram 4] Enable Reference"
FUSED_OPTION = "ideogram4_fused_kernels"
FUSED_DEFAULT = True
FUSED_LABEL = "[Ideogram 4] Fused kernels"
SNAPBACK_OPTION = "ideogram4_snapback"
SNAPBACK_DEFAULT = True
SNAPBACK_LABEL = "[Ideogram 4] Snapback"
THRESHOLD_OPTION = "ideogram4_snapback_threshold"
THRESHOLD_DEFAULT = 15
THRESHOLD_LABEL = "[Ideogram 4] Snapback change threshold"
FEATHER_OPTION = "ideogram4_snapback_feather"
FEATHER_DEFAULT = 60
FEATHER_LABEL = "[Ideogram 4] Snapback feather"
DISTILLED_OPTION = "ideogram4_distilled_settings"
DISTILLED_DEFAULT = True
DISTILLED_LABEL = "[Ideogram 4] Ideogram 4.6 dev: its own settings"
EDIT_SIZE_OPTION = "ideogram4_edit_own_size"
EDIT_SIZE_DEFAULT = True
EDIT_SIZE_LABEL = "[Ideogram 4] Edit at the picture's own size"
STITCH_SIZE_OPTION = "ideogram4_stitch_own_size"
STITCH_SIZE_DEFAULT = True
STITCH_SIZE_LABEL = "[Ideogram 4] ImageStitch pictures at their own size"
# Ideogram 4's own guidance (guidance.py)
GUIDANCE_OPTION = "ideogram4_guidance"
GUIDANCE_DEFAULT = True
GUIDANCE_LABEL = "[Ideogram 4] Ideogram 4's guidance"
UNCOND_OPTION = "ideogram4_unconditional"
UNCOND_AUTOMATIC = "Automatic"
UNCOND_NONE = "None"
UNCOND_LABEL = "[Ideogram 4] Unconditional weights"
UNCOND_LORA_OPTION = "ideogram4_unconditional_lora_strength"
UNCOND_LORA_DEFAULT = 1.0
UNCOND_LORA_LABEL = "[Ideogram 4] Unconditional LoRA strength"
PROMPT_LORAS_OPTION = "ideogram4_unconditional_prompt_loras"
PROMPT_LORAS_DEFAULT = True
PROMPT_LORAS_LABEL = "[Ideogram 4] The prompt's LoRAs in the unconditional model"
POLISH_OPTION = "ideogram4_polish"
POLISH_DEFAULT = True
POLISH_LABEL = "[Ideogram 4] Polish steps"
POLISH_GUIDANCE_OPTION = "ideogram4_polish_guidance"
POLISH_GUIDANCE_DEFAULT = 3.0
POLISH_GUIDANCE_LABEL = "[Ideogram 4] Polish guidance"
POLISH_STEPS_OPTION = "ideogram4_polish_steps"
POLISH_STEPS_DEFAULT = 0
POLISH_STEPS_LABEL = "[Ideogram 4] Polish steps, number"
# a page under Settings -> Extensions: a section with no category lands there
SECTION = ("ideogram4", "Ideogram 4")
# where the user finds them, for console messages
PAGE = "Settings -> Extensions -> Ideogram 4"


def _get(option: str, default):
    try:
        from modules.shared import opts

        return getattr(opts, option, default)
    except Exception:  # outside Forge Neo (CPU tests), or before the options exist
        return default


def references_enabled() -> bool:
    return bool(_get(OPTION, DEFAULT))


def fused_enabled() -> bool:
    return bool(_get(FUSED_OPTION, FUSED_DEFAULT))


def snapback_enabled() -> bool:
    return bool(_get(SNAPBACK_OPTION, SNAPBACK_DEFAULT))


def distilled_enabled() -> bool:
    return bool(_get(DISTILLED_OPTION, DISTILLED_DEFAULT))


def edit_size_enabled() -> bool:
    return bool(_get(EDIT_SIZE_OPTION, EDIT_SIZE_DEFAULT))


def stitch_size_enabled() -> bool:
    return bool(_get(STITCH_SIZE_OPTION, STITCH_SIZE_DEFAULT))


def forget_stitched() -> None:
    """ImageStitch keeps its pictures' latents until one of its own inputs changes; a change of the size they go in
    at must encode them again."""
    try:
        from modules import scripts
    except ImportError:
        return
    # Forge loads script files as modules of their own, outside sys.modules; its list of script classes has them
    for data in list(getattr(scripts, "scripts_data", [])):
        stitch = data.script_class
        if stitch.__name__ == "ImageStitch" and hasattr(stitch, "cached_parameters"):
            stitch.cached_parameters = None


def guidance_enabled() -> bool:
    return bool(_get(GUIDANCE_OPTION, GUIDANCE_DEFAULT))


def unconditional_choice() -> str:
    return str(_get(UNCOND_OPTION, UNCOND_AUTOMATIC) or UNCOND_AUTOMATIC)


def unconditional_prompt_loras() -> bool:
    return bool(_get(PROMPT_LORAS_OPTION, PROMPT_LORAS_DEFAULT))


def polish_enabled() -> bool:
    return bool(_get(POLISH_OPTION, POLISH_DEFAULT))


def _number(option: str, default: float, low: float, high: float) -> float:
    try:
        return min(max(float(_get(option, default)), low), high)
    except (TypeError, ValueError):
        return float(default)


def unconditional_lora_strength() -> float:
    return _number(UNCOND_LORA_OPTION, UNCOND_LORA_DEFAULT, 0.0, 4.0)


def polish_guidance() -> float:
    return _number(POLISH_GUIDANCE_OPTION, POLISH_GUIDANCE_DEFAULT, 1.0, 30.0)


def polish_steps() -> int:
    """The number of polish steps the setting gives, 0 for automatic (ceil(steps / 16))."""
    return int(_number(POLISH_STEPS_OPTION, POLISH_STEPS_DEFAULT, 0, 64))


def snapback_threshold() -> float:
    return _number(THRESHOLD_OPTION, THRESHOLD_DEFAULT, 1.0, 255.0)


def snapback_feather() -> float:
    return _number(FEATHER_OPTION, FEATHER_DEFAULT, 0.0, 512.0)


def register() -> None:
    import gradio as gr
    from modules import shared
    from modules.options import OptionInfo

    if OPTION not in shared.opts.data_labels:
        info = OptionInfo(DEFAULT, LABEL, section=SECTION)
        info = info.info("for Ideogram 4.6 dev: enable Edit ; disable img2img")
        info = info.info("pin to <b>Quicksettings</b> is recommended if changed often")
        shared.opts.add_option(OPTION, info)
    if FUSED_OPTION not in shared.opts.data_labels:
        info = OptionInfo(FUSED_DEFAULT, FUSED_LABEL, section=SECTION)
        info = info.info("comfy-kitchen fused norms, RoPE and SwiGLU in the DiT (bf16 and INT8 ConvRot files on CUDA) ; "
                         "off runs the plain path, for comparisons")
        shared.opts.add_option(FUSED_OPTION, info)
    if DISTILLED_OPTION not in shared.opts.data_labels:
        info = OptionInfo(DISTILLED_DEFAULT, DISTILLED_LABEL, section=SECTION)
        info = info.info("selecting an Ideogram 4.6 dev checkpoint sets Steps, CFG and Schedule type to 12, 1, "
                         "Ideogram 4.6 when they are still the preset's 20, 7, Ideogram 4 Default, and a job on those "
                         "is switched too ; other values are kept")
        shared.opts.add_option(DISTILLED_OPTION, info)
    if EDIT_SIZE_OPTION not in shared.opts.data_labels:
        info = OptionInfo(EDIT_SIZE_DEFAULT, EDIT_SIZE_LABEL, section=SECTION)
        info = info.info("for Ideogram 4.6 dev: an img2img edit at Denoising strength 1 is made at the size of the "
                         "picture, whatever Width and Height say, as Ideogram's pipeline does ; off: at Width x Height")
        shared.opts.add_option(EDIT_SIZE_OPTION, info)
    if STITCH_SIZE_OPTION not in shared.opts.data_labels:
        info = OptionInfo(STITCH_SIZE_DEFAULT, STITCH_SIZE_LABEL, section=SECTION, onchange=forget_stitched)
        info = info.info("for Ideogram 4.6 dev: each ImageStitch picture is read at its own size, up to 4096x4096, as "
                         "Ideogram's pipeline does ; off: at Forge Neo's Maximum Side Length for Reference Images")
        shared.opts.add_option(STITCH_SIZE_OPTION, info)
    if GUIDANCE_OPTION not in shared.opts.data_labels:
        info = OptionInfo(GUIDANCE_DEFAULT, GUIDANCE_LABEL, section=SECTION)
        info = info.info("for Ideogram 4 at CFG above 1: the negative pass runs on the picture alone with the "
                         "unconditional weights below, as Ideogram's pipeline does, and the negative prompt is not "
                         "read ; without weights, or off, the negative prompt runs as usual")
        shared.opts.add_option(GUIDANCE_OPTION, info)
    if UNCOND_OPTION not in shared.opts.data_labels:
        from . import guidance

        info = OptionInfo(UNCOND_AUTOMATIC, UNCOND_LABEL, gr.Dropdown, lambda: {"choices": guidance.choices()},
                          refresh=lambda: None, section=SECTION)
        info = info.info("a file with 'unconditional' in its name, in the checkpoint folders (the full model) or the "
                         "LoRA folders (ostris' LoRA) ; Automatic prefers the full model")
        shared.opts.add_option(UNCOND_OPTION, info)
    if UNCOND_LORA_OPTION not in shared.opts.data_labels:
        info = OptionInfo(UNCOND_LORA_DEFAULT, UNCOND_LORA_LABEL, gr.Slider,
                          {"minimum": 0.0, "maximum": 2.0, "step": 0.05}, section=SECTION)
        info = info.info("the strength of the unconditional LoRA in the negative pass")
        shared.opts.add_option(UNCOND_LORA_OPTION, info)
    if PROMPT_LORAS_OPTION not in shared.opts.data_labels:
        info = OptionInfo(PROMPT_LORAS_DEFAULT, PROMPT_LORAS_LABEL, section=SECTION)
        info = info.info("the prompt's LoRAs act in the unconditional model's pass too, so guidance does not "
                         "multiply their effect ; with the unconditional LoRA they always do")
        shared.opts.add_option(PROMPT_LORAS_OPTION, info)
    if POLISH_OPTION not in shared.opts.data_labels:
        info = OptionInfo(POLISH_DEFAULT, POLISH_LABEL, section=SECTION)
        info = info.info("for Ideogram 4: the last steps run at the polish guidance when CFG is higher, as in "
                         "Ideogram's presets (1 of 12, 2 of 20, 3 of 48 steps)")
        shared.opts.add_option(POLISH_OPTION, info)
    if POLISH_GUIDANCE_OPTION not in shared.opts.data_labels:
        info = OptionInfo(POLISH_GUIDANCE_DEFAULT, POLISH_GUIDANCE_LABEL, gr.Slider,
                          {"minimum": 1.0, "maximum": 7.0, "step": 0.5}, section=SECTION)
        shared.opts.add_option(POLISH_GUIDANCE_OPTION, info)
    if POLISH_STEPS_OPTION not in shared.opts.data_labels:
        info = OptionInfo(POLISH_STEPS_DEFAULT, POLISH_STEPS_LABEL, gr.Slider, {"minimum": 0, "maximum": 8, "step": 1},
                          section=SECTION)
        info = info.info("0: automatic, one step in sixteen, rounded up")
        shared.opts.add_option(POLISH_STEPS_OPTION, info)
    if SNAPBACK_OPTION not in shared.opts.data_labels:
        info = OptionInfo(SNAPBACK_DEFAULT, SNAPBACK_LABEL, section=SECTION)
        info = info.info("after an edit in img2img, put back the pixels the edit did not change from the picture "
                         "that was edited ; turn off for a restyle of the whole picture")
        shared.opts.add_option(SNAPBACK_OPTION, info)
    if THRESHOLD_OPTION not in shared.opts.data_labels:
        info = OptionInfo(THRESHOLD_DEFAULT, THRESHOLD_LABEL, gr.Slider, {"minimum": 1, "maximum": 64, "step": 1},
                          section=SECTION)
        info = info.info("how different a pixel must be to count as changed, 0 to 255 ; lower keeps subtler changes "
                         "of the edit, higher puts more of the original back")
        shared.opts.add_option(THRESHOLD_OPTION, info)
    if FEATHER_OPTION not in shared.opts.data_labels:
        info = OptionInfo(FEATHER_DEFAULT, FEATHER_LABEL, gr.Slider, {"minimum": 0, "maximum": 200, "step": 5},
                          section=SECTION)
        info = info.info("width in pixels of the blend around a changed area")
        shared.opts.add_option(FEATHER_OPTION, info)
