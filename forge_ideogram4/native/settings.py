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


def _number(option: str, default: float, low: float, high: float) -> float:
    try:
        return min(max(float(_get(option, default)), low), high)
    except (TypeError, ValueError):
        return float(default)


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
