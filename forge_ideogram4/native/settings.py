# Ideogram 4 support for Forge Neo
# The extension's options, on an "Ideogram 4" page of their own under Settings -> Extensions.
# "[Ideogram 4] Fused kernels": on, the DiT runs on comfy-kitchen's fused kernels where it can (kernels.py); off, the
# eager path, the reference's arithmetic, for A/B pictures and timings and for bug reports.

# "[Ideogram 4] Enable Reference", as Forge Neo's own "[Klein] / [Qwen 2.1] Enable Reference", for the checkpoints
# that have reference-image inputs: on, the img2img image (and the ones ImageStitch adds) are reference images, and
# the prompt says what to make of them; off, img2img is plain image-to-image. The DiT reads it at every step
# (transformer.py), so it also works as an override of a single generation.

OPTION = "ideogram4_do_reference"
DEFAULT = True
LABEL = "[Ideogram 4] Enable Reference"
FUSED_OPTION = "ideogram4_fused_kernels"
FUSED_DEFAULT = True
FUSED_LABEL = "[Ideogram 4] Fused kernels"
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


def register() -> None:
    from modules import shared
    from modules.options import OptionInfo

    if OPTION not in shared.opts.data_labels:
        info = OptionInfo(DEFAULT, LABEL, section=SECTION)
        info = info.info("for checkpoints with reference-image inputs: enable Edit ; disable img2img")
        info = info.info("pin to <b>Quicksettings</b> is recommended if changed often")
        shared.opts.add_option(OPTION, info)
    if FUSED_OPTION not in shared.opts.data_labels:
        info = OptionInfo(FUSED_DEFAULT, FUSED_LABEL, section=SECTION)
        info = info.info("comfy-kitchen fused norms, RoPE and SwiGLU in the DiT (bf16 and INT8 ConvRot files on CUDA) ; "
                         "off runs the plain path, for comparisons")
        shared.opts.add_option(FUSED_OPTION, info)
