# Ideogram 4 support for Forge Neo
# The sizes Ideogram 4.6 dev works at with reference images, as its pipeline chooses them (pipeline_ideogram4_6.py,
# Apache-2.0), and the extension's way of meeting them in Forge Neo.
#
# Ideogram's pipeline makes an edit at the size of the edited picture: it shrinks the picture to whole reference
# tokens (32 x 32 pixels), generates at that size and resizes the result back. Here an edit is made at the picture's
# own size the other way round: the picture is padded with its edge pixels up to whole tokens, the edit generated at
# that size, and the padding cropped off afterwards, so no pixel is resampled on the way in or out. The edit size
# follows eduardoabreu81's ideogram-forge-neo (AGPL-3.0), which makes edits at the picture's own size the pipeline's
# way.
#
# ImageStitch's pictures are references the model only reads; each goes in at its own size, shrunk to whole tokens,
# as the pipeline takes them, instead of at Forge Neo's Maximum Side Length for Reference Images.

import math

import numpy as np
import torch
from PIL import Image

# a reference token covers 32 x 32 pixels (transformer.to_reference_tokens)
GRID = 32
# the largest reference the pipeline takes at its own size; a larger one is shrunk to this area
MAX_PIXELS = 4096 * 4096
# what the job keeps while an edit is made at its picture's own size
STATE = "ideogram4_edit_size"
INFOTEXT = "Ideogram 4 edit size"


def snapped(width: int, height: int) -> tuple[int, int]:
    """(width, height) of a reference on the token grid, as the pipeline's _snap_reference_size: shrunk to MAX_PIXELS
    when larger, each side floored to whole tokens (at least one)."""
    scale = min(1.0, math.sqrt(MAX_PIXELS / float(width * height)))
    return (max(GRID, int(width * scale) // GRID * GRID), max(GRID, int(height * scale) // GRID * GRID))


def reference_at_own_size(x: torch.Tensor) -> torch.Tensor:
    """An ImageStitch picture (B, C, H, W) at its own size on the token grid; bicubic like the pipeline's PIL resize,
    with antialiasing when it shrinks."""
    height, width = x.shape[-2:]
    new_width, new_height = snapped(width, height)
    if (new_width, new_height) == (width, height):
        return x
    shrink = new_width < width or new_height < height
    out = torch.nn.functional.interpolate(x.float(), size=(new_height, new_width), mode="bicubic", antialias=shrink)
    return out.clamp(-1.0, 1.0).to(x.dtype)


def edit_size(width: int, height: int):
    """The size an edit of a width x height picture is made at: each side rounded up to whole tokens. None past
    MAX_PIXELS, where the edit is made at the job's size as before."""
    if width < 1 or height < 1 or width * height > MAX_PIXELS:
        return None
    return (math.ceil(width / GRID) * GRID, math.ceil(height / GRID) * GRID)


def pad(picture: Image.Image, size: tuple[int, int]) -> Image.Image:
    """The picture on a canvas of `size`, its right and bottom edges repeated into the extra pixels."""
    if picture.size == tuple(size):
        return picture
    if picture.mode not in ("RGB", "RGBA", "L", "LA"):
        picture = picture.convert("RGBA" if "transparency" in picture.info else "RGB")
    array = np.asarray(picture)
    extra = ((0, size[1] - picture.height), (0, size[0] - picture.width)) + ((0, 0),) * (array.ndim - 2)
    return Image.fromarray(np.pad(array, extra, mode="edge"), mode=picture.mode)


def crop(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    """The top-left `size` of an image: the edit without its padding."""
    if image.size == tuple(size):
        return image
    return image.crop((0, 0, size[0], size[1]))


# --- ImageStitch's pictures between jobs

# the engine attribute that records the setting its ImageStitch latents were made with
STITCHED_WITH = "ideogram4_stitched_own_size"


def stitch_setting_for(p) -> bool:
    """The ImageStitch size setting this job will run with, its own override included (read before Forge applies
    the overrides)."""
    from . import settings

    overrides = getattr(p, "override_settings", None) or {}
    if settings.STITCH_SIZE_OPTION in overrides:
        return bool(overrides[settings.STITCH_SIZE_OPTION])
    return settings.stitch_size_enabled()


def before_job(p) -> bool:
    """From the script's before_process: ImageStitch keeps its latents while its own inputs stay the same, and a
    job's override of the size setting (API, X/Y/Z plot) does not call the setting's onchange. When this job's
    setting differs from the one the kept latents were made with, ImageStitch is made to encode them again. Returns
    whether it was."""
    from . import settings

    model = getattr(p, "sd_model", None)
    made_with = getattr(model, STITCHED_WITH, None)
    if made_with is None or made_with == stitch_setting_for(p):
        return False
    settings.forget_stitched()
    return True


def start_txt2img(p) -> None:
    """From the script's process() in txt2img: an img2img job whose conditioning came from Forge's cache never handed
    its picture's latent on (the engine does that while it encodes the prompt), and the next prompt encoded would
    take it as a first reference. A text-to-image job has none."""
    model = getattr(p, "sd_model", None)
    if getattr(p, "init_images", None) is None and getattr(model, "ini_latent", None) is not None:
        model.ini_latent = None


# --- an img2img edit at its picture's own size


def is_edit(p) -> bool:
    """An Ideogram 4.6 dev img2img job that the reference code would make at the picture's own size: references on,
    a picture to edit, no inpaint mask, Denoising strength 1 (an edit from pure noise)."""
    from . import settings

    if not settings.edit_size_enabled() or not settings.references_enabled():
        return False
    if not getattr(getattr(p, "sd_model", None), "ideogram4_references", False):
        return False
    if not getattr(p, "init_images", None) or getattr(p, "image_mask", None) is not None:
        return False
    try:
        return float(getattr(p, "denoising_strength", 0.0)) >= 1.0
    except (TypeError, ValueError):
        return False


def apply(p) -> bool:
    """From the script's process(), before Forge resizes the img2img pictures to the job's size: the job's size and
    pictures become the picture's own size, padded to whole tokens (pad). Returns whether it changed the job."""
    if getattr(p, STATE, None) is not None or not is_edit(p):
        return False
    pictures = list(p.init_images)
    sizes = {picture.size for picture in pictures}
    if len(sizes) != 1:
        print("[Ideogram 4] the img2img pictures of this job differ in size: the edit is made at Width x Height")
        return False
    original = sizes.pop()
    size = edit_size(*original)
    if size is None:
        return False
    setattr(p, STATE, {"page": (p.width, p.height), "pictures": pictures, "original": original, "size": size})
    p.init_images = [pad(picture, size) for picture in pictures]
    p.width, p.height = size
    made = "" if size == original else f" (made at {size[0]}x{size[1]})"
    p.extra_generation_params[INFOTEXT] = f"{original[0]}x{original[1]}{made}"
    return True


def finish(p, image: Image.Image) -> Image.Image:
    """From postprocess_image: the edit without its padding, at the picture's own size."""
    state = getattr(p, STATE, None)
    if state is None or image.size != tuple(state["size"]):
        return image
    return crop(image, state["original"])


def original_picture(p, size: tuple[int, int]):
    """The picture that was edited, unpadded, when `size` is its own size and the job made it at that size; else
    None (snapback then takes the picture Forge handed to the model)."""
    state = getattr(p, STATE, None)
    if state is None or tuple(size) != tuple(state["original"]):
        return None
    pictures = state["pictures"]
    index = int(getattr(p, "batch_index", 0) or 0)
    return pictures[index] if index < len(pictures) else pictures[0]


def restore(p) -> None:
    """From postprocess(): the job's own size and pictures back, for the next job on the same object (img2img batch
    mode) and for the scripts that read them after the job."""
    state = getattr(p, STATE, None)
    if state is None:
        return
    p.init_images = state["pictures"]
    p.width, p.height = state["page"]
    setattr(p, STATE, None)
