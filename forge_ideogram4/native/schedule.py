# Ideogram 4 support for Forge Neo
# Ideogram 4's noise schedule, ported from Ideogram's inference code (IDEOGRAM4_SOURCE in native/__init__.py,
# src/ideogram4/scheduler.py and sampler_configs.py, Apache-2.0), as entries of Forge's Schedule type list.
#
# The reference spaces its steps evenly in the quantiles of a logit-normal distribution whose mean grows with the
# image size: sigma = expit(mean + std * probit(u)), mean = mu + alpha * ln(pixels / 512 ** 2). Its presets differ in
# mu, std and alpha (and in step count and guidance, which are Forge's own controls).
#
# Ideogram 4.6 dev has one preset of its own in Ideogram 4.6's inference code (V4_6_TURBO_12 in
# sampler_configs.py, IDEOGRAM46_SOURCE in native/__init__.py): 12 steps without guidance, a wider curve (std 2.25)
# that starts higher (mu 1.25) and grows half as fast with the size (alpha 0.25). It is "Ideogram 4.6" here, for that
# model's text-to-image as well as its edits. Its label was "Ideogram 4 Edit" before, which stays an alias, so that
# old infotexts, API calls and saved preset values still find it.
#
# Any other Schedule type runs on Forge's flow predictor, whose time shift the engine sets from the same mean
# (shift_of): the logistic curve of a shift is close to the logit-normal one at std 1.75, so Simple or Beta stay near
# the reference at every size.

import math

import torch

LOGSNR_MIN = -15.0
LOGSNR_MAX = 18.0
KNOWN_PIXELS = 512 * 512
# pixels per latent cell: the FLUX.2 autoencoder's 8 and its 2 x 2 patches
LATENT_SCALE = 16

ALPHA = 0.5
# Ideogram 4.6 dev's preset, V4_6_TURBO_12
EDIT_MU, EDIT_STD, EDIT_ALPHA = 1.25, 2.25, 0.25

# name, label, mu, std, alpha: the reference's V4_DEFAULT_20, V4_TURBO_12 and V4_QUALITY_48, and Ideogram 4.6 dev's
# V4_6_TURBO_12 (the name ideogram4_edit is kept from when its label was "Ideogram 4 Edit")
SCHEDULES = (
    ("ideogram4_default", "Ideogram 4 Default", 0.0, 1.75, ALPHA),
    ("ideogram4_turbo", "Ideogram 4 Turbo", 0.5, 1.75, ALPHA),
    ("ideogram4_quality", "Ideogram 4 Quality", 0.0, 1.5, ALPHA),
    ("ideogram4_edit", "Ideogram 4.6", EDIT_MU, EDIT_STD, EDIT_ALPHA),
)
DEFAULT_LABEL, TURBO_LABEL, EDIT_LABEL = SCHEDULES[0][1], SCHEDULES[1][1], SCHEDULES[3][1]
EDIT_NAME = SCHEDULES[3][0]
# former labels, by schedule name: Forge Neo finds a schedule by its name or label in schedulers_map, so these are
# added there too, and a saved preset value that holds one is read as the current label
ALIASES = {EDIT_NAME: ("Ideogram 4 Edit",)}
# every name a Schedule type value may carry for Ideogram 4.6 dev's schedule
EDIT_NAMES = (EDIT_LABEL, EDIT_NAME, *ALIASES[EDIT_NAME])


def canonical(value):
    """The current label for a former one; any other value unchanged."""
    for name, aliases in ALIASES.items():
        if value in aliases:
            return next(label for n, label, *_ in SCHEDULES if n == name)
    return value

# the (width, height) of the sampling pass about to run, set by the engine before every pass, Hires fix included
# (engine.set_size): a Schedule type function is not told the size
_size = [1024, 1024]


def set_size(width: int, height: int) -> None:
    _size[:] = int(width), int(height)


def size() -> tuple[int, int]:
    return _size[0], _size[1]


def pass_size(p, x=None):
    """(width, height) of the sampling pass about to run, as Forge Neo passed it to set_shift until 2026-12-13: the
    Hires fix target in the Hires fix pass, the job's size otherwise. From the latent x (16 pixels a cell) when p
    has neither; None when nothing says."""
    if getattr(p, "is_hr_pass", False):
        width, height = getattr(p, "hr_upscale_to_x", 0), getattr(p, "hr_upscale_to_y", 0)
    else:
        width, height = getattr(p, "width", 0), getattr(p, "height", 0)
    if width and height:
        return int(width), int(height)
    if x is not None and getattr(x, "ndim", 0) >= 4:
        return int(x.shape[-1]) * LATENT_SCALE, int(x.shape[-2]) * LATENT_SCALE
    return None


def resolution_mean(width: int, height: int, mu: float = 0.0, alpha: float = ALPHA) -> float:
    return mu + alpha * math.log((width * height) / KNOWN_PIXELS)


def shift_of(width: int, height: int, mu: float = 0.0, alpha: float = ALPHA) -> float:
    """The time shift whose curve follows the schedule's mean at this size: 2 at 1024 x 1024 for mu 0."""
    return math.exp(resolution_mean(width, height, mu, alpha))


def sigmas(steps: int, width: int, height: int, mu: float, std: float, alpha: float = ALPHA) -> torch.Tensor:
    """steps + 1 descending sigmas, the last one 0."""
    mean = resolution_mean(width, height, mu, alpha)
    u = torch.linspace(0.0, 1.0, steps + 1, dtype=torch.float64)
    # the reference's time is 1 - sigma, clamped by log-SNR at both ends
    t = 1.0 - torch.special.expit(mean + std * torch.special.ndtri(u))
    t = t.clamp(1.0 / (1.0 + math.exp(0.5 * LOGSNR_MAX)), 1.0 / (1.0 + math.exp(0.5 * LOGSNR_MIN)))
    out = (1.0 - t).flip(0)
    out[-1] = 0.0  # the clamp leaves 6e-4; finish the denoising
    return out.to(torch.float32)


def _scheduler(mu: float, std: float, alpha: float):
    def function(n, sigma_min=None, sigma_max=None, device="cpu", **kwargs):
        return sigmas(n, _size[0], _size[1], mu, std, alpha).to(device)

    return function


def register() -> None:
    """Add the schedules to Forge's Schedule type list: the full list, the visible one, and the lookup maps, with the
    former labels as aliases; and read saved preset values that hold a former label as the current one."""
    from modules import sd_samplers_kdiffusion, sd_schedulers
    from modules.shared import opts

    known = {s.name for s in sd_schedulers.all_schedulers}
    hidden = set(getattr(opts, "hide_schedulers", None) or [])
    hidden_aliases = {name for name, aliases in ALIASES.items() if hidden.intersection(aliases)}
    for name, label, mu, std, alpha in SCHEDULES:
        if name in known:
            continue
        scheduler = sd_schedulers.Scheduler(name, label, _scheduler(mu, std, alpha))
        if ALIASES.get(name):
            scheduler.aliases = list(ALIASES[name])
        sd_schedulers.all_schedulers.append(scheduler)
        # a schedule hidden under its former label stays hidden
        if label not in hidden and name not in hidden_aliases:
            sd_schedulers.schedulers.append(scheduler)
    # Forge Neo's lookup by name and label (infotexts, the API's scheduler field, the sampling itself), plus the
    # aliases of these schedules, which it otherwise reads only as a suffix of the sampler's name
    visible = sd_schedulers.schedulers
    aliases = {a: x for x in visible if x.name in ALIASES for a in x.aliases or ()}
    sd_schedulers.schedulers_map = {**{x.name: x for x in visible}, **aliases, **{x.label: x for x in visible}}
    _migrate(opts)
    if hasattr(sd_samplers_kdiffusion, "k_diffusion_scheduler"):
        sd_samplers_kdiffusion.k_diffusion_scheduler = {x.name: x.function for x in sd_schedulers.schedulers}


def _migrate(opts) -> None:
    """A preset's saved Schedule type (the ideogram4 preset's or any other, txt2img, img2img and Hires. fix) that
    holds a former label holds the current one from now on, so the page's dropdown shows a value it knows."""
    data = getattr(opts, "data", None)
    if not isinstance(data, dict):
        return
    for key, value in list(data.items()):
        if key.endswith("_scheduler") and isinstance(value, str) and canonical(value) != value:
            data[key] = canonical(value)
