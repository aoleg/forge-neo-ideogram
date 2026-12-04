# Ideogram 4 support for Forge Neo
# Ideogram 4's noise schedule, ported from Ideogram's inference code (IDEOGRAM4_SOURCE in native/__init__.py,
# src/ideogram4/scheduler.py and sampler_configs.py, Apache-2.0), as entries of Forge's Schedule type list.
#
# The reference spaces its steps evenly in the quantiles of a logit-normal distribution whose mean grows with the
# image size: sigma = expit(mean + std * probit(u)), mean = mu + alpha * ln(pixels / 512 ** 2). Its presets differ in
# mu, std and alpha (and in step count and guidance, which are Forge's own controls).
#
# The distilled model with reference-image inputs has one preset of its own in Ideogram's code for that model: 12
# steps without guidance, a wider curve (std 2.25) that starts higher (mu 1.25) and grows half as fast with the size
# (alpha 0.25). It is "Ideogram 4 Edit" here, for that model's text-to-image as well as its edits.
#
# Any other Schedule type runs on Forge's flow predictor, whose time shift the engine sets from the same mean
# (shift_of): the logistic curve of a shift is close to the logit-normal one at std 1.75, so Simple or Beta stay near
# the reference at every size.

import math

import torch

LOGSNR_MIN = -15.0
LOGSNR_MAX = 18.0
KNOWN_PIXELS = 512 * 512

ALPHA = 0.5
# the preset of the distilled model with reference-image inputs
EDIT_MU, EDIT_STD, EDIT_ALPHA = 1.25, 2.25, 0.25

# name, label, mu, std, alpha: the reference's V4_DEFAULT_20, V4_TURBO_12 and V4_QUALITY_48, and the edit model's
SCHEDULES = (
    ("ideogram4_default", "Ideogram 4 Default", 0.0, 1.75, ALPHA),
    ("ideogram4_turbo", "Ideogram 4 Turbo", 0.5, 1.75, ALPHA),
    ("ideogram4_quality", "Ideogram 4 Quality", 0.0, 1.5, ALPHA),
    ("ideogram4_edit", "Ideogram 4 Edit", EDIT_MU, EDIT_STD, EDIT_ALPHA),
)
DEFAULT_LABEL, TURBO_LABEL, EDIT_LABEL = SCHEDULES[0][1], SCHEDULES[1][1], SCHEDULES[3][1]

# the (width, height) of the sampling pass about to run, set by the engine (Forge calls its set_shift before every
# pass, Hires fix included): a Schedule type function is not told the size
_size = [1024, 1024]


def set_size(width: int, height: int) -> None:
    _size[:] = int(width), int(height)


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
    """Add the schedules to Forge's Schedule type list: the full list, the visible one, and the lookup maps."""
    from modules import sd_samplers_kdiffusion, sd_schedulers
    from modules.shared import opts

    known = {s.name for s in sd_schedulers.all_schedulers}
    hidden = set(getattr(opts, "hide_schedulers", None) or [])
    for name, label, mu, std, alpha in SCHEDULES:
        if name in known:
            continue
        scheduler = sd_schedulers.Scheduler(name, label, _scheduler(mu, std, alpha))
        sd_schedulers.all_schedulers.append(scheduler)
        if label not in hidden:
            sd_schedulers.schedulers.append(scheduler)
    sd_schedulers.schedulers_map = {**{x.name: x for x in sd_schedulers.schedulers},
                                    **{x.label: x for x in sd_schedulers.schedulers}}
    if hasattr(sd_samplers_kdiffusion, "k_diffusion_scheduler"):
        sd_samplers_kdiffusion.k_diffusion_scheduler = {x.name: x.function for x in sd_schedulers.schedulers}
