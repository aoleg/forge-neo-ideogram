# Ideogram 4 support for Forge Neo
# Ideogram 4.6 dev's own settings, applied by themselves.
#
# The ideogram4 UI preset carries the reference's default preset (20 Euler steps at CFG 7 on Ideogram 4 Default),
# which is Ideogram 4's. Ideogram 4.6 dev (a distilled model, the checkpoint with reference-image inputs) is made for
# 12 steps without guidance on its own schedule (schedule.py, "Ideogram 4.6"); at 20 steps and CFG 7 it overcooks and
# takes twice the time. Forge Neo keeps one set of preset values per UI preset, not per checkpoint, so the switch is
# made here, in two places:
#
# - In the page: selecting an Ideogram 4.6 dev checkpoint (and loading the page with it selected) sets Steps, CFG and
#   Schedule type to its values when they are still the base preset's; selecting an Ideogram 4 checkpoint sets them
#   back when they are still Ideogram 4.6 dev's. Forge loads a checkpoint only at the first Generate, so which model
#   it is comes from its safetensors header (the reference-image projection).
# - Per job, for the API, for a page whose values came back to the preset's after the switch (a UI preset change),
#   and for Hires. fix: an Ideogram 4.6 dev job whose steps, CFG and Schedule type are still the base preset's runs
#   at Ideogram 4.6 dev's settings instead, with one console line; the infotext records what ran.
#
# The schedule counts under its label, its name and its former label "Ideogram 4 Edit" (schedule.EDIT_NAMES).
#
# Any other value counts as the user's choice and is left alone, in both places.

import json
import os
import struct

from . import detect, schedule, settings

BASE_STEPS, BASE_CFG, BASE_SCHEDULERS = 20, 7.0, (schedule.DEFAULT_LABEL, "ideogram4_default")
STEPS, CFG, SCHEDULER = 12, 1.0, schedule.EDIT_LABEL
DISTILLED, BASE = "distilled", "base"
# key prefixes a checkpoint's DiT tensors may carry
PREFIXES = ("", "model.diffusion_model.", "diffusion_model.")
# the controls the page switch sets, by elem_id after the tab
CONTROLS = ("steps", "cfg_scale", "scheduler")
CHECKPOINT = "setting_sd_model_checkpoint"


def _is(value, number) -> bool:
    try:
        return float(value) == float(number)
    except (TypeError, ValueError):
        return False


def is_base_values(steps, cfg, scheduler) -> bool:
    return _is(steps, BASE_STEPS) and _is(cfg, BASE_CFG) and scheduler in BASE_SCHEDULERS


def is_distilled_values(steps, cfg, scheduler) -> bool:
    return _is(steps, STEPS) and _is(cfg, CFG) and scheduler in schedule.EDIT_NAMES


def is_base_preset(p) -> bool:
    """Whether the job's steps, CFG and Schedule type are the base preset's, all three."""
    return is_base_values(getattr(p, "steps", None), getattr(p, "cfg_scale", None), getattr(p, "scheduler", None))


def apply(p) -> bool:
    """Switch the job to Ideogram 4.6 dev's settings when its checkpoint is Ideogram 4.6 dev and its settings are the
    base preset's. Returns whether it did; says so in the console."""
    if not settings.distilled_enabled() or not getattr(getattr(p, "sd_model", None), "ideogram4_references", False):
        return False
    if not is_base_preset(p):
        return False
    p.steps, p.cfg_scale, p.scheduler = STEPS, CFG, SCHEDULER
    hires = []
    if getattr(p, "enable_hr", False):
        if _is(getattr(p, "hr_second_pass_steps", None), BASE_STEPS):
            p.hr_second_pass_steps = STEPS
            hires.append(f"Hires. steps {STEPS}")
        if _is(getattr(p, "hr_cfg", None), BASE_CFG):
            p.hr_cfg = CFG
            hires.append(f"Hires. CFG {CFG:g}")
        if getattr(p, "hr_scheduler", None) in BASE_SCHEDULERS:
            p.hr_scheduler = SCHEDULER
            hires.append(f"Hires. schedule type {SCHEDULER}")
    extra = f" ({', '.join(hires)})" if hires else ""
    print(f"[Ideogram 4] Ideogram 4.6 dev: {BASE_STEPS} steps at CFG {BASE_CFG:g} on {schedule.DEFAULT_LABEL} are "
          f"Ideogram 4's settings; this job runs at {STEPS} steps, CFG {CFG:g}, {SCHEDULER}{extra}. Set other "
          f"values to keep them, or turn this off in {settings.PAGE}")
    return True


# --- which kind of checkpoint a file is, from its header

_kinds: dict = {}


def kind_of_header(header: dict):
    """DISTILLED (Ideogram 4.6 dev), BASE (Ideogram 4), or None when the tensors are not an Ideogram 4 DiT."""
    for prefix in PREFIXES:
        if detect.is_ideogram4(header, prefix):
            return DISTILLED if f"{prefix}{detect.REFERENCE_KEY}" in header else BASE
    return None


def kind_of_file(path):
    """The kind of a checkpoint file (see kind_of_header), read from its safetensors header once per file version;
    None for another model, another format or an unreadable file."""
    try:
        stamp = (path, os.path.getmtime(path), os.path.getsize(path))
    except (OSError, TypeError):
        return None
    if stamp not in _kinds:
        kind = None
        if str(path).lower().endswith((".safetensors", ".sft")):
            try:
                with open(path, "rb") as handle:
                    size = struct.unpack("<Q", handle.read(8))[0]
                    header = json.loads(handle.read(size)) if 0 < size < 256 * 1024 * 1024 else {}
                kind = kind_of_header({k: v for k, v in header.items() if k != "__metadata__"})
            except (OSError, ValueError, struct.error):
                kind = None
        _kinds[stamp] = kind
    return _kinds[stamp]


def page_values(kind, steps, cfg, scheduler, preset=(BASE_STEPS, BASE_CFG, schedule.DEFAULT_LABEL)):
    """The (steps, CFG, schedule) the page should show for a newly selected checkpoint of this kind, or None to
    leave the controls as they are. preset is what the ideogram4 UI preset holds for the tab."""
    if kind == DISTILLED and is_base_values(steps, cfg, scheduler):
        return STEPS, CFG, SCHEDULER
    if kind == BASE and is_distilled_values(steps, cfg, scheduler):
        return preset
    return None


# --- the page switch: Forge's checkpoint dropdown and each tab's Steps, CFG and Schedule type

COMPONENTS: dict = {}
BOUND: set = set()


def _preset(tab):
    kind = "i2i" if tab == "img2img" else "t2i"
    try:
        from modules import shared

        opts = shared.opts
    except (ImportError, AttributeError):
        opts = None
    steps = getattr(opts, f"ideogram4_{kind}_step", BASE_STEPS) or BASE_STEPS
    cfg = getattr(opts, f"ideogram4_{kind}_cfg", BASE_CFG) or BASE_CFG
    scheduler = getattr(opts, f"ideogram4_{kind}_scheduler", schedule.DEFAULT_LABEL) or schedule.DEFAULT_LABEL
    return steps, cfg, scheduler


def _update(tab):
    def update(value, steps, cfg, scheduler):
        import gradio as gr

        keep = (gr.update(), gr.update(), gr.update())
        if not settings.distilled_enabled():
            return keep
        try:
            from modules import sd_models

            info = sd_models.get_closet_checkpoint_match(value) if value else None
            chosen = page_values(kind_of_file(info.filename) if info else None, steps, cfg, scheduler, _preset(tab))
        except Exception:  # noqa: BLE001 - the page keeps working with the values it has
            return keep
        if chosen is None:
            return keep
        return tuple(gr.update(value=v) for v in chosen)

    return update


def bind(tab):
    import gradio as gr

    names = [f"{tab}_{name}" for name in CONTROLS]
    if tab in BOUND or CHECKPOINT not in COMPONENTS or any(n not in COMPONENTS for n in names):
        return
    if gr.context.Context.root_block is None:  # a component made outside the UI build
        return
    checkpoint, controls = COMPONENTS[CHECKPOINT], [COMPONENTS[n] for n in names]
    update = _update(tab)
    checkpoint.change(update, inputs=[checkpoint, *controls], outputs=controls, queue=False, show_progress=False)
    gr.context.Context.root_block.load(update, inputs=[checkpoint, *controls], outputs=controls, queue=False,
                                       show_progress=False)
    BOUND.add(tab)


def capture(component, **kwargs):
    """on_after_component: keep the components the switch needs, and bind a tab once it has them all."""
    elem_id = getattr(component, "elem_id", None)
    if elem_id == CHECKPOINT or (elem_id and elem_id.split("_", 1)[-1] in CONTROLS and elem_id.split("_", 1)[0] in ("txt2img", "img2img")):
        COMPONENTS[elem_id] = component
        for tab in ("txt2img", "img2img"):
            bind(tab)


def reset(*args):
    COMPONENTS.clear()
    BOUND.clear()
