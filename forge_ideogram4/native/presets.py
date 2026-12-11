# Ideogram 4 support for Forge Neo
# An "Ideogram 4" UI preset (architecture "ideogram4"), added at runtime. Forge Neo since its presets rewrite
# (2026-12-11) takes an extension's preset through presets.register_arch, which has to run again before every UI build
# (Forge Neo clears the registrations first), so it goes in an on_ui_settings callback. An older Forge Neo keeps one
# PresetArch member per preset and builds its options through presets.register.

from enum import Enum

from modules_forge import presets

from . import schedule

PRESET = "ideogram4"
NAME = "Ideogram 4"

# the reference's default preset, V4_DEFAULT_20: 20 Euler steps on its own schedule at guidance 7. Ideogram 4.6 dev
# wants 12 steps at CFG 1 on Ideogram 4.6; a job still on these values is switched to those (distilled.py), since
# Forge Neo keeps one set of values per UI preset, not per checkpoint
SAMPLER = "Euler"
SCHEDULER = schedule.DEFAULT_LABEL
STEPS = 20
CFG = 7.0


def preset_dict() -> dict:
    """The preset in Forge Neo's JSON shape: a width or height of 0 leaves the page's size as it is."""
    t2i = {"sampler": SAMPLER, "scheduler": SCHEDULER, "step": STEPS, "cfg": CFG, "width": 0, "height": 0, "batch_size": 1}
    hr = {**t2i, "sampler": "Use same sampler", "scheduler": "Use same scheduler"}
    return {"name": NAME, "arch": PRESET, "t2i": t2i, "hr": hr, "i2i": dict(t2i)}


def _register_arch(*args, **kwargs) -> None:
    try:
        presets.register_arch(PRESET, preset_dict())
    except ValueError:
        pass  # already registered for this UI build


def selected_preset():
    """Forge Neo's selected UI preset (a presets.Preset), or None in an older Forge Neo, where the selection is the
    architecture's name itself."""
    try:
        from modules import shared
        from modules_forge import main_entry

        return getattr(main_entry, "ALL_PRESETS", {}).get(getattr(shared.opts, "forge_preset", None))
    except Exception:
        return None


def preset_values(kind: str):
    """(steps, cfg, scheduler) of the ideogram4 preset for kind "t2i" or "i2i": the selected preset when it is one (a
    user's copy too), else the extension's own; None for a value the preset does not hold."""
    if hasattr(presets, "register_arch"):
        preset = selected_preset()
        if preset is None or preset.arch != PRESET:
            try:
                from modules_forge import main_entry

                preset = getattr(main_entry, "DEFAULTS", {}).get(PRESET)
            except Exception:
                preset = None
        sampling = getattr(preset, kind, None)
        if sampling is None:
            return None, None, None
        return sampling.step, sampling.cfg, sampling.scheduler
    try:
        from modules import shared

        opts = shared.opts
    except (ImportError, AttributeError):
        opts = None
    return tuple(getattr(opts, f"{PRESET}_{kind}_{key}", None) for key in ("step", "cfg", "scheduler"))


def _add_enum_member(enum_cls: type[Enum], name: str) -> Enum:
    if name in enum_cls.__members__:
        return enum_cls[name]

    value = max(m.value for m in enum_cls) + 1
    member = object.__new__(enum_cls)
    member._name_ = name
    member._value_ = value
    member.__objclass__ = enum_cls
    member._sort_order_ = len(enum_cls._member_names_)

    # EnumType.__setattr__ refuses new members, so go through type
    type.__setattr__(enum_cls, name, member)
    enum_cls._member_map_[name] = member
    enum_cls._member_names_.append(name)
    enum_cls._value2member_map_[value] = member
    if hasattr(enum_cls, "_hashable_values_"):
        enum_cls._hashable_values_.append(value)
    return member


def _is_preset_option(key: str) -> bool:
    return key.startswith(f"{PRESET}_") or key.endswith(f"_{PRESET}")


def _register_legacy() -> None:
    arch = _add_enum_member(presets.PresetArch, PRESET)

    presets.SAMPLERS[arch] = SAMPLER
    presets.SCHEDULERS[arch] = SCHEDULER
    presets.STEPS[arch] = STEPS
    presets.CFG[arch] = CFG

    from modules import shared

    templates: dict = {}
    presets.register(templates)
    for key, info in templates.items():
        if _is_preset_option(key) and key not in shared.opts.data_labels:
            shared.opts.add_option(key, info)


def register() -> None:
    """Call on every load of the extension's script: Reload UI drops the callbacks registered before it."""
    if hasattr(presets, "register_arch"):
        from modules import script_callbacks

        script_callbacks.on_ui_settings(_register_arch)
    else:
        _register_legacy()
