# Ideogram 4 support for Forge Neo
# An "ideogram4" UI preset, added at runtime: PresetArch gains a member and the preset's options are registered
# through Forge Neo's own presets.register, so they match every other preset.

from enum import Enum

from modules_forge import presets

from . import schedule

PRESET = "ideogram4"

# the reference's default preset, V4_DEFAULT_20: 20 Euler steps on its own schedule at guidance 7. The distilled
# checkpoint wants 12 steps at CFG 1 on Ideogram 4 Edit; a job still on these values is switched to those
# (distilled.py), since Forge Neo keeps one set of values per UI preset, not per checkpoint
SAMPLER = "Euler"
SCHEDULER = schedule.DEFAULT_LABEL
STEPS = 20
CFG = 7.0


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


def register() -> None:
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
