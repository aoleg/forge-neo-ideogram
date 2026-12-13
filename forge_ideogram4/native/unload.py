# Ideogram 4 support for Forge Neo
# The loaded engine, held until Forge has unloaded its models.
#
# At a checkpoint change Forge drops its reference to the engine first (model_data.sd_model = None) and unloads the
# models afterwards, from a list that holds them by weak reference only. An engine nothing else refers to is collected
# in between, its patchers with it, and Forge is left to unload models that are already gone or half gone. Holding the
# engine here until that unload has run lets Forge detach every model while it is still whole; after it the engine is
# let go and its memory freed as before.
#
# The idea is eduardoabreu81's (ideogram-forge-neo, AGPL-3.0). No Forge file is changed: the hook wraps
# memory_management.unload_all_models, which every caller in Forge reaches through the module.

import functools
import sys

ALIVE: list = []
MARK = "_ideogram4_holds_engine"


def hold(engine) -> None:
    """Keep this engine, and only this one: an engine loaded earlier is let go here at the latest."""
    ALIVE[:] = [engine]


def current_engine():
    """The engine Forge has loaded now, or None (also outside Forge)."""
    sd_models = sys.modules.get("modules.sd_models")
    return getattr(getattr(sd_models, "model_data", None), "sd_model", None)


def release() -> None:
    """Let go of every held engine that is no longer Forge's loaded one."""
    current = current_engine()
    ALIVE[:] = [engine for engine in ALIVE if engine is current]


def install(memory_management=None) -> bool:
    """Wrap Forge's unload_all_models once; returns whether it wrapped it now."""
    if memory_management is None:
        from backend import memory_management
    original = memory_management.unload_all_models
    if getattr(original, MARK, False):
        return False

    @functools.wraps(original)
    def unload_all_models(*args, **kwargs):
        try:
            return original(*args, **kwargs)
        finally:
            release()

    setattr(unload_all_models, MARK, True)
    memory_management.unload_all_models = unload_all_models
    return True
