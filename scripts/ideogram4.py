# Ideogram 4 support for Forge Neo
# Entry point: Forge Neo imports every scripts/*.py at startup, before the UI and before any model loads, which is
# when the model gets registered in the checkpoint list. Everything runs in the module scope; any failure leaves
# Forge Neo unchanged and says so in the console.
#
# The script classes have no controls: one hands each sampling pass's size to the engine, one switches a job to
# Ideogram 4.6 dev's own settings (distilled.py), one keeps a typed JSON caption whole (caption.py), and one finishes
# an edit in img2img: snapback (forge_ideogram4/native/snapback.py). Their options are under Settings -> Extensions ->
# Ideogram 4.

import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ENABLED = False

try:
    from forge_ideogram4.native import compat

    _problems = compat.check()
    if _problems:
        compat.report(_problems)
    elif (_native := compat.native_support()) is not None:
        compat.report_native(_native)
    else:
        from forge_ideogram4.native import patches

        patches.apply()
        ENABLED = True
except Exception:
    print("[Ideogram 4] failed to enable, Forge Neo is unchanged:")
    traceback.print_exc()

if ENABLED:
    from modules import script_callbacks, scripts

    from forge_ideogram4.native import distilled as _distilled

    # the page switch to Ideogram 4.6 dev's settings when it is selected (distilled.py)
    script_callbacks.on_before_ui(_distilled.reset)
    script_callbacks.on_after_component(_distilled.capture)
    script_callbacks.on_script_unloaded(_distilled.reset)

    class Ideogram4PassSize(scripts.Script):
        """No UI: hands the size of each sampling pass, Hires fix included, to the engine, whose schedule follows it
        (engine.set_size). Forge Neo stopped passing the size to set_shift on 2026-12-13."""

        def title(self):
            return "Ideogram 4 pass size"

        def show(self, is_img2img):
            return scripts.AlwaysVisible

        def process_before_every_sampling(self, p, *args, **kwargs):
            if not getattr(p.sd_model, "is_ideogram4", False):
                return
            from forge_ideogram4.native import schedule

            size = schedule.pass_size(p, kwargs.get("x"))
            if size is not None:
                p.sd_model.set_size(*size)

    class Ideogram4Distilled(scripts.Script):
        """Ideogram 4.6 dev's own settings for a job still on the base preset's (distilled.py)."""

        def title(self):
            return "Ideogram 4 Distilled settings"

        def show(self, is_img2img):
            return scripts.AlwaysVisible

        def process(self, p, *args):
            try:
                from forge_ideogram4.native import distilled

                distilled.apply(p)
            except Exception:
                # the job runs with the settings it was given
                print("[Ideogram 4] Ideogram 4.6 dev's settings were not applied:")
                traceback.print_exc()

    class Ideogram4Caption(scripts.Script):
        """No UI: a prompt typed as a JSON caption goes to the model whole, after Forge's comment remover and
        sd-dynamic-prompts have read its colors and braces as their own syntax (caption.py)."""

        def title(self):
            return "Ideogram 4 JSON caption"

        def show(self, is_img2img):
            return scripts.AlwaysVisible

        def before_process(self, p, *args):
            try:
                from forge_ideogram4.native import caption

                caption.capture(p)
            except Exception:
                traceback.print_exc()

        def before_process_batch(self, p, *args, **kwargs):
            if not getattr(p.sd_model, "is_ideogram4", False):
                return
            try:
                from modules import shared

                from forge_ideogram4.native import caption

                styles = shared.prompt_styles
                caption.keep_whole(p, styles.apply_styles_to_prompt, styles.apply_negative_styles_to_prompt,
                                   comments=bool(getattr(shared.opts, "enable_prompt_comments", False)),
                                   batch_number=int(kwargs.get("batch_number", 0) or 0))
            except Exception:
                # the job runs with the prompts as the other extensions left them
                print("[Ideogram 4] a JSON caption could not be checked:")
                traceback.print_exc()

    class Ideogram4Snapback(scripts.Script):
        def title(self):
            return "Ideogram 4 Snapback"

        def show(self, is_img2img):
            return scripts.AlwaysVisible if is_img2img else False

        def postprocess_image(self, p, pp, *args):
            try:
                from forge_ideogram4.native import snapback

                snapback.postprocess_image(p, pp)
            except Exception:
                # the picture as generated is still a result
                print("[Ideogram 4] snapback failed, the picture is left as generated:")
                traceback.print_exc()
