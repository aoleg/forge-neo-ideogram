# Ideogram 4 support for Forge Neo
# Entry point: Forge Neo imports every scripts/*.py at startup, before the UI and before any model loads, which is
# when the model gets registered in the checkpoint list. Everything runs in the module scope; any failure leaves
# Forge Neo unchanged and says so in the console.
#
# The one script class finishes an edit in img2img: snapback (forge_ideogram4/native/snapback.py). It has no controls;
# its options are under Settings -> Extensions -> Ideogram 4.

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
    from modules import scripts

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
