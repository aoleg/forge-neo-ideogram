# Ideogram 4 support for Forge Neo
# Checks that the installed Forge Neo has every piece the Ideogram 4 backend builds on, before anything is patched,
# and that it does not support Ideogram 4 by itself.

import importlib
import inspect

from .detect import IMAGE_MODEL

# what the backend imports or patches, by module; an older Forge Neo misses some of these
REQUIRED = {
    "backend.args": ("dynamic_args",),
    "backend.attention": ("attention_function",),
    "backend.memory_management": ("load_model_gpu", "cast_to"),
    "backend.misc.image_resize": ("resize_reference",),
    "backend.loader": ("load_huggingface_component", "possible_models"),
    "backend.nn.krea": ("SingleStreamDiT",),
    "backend.nn.llm.llama": ("Qwen3VL",),
    "backend.nn.vae": ("AutoencoderKLFlux2",),
    "backend.diffusion_engine.base": ("ForgeDiffusionEngine", "ForgeObjects"),
    "backend.patcher.clip": ("CLIP",),
    "backend.patcher.lora": ("model_lora_keys_unet",),
    "backend.patcher.unet": ("UnetPatcher",),
    "backend.patcher.vae": ("VAE",),
    "backend.sampling.condition": ("ConditionCrossAttn",),
    "backend.text_processing._comfy": ("SDClipModel", "SDTokenizer", "INF"),
    "backend.text_processing.emphasis": ("EmphasisNone", "uses_emphasis"),
    "modules_forge.presets": ("PresetArch",),
    "modules.sd_schedulers": ("Scheduler", "all_schedulers", "schedulers", "schedulers_map"),
    "huggingface_guess.detection": ("detect_unet_config",),
    "huggingface_guess.model_list": ("models", "BASE", "ModelType"),
    "huggingface_guess.latent": ("Flux2",),
}

# the transformer goes through the Krea 2 branch of the loader, the autoencoder and the text encoder (the Qwen3-VL 8B
# of Qwen-Image 2.1) through theirs
LOADER_BRANCHES = ("Krea2Transformer2DModel", "AutoencoderKLFlux2", "Qwen3VLForConditionalGeneration")


def native_support() -> str | None:
    """The name of Forge Neo's own Ideogram 4 model, when it has one."""
    from huggingface_guess import model_list

    for config in model_list.models:
        # the extension's own model, already listed when Reload UI runs the script again
        if getattr(config, "__module__", "").startswith("forge_ideogram4."):
            continue
        if getattr(config, "unet_config", {}).get("image_model") == IMAGE_MODEL:
            return getattr(config, "__name__", str(config))
    return None


def check() -> list[str]:
    problems: list[str] = []

    for module_name, names in REQUIRED.items():
        try:
            module = importlib.import_module(module_name)
        except Exception as e:
            problems.append(f"{module_name} could not be imported ({type(e).__name__}: {e})")
            continue
        missing = [n for n in names if not hasattr(module, n)]
        if missing:
            problems.append(f"{module_name} is missing {', '.join(missing)}")

    if not problems:
        from modules_forge import presets

        # the UI preset goes in through presets.register_arch (Forge Neo since its presets rewrite) or, in an older
        # Forge Neo, through these
        if not hasattr(presets, "register_arch"):
            missing = [n for n in ("SAMPLERS", "SCHEDULERS", "STEPS", "CFG", "register") if not hasattr(presets, n)]
            if missing:
                problems.append(f"modules_forge.presets has neither register_arch nor {', '.join(missing)}")

        from huggingface_guess.model_list import ModelType

        if not hasattr(ModelType, "FLOW"):
            problems.append("huggingface_guess has no FLOW model type (its linear flow predictor)")

        from backend import loader
        from backend.args import dynamic_args

        # the reference images of an edit, as Forge hands them to its own edit models
        missing = [n for n in ("can_reference", "is_referencing", "ref_latents") if not hasattr(dynamic_args, n)]
        if missing:
            problems.append(f"backend.args.dynamic_args is missing {', '.join(missing)}")

        # the whole module, not load_huggingface_component: an extension that loaded first has already put its own
        # wrapper there, and a wrapper's source holds none of Forge's branches
        source = inspect.getsource(loader)
        missing = [b for b in LOADER_BRANCHES if f'"{b}"' not in source]
        if missing:
            problems.append(f"the model loader has no {', '.join(missing)} branch")
        if "qwen3vl_8b" not in source:
            problems.append("the model loader does not know the Qwen3-VL 8B text encoder")

    return problems


def report(problems: list[str]) -> None:
    print("[Ideogram 4] this Forge Neo is too old or too new for the extension, so it stays disabled "
          "(Forge Neo itself keeps working as usual):")
    for problem in problems:
        print(f"             {problem}")


def report_native(name: str) -> None:
    print(f"[Ideogram 4] this Forge Neo supports Ideogram 4 by itself ({name}), so the extension stays out of its "
          "way; you can uninstall it")
