# Ideogram 4 support for Forge Neo
# Ideogram 4's own classifier-free guidance, as its inference code runs it (pipeline_ideogram4.py, Apache-2.0):
#
#   v = w * v_cond + (1 - w) * v_uncond
#
# v_cond is the model on the prompt and the picture; v_uncond a second, unconditional model on the picture's tokens
# alone (no text: an image-only sequence, the image at its usual positions); w is 7 for the main steps and 3 for the
# last "polish" steps (1 of 12, 2 of 20, 3 of 48 in its presets).
#
# In Forge the negative prompt's pass is the unconditional one. With "[Ideogram 4] Ideogram 4's guidance" on and
# unconditional weights found, the rows of a batch that Forge marks unconditional run image-only with those weights,
# and the negative prompt is not read:
#   - the unconditional model (ideogram4_unconditional_*.safetensors, Comfy-Org/Ideogram-4), a second DiT that Forge's
#     memory management loads with the main one for the sampling; or
#   - ostris' unconditional LoRA (ideogram_4_unconditional_lora_r16, 109 MB), the difference of the two models
#     distilled into a LoRA, added to the conditional model's layers for the unconditional rows only. The fused path
#     runs some products inside comfy-kitchen kernels that no layer hook sees, so those rows run the eager path.
# Without either, the negative prompt runs on the conditional model, as before. The polish steps apply either way.
#
# The prompt's own LoRAs (Forge's LoRA path) are in the conditional model's weights, so the LoRA route has them in
# both passes; the unconditional model gets them too, as the same patches (setting on). Without them, guidance would
# multiply a style LoRA's effect by the guidance.
#
# The routing by Forge's cond_or_uncond marks, the polish steps as a conditioning modifier on recorded sigmas, the
# LoRA as forward hooks and the unconditional model as an extra patcher of the sampling follow eduardoabreu81's
# ideogram-forge-neo (AGPL-3.0), which brought Ideogram 4's guidance to Forge Neo first.
#
# Ideogram 4.6 dev runs without guidance: none of this applies to it.

import copy
import math
import os
import time
import uuid

import torch

from . import settings

# Forge's marks for the chunks of a batch (backend.sampling.sampling_function)
COND, UNCOND = 0, 1
MODEL, LORA = "model", "lora"
INFOTEXT = "Ideogram 4 guidance"
PREFIXES = ("model.diffusion_model.", "diffusion_model.", "transformer.", "")
FILE_CACHE_SECONDS = 30.0


# --- the polish steps


class Pass:
    """What the sampling pass about to run uses: set by the script before every pass (prepare), read by the DiT and
    by the conditioning modifier at every step."""

    weights = None  # Weights, or None: the negative prompt runs
    polish = False
    sigmas = None  # the schedule of the pass, recorded where Forge builds it


PASS = Pass()


def record_sigmas(sigmas) -> None:
    try:
        PASS.sigmas = [float(s) for s in sigmas]
    except (TypeError, ValueError):
        PASS.sigmas = None


def polish_steps(steps: int) -> int:
    """How many of the last steps run at the polish guidance: ceil(steps / 16) as in Ideogram's presets (1 of 12,
    2 of 20, 3 of 48), or the number the setting gives."""
    if steps <= 0:
        return 0
    fixed = settings.polish_steps()
    return min(steps, fixed if fixed > 0 else math.ceil(steps / 16))


def step_index(sigma: float, sigmas):
    """The step a schedule of steps + 1 sigmas starts at sigma, or None."""
    if not sigmas or len(sigmas) < 2:
        return None
    index = min(range(len(sigmas) - 1), key=lambda i: abs(sigmas[i] - sigma))
    if abs(sigmas[index] - sigma) > 1e-4 * max(1.0, abs(sigma)):
        return None
    return index


def guidance_for(sigma: float, cond_scale: float, sigmas) -> float:
    """The guidance of the step at sigma: cond_scale, or the polish guidance for the last steps when it is lower."""
    polish = settings.polish_guidance()
    if cond_scale <= polish:
        return cond_scale
    index = step_index(sigma, sigmas)
    if index is None:
        return cond_scale
    steps = len(sigmas) - 1
    return polish if index >= steps - polish_steps(steps) else cond_scale


def conditioning_modifier(model, x, timestep, uncond, cond, cond_scale, model_options, seed):
    """Forge's per-step hook (model_options["conditioning_modifiers"], set on Ideogram 4's UNet only)."""
    if PASS.polish and cond_scale > 1.0 and uncond is not None:
        sigma = float(timestep.flatten()[0]) if torch.is_tensor(timestep) else float(timestep)
        cond_scale = guidance_for(sigma, cond_scale, PASS.sigmas)
    return model, x, timestep, uncond, cond, cond_scale, model_options, seed


# --- the unconditional weights: which file


_files = {"time": -FILE_CACHE_SECONDS, "found": []}


def _folders() -> list:
    """(kind hint, folder): Forge's checkpoint folders, then its LoRA folders."""
    folders = []
    try:
        from modules import sd_models, shared

        for folder in (*shared.cmd_opts.ckpt_dirs, sd_models.model_path):
            folders.append((MODEL, folder))
        for folder in (getattr(shared.cmd_opts, "lora_dir", None), *getattr(shared.cmd_opts, "lora_dirs", [])):
            folders.append((LORA, folder))
    except Exception:  # outside Forge Neo
        pass
    return [(kind, folder) for kind, folder in folders if folder and os.path.isdir(folder)]


def header_keys(path: str) -> list:
    """The tensor names of a .safetensors file, from its header alone."""
    import json
    import struct

    with open(path, "rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        if size > 64 * 1024 * 1024:
            return []
        header = json.loads(f.read(size))
    return [k for k in header if k != "__metadata__"]


def classify(keys) -> str | None:
    """MODEL for an Ideogram 4 DiT without reference inputs, LORA for a LoRA of one, None otherwise."""
    from . import detect

    if any(k.endswith((".lora_A.weight", ".lora_down.weight")) for k in keys):
        return LORA if any(".attention." in k or "adaln_proj" in k for k in keys) else None
    names = dict.fromkeys(keys)
    for prefix in PREFIXES:
        if detect.is_ideogram4(names, prefix):
            return None if f"{prefix}{detect.REFERENCE_KEY}" in names else MODEL
    return None


def files() -> list:
    """[(kind, path)] of the unconditional weights in Forge's model folders: .safetensors files whose name says
    "uncond", full models first. The folders are walked at most every FILE_CACHE_SECONDS."""
    if time.monotonic() - _files["time"] < FILE_CACHE_SECONDS:
        return list(_files["found"])
    found = []
    for _, folder in _folders():
        for root, _, names in os.walk(folder, followlinks=True):
            for name in names:
                if not (name.lower().endswith(".safetensors") and "uncond" in name.lower()):
                    continue
                path = os.path.join(root, name)
                try:
                    kind = classify(header_keys(path))
                except (OSError, ValueError):
                    kind = None
                if kind and all(path != p for _, p in found):
                    found.append((kind, path))
    found.sort(key=lambda item: (item[0] != MODEL, os.path.basename(item[1]).lower()))
    _files.update(time=time.monotonic(), found=found)
    return list(found)


def choices() -> list:
    return [settings.UNCOND_AUTOMATIC, settings.UNCOND_NONE, *[os.path.basename(p) for _, p in files()]]


def chosen():
    """(kind, path) of the unconditional weights the settings pick, or None."""
    choice = settings.unconditional_choice()
    if choice == settings.UNCOND_NONE:
        return None
    found = files()
    if choice == settings.UNCOND_AUTOMATIC:
        return found[0] if found else None
    return next(((k, p) for k, p in found if os.path.basename(p) == choice), None)


# --- the unconditional weights: loaded


class LoraHooks:
    """A LoRA as forward hooks that add (x @ A^T) @ B^T * scale * strength to the outputs of the layers it names, for
    as long as it is applied (a with block). Layers the DiT runs stacked (qkv from to_q / to_k / to_v, w13 from w1 and
    w3) take their part of the rows; a LoRA of a stacked layer reaches separate projections through its thirds."""

    STACKED = {"attention.to_q": ("attention.qkv", 0, 3), "attention.to_k": ("attention.qkv", 1, 3),
               "attention.to_v": ("attention.qkv", 2, 3), "feed_forward.w1": ("feed_forward.w13", 0, 2),
               "feed_forward.w3": ("feed_forward.w13", 1, 2)}
    SPLIT = {"attention.qkv": ("attention.to_q", "attention.to_k", "attention.to_v"),
             "feed_forward.w13": ("feed_forward.w1", "feed_forward.w3")}

    def __init__(self, tensors: dict, strength: float = 1.0):
        self.strength = strength
        self.pairs = {}  # layer -> (A, B, scale)
        for key in tensors:
            for down, up in (("lora_A", "lora_B"), ("lora_down", "lora_up")):
                if key.endswith(f".{down}.weight"):
                    base = key[: -len(f"{down}.weight")]
                    if base + f"{up}.weight" in tensors:
                        a, b = tensors[key], tensors[base + f"{up}.weight"]
                        alpha = tensors.get(base + "alpha")
                        scale = float(alpha) / a.shape[0] if alpha is not None else 1.0
                        self.pairs[self.layer(base[:-1])] = (a, b, scale)
                    break
        self._on_device = {}
        self._targets = {}

    @staticmethod
    def layer(name: str) -> str:
        for prefix in PREFIXES[:-1]:
            if name.startswith(prefix):
                return name[len(prefix):]
        return name

    def __len__(self):
        return len(self.pairs)

    def _tensors(self, layer, device, dtype):
        key = (layer, str(device), dtype)
        if key not in self._on_device:
            a, b, scale = self.pairs[layer]
            self._on_device[key] = (a.to(device=device, dtype=dtype), b.to(device=device, dtype=dtype), scale)
        return self._on_device[key]

    def targets(self, dit) -> list:
        """[(module, [(layer, place)])]; place None for the whole output, (index, count) for a part of a stacked
        layer, ("split", index, count) for a stacked LoRA on separate layers."""
        if id(dit) in self._targets:
            return self._targets[id(dit)]
        modules = dict(dit.named_modules())
        found = {}
        for layer in self.pairs:
            if layer in modules:
                found.setdefault(layer, []).append((layer, None))
                continue
            for suffix, (target, index, count) in self.STACKED.items():
                if layer.endswith(suffix):
                    name = layer[: -len(suffix)] + target
                    if name in modules:
                        found.setdefault(name, []).append((layer, (index, count)))
                    break
            else:
                for suffix, parts in self.SPLIT.items():
                    if layer.endswith(suffix):
                        prefix = layer[: -len(suffix)]
                        for i, part in enumerate(parts):
                            if prefix + part in modules:
                                found.setdefault(prefix + part, []).append((layer, ("split", i, len(parts))))
                        break
        self._targets[id(dit)] = [(modules[name], parts) for name, parts in found.items()]
        return self._targets[id(dit)]

    def _hook(self, parts):
        def add(module, inputs, output):
            x = inputs[0]
            for layer, place in parts:
                a, b, scale = self._tensors(layer, x.device, x.dtype)
                if place is not None and place[0] == "split":
                    rows = b.shape[0] // place[2]
                    b = b[place[1] * rows:(place[1] + 1) * rows]
                y = ((x @ a.T) @ b.T * (scale * self.strength)).to(output.dtype)
                if place is None or place[0] == "split":
                    output = output + y
                else:
                    index, count = place
                    rows = output.shape[-1] // count
                    output = output + torch.nn.functional.pad(y, (index * rows, output.shape[-1] - (index + 1) * rows))
            return output

        return add

    def applied(self, dit):
        hooks = self

        class _Applied:
            def __enter__(self):
                self.handles = [m.register_forward_hook(hooks._hook(parts)) for m, parts in hooks.targets(dit)]
                return self

            def __exit__(self, *exc):
                for handle in self.handles:
                    handle.remove()
                return False

        return _Applied()


class Weights:
    """Unconditional weights, loaded: a full model (patcher) or a LoRA (lora)."""

    def __init__(self, kind, path, patcher=None, lora=None):
        self.kind, self.path, self.patcher, self.lora = kind, path, patcher, lora

    @property
    def name(self) -> str:
        return os.path.basename(self.path)

    def describe(self) -> str:
        if self.kind == MODEL:
            return f"unconditional model {self.name}"
        return f"unconditional LoRA {self.name} at {self.lora.strength:g}"


def load_model(path: str, engine):
    """The unconditional DiT of path as a ModelPatcher, built by Forge's loader through the extension's hooks."""
    from backend import loader, utils
    from backend.patcher.base import ModelPatcher

    from . import detect, model

    state_dict = utils.load_torch_file(path)
    for prefix in PREFIXES:
        if detect.is_ideogram4(state_dict, prefix):
            break
    else:
        raise ValueError(f"{os.path.basename(path)} is not an Ideogram 4 DiT")
    if prefix:
        state_dict = {k[len(prefix):]: v for k, v in state_dict.items() if k.startswith(prefix)}
    config = detect.detect(state_dict)
    if config["ref_in_channels"]:
        raise ValueError(f"{os.path.basename(path)} is Ideogram 4.6 dev, not Ideogram 4's unconditional model")
    guess = copy.copy(engine.model_config)
    guess.unet_config = dict(config)
    with torch.inference_mode():
        dit = loader.load_huggingface_component(guess, "transformer", "diffusers", "Ideogram4Transformer2DModel",
                                                model.CONFIG_DIR, state_dict)
    del state_dict
    if dit is None:
        raise ValueError(f"{os.path.basename(path)} could not be built")
    return ModelPatcher(dit, load_device=dit.load_device, offload_device=dit.offload_device,
                        current_device=dit.initial_device)


def release(patcher) -> None:
    """Take a patcher this module lets go of out of Forge's loaded models first: Forge holds it by weak reference
    only, and an entry whose model is collected breaks Forge's next unload."""
    try:
        from backend import memory_management
    except ImportError:  # outside Forge Neo
        return
    loaded = memory_management.current_loaded_models
    for i in reversed(range(len(loaded))):
        if loaded[i].model is patcher:
            try:
                loaded[i].model_unload()
            finally:
                loaded.pop(i)
    memory_management.soft_empty_cache()


def load(engine, kind: str, path: str) -> Weights:
    """The unconditional weights of path for this engine, loaded once and kept on it (they go with it)."""
    held = getattr(engine, "ideogram4_unconditional", None)
    if held is not None and held.path == path:
        if held.kind == LORA:
            held.lora.strength = settings.unconditional_lora_strength()
        return held
    if held is not None and held.kind == MODEL:
        release(held.patcher)
    engine.ideogram4_unconditional = None
    if kind == LORA:
        from safetensors.torch import load_file

        weights = Weights(LORA, path, lora=LoraHooks(load_file(path), settings.unconditional_lora_strength()))
        print(f"[Ideogram 4] unconditional LoRA {weights.name}: {len(weights.lora)} layers")
    else:
        started = time.monotonic()
        weights = Weights(MODEL, path, patcher=load_model(path, engine))
        print(f"[Ideogram 4] unconditional model {weights.name} loaded in {time.monotonic() - started:.1f} s")
    engine.ideogram4_unconditional = weights
    return weights


def share_prompt_loras(main, unconditional) -> None:
    """The prompt's LoRAs, as Forge patched them onto the main UNet, onto the unconditional model's patcher too (or
    none, with the setting off). The main UNet's keys carry KModel's "diffusion_model." prefix."""
    prefix = "diffusion_model."
    patches, wrappers = {}, {}
    if settings.unconditional_prompt_loras():
        patches = {k[len(prefix):]: list(v) for k, v in main.patches.items() if k.startswith(prefix)}
        wrappers = {k[len(prefix):]: v for k, v in main.weight_wrapper_patches.items() if k.startswith(prefix)}
    if patches != unconditional.patches or wrappers != unconditional.weight_wrapper_patches:
        unconditional.patches = patches
        unconditional.weight_wrapper_patches = wrappers
        # a new id makes Forge patch the weights again at the next load
        unconditional.patches_uuid = uuid.uuid4()


# --- every sampling pass


_told = set()


def _tell(key: str, text: str) -> None:
    if key not in _told:
        _told.add(key)
        print(text)


def prepare(p, cfg_scale: float) -> None:
    """From the script before every sampling pass of an Ideogram 4 job (not 4.6 dev): the weights and the polish
    steps of the pass, the unconditional model handed to Forge for loading, and the infotext."""
    engine = p.sd_model
    unet = engine.forge_objects.unet
    unet.extra_model_patchers_during_sampling = [m for m in unet.extra_model_patchers_during_sampling
                                                 if not getattr(m, "ideogram4_unconditional", False)]
    PASS.weights, PASS.polish = None, False
    if cfg_scale <= 1.0:
        return
    PASS.polish = settings.polish_enabled() and cfg_scale > settings.polish_guidance()
    notes = []
    if settings.guidance_enabled():
        found = chosen()
        if found is None:
            if settings.unconditional_choice() != settings.UNCOND_NONE:
                _tell("none", "[Ideogram 4] no unconditional weights found for Ideogram 4's guidance (a file with "
                      "\"unconditional\" in its name in the checkpoint or LoRA folders): the negative prompt runs "
                      "on the conditional model")
        else:
            try:
                PASS.weights = load(engine, *found)
            except Exception as problem:  # noqa: BLE001 - the job goes on with the negative prompt
                _tell(f"failed {found[1]}", f"[Ideogram 4] the unconditional weights {os.path.basename(found[1])} "
                      f"could not be used, the negative prompt runs instead: {problem}")
        if PASS.weights is not None:
            if PASS.weights.kind == MODEL:
                patcher = PASS.weights.patcher
                patcher.ideogram4_unconditional = True
                share_prompt_loras(unet, patcher)
                unet.extra_model_patchers_during_sampling = [*unet.extra_model_patchers_during_sampling, patcher]
            notes.append(PASS.weights.describe())
            _tell("negative", "[Ideogram 4] Ideogram 4's guidance: the unconditional pass runs on the picture alone, "
                  "the negative prompt is not read")
    if PASS.polish:
        notes.append(f"polish {settings.polish_guidance():g}")
    if notes:
        p.extra_generation_params[INFOTEXT] = ", ".join(notes)


def finish() -> None:
    PASS.weights, PASS.polish, PASS.sigmas = None, False, None


# --- the DiT's batch


def route(dit, x, timestep, context, transformer_options, forward):
    """The velocity of a batch whose unconditional rows take the image-only pass, or None to run the batch as it is.
    forward(dit, x, timestep, context, options, fused): the DiT's own forward on a part of the batch."""
    weights = PASS.weights
    chunks = (transformer_options or {}).get("cond_or_uncond")
    if weights is None or not chunks or UNCOND not in chunks or x.shape[0] % len(chunks):
        return None
    rows = x.shape[0] // len(chunks)
    cond = [i for i, kind in enumerate(chunks) if kind != UNCOND]
    uncond = [i for i, kind in enumerate(chunks) if kind == UNCOND]

    def take(tensor, indices):
        return torch.cat([tensor[i * rows:(i + 1) * rows] for i in indices])

    def options(kind, indices):
        """The options of a part: its own marks, and the rows of any per-row tensor that is batched like x (NegPiP's
        masks are). The image-only part has no text, so nothing that indexes text tokens goes to it."""
        part = {"cond_or_uncond": [kind] * len(indices)}
        for key, value in transformer_options.items():
            if key in part:
                continue
            if kind == UNCOND and "negpip" in str(key).lower():
                continue
            if torch.is_tensor(value) and value.ndim and value.shape[0] == x.shape[0]:
                value = take(value, indices)
            part[key] = value
        return part

    out = torch.empty_like(x)
    if cond:
        result = forward(dit, take(x, cond), take(timestep, cond), take(context, cond), options(COND, cond), None)
        for n, i in enumerate(cond):
            out[i * rows:(i + 1) * rows] = result[n * rows:(n + 1) * rows]
    x_u, t_u = take(x, uncond), take(timestep, uncond)
    empty = context[:1, :0].expand(x_u.shape[0], 0, context.shape[-1])
    if weights.kind == MODEL:
        result = forward(weights.patcher.model, x_u, t_u, empty, options(UNCOND, uncond), None)
    else:
        with weights.lora.applied(dit):
            result = forward(dit, x_u, t_u, empty, options(UNCOND, uncond), False)
    for n, i in enumerate(uncond):
        out[i * rows:(i + 1) * rows] = result[n * rows:(n + 1) * rows]
    return out
