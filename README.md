# Ideogram 4 for Forge Neo

> **Extension for [Stable Diffusion WebUI Forge - Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo)**

Generate with **[Ideogram 4](https://github.com/ideogram-oss/ideogram4)** inside Forge Neo, using the checkpoint list, the preset and the Generate button you already know. The model loads natively: it shares Forge Neo's memory management, samplers, Hires. fix, img2img and LoRA path, and needs no separate Python environment.

> [!Important]
> This extension requires an up-to-date **Forge Neo** (the `neo` branch). On an older version it stays disabled and tells you so in the console - Forge Neo itself keeps working as usual. If your Forge Neo learns Ideogram 4 by itself, the extension steps aside and says so.

## Features

- **Native model** - the Ideogram 4 DiT, ported from Ideogram's inference code, with the Qwen3-VL 8B text encoder and the FLUX.2 autoencoder Forge Neo already has
- **bf16 and INT8 ConvRot** safetensors, in ComfyUI's key layout or the diffusers one (separate `to_q`, `to_k` and `to_v` projections, which are stacked at load)
- **Ideogram's own schedules** as Schedule types: **Ideogram 4 Default**, **Ideogram 4 Turbo** and **Ideogram 4 Quality**, which follow the picture's size as the reference does
- **Fused kernels** - the DiT runs on comfy-kitchen's fused kernels, see [Fused Kernels](#fused-kernels)
- **ideogram4** UI preset
- **LoRAs** on Forge Neo's own LoRA path, trained on either key layout
- **Reference images**, for the checkpoints that have reference-image inputs: the img2img picture and the pictures of ImageStitch are images to edit or to combine, see [Reference Images](#reference-images)

## Installation

1. In Forge Neo, open **Extensions > Install from URL**, paste this repository's URL and install it
2. Restart Forge Neo; the console says `[Ideogram 4] native backend enabled`

### Models

| File | Folder |
| --- | --- |
| `ideogram4_int8_convrot.safetensors` from [Comfy-Org/Ideogram-4](https://huggingface.co/Comfy-Org/Ideogram-4) (`diffusion_models`), or another bf16 or INT8 ConvRot build of the model | `models/Stable-diffusion` |
| `qwen3vl_8b_fp8_scaled.safetensors` from the same repository (`text_encoders`), or another Qwen3-VL 8B build | `models/text_encoder` |
| `flux2-vae.safetensors` from the same repository (`vae`) | `models/VAE` |

Select the diffusion model as the Checkpoint, and the text encoder and the autoencoder under **VAE / Text Encoder**. The model weights are under Ideogram's non-commercial license.

The autoencoder is FLUX.2's, but Ideogram 4 normalizes its latents with its own statistics, not with the ones stored in the FLUX.2 file. The extension applies Ideogram's, whatever the autoencoder file carries, so the stock `flux2-vae.safetensors` is the right file; without that the pictures come out grainy.

## Recommended Settings

Select the **ideogram4** UI preset. Its defaults are the reference's default preset.

| Reference preset | Steps | CFG | Sampler | Schedule type |
| --- | --- | --- | --- | --- |
| Default | 20 | 7 | Euler | Ideogram 4 Default |
| Turbo | 12 | 7 | Euler | Ideogram 4 Turbo |
| Quality | 48 | 7 | Euler | Ideogram 4 Quality |

A distilled checkpoint, made for 12 steps without guidance, runs at **12 steps, CFG 1, Euler, Ideogram 4 Turbo**. The console says so when the model loads, which in Forge Neo is at the first **Generate**, not when you select the checkpoint.

There is no Shift slider: the three Ideogram 4 schedules set their noise levels from the picture's size, Hires. fix pass included. Every other Schedule type (Simple, Beta, Automatic...) runs on Forge Neo's own flow schedule with a shift that follows the same size rule, which stays close to **Ideogram 4 Default**.

The prompt is plain text or one of Ideogram's structured JSON captions. Prompt emphasis such as `(word:1.2)` is not applied. If you use sd-dynamic-prompts, note that it reads the braces of a JSON caption as its own syntax.

### Reference Images

A checkpoint with reference-image inputs edits a picture, or combines several, as the prompt says. Its reference images are the picture of **img2img** and the pictures added under **ImageStitch**, in that order.

- To edit one picture, use img2img: set **Denoising strength** to 1 and the size to the picture's, and describe the change, and what to keep, in the prompt.
- To combine pictures, enable **ImageStitch** in txt2img or img2img and add them. The prompt refers to them by position: "image 1", "image 2", and so on.
- Forge Neo resizes every reference to **Maximum Side Length for Reference Images** (Settings > Stable Diffusion), with sides in multiples of 32. All references together may take 20480 reference tokens, one token per 32x32 pixels: twenty pictures of 1024x1024.
- Every reference adds to the work of each step: one of 1024x1024 costs about 40 % more time at 1024x1024.

**[Ideogram 4] Enable Reference** under **Settings > Extensions > Ideogram 4** is on by default. Turn it off for plain image-to-image, where the picture is only the starting point of the denoising.

### Differences from the reference

- The reference runs classifier-free guidance on a second, unconditional model that sees no text, and lowers the guidance from 7 to 3 for the last steps. Here CFG above 1 runs the negative prompt on the same model, at one guidance value.
- Each prompt is encoded alone and never padded; a positive and a negative prompt of different lengths run as two passes.
- The reference-image inputs are wired by measurement on a checkpoint that has them, not from reference code: the layout under which the model best restores a noised picture from a clean copy of it. One reference image is the well-measured case. Several work too, and the prompt's "image 1" and "image 2" find the right pictures, but where the model expects the second and later ones is the least certain part.

## Fused Kernels

The DiT runs on [comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen)'s fused CUDA kernels where it can: the query and key norms with the rotary embedding in one pass, each block norm in one pass with the modulation folded into its weight, and, for INT8 ConvRot files, SwiGLU and the blocks' first norms folded into the quantizer of the next INT8 matrix product. Pictures keep their composition; details differ at the level of rounding.

Measured on an RTX 5090 at 1024x1024 with a distilled checkpoint at 12 steps: INT8 ConvRot 2.5 to 2.9 it/s, bf16 1.4 to 1.8 it/s.

**[Ideogram 4] Fused kernels** under **Settings > Extensions > Ideogram 4** turns them off, for comparisons and bug reports. The console says which path runs.

## Other Ideogram 4 Extensions

[forge-neo-ideogram4](https://github.com/Whatwhatio/forge-neo-ideogram4) by Whatwhatio is a different extension: a separate tab that runs Ideogram's official package with the NF4 weights in its own Python environment, with a Visual JSON Builder. This one shares no code with it. Install one or the other.

## License

[AGPL-3.0](LICENSE), as Forge Neo and the FIBO 2 extension this one builds on. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the ported code and the bundled files.

## Credits

- [Ideogram](https://github.com/ideogram-oss/ideogram4) for the model and its inference code, which the DiT and the schedules are ported from
- [Whatwhatio](https://github.com/Whatwhatio/forge-neo-ideogram4) for the first Ideogram 4 extension for Forge Neo
- [eduardoabreu81](https://github.com/eduardoabreu81/fibo2-forge-neo) for the FIBO 2 extension, whose way of adding a model to Forge Neo at runtime this one follows
- [Haoming02](https://github.com/Haoming02/sd-webui-forge-classic) for Forge Neo, and [Comfy-Org](https://github.com/Comfy-Org) for ComfyUI's key layout and comfy-kitchen
