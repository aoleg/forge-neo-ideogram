# Ideogram 4 and 4.6 for Forge Neo

[![Forge Neo](https://img.shields.io/badge/Forge-Neo-blue)](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo)
[![Version](https://img.shields.io/badge/Version-0.4.0-brightgreen)](#whats-new)
[![License](https://img.shields.io/badge/License-AGPL--3.0-green)](LICENSE)

> **Extension for [Stable Diffusion WebUI Forge - Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo)**

Generate with **[Ideogram 4](https://github.com/ideogram-oss/ideogram4)** and **[Ideogram 4.6 dev](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev)** inside Forge Neo, using the checkpoint list, the preset and the Generate button you already know. Ideogram 4.6 dev also edits pictures and combines them, from reference images. The models load natively: they share Forge Neo's memory management, samplers, Hires. fix, img2img and LoRA path, and need no separate Python environment.

This is an unofficial community project, not affiliated with, sponsored by or endorsed by Ideogram.

> [!Important]
> This extension requires an up-to-date **Forge Neo** (the `neo` branch). On an older version it stays disabled and tells you so in the console - Forge Neo itself keeps working as usual. If your Forge Neo learns Ideogram 4 by itself, the extension steps aside and says so.

## What's New

### 0.4.0 - Ideogram 4's own guidance

- Ideogram 4 runs its guidance as Ideogram's pipeline does: the negative pass sees the picture alone, on a second, unconditional model, and the negative prompt is not read. Put the unconditional model, or ostris' much smaller unconditional LoRA, in the checkpoint or LoRA folder, see [Ideogram 4's Guidance](#ideogram-4s-guidance). Without either, CFG runs the negative prompt as before. The guidance follows eduardoabreu81's [Ideogram for Forge Neo](https://github.com/eduardoabreu81/ideogram-forge-neo), which brought it to Forge Neo first
- The last steps run at guidance 3, as in Ideogram's presets (1 of 12 steps, 2 of 20, 3 of 48), with or without the unconditional weights. **Pictures of Ideogram 4 at CFG above 3 change with this version.** Settings **[Ideogram 4] Polish steps**
- Ideogram 4.6 dev is unchanged: it runs without guidance

### 0.3.0 - Edits at the picture's own size

- An edit in img2img at **Denoising strength** 1 is made at the size of the picture, whatever Width and Height say, as Ideogram's pipeline does: a 1000x750 picture gives a 1000x750 edit. Before, the picture was stretched to Width x Height. Nothing is resampled: the picture is padded with its edge pixels to whole reference tokens, and the padding is cut off the edit. Setting **[Ideogram 4] Edit at the picture's own size**, on. The idea is from eduardoabreu81's [Ideogram for Forge Neo](https://github.com/eduardoabreu81/ideogram-forge-neo)
- The pictures of ImageStitch are read at their own size, up to 4096x4096, as Ideogram's pipeline reads them, instead of at Forge Neo's **Maximum Side Length for Reference Images**. Large pictures make each step slower, see [Reference Images](#reference-images). Setting **[Ideogram 4] ImageStitch pictures at their own size**, on
- An img2img edit followed by a text-to-image job no longer passes the edited picture to it as an extra reference image. This happened when the edit reused Forge Neo's cached prompt
- Changing the ImageStitch size setting for one job (API, X/Y/Z plot) now encodes the pictures again

### 0.2.4 - The text encoder's last layer, and whole JSON captions

- **Pictures change with this version, and a seed from an earlier one does not give the same picture.** The model reads thirteen layers of the text encoder. The last of them reached it after the encoder's final norm, which Ideogram's pipeline does not apply and the model was not trained on; it now reaches it as the layer leaves it, as the other twelve always did. The difference was found in eduardoabreu81's [Ideogram for Forge Neo](https://github.com/eduardoabreu81/ideogram-forge-neo)
- A prompt typed as a JSON caption is kept whole. Forge Neo's comment remover cut a caption at its first `#RRGGBB` color, and sd-dynamic-prompts dropped its braces; the caption now goes to the model as typed. Other prompts keep their comments, wildcards and variants handling
- The loaded model is held until Forge Neo has unloaded it at a checkpoint change, so that every part of it is unloaded while it is still whole

### 0.2.3 - Schedule at every size again

- Forge Neo (December 13, 2026) stopped telling the model the size of the picture, so the schedule ran as for 1024x1024 at every size, Hires fix included. The extension now reads the size itself before each pass; with an older Forge Neo it works as before

### 0.2.2 - Forge Neo's new presets

- Works with Forge Neo's new preset system (December 2026), which disabled the extension: the UI preset is now called **Ideogram 4**, and you change its values in **Settings -> Preset Editor**. An older Forge Neo keeps the **ideogram4** preset and its Settings page
- Reload UI no longer makes the extension think that Forge Neo supports Ideogram 4 by itself

### 0.2.1 - Adaptive Smooth

- An Ideogram 4.6 dev checkpoint now tells other extensions what it is. With [Extra Schedulers](https://github.com/aoleg/Neo_ExtraSchedulers) installed, its Schedule type **Adaptive Smooth** runs Ideogram 4.6 dev's own schedule with a higher last noise level, for less skin texture and grain, see [Recommended Settings](#recommended-settings)

### 0.2.0 - Ideogram 4.6 dev

- **Ideogram 4.6 dev** by name, in this README, the console and the settings page
- Its schedule is the Schedule type **Ideogram 4.6**, the model's own preset in Ideogram's code. It was called **Ideogram 4 Edit**; that name still works in pasted infotexts, API calls and saved presets
- Selecting an Ideogram 4.6 dev checkpoint switches Steps, CFG and Schedule type to its own settings by itself, see [Recommended Settings](#recommended-settings)
- **Edits** with reference images: the img2img picture and the pictures of ImageStitch, see [Reference Images](#reference-images)
- **Snapback** after an edit puts back what the edit did not change, see [Snapback](#snapback). With the stand-alone [Snapback](https://github.com/aoleg/sd-forge-neo-Snapback) extension installed, this extension steps aside and lets it do the work
- The Apache-2.0 license of the ported code, and Ideogram 4.6 dev's own model license, see [License](#license)

### 0.1.0 - Ideogram 4

- Ideogram 4 natively in Forge Neo: the DiT, Ideogram's three schedules, bf16 and INT8 ConvRot files, LoRAs, fused kernels and the **ideogram4** UI preset

## Features

- **Native model** - the Ideogram 4 DiT, ported from Ideogram's inference code, with the Qwen3-VL 8B text encoder and the FLUX.2 autoencoder Forge Neo already has; Ideogram 4.6 dev is the same DiT with reference-image inputs
- **bf16 and INT8 ConvRot** safetensors, in ComfyUI's key layout or the diffusers one (separate `to_q`, `to_k` and `to_v` projections, which are stacked at load)
- **Ideogram's own schedules** as Schedule types: **Ideogram 4 Default**, **Ideogram 4 Turbo** and **Ideogram 4 Quality** for Ideogram 4, and **Ideogram 4.6** for Ideogram 4.6 dev, which follow the picture's size as the reference does
- **Fused kernels** - the DiT runs on comfy-kitchen's fused kernels, see [Fused Kernels](#fused-kernels)
- **Ideogram 4** UI preset, and Ideogram 4.6 dev's own settings applied by themselves
- **LoRAs** on Forge Neo's own LoRA path, trained on either key layout
- **Reference images** for Ideogram 4.6 dev: the img2img picture and the pictures of ImageStitch are images to edit or to combine, see [Reference Images](#reference-images)
- **Snapback** for edits: what an edit did not change is put back from the original, pixel for pixel, see [Snapback](#snapback)

## Installation

1. In Forge Neo, open **Extensions > Install from URL**, paste this repository's URL and install it
2. Restart Forge Neo; the console says `[Ideogram 4] native backend 0.4.0 enabled`

### Models

| Model | File | Folder |
| --- | --- | --- |
| Ideogram 4 | `ideogram4_int8_convrot.safetensors` from [Comfy-Org/Ideogram-4](https://huggingface.co/Comfy-Org/Ideogram-4) (`diffusion_models`), or another bf16 or INT8 ConvRot build of the model | `models/Stable-diffusion` |
| Ideogram 4.6 dev | `ideogram_4.6_int8_convrot.safetensors` or `ideogram_4.6_bf16.safetensors` from Ideogram's [ideogram-ai/Ideogram-4.6-dev-Comfy](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy) (`diffusion_models`), or another bf16 or INT8 ConvRot single file of the model | `models/Stable-diffusion` |
| Text encoder, for both | `qwen3vl_8b_fp8_scaled.safetensors` from [Comfy-Org/Ideogram-4](https://huggingface.co/Comfy-Org/Ideogram-4), or `qwen3vl_8b_int8_convrot.safetensors` or `qwen3vl_8b_bf16.safetensors` from [ideogram-ai/Ideogram-4.6-dev-Comfy](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy) (`text_encoders`), or another Qwen3-VL 8B build | `models/text_encoder` |
| Autoencoder, for both | `flux2-vae.safetensors` from either repository (`vae`) | `models/VAE` |
| Ideogram 4's unconditional model, optional | `ideogram4_unconditional_int8_convrot.safetensors` (or the fp8 one) from [Comfy-Org/Ideogram-4](https://huggingface.co/Comfy-Org/Ideogram-4) (`diffusion_models`), for [Ideogram 4's Guidance](#ideogram-4s-guidance) | `models/Stable-diffusion` |
| or ostris' unconditional LoRA, optional | `ideogram_4_unconditional_lora_r16.safetensors` from [ostris/ideogram_4_unconditional_lora](https://huggingface.co/ostris/ideogram_4_unconditional_lora), 109 MB | `models/Lora` |

Select the diffusion model as the Checkpoint, and the text encoder and the autoencoder under **VAE / Text Encoder**. The weights are under Ideogram's licenses, one for each model, see [Model licenses](#model-licenses).

Tested: bf16 and INT8 ConvRot single files of either model, in ComfyUI's key layout or the diffusers one, among them both diffusion models of Ideogram's Comfy repository with its INT8 text encoder, and Comfy-Org's INT8 ConvRot Ideogram 4 with its unconditional model and ostris' unconditional LoRA. Not tested: Ideogram's own [fp8](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-fp8) and [nf4](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-nf4) repositories of Ideogram 4.6 dev, and GGUF files. Ideogram's [bf16 repository](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) holds the transformer as a diffusers folder of several files, and the checkpoint list takes one file, so use a single-file build such as those in Ideogram's Comfy repository above. Ideogram's repositories are gated: accept the license on the model page before you download.

The autoencoder is FLUX.2's, but Ideogram 4 normalizes its latents with its own statistics, not with the ones stored in the FLUX.2 file. The extension applies Ideogram's, whatever the autoencoder file carries, so the stock `flux2-vae.safetensors` is the right file; without that the pictures come out grainy.

## Recommended Settings

Select the **Ideogram 4** UI preset. Its defaults are Ideogram 4's default preset.

| Model and reference preset | Steps | CFG | Sampler | Schedule type |
| --- | --- | --- | --- | --- |
| Ideogram 4, Default | 20 | 7 | Euler | Ideogram 4 Default |
| Ideogram 4, Turbo | 12 | 7 | Euler | Ideogram 4 Turbo |
| Ideogram 4, Quality | 48 | 7 | Euler | Ideogram 4 Quality |
| Ideogram 4.6 dev | 12 | 1 | Euler | Ideogram 4.6 |

Ideogram 4.6 dev, a distilled model made for 12 steps without guidance, runs at **12 steps, CFG 1, Euler, Ideogram 4.6**, for text-to-image as well as for edits: that schedule is the model's only preset in Ideogram's code (`V4_6_TURBO_12`). It needs no negative prompt. Before 0.2.0 the schedule was called **Ideogram 4 Edit**, and that name still works.

The extension switches to these by itself. Selecting an Ideogram 4.6 dev checkpoint, or loading the page with it selected, sets **Sampling Steps**, **CFG Scale** and **Schedule Type** in txt2img and img2img to 12, 1 and Ideogram 4.6 when they are still the preset's 20, 7 and Ideogram 4 Default; selecting an Ideogram 4 checkpoint sets them back to the preset's values when they are still Ideogram 4.6 dev's. Which model a checkpoint is comes from its file header, so this works before the model is loaded. A job that still reaches Generate with the preset's values (from the API, or after switching UI presets) is switched the same way, with one line in the console, and Hires. fix steps and CFG follow when they are the preset's too; the infotext records what ran. Any other value counts as your choice and is kept. **Settings -> Extensions -> Ideogram 4 -> Ideogram 4.6 dev: its own settings** turns both off.

There is no Shift slider: the Ideogram schedules set their noise levels from the picture's size, Hires. fix pass included. Every other Schedule type (Simple, Beta, Automatic...) runs on Forge Neo's own flow schedule with a shift that follows the same size rule, which stays close to **Ideogram 4 Default**, or, with Ideogram 4.6 dev, to **Ideogram 4.6**.

Ideogram 4.6 dev draws a lot of fine skin texture and grain. For a smoother picture, the [Extra Schedulers](https://github.com/aoleg/Neo_ExtraSchedulers) extension has the Schedule type **Adaptive Smooth**: the **Ideogram 4.6** schedule, stopped at a higher last noise level, with a smoothness slider in the **Extra Schedulers** accordion. Keep 12 steps, CFG 1 and Euler. It recognises the model through this extension, so it needs 0.2.1 or later; with Ideogram 4 it runs as Simple.

The prompt is plain text or one of Ideogram's structured JSON captions. **Ideogram 4 needs a JSON caption:** with a plain-text prompt, Comfy-Org's INT8 ConvRot file of Ideogram 4 draws a gray picture that reads "Image blocked by safety filter", at any CFG (Ideogram's own pipeline takes only captions). Ideogram 4.6 dev takes plain text as well. Prompt emphasis such as `(word:1.2)` is not applied. A JSON caption goes to the model as typed: Forge Neo's comment remover and sd-dynamic-prompts, which read its `#` colors and its braces as their own syntax, do not change it (text after the caption is theirs as before). Ideogram's Magic Prompt, which writes such a caption from a plain prompt and an edit instruction from the reference images, is available through the [Prompt Expansion](https://github.com/aoleg/webui-prompt-expansion) extension.

### Ideogram 4's Guidance

Ideogram 4 is trained for a guidance of its own. Its negative pass runs on a second model, trained without text, that sees only the picture; there is no negative prompt. The guidance is 7, and 3 for the last steps. The extension runs it that way when it finds the unconditional weights:

- **The unconditional model**, `ideogram4_unconditional_*.safetensors` from [Comfy-Org/Ideogram-4](https://huggingface.co/Comfy-Org/Ideogram-4), in the checkpoint folder. It is as large as Ideogram 4 itself (9.6 GB in INT8) and is loaded next to it for the sampling, so it needs memory for both. This is Ideogram's pipeline. A step takes as long as with a negative prompt.
- **Ostris' unconditional LoRA**, `ideogram_4_unconditional_lora_r16.safetensors` from [ostris/ideogram_4_unconditional_lora](https://huggingface.co/ostris/ideogram_4_unconditional_lora), in the LoRA folder. It is the difference between the two models distilled into a LoRA of 109 MB, applied to Ideogram 4 itself during the negative pass only. Its author says the full model will likely give better results. That pass runs without the fused kernels, so a step takes about a fifth longer.

Either file is found by **"unconditional"** in its name; **[Ideogram 4] Unconditional weights** under **Settings > Extensions > Ideogram 4** picks one (**Automatic** prefers the full model) or none. The unconditional model's file shows in the checkpoint list too; select Ideogram 4 itself as the checkpoint. The infotext says which weights ran.

- The negative prompt is not read while the unconditional weights run. To use a negative prompt, turn **[Ideogram 4] Ideogram 4's guidance** off, or set **Unconditional weights** to None. [NegPiP](https://github.com/aoleg/neo-krea2-negpip)'s negative weights in the prompt still work: they act in the prompt's own pass.
- The prompt's LoRAs act in the negative pass too, so the guidance does not exaggerate their effect: with the LoRA route through Ideogram 4's own weights, with the full model by **[Ideogram 4] The prompt's LoRAs in the unconditional model** (on).
- **[Ideogram 4] Polish steps** (on) runs the last steps at **[Ideogram 4] Polish guidance** (3) when CFG is higher: one step in sixteen, as Ideogram's presets have it. This applies with or without the unconditional weights.
- At CFG 1 there is no negative pass, and nothing of this runs. Ideogram 4.6 dev has no guidance.

Measured on an RTX 5090 with INT8 ConvRot files at 1024x1024 and 20 steps: 0.74 s per step with the negative prompt or with the unconditional model, 0.88 s with the LoRA, 0.37 s at CFG 1. The unconditional model adds its 9.6 GB of weights: with it the 32 GB card was full, and Forge Neo kept parts of the models out of VRAM as it needed, at no cost in speed there. The LoRA adds about 3 GB. On a smaller card the LoRA is the lighter choice.

### Reference Images

Ideogram 4.6 dev edits a picture, or combines several, as the prompt says. Its reference images are the picture of **img2img** and the pictures added under **ImageStitch**, in that order. Ideogram 4 has no reference-image inputs: with it, img2img is plain image-to-image.

- To edit one picture, use img2img: set **Denoising strength** to 1 and describe the change, and what to keep, in the prompt. The edit is made at the size of the picture, whatever Width and Height say, as in Ideogram's pipeline; the infotext records it as **Ideogram 4 edit size**. The model sees the picture at the size of the output, not at Forge Neo's **Maximum Side Length for Reference Images**: it can only keep what it is not asked to change when the two match. A side that is not a multiple of 32 is padded with its edge pixels for the model, and the padding is cut off the edit, so every pixel keeps its place and nothing is resampled. A picture over 4096x4096 pixels, an inpaint mask, or **Denoising strength** below 1 makes a job at Width x Height as in plain img2img.
- **[Ideogram 4] Edit at the picture's own size** under **Settings > Extensions > Ideogram 4** is on by default. Turn it off to make every edit at Width x Height; the picture is then resized to that size first.
- To go on editing, send the result back to img2img and describe the next change.
- To combine pictures, enable **ImageStitch** in txt2img or img2img and add them. The prompt refers to them by position: "image 1", "image 2", and so on.
- The pictures of ImageStitch are read at their own size, as Ideogram's pipeline reads them: each side a multiple of 32, a picture over 4096x4096 pixels shrunk to that area. With **[Ideogram 4] ImageStitch pictures at their own size** off, Forge Neo resizes them to **Maximum Side Length for Reference Images** (Settings > Stable Diffusion) instead. All references together may take 20480 reference tokens, one token per 32x32 pixels: twenty pictures of 1024x1024, or five of 2048x2048. The console says when some are left out.
- Every reference adds to the work of each step, by its number of tokens: a 1024x1024 picture adds 1024 tokens to the 4096 of a 1024x1024 output, a 2048x1536 picture 3072. On an RTX 5090 with INT8 ConvRot at 1024x1024, two 2048x1536 pictures at their own size take 1.33 s per step, against 0.58 s at a Maximum Side Length of 1024. For quick drafts, scale large pictures down before adding them, or turn the setting off.
- With reference images the prompt goes to the model without the assistant turn that ends a text-to-image prompt, as in Ideogram's code. The extension does that by itself.
- Edit prompts are used as you type them. Magic Prompt, through the [Prompt Expansion](https://github.com/aoleg/webui-prompt-expansion) extension, can write the edit instruction from the pictures, as Ideogram's pipeline does.

**[Ideogram 4] Enable Reference** under **Settings > Extensions > Ideogram 4** is on by default. Turn it off for plain image-to-image, where the picture is only the starting point of the denoising.

### Snapback

An edit model writes a whole new picture for every edit, so even the parts it was told to keep come back slightly different, and over a chain of edits that adds up. Snapback, which Ideogram 4.6's own pipeline runs after every edit by default, puts those parts back from the original after the edit: it marks what the edit changed (the difference of the two pictures, blurred so that re-drawn texture does not count), blends the edit in over a soft edge around that area, and takes every other pixel from the original, unchanged. When you edit a result again, only the areas an edit touches are ever generated.

It runs for an Ideogram 4.6 dev edit in img2img (whole picture, **Enable Reference** on), and the picture's infotext says so. Inpainting has its own mask and is left alone, and so are pictures made with ImageStitch only, which have no original of their size.

Under **Settings > Extensions > Ideogram 4**:

- **[Ideogram 4] Snapback** - on by default. Turn it off for an edit that restyles the whole picture: a subtle overall change can be partly undone. Turn it off as well to remove or change something thin, such as a necklace chain, a wire or fine lettering: the blur that keeps re-drawn texture from counting also hides a change a few pixels wide, so the thin part comes back from the original while the larger parts of the same object go. The console tells you when an edit changed more than half of the picture.
- **[Ideogram 4] Snapback change threshold** - 15 by default, on the 0 to 255 scale. Lower it when a subtle change you asked for is missing from the result; raise it when too much of the picture is treated as changed.
- **[Ideogram 4] Snapback feather** - 60 pixels by default: the width of the blend around a changed area.

With the stand-alone [Snapback](https://github.com/aoleg/sd-forge-neo-Snapback) extension installed and enabled, it does the snapback for Ideogram 4.6 dev edits, with its own settings, and the three settings above are not used; the console says so at the first edit. This extension still tells it which generations are edits and which picture was edited. Disable or remove Snapback and this extension's own snapback runs again.

### Differences from the reference

- Ideogram 4's reference runs its guidance on the unconditional model. Here that needs the model's file (see [Ideogram 4's Guidance](#ideogram-4s-guidance)); ostris' LoRA comes close to it, and without either, CFG above 1 runs the negative prompt on Ideogram 4 itself. Ideogram 4.6 dev runs without guidance, in its reference as here.
- Each prompt is encoded alone and never padded; a positive and a negative prompt of different lengths run as two passes.
- Ideogram 4.6's reference makes an edit at the size of the first reference image, always from pure noise. It shrinks the picture to whole reference tokens and resizes the edit back; here the picture is padded to whole tokens and the padding cut off, so no pixel is resampled. With **Denoising strength** below 1 the edit starts from the noised picture, at Width x Height.
- Ideogram's pipeline rewrites the prompt with Magic Prompt by default, edit requests included. Here Magic Prompt is available through the [Prompt Expansion](https://github.com/aoleg/webui-prompt-expansion) extension, for text to image and for edits; without it the prompt is used as typed.
- There is no safety screening here. Ideogram's pipeline screens the prompt, the reference images and the output through Hive, a hosted service, when it is given Hive keys. This extension screens nothing and sends nothing to Hive.

## Fused Kernels

The DiT runs on [comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen)'s fused CUDA kernels where it can: the query and key norms with the rotary embedding in one pass, each block norm in one pass with the modulation folded into its weight, and, for INT8 ConvRot files, SwiGLU and the blocks' first norms folded into the quantizer of the next INT8 matrix product. Pictures keep their composition; details differ at the level of rounding.

Measured on an RTX 5090 at 1024x1024 with Ideogram 4.6 dev at 12 steps: INT8 ConvRot 2.5 to 2.9 it/s, bf16 1.4 to 1.8 it/s.

**[Ideogram 4] Fused kernels** under **Settings > Extensions > Ideogram 4** turns them off, for comparisons and bug reports. The console says which path runs.

## Other Ideogram 4 Extensions

[forge-neo-ideogram4](https://github.com/Whatwhatio/forge-neo-ideogram4) by Whatwhatio is a different extension: a separate tab that runs Ideogram's official package with the NF4 weights in its own Python environment, with a Visual JSON Builder. This one shares no code with it. Install one or the other.

Three extensions go with this one: [Snapback](https://github.com/aoleg/sd-forge-neo-Snapback), Ideogram's snapback for every edit model in Forge Neo, [Prompt Expansion](https://github.com/aoleg/webui-prompt-expansion), which brings Ideogram's Magic Prompt to Forge Neo, and [Extra Schedulers](https://github.com/aoleg/Neo_ExtraSchedulers), whose **Adaptive Smooth** schedule gives Ideogram 4.6 dev a smoother picture.

## License

[AGPL-3.0](LICENSE), as Forge Neo and the FIBO 2 extension this one builds on. The code ported from Ideogram's inference code is under the Apache License 2.0, a copy of which is in [LICENSE-APACHE](LICENSE-APACHE). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the ported code and the bundled files.

### Model licenses

The model weights are not part of this extension. Ideogram 4 and Ideogram 4.6 dev each come with their own agreement with Ideogram.

- **Ideogram 4** is under the Ideogram Non-Commercial Model Agreement, see the [Ideogram 4 repository](https://github.com/ideogram-oss/ideogram4).
- **Ideogram 4.6 dev**, in Ideogram's own summary: [Ideogram 4.6 Non-Commercial](https://github.com/ideogram-oss/ideogram4.6/blob/main/model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL). It allows non-commercial use, and commercial use if your total annual revenue (including affiliates) is under US$1M. Offering the model to others as an API or hosting service is not covered and needs a separate agreement with Ideogram. The license also covers what you may do with generated images, so read it before you build on the model.

That is Ideogram's summary, not the license; the license text decides. Two of its points concern every user directly: outputs may not be used to develop, train, fine-tune or distill a model that competes with Ideogram's (section 7), and Ideogram's [Acceptable Use Policy](https://ideogram.ai/legal/usage-policy) applies (section 4).

## Credits

- [Ideogram](https://github.com/ideogram-oss), first: for the weights of [Ideogram 4](https://github.com/ideogram-oss/ideogram4) and [Ideogram 4.6 dev](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev), each under its own license; for the inference code ([ideogram4](https://github.com/ideogram-oss/ideogram4) and [ideogram4.6](https://github.com/ideogram-oss/ideogram4.6), Apache-2.0) that the DiT, the schedules, the reference-image conditioning and snapback are ported from; for **Snapback**, Ideogram's idea and code, which the stand-alone [Snapback](https://github.com/aoleg/sd-forge-neo-Snapback) extension brings to every edit model in Forge Neo; and for **Magic Prompt**, which the [Prompt Expansion](https://github.com/aoleg/webui-prompt-expansion) extension brings to Forge Neo
- [Whatwhatio](https://github.com/Whatwhatio/forge-neo-ideogram4) for the first Ideogram 4 extension for Forge Neo
- [eduardoabreu81](https://github.com/eduardoabreu81/fibo2-forge-neo) for the FIBO 2 extension, whose way of adding a model to Forge Neo at runtime this one follows, and for [Ideogram for Forge Neo](https://github.com/eduardoabreu81/ideogram-forge-neo), where the text encoder's final norm was found and whose guards for JSON captions and for the unload at a checkpoint change, edits at the picture's own size and Ideogram 4's guidance this one follows
- [ostris](https://huggingface.co/ostris/ideogram_4_unconditional_lora) for the unconditional LoRA of Ideogram 4
- [Haoming02](https://github.com/Haoming02/sd-webui-forge-classic) for Forge Neo, and [Comfy-Org](https://github.com/Comfy-Org) for ComfyUI's key layout and comfy-kitchen
