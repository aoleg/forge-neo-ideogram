# Third-Party Notices

This extension is Copyright (C) 2026 ghleg and is licensed under the GNU Affero General Public License v3.0 (see `LICENSE`). It contains code ported or adapted from the works below, which are used under their own licenses.

## Ideogram 4 inference code

`forge_ideogram4/native/transformer.py`, `schedule.py` and `text_engine.py` are ported from Ideogram's official Ideogram 4 inference code (https://github.com/ideogram-oss/ideogram4: `src/ideogram4/modeling_ideogram4.py`, `scheduler.py`, `sampler_configs.py` and `pipeline_ideogram4.py`), and the latent statistics in `latent_norm.py` are those of its `latent_norm.py`, Copyright Ideogram, Inc., Apache License 2.0. The reference-image inputs in `transformer.py` (token layout, positions, indicator rows), the **Ideogram 4 Edit** schedule in `schedule.py` and `snapback.py` follow Ideogram's inference code for its edit model (`pipeline`, `sampler_configs.py` and `snapback.py` there), Copyright Ideogram, Inc., Apache License 2.0.

## FIBO 2 for Forge Neo

`scripts/ideogram4.py` and `forge_ideogram4/native/patches.py`, `engine.py`, `compat.py`, `lora.py`, `presets.py`, `settings.py` and `kernels.py` follow the corresponding files of FIBO 2 for Forge Neo (https://github.com/eduardoabreu81/fibo2-forge-neo), Copyright 2026 eduardoabreu81, GNU Affero General Public License v3.0.

## ComfyUI

The key layout of the DiT (`attention.qkv`, `attention.o`), the tapped text encoder layers as Forge Neo counts them and the memory estimate are those of ComfyUI's Ideogram 4 support (https://github.com/Comfy-Org/ComfyUI), GNU General Public License v3.0. No ComfyUI code is part of this extension.

## Bundled configuration files

`forge_ideogram4/native/huggingface/ideogram4/tokenizer/` holds the Qwen2 tokenizer files (Qwen Team, Apache License 2.0); `text_encoder/config.json` restates the Qwen3-VL 8B configuration and `vae/config.json` the FLUX.2 autoencoder configuration, as Forge Neo ships them; `transformer/config.json` restates the Ideogram 4 configuration.

## Ideogram 4 model

The model weights are not part of this extension. Ideogram 4 is provided under and subject to the Ideogram Non-Commercial Model Agreement. All rights reserved. Copyright Ideogram, Inc.

This extension is an unofficial community integration and is not endorsed, approved, or validated by Ideogram.
