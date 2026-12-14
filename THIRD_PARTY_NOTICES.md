# Third-Party Notices

This extension is Copyright (C) 2026 aoleg and is licensed under the GNU Affero General Public License v3.0 (see `LICENSE`). It contains code ported or adapted from the works below, which are used under their own licenses. A copy of the Apache License 2.0, under which Ideogram's inference code is licensed, is in `LICENSE-APACHE`.

## Ideogram 4 inference code

`forge_ideogram4/native/transformer.py`, `schedule.py`, `text_engine.py` and the guidance in `guidance.py` are ported from Ideogram's official Ideogram 4 inference code (https://github.com/ideogram-oss/ideogram4: `src/ideogram4/modeling_ideogram4.py`, `scheduler.py`, `sampler_configs.py` and `pipeline_ideogram4.py`), and the latent statistics in `latent_norm.py` are those of its `latent_norm.py`, Copyright Ideogram, Inc., Apache License 2.0.

## Ideogram 4.6 inference code

The reference-image inputs in `forge_ideogram4/native/transformer.py` (token layout, positions, indicator rows), the **Ideogram 4.6** schedule in `schedule.py` (the `V4_6_TURBO_12` preset), the reference sizes in `sizes.py` and `snapback.py` follow Ideogram 4.6's inference code (https://github.com/ideogram-oss/ideogram4.6: `src/ideogram4/pipeline_ideogram4_6.py`, `modeling_ideogram4_6.py`, `sampler_configs.py` and `snapback.py`), Copyright Ideogram, Inc., Apache License 2.0.

## FIBO 2 for Forge Neo

`scripts/ideogram4.py` and `forge_ideogram4/native/patches.py`, `engine.py`, `compat.py`, `lora.py`, `presets.py`, `settings.py` and `kernels.py` follow the corresponding files of FIBO 2 for Forge Neo (https://github.com/eduardoabreu81/fibo2-forge-neo), Copyright 2026 eduardoabreu81, GNU Affero General Public License v3.0.

## Ideogram for Forge Neo

The tapped text encoder layers read without the final norm in `forge_ideogram4/native/text_engine.py`, the engine held until Forge Neo's unload in `unload.py` the JSON caption kept whole in `caption.py`, the edit at the picture's own size in `sizes.py` and Ideogram 4's guidance in `guidance.py` (the routing of the unconditional rows, the polish steps on recorded sigmas, the unconditional LoRA as layer hooks, the unconditional model as an extra patcher) follow Ideogram for Forge Neo (https://github.com/eduardoabreu81/ideogram-forge-neo: `forge_ideogram/native/text_engine.py`, `engine.py`, `patches.py`, `caption.py`, `references.py`, `sampling.py`, `guidance.py` and `lora_delta.py`), Copyright 2026 eduardoabreu81, GNU Affero General Public License v3.0.

## ComfyUI

The key layout of the DiT (`attention.qkv`, `attention.o`), the tapped text encoder layers as Forge Neo counts them and the memory estimate are those of ComfyUI's Ideogram 4 support (https://github.com/Comfy-Org/ComfyUI), GNU General Public License v3.0. No ComfyUI code is part of this extension.

## Bundled configuration files

`forge_ideogram4/native/huggingface/ideogram4/tokenizer/` holds the Qwen2 tokenizer files (Qwen Team, Apache License 2.0); `text_encoder/config.json` restates the Qwen3-VL 8B configuration and `vae/config.json` the FLUX.2 autoencoder configuration, as Forge Neo ships them; `transformer/config.json` restates the Ideogram 4 configuration.

## Ideogram 4 model

The model weights are not part of this extension. Ideogram 4 is provided under and subject to the Ideogram Non-Commercial Model Agreement. All rights reserved. Copyright Ideogram, Inc.

## Ideogram 4.6 dev model

The model weights are not part of this extension, and their agreement is separate from Ideogram 4's. Ideogram 4.6 is provided under and subject to the Ideogram Non-Commercial Model Agreement available at https://github.com/ideogram-oss/ideogram4.6/blob/main/model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL. All rights reserved. Copyright © Ideogram, Inc.

This extension is an unofficial community project. It is not affiliated with, sponsored by or endorsed by Ideogram, and it is not approved or validated by Ideogram.
