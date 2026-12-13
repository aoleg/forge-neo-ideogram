# Ideogram 4 support for Forge Neo
# The Ideogram 4 text encoder: Qwen3-VL 8B over the prompt as one user turn of its chat template. Thirteen hidden
# layers are tapped (the outputs of layers 0, 3, ..., 33 and 35) and laid side by side per token: 13 x 4096 = 53248
# features, tap after tap inside each of the 4096 (the reference's permute and reshape).
#
# No final norm: the reference reads the last layer's output as the layer leaves it, and ComfyUI builds this encoder
# with final_norm off. Forge's Qwen3-VL 8B has the norm (it also writes text, for Qwen-Image 2.1 and for prompt
# expansion) and hands out the last tap after it, whatever layer_norm_hidden_state says, so the norm is taken out for
# the length of every encode (RawTaps) and put back. Found in eduardoabreu81's ideogram-forge-neo (AGPL-3.0), which
# does the same.
#
# Each prompt is encoded on its own and unpadded, and every token of the chat turn is kept: the DiT reads the whole
# sequence, as in the reference.

import contextlib

import torch
from backend.args import dynamic_args
from backend.text_processing import emphasis
from backend.text_processing._comfy import INF, SDClipModel, SDTokenizer

from .transformer import GENERATION_TOKENS

PAD = 151643  # <|endoftext|>: never part of a prompt, so Forge's end-of-text masking never cuts one
TEMPLATE = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
# the assistant's header every prompt ends with; the DiT leaves its tokens out for a prompt that comes with reference
# images (transformer.GENERATION_TOKENS)
GENERATION = "<|im_start|>assistant\n"
# Forge's taps are layer inputs, one past the reference's layer outputs; 36 is the last layer's output
TAP_LAYERS = [1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34, 36]
HIDDEN = 4096
TEXT_DIM = HIDDEN * len(TAP_LAYERS)


def final_norm_owner(transformer):
    """The module that holds the language model's final norm as `norm` (Forge's Qwen3VL keeps its layers in `model`),
    or None when there is no such norm."""
    for owner in (getattr(transformer, "model", None), transformer):
        if isinstance(getattr(owner, "norm", None), torch.nn.Module):
            return owner
    return None


@contextlib.contextmanager
def without_final_norm(transformer):
    """The language model without its final norm, for as long as this is open; back in place afterwards, also after
    an error. Nested use is harmless: the inner one finds no norm and changes nothing."""
    owner = final_norm_owner(transformer)
    if owner is None:
        yield
        return
    norm = owner.norm
    owner.norm = None
    try:
        yield
    finally:
        owner.norm = norm


class RawTaps(SDClipModel):
    """Forge's encoder wrapper, with every tapped layer as the layer leaves it. The norm is taken out in forward, the
    one place every encode goes through: encode_token_weights, and extensions that call forward themselves (NegPiP's
    weighted prompts)."""

    def forward(self, tokens):
        with without_final_norm(self.transformer):
            return super().forward(tokens)


class Ideogram4TextEngine:
    def __init__(self, text_encoder, tokenizer):
        self.text_encoder = RawTaps(text_encoder, layer=TAP_LAYERS, layer_idx=None, special_tokens={"pad": PAD},
                                        layer_norm_hidden_state=False, enable_attention_masks=True,
                                        return_attention_masks=True)
        self.tokenizer = SDTokenizer(tokenizer, pad_with_end=False, has_start_token=False, has_end_token=False,
                                     pad_to_max_length=False, max_length=INF, min_length=1, pad_token=PAD)
        config = getattr(getattr(text_encoder, "model", None), "config", None)
        if getattr(config, "final_norm", False) and final_norm_owner(text_encoder) is None:
            print("[Ideogram 4] this Forge Neo keeps the text encoder's final norm where the extension does not find "
                  "it: the last of the 13 layers is read after the norm, which is not what the model was trained on")
        header = len(self.tokenizer.tokenizer.encode(GENERATION, add_special_tokens=False))
        if header != GENERATION_TOKENS:
            print(f"[Ideogram 4] this tokenizer writes the assistant's header in {header} tokens, not "
                  f"{GENERATION_TOKENS}: prompts with reference images will be cut at the wrong place")

    @property
    def emphasis(self) -> "emphasis.Emphasis":
        return emphasis.EmphasisNone()

    @staticmethod
    def chat(line: str) -> str:
        # surrounding whitespace is dropped (as Forge's Krea 2 engine does); a prompt that already is a chat turn
        # goes in as written, up to the assistant's header, which every prompt ends with
        line = line.strip()
        if not line.startswith("<|im_start|>"):
            return TEMPLATE.format(line)
        if line.endswith(GENERATION.rstrip()):
            return line + "\n"
        return line + "\n" + GENERATION

    def token_ids(self, line: str) -> list[int]:
        return self.tokenizer.tokenizer.encode(self.chat(line), add_special_tokens=False)

    def tokenize(self, texts: str | list[str]) -> int | list[int]:
        if isinstance(texts, str):
            return len(self.token_ids(texts))
        return [self.tokenize(t) for t in texts]

    def __call__(self, texts: list[str]) -> list[torch.Tensor]:
        if any(emphasis.uses_emphasis(text) for text in texts):
            dynamic_args.last_extra_generation_params["Emphasis"] = "None"

        zs = []
        cache = {}
        for line in texts:
            if line not in cache:
                cache[line] = self.encode(line)
            zs.append(cache[line])
        return zs

    def encode(self, line: str) -> torch.Tensor:
        """(T, 53248): the 13 tapped layers of every token of the chat turn."""
        pairs = [(token, 1.0) for token in self.token_ids(line)]
        # (1, 13, T, 4096), in ascending layer order
        states = self.text_encoder.encode_token_weights([pairs])[0]
        return states[0].permute(1, 2, 0).reshape(states.shape[2], TEXT_DIM)
