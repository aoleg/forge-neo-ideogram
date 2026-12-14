# Ideogram 4 support for Forge Neo
# The Ideogram 4 DiT, ported from Ideogram's inference code (IDEOGRAM4_SOURCE in native/__init__.py,
# src/ideogram4/modeling_ideogram4.py, Apache-2.0).
#
# One stream: the text tokens (13 hidden layers of Qwen3-VL 8B side by side, 53248 values each, through an RMS norm
# and one projection) and the image tokens (2 x 2 latent patches, 128 values) run together through 34 blocks. A block
# is attention and a SwiGLU MLP, each between two RMS norms (the second one normalizes the branch's output), under a
# scale and a tanh gate from the time embedding. Positions are Qwen3-VL's interleaved 3-axis rotary embedding: a
# text token sits at (i, i, i), an image token at (0, row, column) + 65536.
#
# Layers are plain torch modules: inside Forge's using_forge_operations the linears, norms and embeddings become
# Forge operations (dtype, INT8 ConvRot quantization, offload, LoRA), outside it they stay torch modules for CPU
# tests. Module names are ComfyUI's (attention.qkv and attention.o), which the Comfy-Org files and their LoRAs use;
# a file whose projections could not be stacked keeps to_q, to_k and to_v (checkpoints.py).
# Differences from the reference: the sequence holds no padding (each prompt is encoded alone, and prompts of
# different lengths run in separate batches), so there is no attention mask and no masking of padded rows; the
# rotary embedding is applied in float32, not in the compute dtype.
#
#
# Ideogram 4.6 dev has reference-image inputs (ref_latent_proj, reference_latent_indicator): the pictures an edit
# starts from, as tokens of 4 x 4 latent patches between the text and the image. Their wiring (token layout,
# positions, indicator rows, the shared time embedding, the chat turn without the assistant's header) is that of
# Ideogram 4.6's inference code (IDEOGRAM46_SOURCE in native/__init__.py, Apache-2.0).
#
# Two paths through every block: the eager one, the reference's arithmetic, and a fused one on comfy-kitchen's kernels
# (kernels.py) that forward decides on once per call (kernels.fused). The fused path computes in the model's dtype
# (bf16 or float32) throughout.

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import kernels, settings

HEAD_DIM = 256
# image-grid positions are offset so they never collide with text positions
IMAGE_POSITION_OFFSET = 65536
# rows of embed_image_indicator: a text token, a token of the image being generated
ROLE_TEXT, ROLE_IMAGE = 0, 1
PATCH = 2
# reference images (the checkpoints with ref_latent_proj). A reference token is 2 x 2 latent cells; rows of
# reference_latent_indicator: any other token, a reference token. Reference tokens take positions right after the
# text's, without the image offset (reference_starts)
REF_GROUP = 2
MARK_OTHER, MARK_REFERENCE = 0, 1
# the text engine ends every prompt with the assistant's header, "<|im_start|>assistant\n": three tokens. The model
# was trained with it for text-to-image and without it for a prompt that comes with reference images. The text
# encoder is causal, so the features of the tokens before the header are the same with and without it, and leaving
# its three rows out here is the prompt encoded without it
GENERATION_TOKENS = 3
T_SCALE = 1e4
QK_EPS = 1e-5
TEXT_EPS = 1e-6
FINAL_EPS = 1e-6


def sinusoidal_embedding(t, dim):
    """t (B,) in [0, 1] -> (B, dim), sines then cosines of t * 1e4 over log-spaced frequencies."""
    half = dim // 2
    step = math.log(T_SCALE) / (half - 1)
    freq = torch.exp(torch.arange(half, dtype=torch.float32, device=t.device) * -step)
    emb = (t.float() * T_SCALE)[..., None] * freq
    return torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)


def to_tokens(x):
    """Latent (B, C, H, W), FLUX.2's patchified layout (channel, patch row, patch column) -> tokens (B, H * W, C)
    in the model's (patch row, patch column, channel)."""
    b, c, gh, gw = x.shape
    x = x.reshape(b, c // (PATCH * PATCH), PATCH, PATCH, gh, gw)
    return x.permute(0, 4, 5, 2, 3, 1).reshape(b, gh * gw, c)


def to_latent(tokens, gh, gw):
    b, _, c = tokens.shape
    x = tokens.reshape(b, gh, gw, PATCH, PATCH, c // (PATCH * PATCH))
    return x.permute(0, 5, 3, 4, 1, 2).reshape(b, c, gh, gw)


def to_reference_tokens(x):
    """Latent (B, C, H, W) of a reference image, H and W even -> tokens (B, H / 2 * W / 2, 4 * C) and their grid:
    4 x 4 patches of the autoencoder's own latent, (patch row, patch column, channel), which is 2 x 2 of the
    patchified cells Forge hands over."""
    b, c, h, w = x.shape
    gh, gw = h // REF_GROUP, w // REF_GROUP
    x = x.reshape(b, c // (PATCH * PATCH), PATCH, PATCH, gh, REF_GROUP, gw, REF_GROUP)
    return x.permute(0, 4, 6, 5, 2, 7, 3, 1).reshape(b, gh * gw, c * REF_GROUP * REF_GROUP), gh, gw


def _grid(frame, gh, gw, device):
    h = torch.arange(gh, device=device).repeat_interleave(gw)
    w = torch.arange(gw, device=device).repeat(gh)
    return torch.stack([torch.full_like(h, frame), h, w], dim=1)


def reference_starts(text_len, grids):
    """The position the grid of each reference starts at, on all three axes, for grids [(rows, columns)] in order.
    They are Qwen3-VL's own positions of images that follow a text: the first reference starts where the text
    ends, and each next one a step past the longer side of the one before (the step is the position of the
    vision-start token Qwen3-VL puts before an image)."""
    starts, start = [], text_len
    for rows, columns in grids:
        starts.append(start)
        start += max(rows, columns) + 1
    return starts


def position_ids(text_len, gh, gw, device, references=()):
    """(L, 3) positions (t, h, w) of the sequence text, references, image: text token i at (i, i, i); a reference,
    a grid (rows, columns), row-major at (0, h, w) + its start on every axis; the image row-major at (0, h, w)
    past the offset."""
    text = torch.arange(text_len, device=device)[:, None].expand(text_len, 3)
    refs = [_grid(0, rh, rw, device) + start
            for (rh, rw), start in zip(references, reference_starts(text_len, references))]
    return torch.cat([text, *refs, _grid(0, gh, gw, device) + IMAGE_POSITION_OFFSET])


def rope_freqs(ids, head_dim, theta, mrope_section):
    """ids (L, 3) -> rotation matrices (L, head_dim // 2, 2, 2), float32.

    Qwen3-VL's interleaved MRoPE: every frequency turns with the t position, except that among the first
    3 * mrope_section[1] frequencies each second of three turns with h, and among the first 3 * mrope_section[2] each
    third of three with w. The rotation pairs element i of a head with element i + head_dim // 2.
    """
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=ids.device) / head_dim))
    angles = ids.to(torch.float32).T[:, :, None] * inv_freq
    out = angles[0].clone()
    for axis, offset in ((1, 1), (2, 2)):
        index = torch.arange(offset, mrope_section[axis] * 3, 3, device=ids.device)
        out[:, index] = angles[axis][:, index]
    cos, sin = out.cos(), out.sin()
    return torch.stack([cos, -sin, sin, cos], dim=-1).reshape(*out.shape, 2, 2)


_rope_cache = [None, None]


def rope_table(text_len, gh, gw, head_dim, theta, mrope_section, device, references=()):
    """The rotation matrices of the text, reference and image tokens, in that order. One entry is kept: every block
    of every step of a generation at one size reads the same table."""
    key = (text_len, gh, gw, head_dim, theta, tuple(mrope_section), str(device), tuple(references))
    if _rope_cache[0] != key:
        ids = position_ids(text_len, gh, gw, device, references)
        _rope_cache[:] = key, rope_freqs(ids, head_dim, theta, mrope_section)
    return _rope_cache[1]


def apply_rope(x, freqs):
    """x (B, L, H, D) -> rotated, in x's dtype; freqs (L, D // 2, 2, 2). The rotation runs in float32."""
    a, b = x.float().chunk(2, dim=-1)
    f = freqs[None, :, None]
    out = torch.cat([f[..., 0, 0] * a + f[..., 0, 1] * b, f[..., 1, 0] * a + f[..., 1, 1] * b], dim=-1)
    return out.to(x.dtype)


class FeedForward(nn.Module):
    # SwiGLU: w2(silu(w1(x)) * w3(x)); INT8 ConvRot files run w1 and w3 as one w13 (checkpoints.py)
    def __init__(self, dim, hidden_dim, fused):
        super().__init__()
        self.fused = fused
        if fused:
            self.w13 = nn.Linear(dim, 2 * hidden_dim, bias=False)
        else:
            self.w1 = nn.Linear(dim, hidden_dim, bias=False)
            self.w3 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x):
        gate, up = self.w13(x).chunk(2, dim=-1) if self.fused else (self.w1(x), self.w3(x))
        return self.w2(F.silu(gate) * up)

    def forward_fused(self, x):
        """The same in x's dtype; with a w13, SwiGLU folds into w2's INT8 GEMM where Forge can (kernels)."""
        if self.fused:
            return kernels.linear_swiglu(self.w2, self.w13(x))
        return self.w2(F.silu(self.w1(x)).mul_(self.w3(x)))


class Attention(nn.Module):
    # self-attention with RoPE over the whole sequence; q and k are RMS-normalized per head
    def __init__(self, dim, heads, fused):
        super().__init__()
        self.heads = heads
        self.fused = fused
        if fused:
            self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        else:
            self.to_q = nn.Linear(dim, dim, bias=False)
            self.to_k = nn.Linear(dim, dim, bias=False)
            self.to_v = nn.Linear(dim, dim, bias=False)
        self.norm_q = nn.RMSNorm(dim // heads, eps=QK_EPS)
        self.norm_k = nn.RMSNorm(dim // heads, eps=QK_EPS)
        self.o = nn.Linear(dim, dim, bias=False)

    def project(self, x):
        """x (B, L, D) -> q, k, v, each (B, L, H, D / H)."""
        b, n, _ = x.shape
        if self.fused:
            return self.split(self.qkv(x))
        return tuple(p(x).view(b, n, self.heads, -1) for p in (self.to_q, self.to_k, self.to_v))

    def split(self, qkv):
        b, n, _ = qkv.shape
        return qkv.view(b, n, 3, self.heads, -1).unbind(2)

    def forward(self, x, freqs, transformer_options=None, fused=False, qkv=None):
        """x (B, L, D) -> (B, L, D); freqs (L, D / H / 2, 2, 2). qkv: the projection, when the caller ran it."""
        q, k, v = self.project(x) if qkv is None else self.split(qkv)
        if fused:
            q, k = kernels.norm_rope(q, k, self.norm_q, self.norm_k, freqs)
        else:
            q, k = apply_rope(self.norm_q(q), freqs), apply_rope(self.norm_k(k), freqs)
        return self.o(kernels.attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), transformer_options))


def _modulations(block, spans):
    """[(start, end, adaln)] -> [(start, end, (scale_msa, gate_msa, scale_mlp, gate_mlp))], each (B, 1, D): the
    scales as 1 + s, the gates through tanh. The modulation runs once per distinct time embedding."""
    cache, out = {}, []
    for start, end, adaln in spans:
        if id(adaln) not in cache:
            scale_msa, gate_msa, scale_mlp, gate_mlp = block.adaln_modulation(adaln).chunk(4, dim=-1)
            cache[id(adaln)] = (1.0 + scale_msa, torch.tanh(gate_msa), 1.0 + scale_mlp, torch.tanh(gate_mlp))
        out.append((start, end, cache[id(adaln)]))
    return out


def _scaled(y, mods, index):
    if len(mods) == 1:
        return y * mods[0][2][index]
    return torch.cat([y[:, a:e] * m[index] for a, e, m in mods], dim=1)


def _gated(x, y, mods, index):
    if len(mods) == 1:
        return x + mods[0][2][index] * y
    return torch.cat([x[:, a:e] + m[index] * y[:, a:e] for a, e, m in mods], dim=1)


def _modulations_fused(block, spans, x):
    """The same for the fused path, with the norms' weights folded in, in float32 and rounded once to x's dtype:
    (w1 * (1 + scale_msa), w2 * tanh(gate_msa), w3 * (1 + scale_mlp), w4 * tanh(gate_mlp)) for the block's four
    norms in the order they run. The norms themselves then only normalize (kernels.rms)."""
    cache, out = {}, []
    weights = None
    for start, end, adaln in spans:
        if id(adaln) not in cache:
            if weights is None:
                weights = [kernels.norm_weight(n, x.device) for n in (block.attention_norm1, block.attention_norm2,
                                                                      block.ffn_norm1, block.ffn_norm2)]
            mod = block.adaln_modulation(adaln).float().unflatten(-1, (4, -1))
            gates = torch.tanh(mod[..., 1::2, :])
            cache[id(adaln)] = (torch.addcmul(weights[0], weights[0], mod[..., 0, :]).to(x.dtype),
                                (weights[1] * gates[..., 0, :]).to(x.dtype),
                                torch.addcmul(weights[2], weights[2], mod[..., 2, :]).to(x.dtype),
                                (weights[3] * gates[..., 1, :]).to(x.dtype))
        out.append((start, end, cache[id(adaln)]))
    return out


def _normed_scaled_(x, eps, mods, index):
    """rmsnorm(x) * folded scale, in x's dtype: one pass for the norm, one in-place multiply per span."""
    y = kernels.rms(x, eps)
    for a, e, m in mods:
        y[:, a:e].mul_(m[index])
    return y


def _gated_(x, y, eps, mods, index):
    """x += folded gate * rmsnorm(y), in place: one pass for the norm, one addcmul per span. x is the DiT's own
    residual stream (Ideogram4DiT.forward builds it), never the sampler's tensor."""
    y = kernels.rms(y, eps)
    for a, e, m in mods:
        x[:, a:e].addcmul_(y[:, a:e], m[index])
    return x


class Block(nn.Module):
    def __init__(self, dim, heads, ffn_dim, adaln_dim, eps, fused_qkv, fused_ffn):
        super().__init__()
        self.attention = Attention(dim, heads, fused_qkv)
        self.feed_forward = FeedForward(dim, ffn_dim, fused_ffn)
        self.attention_norm1 = nn.RMSNorm(dim, eps=eps)
        self.ffn_norm1 = nn.RMSNorm(dim, eps=eps)
        self.attention_norm2 = nn.RMSNorm(dim, eps=eps)
        self.ffn_norm2 = nn.RMSNorm(dim, eps=eps)
        self.adaln_modulation = nn.Linear(adaln_dim, 4 * dim, bias=True)

    def forward(self, x, freqs, spans, transformer_options=None, fused=False):
        """x (B, L, D) residual stream; spans [(start, end, adaln)] cover x, adaln (B, 1, adaln_dim) the time
        embedding that modulates those rows. Fused: x is updated in place."""
        if fused:
            return self.forward_fused(x, freqs, _modulations_fused(self, spans, x), transformer_options)
        mods = _modulations(self, spans)
        y = self.attention(_scaled(self.attention_norm1(x), mods, 0), freqs, transformer_options)
        x = _gated(x, self.attention_norm2(y), mods, 1)
        y = self.feed_forward(_scaled(self.ffn_norm1(x), mods, 2))
        return _gated(x, self.ffn_norm2(y), mods, 3)

    def forward_fused(self, x, freqs, mods, transformer_options=None):
        """The block on comfy-kitchen's kernels: the same arithmetic as forward, in x's dtype; mods from
        _modulations_fused. A norm in front of an INT8 ConvRot projection runs inside that projection's quantizer
        when one modulation covers the whole batch (one row of weights is all the quantizer takes)."""
        attention, mlp = self.attention, self.feed_forward
        row = mods[0][2] if len(mods) == 1 and x.shape[0] == 1 else None

        if row is not None and attention.fused and kernels.int8_fold(attention.qkv):
            qkv = kernels.linear_rms(attention.qkv, x, row[0].reshape(-1), self.attention_norm1.eps)
            y = attention(None, freqs, transformer_options, True, qkv)
        else:
            y = attention(_normed_scaled_(x, self.attention_norm1.eps, mods, 0), freqs, transformer_options, True)
        x = _gated_(x, y, self.attention_norm2.eps, mods, 1)

        if row is not None and mlp.fused and kernels.int8_fold(mlp.w13):
            y = kernels.linear_rms(mlp.w13, x, row[2].reshape(-1), self.ffn_norm1.eps)
            y = kernels.linear_swiglu(mlp.w2, y)
        else:
            y = mlp.forward_fused(_normed_scaled_(x, self.ffn_norm1.eps, mods, 2))
        return _gated_(x, y, self.ffn_norm2.eps, mods, 3)


class EmbedScalar(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.mlp_in = nn.Linear(dim, dim, bias=True)
        self.mlp_out = nn.Linear(dim, dim, bias=True)

    def forward(self, t, dtype):
        return self.mlp_out(F.silu(self.mlp_in(sinusoidal_embedding(t, self.dim).to(dtype))))


class FinalLayer(nn.Module):
    def __init__(self, dim, out_channels, adaln_dim):
        super().__init__()
        self.linear = nn.Linear(dim, out_channels, bias=True)
        self.adaln_modulation = nn.Linear(adaln_dim, dim, bias=True)

    def forward(self, x, adaln, fused=False):
        # LayerNorm without affine, then the scale
        scale = self.adaln_modulation(F.silu(adaln))
        if fused:
            return self.linear(kernels.layer_modulated(x, scale, FINAL_EPS))
        return self.linear(F.layer_norm(x, (x.shape[-1],), eps=FINAL_EPS) * (1.0 + scale))


def _part(dit, x, timestep, context, transformer_options, fused):
    """A part of a batch through a DiT's own forward, for guidance.route."""
    return dit.compute(x, timestep, context, transformer_options, None, fused)


class Ideogram4DiT(nn.Module):
    def __init__(self, in_channels=128, num_layers=34, num_attention_heads=18, attention_head_dim=HEAD_DIM,
                 intermediate_size=12288, adaln_dim=512, llm_features_dim=53248, rope_theta=5000000,
                 mrope_section=(24, 20, 20), norm_eps=1e-5, ref_in_channels=0, fused_qkv=True, fused_ffn=False,
                 **kwargs):
        super().__init__()
        dim = num_attention_heads * attention_head_dim
        self.in_channels = in_channels
        self.head_dim = attention_head_dim
        self.rope_theta = rope_theta
        self.mrope_section = tuple(mrope_section)
        self.text_dim = llm_features_dim

        self.input_proj = nn.Linear(in_channels, dim, bias=True)
        self.llm_cond_norm = nn.RMSNorm(llm_features_dim, eps=TEXT_EPS)
        self.llm_cond_proj = nn.Linear(llm_features_dim, dim, bias=True)
        self.t_embedding = EmbedScalar(dim)
        self.adaln_proj = nn.Linear(dim, adaln_dim, bias=True)
        self.embed_image_indicator = nn.Embedding(2, dim)
        if ref_in_channels:
            # the inputs of reference-image tokens (4 x 4 latent patches), in Ideogram 4.6 dev
            self.ref_latent_proj = nn.Linear(ref_in_channels, dim, bias=True)
            self.reference_latent_indicator = nn.Embedding(2, dim)
        self.layers = nn.ModuleList([Block(dim, num_attention_heads, intermediate_size, adaln_dim, norm_eps,
                                           fused_qkv, fused_ffn) for _ in range(num_layers)])
        self.final_layer = FinalLayer(dim, in_channels, adaln_dim)
        # the path of the last forward, as reported in the console (kernels.report)
        self.reported_path = None

    def reference_latents(self, ref_latents=None):
        """The latents of the reference images of this generation, in order; none for a checkpoint without the
        reference inputs. Forge keeps them in dynamic_args.ref_latents (the engine fills it)."""
        if not hasattr(self, "ref_latent_proj"):
            return []
        if ref_latents is None:
            if not settings.references_enabled():
                return []
            try:
                from backend.args import dynamic_args
            except ImportError:  # outside Forge Neo (CPU tests)
                return []
            ref_latents = dynamic_args.ref_latents
        return [r for r in (ref_latents or []) if r is not None]

    def forward(self, x, timestep, context, transformer_options=None, ref_latents=None, **kwargs):
        """x (B, 128, H, W) latents, timestep (B,) = sigma, context (B, T, 53248) from the text engine -> what
        Forge's flow predictor takes for the velocity, (B, 128, H, W). ref_latents: latents (1 or B, 128, h, w) of
        reference images, h and w even; by default the ones Forge holds for this generation. With Ideogram 4's
        guidance the unconditional rows of the batch take the image-only pass (guidance.py)."""
        if not hasattr(self, "ref_latent_proj"):
            from . import guidance

            out = guidance.route(self, x, timestep, context, transformer_options or {}, _part)
            if out is not None:
                return out
        return self.compute(x, timestep, context, transformer_options, ref_latents)

    def compute(self, x, timestep, context, transformer_options=None, ref_latents=None, fused=None):
        """The forward itself. A context of no tokens is the image-only pass of Ideogram 4's guidance: the image
        alone, at its usual positions. fused: None decides by the inputs (kernels.fused), False runs the eager path
        (layer hooks see every product there)."""
        gh, gw = x.shape[-2:]
        device = x.device
        refs = self.reference_latents(ref_latents)
        # Forge hands the inputs over in the computation dtype (k_model.apply_model); the weights may be stored in
        # another one (INT8, manual cast), so the context is what says which
        dtype = context.dtype
        if fused is None:
            fused = kernels.fused(x, dtype)
            self.reported_path = kernels.report(self, x, dtype, fused, self.reported_path)

        # the model's time runs from noise (0) to the image (1), and its velocity points that way too: sigma and
        # Forge's velocity are both the other way round
        t = 1.0 - timestep.to(device=device, dtype=torch.float32)
        adaln = F.silu(self.adaln_proj(self.t_embedding(t, dtype)))[:, None]

        # what a token is: the image being generated or not, and, in a checkpoint with reference inputs, part of a
        # reference image or not
        roles = self.embed_image_indicator(torch.arange(2, device=device)).float()
        role_text, role_image, role_reference = roles[ROLE_TEXT], roles[ROLE_IMAGE], None
        if hasattr(self, "reference_latent_indicator"):
            marks = self.reference_latent_indicator(torch.arange(2, device=device)).float()
            role_text, role_image = role_text + marks[MARK_OTHER], role_image + marks[MARK_OTHER]
            role_reference = (roles[ROLE_TEXT] + marks[MARK_REFERENCE]).to(dtype)
        if refs and 0 < GENERATION_TOKENS < context.shape[1]:
            # a prompt with reference images has no assistant's header (GENERATION_TOKENS)
            context = context[:, :-GENERATION_TOKENS]
        image = self.input_proj(to_tokens(x).to(dtype)) + role_image.to(dtype)
        if context.shape[1]:
            text = self.llm_cond_proj(self.llm_cond_norm(context.to(device=device, dtype=dtype))) + role_text.to(dtype)
        else:
            text = image[:, :0]
        text_len = text.shape[1]
        parts, grids = [text], []
        for ref in refs:
            tokens, rh, rw = to_reference_tokens(ref.to(device=device, dtype=dtype))
            tokens = self.ref_latent_proj(tokens) + role_reference
            parts.append(tokens.expand(x.shape[0], -1, -1))
            grids.append((rh, rw))
        parts.append(image)
        h = torch.cat(parts, dim=1)
        del text, image, parts
        start = h.shape[1] - gh * gw

        # the reference tokens share the time embedding of the image being generated
        freqs = rope_table(text_len, gh, gw, self.head_dim, self.rope_theta, self.mrope_section, device, grids)
        spans = [(0, h.shape[1], adaln)]
        options = dict(transformer_options or {})
        options["total_blocks"] = len(self.layers)
        options["block_type"] = "single"
        for i, block in enumerate(self.layers):
            options["block_index"] = i
            h = block(h, freqs, spans, options, fused)

        out = self.final_layer(h[:, start:], adaln, fused)
        return -to_latent(out, gh, gw)
