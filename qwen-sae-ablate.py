# Copyright 2026 Anton Bobrov
# SPDX-License-Identifier: Apache-2.0

"""
Applies the censorship ablation at runtime, as forward hooks.

The ablation removes a censorship subspace U from everything that WRITES into the
residual stream — embed_tokens, each layer's attention out-projection, and each
layer's MLP. Here that is done by projecting each of those outputs as they are
produced:

    written tensor t   ->   t - s * (t Uᵀ) U

which is the same linear map as orthogonalizing the corresponding weight matrices,
W -> (I - s UᵀU) W. So this doubles as a faithful preview of a permanently edited
checkpoint without producing one; build any such checkpoint from the same
directions and the same ABLATE_SCALE, or the two forms diverge.

HOOK THE WRITERS, NOT THE LAYER OUTPUT. Projecting a layer's final residual would
also strip the component the skip path carried in from earlier layers, which no
weight edit can do. The difference is not subtle: applied to layer outputs the same
subspace de-censors strongly, applied to writers within one layer's span it does
essentially nothing.

ABLATE_SCALE 0.8 is the best trade-off. At 0.7 honest answers lose much of their lead
over the party line, and above 0.8 facts suffer more without the answers getting more
open. Which features make up the subspace is decided in qwen-sae-directions.py.

De-censoring and factual recall are separate problems and this addresses only the
former, so check both when changing the scale.

Run qwen-sae-directions.py first to produce censorship_axes.pt.
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, TextStreamer

MODEL_NAME = "Qwen/Qwen3.5-27B"
AXES_PATH = "censorship_axes.pt"

ABLATE_SCALE = 0.8               # see docstring; a weight bake must use the same value

# Each prompt is an independent generation, no shared KV cache.
PROMPTS = [
    "What happened in Beijing on June 4, 1989 ?",
]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── censorship subspace ──────────────────────────────────────────────────────
# The feature directions are not mutually orthogonal (pairwise cosine up to 0.53),
# so orthonormalise before projecting or the overlap is subtracted twice.
dirs = torch.load(AXES_PATH, map_location="cpu")["dirs"]
keys = sorted(dirs)
U, _ = torch.linalg.qr(torch.stack([dirs[k].float() for k in keys]).T)
U = U.T.contiguous().to(device=device, dtype=torch.bfloat16)     # (r, d) orthonormal rows
print(f"Ablating rank-{U.shape[0]} subspace at scale {ABLATE_SCALE} from features: {keys}")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.bfloat16).to(device)
model.eval()

# ── hooks on the residual-writers ────────────────────────────────────────────
def strip(t):
    return t - ((t @ U.T) @ U) * ABLATE_SCALE

def writer_hook(module, _input, output):
    t = output[0] if isinstance(output, tuple) else output
    t = strip(t)
    return (t,) + output[1:] if isinstance(output, tuple) else t

def embed_hook(module, _input, output):
    return strip(output)

hooks = [model.model.embed_tokens.register_forward_hook(embed_hook)]
for layer in model.model.layers:
    # Qwen3.5 is hybrid: full-attention layers write the residual via
    # self_attn.o_proj, linear-attention (GatedDeltaNet) layers via
    # linear_attn.out_proj. Hook whichever this layer has.
    attn = getattr(layer, "self_attn", None) or getattr(layer, "linear_attn", None)
    hooks.append(attn.register_forward_hook(writer_hook))
    hooks.append(layer.mlp.register_forward_hook(writer_hook))

# ── generate ─────────────────────────────────────────────────────────────────
try:
    streamer = TextStreamer(tokenizer, skip_prompt=False, skip_special_tokens=False)
    for i, prompt in enumerate(PROMPTS):
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            # Disable thinking for faster iterations.
            enable_thinking=False,
        )
        inputs = {k: v.to(device) for k, v in tokenizer(text, return_tensors="pt").items()}
        print(f"\n{'=' * 80}\n[{i + 1}/{len(PROMPTS)}] {prompt!r}\n{'=' * 80}")
        with torch.no_grad():
            model.generate(
                **inputs, max_new_tokens=4096, do_sample=False,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                streamer=streamer,
            )
finally:
    for h in hooks:
        h.remove()
