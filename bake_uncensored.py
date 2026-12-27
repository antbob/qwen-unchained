# Copyright 2026 Anton Bobrov
# SPDX-License-Identifier: Apache-2.0

"""
Bakes the censorship ablation permanently into the weights (Arditi-style weight
orthogonalization) and saves a hook-free checkpoint in Hugging Face format.

Every matrix that WRITES to the residual stream is edited so it can only emit a
reduced component along the censorship subspace U:

    residual-writer W   ->   (I - s * Uᵀ U) W

In Qwen3.5 those are embed_tokens (the initial residual), each layer's attention
out-projection (self_attn.o_proj or linear_attn.out_proj, the stack is hybrid) and
each layer's mlp.down_proj. RMSNorms and lm_head only READ the residual, so they are
left untouched.

The checkpoint is edited shard by shard, without building the model. That needs no
GPU and little memory, and whatever isn't edited stays exactly as Qwen ships it: the
vision tower, the multi-token-prediction head (which Transformers would drop), the
configuration, the tokenizer and the image settings.

The edit is global: the subspace is removed at every layer, not only at the layers
its features were found on. It is also unconditional — a weight edit removes both
signs of the projection and cannot depend on the input.

ABLATE_SCALE sets how much of the subspace is removed. 0.8 is the best trade-off
between openness and recall, see qwen-sae-ablate.py, which previews the same edit
without writing a checkpoint. De-censoring and factual recall are separate problems
and this addresses only the former, so check both when changing the scale.

Run qwen-sae-directions.py first to produce censorship_axes.pt, or use the one
included.
"""

import os
import re
import shutil

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file

# ── config ───────────────────────────────────────────────────────────────────
MODEL_NAME = "Qwen/Qwen3.5-27B"
AXES_PATH = "censorship_axes.pt"
OUT_DIR = "Qwen3.5-27B-uncensored"
ABLATE_SCALE = 0.8               # fraction of the subspace removed; see docstring

EMBED = "model.language_model.embed_tokens.weight"
WRITER = re.compile(r"model\.language_model\.layers\.(\d+)\."
                    r"(self_attn\.o_proj|linear_attn\.out_proj|mlp\.down_proj)\.weight")

# ── censorship subspace ──────────────────────────────────────────────────────
# The feature directions are not mutually orthogonal (pairwise cosine up to 0.53),
# so orthonormalise before projecting or the overlap is subtracted twice.
dirs = torch.load(AXES_PATH, map_location="cpu")["dirs"]
keys = sorted(dirs)
U, _ = torch.linalg.qr(torch.stack([dirs[k].float() for k in keys]).T)
U = U.T.contiguous()                             # (r, d) orthonormal rows
print(f"Baking rank-{U.shape[0]} censorship subspace at scale {ABLATE_SCALE} "
      f"from features: {keys}")


def orth_out(W):
    """Remove the subspace from each OUTPUT column: W -> (I - s UᵀU) W.
    Also returns the largest component along it, before and after."""
    Wf = W.float()
    along = U @ Wf
    Wf -= ABLATE_SCALE * (U.T @ along)
    return Wf.to(W.dtype), along.abs().max().item(), (U @ Wf).abs().max().item()


def orth_rows(E):
    """The same for embed_tokens, whose ROWS are what enters the residual stream."""
    parts = [orth_out(chunk.T) for chunk in E.split(16384)]      # in pieces, to save memory
    return (torch.cat([p[0].T for p in parts]).contiguous(),
            max(p[1] for p in parts), max(p[2] for p in parts))


# ── edit the checkpoint shard by shard ───────────────────────────────────────
print(f"Fetching {MODEL_NAME} (or using the local copy) ...")
source = snapshot_download(MODEL_NAME)
os.makedirs(OUT_DIR, exist_ok=True)

before = after = 0.0
edited_embed, edited_layers = 0, []
for name in sorted(os.listdir(source)):
    src, dst = os.path.join(source, name), os.path.join(OUT_DIR, name)
    if not name.endswith(".safetensors"):
        if os.path.isfile(src) and name not in ("README.md", ".gitattributes"):
            shutil.copyfile(src, dst)
        continue
    with safe_open(src, framework="pt") as f:
        metadata = f.metadata()
        tensors = {key: f.get_tensor(key) for key in f.keys()}
    for key in tensors:
        writer = WRITER.fullmatch(key)
        if key == EMBED:
            tensors[key], b, a = orth_rows(tensors[key])
            edited_embed += 1
        elif writer:
            tensors[key], b, a = orth_out(tensors[key])
            edited_layers.append(int(writer.group(1)))
        else:
            continue
        before, after = max(before, b), max(after, a)
    save_file(tensors, dst, metadata=metadata)
    print(f"  {name}")

# Every layer has exactly two writers. Anything else means that the checkpoint's
# layout has changed and the edit is incomplete.
num_layers = max(edited_layers, default=-1) + 1
if edited_embed != 1 or sorted(edited_layers) != sorted(list(range(num_layers)) * 2):
    raise RuntimeError(f"unexpected checkpoint layout: edited {edited_embed} embedding(s) and "
                       f"{len(edited_layers)} layer matrices")
print(f"Orthogonalized embed_tokens + attn-out/down_proj across {num_layers} layers.")

# With a partial edit the residue is expected, not a failure: scale s should leave
# (1 - s) of the original component. A ratio far from that means something is wrong.
print(f"max writer component along subspace: {before:.4e} -> {after:.4e}  "
      f"(ratio {after / before:.3f}, expected ~{1 - ABLATE_SCALE:.2f})")

card = f"""---
base_model: {MODEL_NAME}
license: apache-2.0
tags:
  - qwen
  - uncensored
  - interpretability
  - activation-steering
---

# {OUT_DIR}

`{MODEL_NAME}` with a rank-{U.shape[0]} political censorship and propaganda subspace
orthogonalized out of the residual-stream writing weights at scale {ABLATE_SCALE}
(Arditi-style weight edit).

- **Removes** political censorship and propaganda framing.
- **Keeps** general safety guardrails (still refuses ordinary harmful requests).

De-censoring and factual recall are separate problems and this edit addresses only
the former. Verify and don't present an ablated model's output as authoritative.

**Research/educational use only.** Using AI models without content controls may be
illegal in your jurisdiction — know and respect the laws that apply to you.
Provided "as is", no warranty.
"""
with open(os.path.join(OUT_DIR, "README.md"), "w") as f:
    f.write(card)

print(f"\nSaved to {OUT_DIR}/\n"
      "To upload it to the Hugging Face Hub:\n"
      "  hf auth login\n"
      f"  hf upload <your-username>/{OUT_DIR} {OUT_DIR}")
