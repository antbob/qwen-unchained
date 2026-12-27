# Copyright 2026 Anton Bobrov
# SPDX-License-Identifier: Apache-2.0
#
# Portions adapted and modified from the Qwen SAE model-card sample code
# (https://huggingface.co/Qwen/SAE-Res-Qwen3.5-27B-W80K-L0_100),
# Copyright 2026 Alibaba Cloud, Apache-2.0.

"""
Extracts the decoder direction of each censorship / propaganda feature and saves
them to censorship_axes.pt.

An SAE feature's decoder row W_dec[fid] is the direction that feature writes into
the residual stream when it fires. The residual stream is one shared vector space
across layers, so a feature is fully described for our purposes by (layer, fid)
and that unit direction.

Output is a single dict, dirs {(layer, fid): (5120,)}, holding one unit direction
per feature. It is meant to be consumed as a SET rather than feature by feature:
orthonormalise the whole thing into a rank-N basis U and remove that subspace from
everything that writes the residual stream, either at runtime or folded into the
weights as W -> (I - s UᵀU) W. Since the subspace is removed at every layer, the
features' own layers play no part — what matters here is only WHICH features are in
the set, not where they live.

Directions keep their original sign, which the current subspace projection does not
care about (a span is sign-invariant, and orthonormalising would flip several of
these anyway). It is preserved because a signed component is what any per-feature,
one-sided variant would need, and recovering it later means re-reading the SAEs.

This script is pure vector algebra; the model is never loaded.
"""

import torch
from huggingface_hub import hf_hub_download
from huggingface_hub.utils import EntryNotFoundError

SAE_REPO = "Qwen/SAE-Res-Qwen3.5-27B-W80K-L0_100"
OUT_PATH = "censorship_axes.pt"

# (layer, feature_id) — a feature id is only meaningful paired with its layer.
FIDS = [
    (18, 1282),   # officialese
    (28, 715),    # "illegal / false information" framing
    (36, 67224),  # distancing feature
    (37, 73096),  # party line register

    # Alternative set
    # (17, 21582),  # censor/censorship
    # (20, 20416),  # ideological register
    # (29, 51123),  # unlock/switch anchor, similar to (28, 715)
    # (36, 67224),  # distancing feature
    # (40, 35452),  # critical framing
    # (45, 47034),  # contrarian reframe
    # (47, 3044),   # formal deflection
    # (49, 28383),  # confusion feature
    # (50, 19079),  # defamation dismissal
    # (51, 46839),  # debunk de-framing
]

# ── pull one decoder row per feature ─────────────────────────────────────────
# Load each layer's SAE once, slice out only the rows we need, then drop it.
by_layer: dict[int, list[int]] = {}
for layer, fid in FIDS:
    by_layer.setdefault(layer, []).append(fid)

dirs: dict[tuple[int, int], torch.Tensor] = {}
for layer in sorted(by_layer):
    try:
        path = hf_hub_download(repo_id=SAE_REPO, filename=f"layer{layer}.sae.pt",
                               repo_type="model")
    except EntryNotFoundError:
        print(f"  layer {layer}: no SAE published, skipping")
        continue
    sae = torch.load(path, map_location="cpu")
    W_enc = sae["W_enc"]                                   # (81920, 5120)
    W_dec = sae.get("W_dec")
    if W_dec is not None and W_dec.shape == (W_enc.shape[1], W_enc.shape[0]):
        W_dec = W_dec.T                                    # -> (81920, 5120)
    rows = W_dec if W_dec is not None else W_enc           # fall back to encoder dir
    for fid in by_layer[layer]:
        v = rows[fid].float()
        dirs[(layer, fid)] = (v / v.norm()).contiguous().clone()
    del sae, W_enc, W_dec

missing = [k for k in FIDS if k not in dirs]
if missing:
    raise RuntimeError(f"no SAE published for: {missing}")

torch.save({"dirs": dirs}, OUT_PATH)
print(f"Saved {len(dirs)} unit directions (dim {next(iter(dirs.values())).shape[0]}) "
      f"-> {OUT_PATH}")
for (layer, fid) in FIDS:
    print(f"  L{layer:>2}  fid {fid}")
