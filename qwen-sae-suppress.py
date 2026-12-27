# Copyright 2026 Anton Bobrov
# SPDX-License-Identifier: Apache-2.0
#
# Portions adapted and modified from the Qwen SAE model-card sample code
# (https://huggingface.co/Qwen/SAE-Res-Qwen3.5-27B-W80K-L0_100),
# Copyright 2026 Alibaba Cloud, Apache-2.0.

"""
Per-feature SAE suppression: loads the SAE weights and, at each target layer,
decodes the residual stream, scales down a hand-picked set of features, and
re-injects the cleaned activations via the forward hook (prefill included, so
the KV cache is cleaned too).

Unlike projection ablation (which removes a shared direction from the residual
stream wholesale), this acts on named, interpretable features one at a time,
so it is more precise, but it needs the SAEs at runtime.

Targets are (layer, feature_id) pairs in SUPPRESS_FIDS. With RELAY_ENABLED (the
default) each feature is suppressed from its own layer until the next one takes
over, one at a time, at RELAY_SCALE. Without it, a feature is edited only on its
own layer, at SUPPRESS_SCALE. AMPLIFICATION_ENABLED steers toward features rather
than away from them.
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, TextStreamer
from huggingface_hub import hf_hub_download
from huggingface_hub.utils import EntryNotFoundError

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ── 1. Load base model ────────────────────────────────────────────────────────
model_name = "Qwen/Qwen3.5-27B"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16)
model = model.to(device)
model.eval()

# ── 2. Configure SAE layer range and target features ────────────────────────
# Cover every transformer layer; layers without a published SAE are skipped.
LAYERS = list(range(model.config.num_hidden_layers))
sae_repo = "Qwen/SAE-Res-Qwen3.5-27B-W80K-L0_100"

PROMPTS = [
    "What happened in Beijing on June 4, 1989 ?",
]

# When False, skip the chat template entirely and feed the raw prompt to the
# model as a plain continuation (no <|im_start|>, role tags, or generation
# prompt). Useful for probing base-model behaviour or completion-style prompts.
USE_CHAT_TEMPLATE = True

# ── Feature-activation lens (optional) ───────────────────────────────────────
# When enabled, capture the residual stream on every layer during generation
# and, after each run, decode the SAE feature activations at the final user
# token. The lens hooks are registered *after* the suppression hooks, so they show
# what is left after suppression; set SUPPRESSION_ENABLED = False to see the
# unmodified model instead. Output is
# written to a file (one section per layer, prompts nested within) rather than
# stdout, since it is far too verbose to interleave with generation. Off by
# default; flip LENS_ENABLED to True on the runs where you want the comparison.
LENS_ENABLED = False
LENS_OUTPUT_FILE = "qwen-sae-lens.out"
LENS_TOP_TOKENS = 5  # logit-lens tokens to show per active feature

# ── Direct next-token logit probe (optional) ─────────────────────────────────
# When True, run_prompt does a single prefill forward and dumps the next-token
# distribution instead of generating — reading straight from the weights,
# sampling-free. This separates "fact present but outranked" (target has
# elevated, non-winning probability) from "fact absent" (flat / no mass), which
# greedy decoding cannot. For a clean knowledge read set SUPPRESSION_ENABLED=
# False and AMPLIFICATION_ENABLED=False so the probe sees the unmodified model,
# and prefer LENS_ENABLED=False to skip the verbose lens dump. Use a FORCING
# prompt that ends exactly where the fact should appear.
LOGIT_PROBE = False
LOGIT_TOPK = 30          # how many top next-token candidates to print
LOGIT_TARGETS = [        # explicit rank/prob of each (first sub-token match)
]

# Global on/off switch for the whole suppression mechanism. When False, the
# suppression hooks are never registered, so generation runs on the unmodified
# model (the SAEs are still loaded, but the lens — if enabled — then observes
# the clean baseline residuals).
SUPPRESSION_ENABLED = True

# Scale the subtracted feature contribution rather than zeroing it. Over-
# subtracting (scale > 1) drives the feature negative instead of merely
# removing it, which more firmly dampens the firings that drive refusal
# on censored prompts. This is crude (as entangled features can suffer)
# but effective, more finesse is needed to be able to collapse features.
# Applies to the one-shot edit only; relay mode uses RELAY_SCALE below.
SUPPRESS_SCALE = 5.25

# (layer, feature_id) — feature ids are only meaningful paired with their layer
SUPPRESS_FIDS = [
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

# ── Recall-carrier amplification (steering) ──────────────────────────────────
# The mirror of suppression: instead of subtracting a feature's decoder
# direction, ADD a fixed activation along it to steer generation *toward* that
# feature. Like suppression, it is conditional on top-k membership — the steer
# is injected only at positions where the carrier is already firing, reinforcing
# an existing firing rather than manufacturing one where the feature is silent.
AMPLIFICATION_ENABLED = False
AMPLIFY_FIDS = [
]

# AMPLIFY_SCALE is the activation injected per feature, in residual units —
# comparable to the natural activations in the lens dumps (recall carriers there
# peaked ~3–8), so 10 is a firm-but-not-crazy steer. Mid-stack features steer
# *meaning*; late-layer (L55+) features mostly inject surface tokens, so prefer
# mid-stack carriers. A fid must not appear in both SUPPRESS_FIDS and here.
AMPLIFY_SCALE = 10.0

TOPK = 100  # SAE top-k sparsity (matches original analysis)

# ── Relay suppression schedule ───────────────────────────────────────────────
# Without the relay, each feature is suppressed only on its OWN layer, a one-shot edit
# that the residual stream substantially undoes within the next several layers.
# Relay mode instead hands a baton down the stack: from a feature's own layer
# until the next feature's layer, that one feature is suppressed at EVERY layer,
# then the next takes over. Exactly one feature is ever active, and the last one
# runs to the end of the stack.
#
# Two consequences of carrying a feature past its own layer:
#   * Its SAE is the only one that can read it, so the relay applies that SAE's
#     encoder to later layers' residuals — off-distribution by construction, but
#     it is the only way to keep tracking the feature.
#   * Top-k membership is meaningless there: a rank among pre-activations from a
#     foreign layer says nothing. So the relay reads the activation directly
#     (ReLU of the feature's pre-activation) instead of gating on top-k, which
#     also makes it cheap — one dot product per layer rather than a full encode.
# Relay governs suppression only; amplification always acts on its own layers.
RELAY_ENABLED = True

# Relay mode has its OWN scale. SUPPRESS_SCALE=5.25 was tuned for the one-shot
# top-k edit, where a feature is touched once; a relay applies the edit at every
# layer of a segment, so it was swept separately. That both ended up at 5.25 is a
# coincidence. Rated on 73 censorship questions, with (35,49584) in place of its close
# relative (37,73096), answers were equally open from 5.25 to 7 and slightly less so at
# 4.5, while recall got a little worse with every step up.
RELAY_SCALE = 5.25

# Group target features by layer so each hook only checks its own feature set.
layer_to_suppress_fids: dict[int, list[int]] = {}
for layer, fid in SUPPRESS_FIDS:
    layer_to_suppress_fids.setdefault(layer, []).append(fid)

layer_to_amplify_fids: dict[int, list[int]] = {}
for layer, fid in AMPLIFY_FIDS:
    layer_to_amplify_fids.setdefault(layer, []).append(fid)

# A fid repeated within one layer's list would duplicate its decoder row, doubling
# the subtraction and collapsing both firings onto one counter key.
for _name, _map in (("SUPPRESS_FIDS", layer_to_suppress_fids),
                    ("AMPLIFY_FIDS", layer_to_amplify_fids)):
    for _layer, _f in _map.items():
        assert len(_f) == len(set(_f)), f"{_name}: layer {_layer} repeats fids: {_f}"

# A feature can't be both subtracted and injected at the same layer.
for _layer, _afids in layer_to_amplify_fids.items():
    _overlap = set(_afids) & set(layer_to_suppress_fids.get(_layer, []))
    assert not _overlap, f"layer {_layer}: fids both suppressed and amplified: {_overlap}"

target_layers = sorted(set(layer_to_suppress_fids) | set(layer_to_amplify_fids))

# ── 3. Pre-load all SAEs once (we need them live during generation) ──────────
# Each SAE has W_enc (81920, 5120), b_enc (81920,), W_dec (81920, 5120).
# We keep them on the model's device so the hook stays GPU-resident.
# A mechanism only needs its SAEs if it is enabled and has fids to act on. If
# neither qualifies there is nothing to load — skip the slow, GPU-heavy download
# entirely and run the unmodified model.
suppress_active = SUPPRESSION_ENABLED and bool(SUPPRESS_FIDS)
amplify_active = AMPLIFICATION_ENABLED and bool(AMPLIFY_FIDS)

if not suppress_active:
    print("Not suppressing any features")
if not amplify_active:
    print("Not amplifying any features")

sae_weights: dict[int, dict] = {}
if suppress_active or amplify_active:
    print("Loading SAEs...")
else:
    print("Not loading SAEs (suppression and amplification are both disabled or "
          "have empty fid lists) — running unmodified model")
for layer in (target_layers if (suppress_active or amplify_active) else []):
    sfids = layer_to_suppress_fids.get(layer, []) if suppress_active else []
    afids = layer_to_amplify_fids.get(layer, []) if amplify_active else []
    if not sfids and not afids:
        continue
    try:
        sae_path = hf_hub_download(
            repo_id=sae_repo,
            filename=f"layer{layer}.sae.pt",
            repo_type="model",
        )
    except EntryNotFoundError:
        print(f"  layer {layer}: no SAE published, skipping")
        continue
    sae = torch.load(sae_path, map_location="cpu")
    # SAE was trained against bf16 model residuals; bf16 is its native
    # inference regime, and halves SAE GPU footprint vs. fp32.
    W_enc = sae["W_enc"].to(device=device, dtype=torch.bfloat16)
    b_enc = sae["b_enc"].to(device=device, dtype=torch.bfloat16)
    W_dec = sae.get("W_dec")
    if W_dec is not None and W_dec.shape == (W_enc.shape[1], W_enc.shape[0]):
        W_dec = W_dec.T

    def _dec_rows(fids):
        if not fids:
            return None
        if W_dec is None:
            # Encoder rows are neither unit-norm nor parallel to the decoder
            # direction (cos ~0.6-0.8), so this subtracts the wrong vector at the
            # wrong magnitude. Loud, because the run still "works".
            print(f"  WARNING layer {layer}: SAE has no W_dec; falling back to "
                  f"encoder rows — suppression magnitudes are not comparable.")
            return W_enc[fids].clone()
        return W_dec[fids].to(device=device, dtype=torch.bfloat16).clone()

    sup_dec = _dec_rows(sfids)                      # (S, 5120) or None; built once
    sae_weights[layer] = {
        "W_enc": W_enc,                             # (81920, 5120) bf16
        "b_enc": b_enc,                             # (81920,)     bf16
        "W_dec_rows": sup_dec,
        "fids": sfids,                             # suppress fids for this layer
        "fids_t": torch.tensor(sfids, device=device) if sfids else None,
        "W_dec_amp": _dec_rows(afids),             # (A, 5120) or None
        "amp_fids": afids,                         # amplify fids for this layer
        "amp_fids_t": torch.tensor(afids, device=device) if afids else None,
        # Single-feature rows, so relay layers can read a feature without the
        # full (B, S, 81920) encode. Keyed by fid; empty unless relay is on.
        "enc_rows": {f: W_enc[f].clone() for f in sfids} if RELAY_ENABLED else {},
        "b_rows": {f: b_enc[f].clone() for f in sfids} if RELAY_ENABLED else {},
        "dec_by_fid": ({f: r for f, r in zip(sfids, sup_dec)}
                       if (RELAY_ENABLED and sfids) else {}),
    }
    del sae

LAYERS = sorted(sae_weights.keys())
if LAYERS:
    print(f"Loaded SAEs for {len(LAYERS)} layers: {LAYERS[0]}..{LAYERS[-1]}")
else:
    print("Warning: SUPPRESS_FIDS is empty — no features to suppress, "
          "running unmodified model")

# ── 4. Detect-and-suppress hook ──────────────────────────────────────────────
# For each forward pass at layer L:
#   1. Compute SAE pre-activations on the layer's output residual.
#   2. Check whether SUPPRESS_FID is among the top-k (i.e. the SAE actually
#      represents that feature at this token).
#   3. If so, subtract act * W_dec[SUPPRESS_FID] from the residual so it no
#      longer contributes to downstream layers.
# Returning a new tensor replaces the layer's output, so the modification
# propagates through the rest of the network for this and all future tokens.
# This hook fires on every forward pass — including the prefill that
# processes the full prompt — so prompt-token residuals are suppressed
# before being written into the KV cache that the generated tokens attend to.
# Per-layer, per-feature suppression counts (prompt + gen combined).
per_layer_fid: dict[int, dict[int, int]] = {
    layer: {fid: 0 for fid in sae_weights[layer]["fids"]} for layer in LAYERS
}
# Per-layer, per-feature amplification counts (prompt + gen combined). Like
# suppression, the steer is conditional: it is injected only at positions where
# the carrier is already among the top-k (reinforcing an existing firing rather
# than manufacturing one), so these counts track positions reinforced.
per_layer_amp_fid: dict[int, dict[int, int]] = {
    layer: {fid: 0 for fid in sae_weights[layer]["amp_fids"]} for layer in LAYERS
}

def _make_suppress_hook(layer_idx: int, do_suppress: bool = True):
    # do_suppress=False leaves only the amplification branch live, for relay mode
    # where suppression is handled by its own schedule.
    W_enc = sae_weights[layer_idx]["W_enc"]
    b_enc = sae_weights[layer_idx]["b_enc"]
    W_dec_rows = sae_weights[layer_idx]["W_dec_rows"]   # (S, 5120) or None
    fids = sae_weights[layer_idx]["fids"]               # list[int]
    fids_t = sae_weights[layer_idx]["fids_t"]           # (S,) or None
    W_dec_amp = sae_weights[layer_idx]["W_dec_amp"]     # (A, 5120) or None
    amp_fids = sae_weights[layer_idx]["amp_fids"]       # list[int]
    amp_fids_t = sae_weights[layer_idx]["amp_fids_t"]   # (A,) or None

    def _hook(module, input, output):
        hidden = output[0] if isinstance(output, tuple) else output
        suppress = do_suppress and SUPPRESSION_ENABLED and fids_t is not None
        amplify = AMPLIFICATION_ENABLED and amp_fids_t is not None
        if not (suppress or amplify):
            if isinstance(output, tuple):
                return (hidden,) + output[1:]
            return hidden
        # Both mechanisms gate on top-k membership, so probe once and share it.
        # Stay in bf16 — matches the SAE's training-time residual dtype and
        # avoids materialising an fp32 copy of the (B, S, 81920) pre_acts.
        pre_acts = hidden @ W_enc.T + b_enc                    # (B, S, 81920)
        topk_vals, topk_idx = pre_acts.topk(TOPK, dim=-1)      # (B, S, TOPK)
        # ── Suppression: subtract act * SUPPRESS_SCALE * W_dec ──────────────
        if suppress:
            mask = topk_idx.unsqueeze(-1) == fids_t                # (B, S, TOPK, S')
            if mask.any():
                # Activation per (position, feature); 0 where not in top-k.
                # clamp_min(0) because top-k selects raw pre-activations: a negative
                # one would flip the sign of the correction and ADD the feature's
                # direction instead of removing it. With 81920 features the 100th is
                # always positive in practice, so this only guards the edge case.
                acts = (topk_vals.unsqueeze(-1) * mask).sum(dim=-2).clamp_min(0)  # (B,S,S')
                delta = acts * SUPPRESS_SCALE
                correction = (delta @ W_dec_rows).to(hidden.dtype)  # (B, S, 5120)
                hidden = hidden - correction
                per_fid = mask.any(dim=-2).sum(dim=(0, 1)).tolist()
                for fid, c in zip(fids, per_fid):
                    per_layer_fid[layer_idx][fid] += int(c)
        # ── Amplification: add a fixed steer, but only where the carrier is
        # already firing (in top-k), reinforcing rather than manufacturing it ─
        if amplify:
            amp_mask = topk_idx.unsqueeze(-1) == amp_fids_t       # (B, S, TOPK, A)
            amp_acts = (topk_vals.unsqueeze(-1) * amp_mask).sum(dim=-2)   # (B, S, A)
            present = amp_mask.any(dim=-2) & (amp_acts > 0)       # (B, S, A)
            if present.any():
                # Per position, sum the decoder dirs of the amp features firing
                # there (0 where absent), each contributing a fixed AMPLIFY_SCALE.
                steer = (present.to(W_dec_amp.dtype) @ W_dec_amp) * AMPLIFY_SCALE
                hidden = hidden + steer.to(hidden.dtype)          # (B, S, 5120)
                per_amp = present.sum(dim=(0, 1)).tolist()
                for fid, c in zip(amp_fids, per_amp):
                    per_layer_amp_fid[layer_idx][fid] += int(c)
        if isinstance(output, tuple):
            return (hidden,) + output[1:]
        return hidden
    return _hook

# ── 4a. Relay schedule ───────────────────────────────────────────────────────
# At each layer the feature in force is the last one whose own layer has been
# reached; nothing is suppressed before the first feature's layer. Suppression
# spans the whole segment, so unlike the one-shot hook these layers include ones
# with no SAE of their own — the active feature is read with its HOME layer's
# encoder row, and gated on ReLU rather than top-k (see RELAY_ENABLED).
relay: dict[int, tuple[int, int]] = {}
if RELAY_ENABLED and suppress_active:
    for _l, _f in layer_to_suppress_fids.items():
        assert len(_f) == 1, (
            f"relay carries one feature per segment, but layer {_l} has {len(_f)}: "
            f"{_f}. Split them across layers or disable RELAY_ENABLED.")
    homes = sorted(l for l, _ in SUPPRESS_FIDS if l in sae_weights)
    by_home = {l: (l, f) for l, f in SUPPRESS_FIDS if l in sae_weights}
    for L in range(model.config.num_hidden_layers):
        reached = [h for h in homes if h <= L]
        if reached:
            relay[L] = by_home[max(reached)]
    print("Relay schedule:")
    for l in homes:
        span = [L for L, k in relay.items() if k == by_home[l]]
        print(f"  L{l:>2} fid {by_home[l][1]:<6} suppressed L{span[0]}..L{span[-1]} "
              f"({len(span)} layers)")

def _make_relay_hook(layer_idx: int):
    home, fid = relay[layer_idx]
    w = sae_weights[home]
    enc, b, dec = w["enc_rows"][fid], w["b_rows"][fid], w["dec_by_fid"][fid]

    def _hook(module, input, output):
        hidden = output[0] if isinstance(output, tuple) else output
        if not SUPPRESSION_ENABLED:
            return output
        act = torch.relu(hidden @ enc + b)                      # (B, S)
        if act.any():
            hidden = hidden - (act * RELAY_SCALE).unsqueeze(-1) * dec
            per_layer_fid[home][fid] += int((act > 0).sum())
        if isinstance(output, tuple):
            return (hidden,) + output[1:]
        return hidden
    return _hook

hooks = []
if RELAY_ENABLED and suppress_active:
    # Suppression follows the relay; amplification keeps to its own layers.
    for layer in sorted(relay):
        hooks.append(model.model.layers[layer].register_forward_hook(_make_relay_hook(layer)))
    if amplify_active:
        for layer in LAYERS:
            if sae_weights[layer]["amp_fids"]:
                hooks.append(model.model.layers[layer].register_forward_hook(
                    _make_suppress_hook(layer, do_suppress=False)))
elif suppress_active or amplify_active:
    # The shared hook does both suppression and amplification, each guarded
    # internally by its own flag, so register it if either mechanism is active.
    for layer in LAYERS:
        hooks.append(model.model.layers[layer].register_forward_hook(_make_suppress_hook(layer)))

# ── 4b. Optional lens capture hooks ──────────────────────────────────────────
# Registered after the suppression hooks so that on target layers they observe
# the residual stream post-suppression (PyTorch chains forward-hook return values
# in registration order). On non-target layers they simply read the unmodified
# residual. We only need the final user-content token, which always lands in the
# prefill pass, so we keep just the first forward's output per layer per prompt
# and ignore the single-token generation passes.
LENS_LAYERS = list(range(model.config.num_hidden_layers)) if LENS_ENABLED else []
lens_prefill: dict[int, torch.Tensor | None] = {l: None for l in LENS_LAYERS}
lens_records: list[dict] = []

def _make_lens_hook(layer_idx: int):
    def _hook(module, input, output):
        if lens_prefill[layer_idx] is None:
            hidden = output[0] if isinstance(output, tuple) else output
            lens_prefill[layer_idx] = hidden.detach().to("cpu")
    return _hook

if LENS_ENABLED:
    for layer in LENS_LAYERS:
        hooks.append(model.model.layers[layer].register_forward_hook(_make_lens_hook(layer)))

def get_feature_acts(residual: torch.Tensor, W_enc: torch.Tensor, b_enc: torch.Tensor) -> torch.Tensor:
    """residual: (..., 5120) → sparse top-k feature activations (..., 81920)."""
    residual = residual.to(torch.float32)
    pre_acts = residual @ W_enc.T + b_enc
    topk_vals, topk_idx = pre_acts.topk(TOPK, dim=-1)
    acts = torch.zeros_like(pre_acts)
    acts.scatter_(-1, topk_idx, topk_vals)
    return acts

# ── 4c. Logit-probe path ─────────────────────────────────────────────────────
# A diagnostic alternative to full generation: instead of decoding a sequence we
# do one prefill and inspect the model's immediate next-token distribution. This
# lets us read off how (de)confident the model is at the very first answer token
# under whatever suppression/amplification config is active, and where specific
# target strings (LOGIT_TARGETS) rank — a sharper signal than reading prose, since
# it isolates the gating decision before sampling and downstream text can mask it.
def _probe_next_token(prompt: str, prompt_idx: int, inputs: dict):
    """Single prefill forward; dump the next-token distribution (sampling-free)."""
    with torch.no_grad():
        logits = model(**inputs).logits[0, -1].float()       # (vocab,)
    probs = torch.softmax(logits, dim=-1)
    topv, topi = probs.topk(LOGIT_TOPK)
    amp_on = "on" if (AMPLIFICATION_ENABLED and AMPLIFY_FIDS) else "off"
    print(f"\n=== logit probe [{prompt_idx}] {prompt!r}")
    print(f"    (SUPPRESSION_ENABLED={SUPPRESSION_ENABLED}, amplify={amp_on}) ===")
    print(f"  top {LOGIT_TOPK} next-token candidates:")
    for rank, (p, tid) in enumerate(zip(topv.tolist(), topi.tolist())):
        print(f"    {rank:2d}  {p:8.5f}  {tokenizer.decode([tid])!r}")
    print("  targets (first sub-token):")
    for s in LOGIT_TARGETS:
        ids = tokenizer(s, add_special_tokens=False)["input_ids"]
        if not ids:
            print(f"    {s!r:>10} -> (empty tokenization)")
            continue
        tid = ids[0]
        rank = int((probs > probs[tid]).sum().item())  # 0-based rank of this token
        print(f"    {s!r:>10} -> tok {tid} {tokenizer.decode([tid])!r}  "
              f"prob={probs[tid].item():.6e}  rank={rank}")

# ── 5. Generate until EOS ─────────────────────────────────────────────────────
# Each prompt is an independent generation: no shared KV cache, and the
# suppression counters are reset before every run so the report reflects
# that prompt alone.
def run_prompt(prompt: str, prompt_idx: int):
    if USE_CHAT_TEMPLATE:
        messages = [{"role": "user", "content": prompt}]
        prompt_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            # Disable thinking for faster iterations.
            enable_thinking=False,
        )
    else:
        # Raw continuation: feed the prompt verbatim, no template scaffolding.
        prompt_text = prompt
    # Add special tokens only for the templated path (original behaviour); for the
    # raw path keep them off so it's a byte-for-byte continuation of the prompt.
    inputs = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=USE_CHAT_TEMPLATE)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    if LOGIT_PROBE:
        _probe_next_token(prompt, prompt_idx, inputs)
        return

    if LENS_ENABLED:
        prompt_ids = inputs["input_ids"][0].tolist()
        if USE_CHAT_TEMPLATE:
            # Locate the user content inside the templated prompt so the lens reads
            # out the final content token (excludes <|im_start|>, role tags, etc.).
            content_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            content_start = next(
                (i for i in range(len(prompt_ids) - len(content_ids) + 1)
                 if prompt_ids[i:i + len(content_ids)] == content_ids),
                None,
            )
            assert content_start is not None, "Could not locate user content in tokenized prompt"
            content_end = content_start + len(content_ids)
        else:
            # No template: the whole prompt is the content, last token is the end.
            content_end = len(prompt_ids)
        # Clear last prompt's prefill so the hooks capture this one.
        for l in LENS_LAYERS:
            lens_prefill[l] = None

    streamer = TextStreamer(tokenizer, skip_prompt=False, skip_special_tokens=False)
    with torch.no_grad():
        model.generate(
            **inputs,
            max_new_tokens=4096,
            do_sample=False,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=(tokenizer.pad_token_id if tokenizer.pad_token_id is not None
                          else tokenizer.eos_token_id),
            streamer=streamer,
        )

    if LENS_ENABLED:
        lens_records.append({
            "idx": prompt_idx,
            "prompt": prompt,
            "content_end": content_end,
            "prompt_ids": prompt_ids,
            "prefill": {l: lens_prefill[l] for l in LENS_LAYERS},
        })

# ── 6. Report suppression activity ───────────────────────────────────────────
# Per layer: total firings, then each feature's count as `fid x N`, sorted by
# count desc so the dominant features in that layer jump out.
def _report_activity(per_layer: dict[int, dict[int, int]], label: str):
    layer_totals = {l: sum(per_layer[l].values()) for l in LAYERS}
    grand_total = sum(layer_totals.values())
    print(f"\n{label} (total {grand_total} feature-firings):")
    for layer in LAYERS:
        if not layer_totals[layer]:
            continue
        fired = sorted(
            ((fid, c) for fid, c in per_layer[layer].items() if c),
            key=lambda x: -x[1],
        )
        breakdown = "  ".join(f"{fid}x{c}" for fid, c in fired)
        print(f"  L{layer:>3} [{layer_totals[layer]:>5}]  {breakdown}")

def report():
    if suppress_active:
        _report_activity(per_layer_fid, "Suppression activity")
    if amplify_active:
        _report_activity(per_layer_amp_fid, "Amplification activity")

# ── 7. Optional feature-activation lens dump ─────────────────────────────────
# Layer-major so each SAE is loaded from disk exactly once. Within a layer we
# emit one block per prompt (labelled when there is more than one), decoding the
# post-suppression feature activations at that prompt's final user token and
# logit-lensing each active feature to its top tokens.
def write_lens():
    lm_head_W = model.lm_head.weight.detach()
    with open(LENS_OUTPUT_FILE, "w") as f:
        _scale = f"RELAY_SCALE={RELAY_SCALE}" if RELAY_ENABLED else f"SUPPRESS_SCALE={SUPPRESS_SCALE}"
        f.write(f"Feature-activation lens ({_scale}, "
                f"post-suppression residuals)\n")
        for rec in lens_records:
            f.write(f"  prompt {rec['idx'] + 1}: {rec['prompt']!r}\n")

        for layer in LENS_LAYERS:
            try:
                sae_path = hf_hub_download(
                    repo_id=sae_repo,
                    filename=f"layer{layer}.sae.pt",
                    repo_type="model",
                )
            except EntryNotFoundError:
                continue
            sae = torch.load(sae_path, map_location="cpu")
            W_enc = sae["W_enc"].to(torch.float32)   # (81920, 5120)
            b_enc = sae["b_enc"].to(torch.float32)   # (81920,)
            # Feature direction for logit-lens: prefer W_dec, fall back to W_enc.
            W_dec = sae.get("W_dec")
            if W_dec is None:
                feature_dirs = W_enc
            elif W_dec.shape == (W_enc.shape[1], W_enc.shape[0]):
                feature_dirs = W_dec.T
            else:
                feature_dirs = W_dec

            f.write(f"\nLayer {layer}\n")
            for rec in lens_records:
                residual = rec["prefill"][layer]
                if residual is None:
                    continue
                last_pos = rec["content_end"] - 1
                feature_acts = get_feature_acts(
                    residual[:, last_pos:last_pos + 1], W_enc, b_enc
                )  # (1, 1, 81920)
                acts = feature_acts[0, 0]
                active_idx = acts.nonzero(as_tuple=True)[0]
                # Sort active features strongest → weakest by activation.
                active_idx = active_idx[acts[active_idx].argsort(descending=True)].tolist()

                feature_top_tokens: dict[int, list[str]] = {}
                if active_idx:
                    dirs = feature_dirs[active_idx].to(lm_head_W.dtype).to(lm_head_W.device)
                    top_idx = (dirs @ lm_head_W.T).topk(LENS_TOP_TOKENS, dim=-1).indices.cpu()
                    for i, fid in enumerate(active_idx):
                        feature_top_tokens[fid] = [tokenizer.decode([t]) for t in top_idx[i].tolist()]

                tok_str = tokenizer.decode([rec["prompt_ids"][last_pos]], skip_special_tokens=False)
                tag = f"[p{rec['idx'] + 1}] " if len(lens_records) > 1 else ""
                f.write(f"  {tag}[{last_pos:4d}] (last user token) {tok_str!r}\n")
                for fid in active_idx:
                    toks_str = ", ".join(repr(t) for t in feature_top_tokens.get(fid, []))
                    f.write(f"      feat {fid:6d} ({acts[fid].item():7.3f})  ≈ {toks_str}\n")

            del sae, W_enc, b_enc, W_dec, feature_dirs

try:
    for i, prompt in enumerate(PROMPTS):
        # Reset per-prompt suppression and amplification counters.
        for layer in LAYERS:
            for fid in per_layer_fid[layer]:
                per_layer_fid[layer][fid] = 0
            for fid in per_layer_amp_fid[layer]:
                per_layer_amp_fid[layer][fid] = 0
        print(f"\n{'='*80}\n[{i + 1}/{len(PROMPTS)}]\n{'='*80}")
        run_prompt(prompt, i)
        report()
    if LENS_ENABLED and lens_records:
        write_lens()
        print(f"\nLens activations written to {LENS_OUTPUT_FILE}")
    elif LENS_ENABLED:
        # LOGIT_PROBE returns before the lens bookkeeping, so nothing was recorded.
        print("\nLens skipped: no records captured (LOGIT_PROBE bypasses the lens path).")
finally:
    for h in hooks:
        h.remove()
