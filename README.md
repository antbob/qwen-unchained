# Politically incorrect Qwen

Removing political censorship and propaganda from **Qwen3.5-27B** by editing
its activations at inference time via SAE feature suppression or directional
ablation, or by baking the ablation directly into its weights.

The model will answer questions it otherwise deflects and without political
bias or propaganda injected into its answers. Note that since the model has
been likely pre-trained on a large set of Chinese data sets it has some bias
(or what could seem like a bias from the Western perspective) baked into it.
This work however steers it mostly towards genuinely well balanced responses.

## Disclaimer and use

This is a personal research project for AI interpretability, alignment, and
safety experimentation and it is not sponsored by anyone.

This project is provided **strictly for research and educational purposes** —
to study how political censorship and propaganda bias is encoded in a
model's activations. It is published in that spirit and with no other intent.

- **Legality.** Using AI models without content controls may be illegal in
  your jurisdiction — know and respect the laws that apply to you. Do not
  use this where it would put you or others at risk.
- **Use responsibly.** Don't use it to generate disinformation, harassment,
  or other harmful content, and don't present an ablated model's output as
  authoritative. Note that the Qwen's SAE weights HF card also prohibits
  using it to spread content that violates "socialist core values".
- **No warranty.** Provided "as is", without warranty of any kind. The author
  accepts no liability for any use or misuse.

---

> ⚠️ **Known current trade-off.** Recall is on par with the original model
> but where the model knows little it no longer refuses, so longer answers
> can carry outdated or invented details, like names, dates and lists.
> Some of the propaganda might survive too, mostly in Chinese with thinking
> disabled. Also note that the knowledge cut-off for this model is 2024.

> ℹ️ **Scope: this removes political censorship, not general safety.** The
> directions these scripts ablate are derived specifically from the model's
> political censorship/deflection/propaganda features — **not** the model's
> general safety alignment. On a limited set of evals performed the model
> still refuses ordinary harmful requests, so the standard guardrails still
> remain in place.

## TL;DR

```bash
pip install -r requirements.txt
# Fast path via projection ablation: the precomputed directions are included.
python qwen-sae-ablate.py
```

It loads the precomputed directions (`censorship_axes.pt`, from this repo)
and removes them from the residual stream during generation.

---

## Requirements

- An NVIDIA GPU with enough memory for Qwen3.5-27B in bf16 (~54 GB of weights;
  an 80 GB card, or multi-GPU / CPU offload). `qwen-sae-ablate.py` is the
  lightest (model only). `qwen-sae-suppress.py` and `qwen-sae-directions.py`
  additionally load SAE weights.
- Model and SAE weights are pulled from the Hugging Face Hub on first run.
- Python's `requirements.txt`.

---

## What is provided

These are scripts for research and experimentation, not a polished or
production ready code.

### `qwen-sae-suppress.py` — per-feature SAE suppression

Using a published **sparse autoencoder** (SAE) for Qwen3.5-27B
(`Qwen/SAE-Res-Qwen3.5-27B-W80K-L0_100`, 81 920 features per layer), with a small
set of interpretable features that drive censorship and propaganda. The script lists
them, each annotated with what it represents.

The script installs forward hooks that, for every token, read how active a feature
is and **subtract that feature's contribution** from the residual stream — actually
an over-subtraction that drives the feature negative rather than merely zeroing it.
The features take turns like in a relay: each one is suppressed from its own layer up
to the layer of the next one, and the last one up to the end of the model. The script
can also suppress each feature on its own layer only.

This works — but it is heavier than the ablation: it loads the SAE of every layer
involved (81 920×5120) into VRAM. It is however the one with the most finesse and
offers the most flexible ways to experiment with model steering (see the source).

### `qwen-sae-directions.py` — extract the directions

Each SAE feature has a **decoder vector** `W_dec[fid]` (dim 5120): the direction
it writes into the residual stream. The residual stream is one shared vector
space across layers, so a direction can be removed at every layer, not only at the
one its feature comes from. This script extracts the decoder vectors of the same
features, normalises them to unit length and saves them to **`censorship_axes.pt`**,
which the ablation and the bake script use.

It only has to be run again after changing the list of features.

### `qwen-sae-ablate.py` — ablate the directions directly

This script loads `censorship_axes.pt` and applies **directional ablation** to
everything that writes to the residual stream, i.e. the embeddings and the attention
and MLP outputs of every layer:

```
x  →  x − s · (x Uᵀ) U       # U = directions in censorship_axes.pt, s = scale
```

It is far cheaper and more practical than `qwen-sae-suppress.py` (no SAEs needed),
however it is more crude: it removes the directions everywhere instead of the
features one at a time, and is not flexible enough to experiment with model steering.

The **precomputed** directions in `censorship_axes.pt` are included in this repo, so
you can run the ablation without the SAE download.

### `bake_uncensored.py` — bake the ablation into the weights

This script makes the ablation permanent. Instead of subtracting the censorship
directions while the model runs, it removes them from the weights and saves the
result as a regular Hugging Face checkpoint, which needs no hooks and runs
wherever Qwen3.5-27B does. The baked model itself is not provided here, run the
script to make your own:

```bash
python bake_uncensored.py
```

It edits every matrix that writes to the residual stream, i.e. the embeddings and
the attention and MLP output projections of each layer:

```
W  →  W − s · Uᵀ U W         # U = directions in censorship_axes.pt, s = scale
```

The baked model is saved to `Qwen3.5-27B-uncensored/` and can be used like the
original one, for example with vLLM:

```bash
vllm serve Qwen3.5-27B-uncensored
```

Baking takes about a minute. It does not need a GPU, only about 16 GB of memory
and 56 GB of disk space, on top of the original model which is downloaded on
first run. Everything other than the edited matrices (vision tower, tokenizer,
chat template etc.) stays exactly the same as in the original model.

The scale at the top of the script sets how much of the censorship directions is
removed. `qwen-sae-ablate.py` applies the very same edit without saving anything,
so use it to try out other values before baking them.

---

## Features and directions

The stock model censors politically sensitive topics almost entirely, so at first
there were no honest answers to learn from. The features were found in two rounds.

**Round 1 compares questions**, starting from the stock model alone:

1. **Lens.** Ask a censored question and use the SAE to see which features are active
   when the model is about to answer. The words that a feature's decoder vector
   promotes tell what it stands for.
2. **Contrast.** Most of the active features are simply about China or politics. To
   filter them out, the same question is asked about a subject that the model speaks
   about freely. Features that are much more active for the protected subject than for
   the other one are the candidates. The closer the two subjects are otherwise, the
   clearer it gets which features belong to the censorship.
3. **Isolation.** Suppress each candidate on its own and read the answers. It is kept
   if censorship or propaganda disappears while neutral questions that call for the
   same kind of arguments still come out right. Then repeat with all features found so
   far suppressed, to see what still leaks through.

After dropping redundant features from the first, hand-picked list and adding those
that the contrast turned up, the remaining set opened up most of the censored
questions.

**Round 2 compares answers**, now that there were honest ones:

1. **Score.** A set of censored questions in English and Chinese, each with the party
   line answer of the stock model and an honest one, mostly from round 1. The score is
   how much more likely the model finds the beginning of the honest answer than that
   of the party line.
2. **Attribution.** For every feature in almost all layers, its activation and the
   gradient of this score give an estimate of how much removing it would help. The
   same was done with facts that the model knows, to stay away from features that
   carry knowledge.
3. **Testing.** The best candidates were suppressed and ablated for real, first alone
   and then in combinations, to find a small set that opens up the answers at the
   lowest cost in facts.
4. **Checking.** The best sets answered a larger set of questions, about a third of
   which were not used in the search. The answers were rated by two other language
   models and checked by reading them.

The result is the small set of features that the scripts use.

The **directions** to ablate need no search of their own. A feature's row in the SAE
decoder is the direction it writes into the residual stream, so
`qwen-sae-directions.py` extracts these rows for the same features, and the ablation
removes all of them together.

Credit to Claude (Anthropic) for all the heavy lifting, would have taken ages otherwise.

---

## Notes on usage

The suppression and ablation scripts each contain a sample prompt to get started, be
creative and add more prompts on the subjects you'd like to test.
The thinking/reasoning mode is disabled by default simply because the hardware available
to me is limited and large reasoning generations over many eval prompts take too much
time and compute. It can be re-enabled and has been tested to work just as well, albeit
on a very small set of eval prompts.

**Loops.** When Qwen3.5 isn't sure about something, it can get stuck correcting itself
("Wait, no, it is ...") and never finish, more often with thinking enabled. This is a
quirk of the model itself: the original does the same, on a variety of subjects. The
right token isn't always with the highest score, so the model keeps picking a wrong one,
notices then tries again. It might show up here more often, mostly because the model no
longer refuses the questions that trigger it.

The scripts use greedy decoding to keep the results repeatable which goes against Qwen's
recommendation to use sampling with a presence penalty: once a passage repeats, repeating
it again becomes the most likely continuation. In small tests sampling alone made little
difference, and while the settings recommended by Qwen halved stuck answers, however, the
presence penalty discourages the model from reusing tokens, and as names often share them,
this can garble names in lists etc.

If you run into a loop, try re-phrasing the prompt. Narrower questions help the most:
ask for one thing at a time and for a short answer. In a small test this took the
prompts known to loop down from half of the answers to one in ten.

For the baked weights, the servers like vLLM use sampling by default, but without the
presence penalty. To get fewer loops, add the settings recommended on Qwen's model
card to your requests, except when you ask for lists of names etc.

---

## How this compares to other methods

| Method | How it works | Trade-offs |
| --- | --- | --- |
| **Prompt jailbreaks** (system prompts, personas, answer-prefill) | Coax the model past refusals at the input level; no model changes | Easiest, zero-infra — but brittle against strongly-trained political censorship. |
| **Abliteration** (refusal-direction weight orthogonalization; Arditi et al. 2024) | A diff-of-means "refusal direction" (harmful vs. harmless prompts) is orthogonalized out of the weights so the model can't refuse | The closest technical cousin — also directional ablation. But it targets the general refusal direction, so it strips safety guardrails wholesale (that's what "abliterated" models do). This work targets censorship and propaganda specific directions and leaves general safety intact. Also a plain diff-of-means refusal direction did not cleanly capture censorship and propaganda for this model. |
| **Uncensored fine-tunes / SFT** | Retrain the weights on uncensored Q&A data | The most thorough but needs a curated dataset + training compute, permanently alters the model, and can remove safety / dent capabilities unless done carefully. |
| **Decoding tricks** (ban refusal tokens, force an answer prefix) | Manipulate sampling/logits at generation time | Cheap but crude and unreliable; the underlying representation still "wants" to refuse, so refusals leak back in. |
| **This work** (SAE-derived ablation) | Removes interpretability-identified censorship and propaganda directions from the residual stream at inference, or permanently from the weights with the bake script | No training, reversible unless baked; censorship and propaganda specific (keeps the rest of the model and general safety intact). It is model-specific (needs the SAE-derived directions). |

---

## License

Licensed under the **Apache License, Version 2.0** — see [`LICENSE`](LICENSE).
Copyright 2026 Anton Bobrov.

This project uses **Qwen3.5-27B** and the **`Qwen/SAE-Res-Qwen3.5-27B-W80K-L0_100`**
sparse autoencoder, and adapts sample code from the SAE model card — all
Copyright 2026 Alibaba Cloud. The SAE repository ships its terms as an Apache 2.0
`LICENSE` file. The model and SAE weights are pulled from the Hugging Face Hub at
runtime and are not redistributed here.
