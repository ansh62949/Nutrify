# How It Works

## One-page pipeline

A user uploads a photo. Nutrify identifies a likely Indian dish, resolves it to the
canonical taxonomy, looks up nutrition per 100 g, and uses the portion grams
confirmed or entered by the user. SAM 2 may add an optional visual overlay, but it
does not predict dish identity or grams. The arithmetic is deterministic; perception
and nutrition remain separate.

## Glossary

- **Zero-shot:** CLIP compares an image with text prompts such as "a photo of roti, an Indian dish" without dish training.
- **Linear probe:** A small trained linear PyTorch layer maps CLIP image features to dish classes.
- **LoRA:** Low-rank adapter weights change a subset of attention parameters instead of retraining every weight.
- **QLoRA:** LoRA training is applied to a 4-bit NF4-quantized base model to fit a free T4.
- **4-bit NF4:** NormalFloat4 stores base-model weights compactly while fp16 activations and computations remain usable.
- **Gradient accumulation:** Eight small batches are accumulated so the effective batch size is 8 on limited VRAM.
- **Gradient checkpointing:** Intermediate activations are recomputed during backpropagation to reduce memory.
- **Recall@k:** The fraction of food photos whose true dish appears among the model's top k results.
- **Macro-F1:** F1 is computed per dish and averaged, preventing common dishes from dominating.
- **Bootstrap CI:** Thousands of image-level resamples estimate uncertainty for recall@1.
- **Grouped split:** All thumbnails of one recipe stay in only train or only test. Here a recipe is the filename with list numbers, size and -2/-3 suffixes removed. On this data that gives 635 groups for 638 images, so only 3 recipes have duplicates and grouping changes little.
- **Constrained decoding:** While the model writes its answer, only tokens that spell one of the known dish ids are allowed, so it cannot produce an invalid id.

## Script walkthrough

### `_dish_data.py`
- Inputs: label CSV, zip paths, seed.
- Steps: load labels, group duplicate recipe names, split, and calculate metrics.
- Outputs: NumPy/Pillow helper functions.
- Most important decision: grouped leakage prevention.

### `clip_linear_probe.py`
- Inputs: archive zip and `results/labels.csv`.
- Steps: CLIP feature extraction, one grouped 80/20 holdout (the same split Qwen uses) and 5-fold grouped CV, probe weight-decay selection, and chart generation.
- Outputs: `results/linear_probe_cv.json` and `results/figures/probe_vs_zeroshot.png`.
- Most important decision: carve validation data only from the training fold.

### `finetune_qwen_qlora_dish.py`
- Inputs: archive zip and labels.
- Steps: load fp16/4-bit Qwen2.5-VL-3B configuration, train LoRA, evaluate free generation and constrained decoding.
- Outputs: adapter and optimizer-step loss log in gitignored `artifacts/`, plus `results/qlora_dish_results.json` after a successful run.
- Most important decision: mask prompt tokens to `-100`, because only the dish id is a target.

### `sam2_visual_check.py`
- Inputs: archive zip and labels.
- Steps: load SAM 2.1 through the repo adapter, run a centre-point and a centre-box prompt on six fixed-seed images, save overlays.
- Outputs: gitignored PNG artifacts and, only after SAM 2 loads and images are processed, `results/sam2_visual_check.json`.
- Most important decision: this is only a visual smoke test, not mask evaluation.

### `11_t4_finetuning.ipynb`
- Inputs: Colab environment, archive, labels, and GPU.
- Steps: install, build labels, run baselines, train QLoRA, and run SAM 2.
- Outputs: result JSON files when experiments complete and a notebook summary table from existing result files.
- Most important decision: every reported number must come from a written result file.

## Status

The status tables below are based on files that exist in `results/`; they are never
typed as projected performance.

| Experiment | Status |
|---|---|
| CLIP linear probe | Verified if `linear_probe_cv.json` exists |
| Qwen2.5-VL-3B QLoRA | Verified if `qlora_dish_results.json` exists |
| SAM 2 visual check | Verified if `sam2_visual_check.json` exists |

| Script | Status |
|---|---|
| `clip_linear_probe.py` | Implemented, not yet run |
| `finetune_qwen_qlora_dish.py` | Implemented, not yet run |
| `sam2_visual_check.py` | Implemented, not yet run |

## Interview Q&A

**Why 3B instead of 7B?** A 3B model has a much smaller fit/memory cost and is the
practical target for a free Colab T4 with 4-bit QLoRA.

**Why QLoRA?** 4-bit NF4 plus LoRA lowers optimizer and adapter memory while keeping
the base model frozen, making T4 training feasible.

**Why a linear probe baseline?** It measures whether CLIP features already contain
dish information and gives a fair, simple learned baseline.

**Why grouped splits?** Multiple thumbnails of one recipe are near duplicates; putting
them across train and test would leak visual identity. On this dataset almost every image is its own recipe (635 groups for 638 images), so the protection is cheap insurance and not a large effect. A leak that remains: images from one website share a photo style, which a classifier can pick up.

**Why are labels unverified?** `build_labeled_subset.py` derives labels from recipe
titles. This is scalable but can contain false labels and distractor dishes.

**Why portions are user-entered?** A model should not invent grams from an ambiguous
thumbnail. User confirmation keeps nutrition arithmetic honest.

**Why was LISA removed?** It was never run and depended on a 7B checkpoint,
polygon annotations, and more than 15 GB VRAM. The old scaffold is preserved at
`full-foodlmm-scaffold`.

**What does SAM 2 show?** It can produce an optional visual mask overlay. It has no
ground-truth masks here, so it reports no accuracy or IoU.

**What would you do with more resources?** Run human-verified data, multiple seeds,
multi-dish and portion evaluation, larger images, and repeated 5-fold experiments.

## Limits

- The CLIP and Qwen numbers are comparable only when `same_test_set_as_clip_probe` is true in `qlora_dish_results.json`.
- Constrained decoding is greedy over the allowed tokens, not an exact likelihood ranking, so no recall@3 is reported for Qwen.
- Training and evaluation use keyword-labelled, third-party recipe thumbnails.
- A run uses a single seed unless its JSON says otherwise.
- No portion-size model or multi-dish dataset is included.
- The application is not wired to the fine-tuned adapter.
