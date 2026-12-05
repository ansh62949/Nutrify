# Nutrify

[![CI](https://github.com/ansh62949/Nutrify/actions/workflows/ci.yml/badge.svg)](https://github.com/ansh62949/Nutrify/actions)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-18-61dafb)](https://react.dev/)

Nutrify identifies an Indian dish from a photo and looks up its nutrition. Portion size is entered by the user. The main experiment is Qwen2.5-VL-3B 4-bit QLoRA fine-tuning on a free Colab T4, compared with CLIP zero-shot and a CLIP linear probe. SAM 2 is used only for a mask overlay.

> **Project status:** The full application (UI, API, nutrition engine, uncertainty model, correction flow)
> runs on a normal laptop in demo mode. Demo mode returns a fixed sample thali and does not analyze the
> uploaded photo. CLIP and Qwen2.5-VL-3B were evaluated offline on a free Colab T4 (see Results at a glance);
> neither model is wired into the app yet.

## Results at a glance

| Method | recall@1 or accuracy | 95% CI | n_test |
|---|---:|---:|---:|
| CLIP zero-shot (labelled classes) | 0.608 | 0.528–0.688 | 125 |
| CLIP zero-shot, 5-fold run (labelled classes) | 0.576 | 0.537–0.614 | 637 |
| CLIP linear probe | 0.664 | 0.576–0.744 | 125 |
| CLIP linear probe, 5-fold CV (mean fold recall@1) | 0.657 | 0.622–0.694 | 637 |
| Qwen before fine-tuning, constrained decoding | 0.296 | 0.216–0.376 | 125 |
| Qwen before fine-tuning, free generation (invalid_answer_rate: 0.064) | 0.280 | 0.208–0.360 | 125 |
| Qwen after fine-tuning, constrained decoding | 0.560 | 0.480–0.640 | 125 |
| Qwen after fine-tuning, free generation (invalid_answer_rate: 0.000) | 0.560 | 0.480–0.640 | 125 |

The 0.498 and 0.520 numbers in the earlier zero-shot section rank all 72 taxonomy dishes; the rows above rank only the 40 labelled classes.

The 5-fold CV point estimate is the arithmetic mean of the five fold recalls; its confidence interval is from the pooled test predictions.

![CLIP probe and zero-shot comparison](results/figures/probe_vs_zeroshot.png)

## What this shows

QLoRA lifted Qwen above its own baseline, from 0.296 constrained-decoding accuracy to 0.560 after fine-tuning. It did not beat the CLIP linear probe on this test set, which had 0.664 recall@1. With n=125, differences below about 9 percentage points are within the confidence intervals.

## How it was measured

- Split mode: stratified, recipe-grouped; seed: 0.
- CLIP probe: n_train=512 after one unreadable image was skipped; Qwen: n_train=513. Both used n_test=125.
- Test-set fingerprint: `65032c328b11`; `same_test_set_as_clip_probe`: true.
- Qwen peak GPU memory: 4.280 GB; trainable parameters: 7,372,800; epochs: 2; train time: 939 seconds; max_pixels: 200704; `before_after_comparable`: true.

`results/labels.csv` contains 638 keyword-labelled thumbnails from 40 classes and 635 filename-derived recipe groups. The Qwen split used 513 training and 125 held-out images; the CLIP holdout used 512 training images after skipping one unreadable image. The split uses seed 0 and keeps each derived recipe group within one side. Labels have not been human-verified.

The Qwen run used Qwen2.5-VL-3B-Instruct with 4-bit NF4, double quantization, fp16 compute and SDPA attention. PEFT LoRA used rank 16, alpha 32, dropout 0.05, and the language-model q/k/v/o projections; it trained for 2 epochs with learning rate 0.0002 and gradient accumulation 8. The training code uses a custom PyTorch loop, not Hugging Face Trainer. The recorded run was on a Tesla T4.

No separate dataset-level validation set was used; the probe selects weight decay using a validation slice within its training data. The holdout comparisons and all Qwen runs share test fingerprint `65032c328b11`. Results are from one seed and single-dish thumbnails, so they do not establish multi-seed performance or generalization to real meals.

## Runs tried

| Qwen run | epochs | max_pixels | final_train_loss | train_seconds | Accuracy after fine-tuning (95% CI) |
|---|---:|---:|---:|---:|---:|
| Default | 2 | 200704 | 0.392 | 939 | 0.560 (0.480–0.640) |
| Higher pixel cap | 2 | 401408 | 0.392 | 934 | 0.560 (0.480–0.640) |
| Longer training | 4 | 200704 | 0.211 | 1693 | 0.560 (0.480–0.640) |

No raw training-log CSV or original stdout logs are present in this checkout. `qlora_run3_epochs4.json` was reconstructed from printed output after the original result file was overwritten; its note says only the epoch count, training time, final loss and after-fine-tuning confidence interval differ from the default record.

max_pixels=401408 gave identical accuracy and peak memory because the 400x320 thumbnails are already under the default cap. 4 epochs lowered training loss but not test accuracy, which suggests overfitting rather than undertraining.

## Sample predictions (12 images, not a metric)

| true_id | base_pred | tuned_pred |
|---|---|---|
| sambar | dal_tadka | sambar |
| chole | pav_bhaji | chicken_curry |
| kala_chana | chana_dal | chole |
| rava_upma | chana_dal | chole |
| pakora | pakora | pakora |
| chole | chana_dal | rajma |
| chicken_tikka | matar_paneer | dhokla |
| puri | egg_curry | pakora |
| pani_puri | dhokla | pani_puri |
| ven_pongal | dal_tadka | rava_upma |
| rasam | dal_tadka | rasam |
| naan | dhokla | puri |

base 1/12, tuned 4/12; 12 images cannot estimate accuracy, see the 125-image table. The sample was drawn with a fixed seed from the same test split. The adapter was the last one written (the max_pixels 401408 run, same 0.560 accuracy) and is not published.

## SAM 2 overlay check

SAM 2.1 Hiera Large ran on 6 images. Box-prompt mask area fractions ranged from 0.199 to 0.490; the point-prompt mask area was 0.004 on 2 of the 6 images. There are no ground-truth masks, so no accuracy or IoU is reported.

<!-- TODO: add a screenshot or GIF of the UI here -->

---

## ✨ Features

- **Indian food taxonomy:** 72 dishes with Hindi and regional names, categories, typical servings and densities
- **Deterministic nutrition engine:** calories and macros come from composition records (`per 100 g × grams / 100`), never from a model's guess
- **Honest uncertainty:** every item and meal gets a min-max range combining record variance, portion uncertainty and recognition confidence
- **Portion estimation:** uses a model-supplied weight or a plate-size geometry heuristic, with its assumptions listed
- **Interactive corrections:** edit a dish or its weight and the totals recalculate immediately
- **Food knowledge lookup:** a 4-level search over identity, recipe, nutrition and dietary notes
- **Swappable AI backends:** mock, Qwen2.5-VL (vLLM), or remote GPU service, switched with one environment variable
- **Fine-tuning (scoped to a free T4):** T4-sized scripts for CLIP baselines and Qwen2.5-VL-3B QLoRA, with SAM 2 used only for a mask overlay.
- **Request safeguards:** image validation, HTTPS URL checks, configurable CORS and process-local rate limiting; see [Security notes](#security-notes)

---

## 🏗️ Architecture

### Overview

```
┌──────────────────────┐        ┌───────────────────────────────────────────┐
│  React 18 + Vite UI  │  HTTP  │              FastAPI backend              │
│  upload · results ·  │ ─────► │  validation · URL checks · rate limit ·  │
│  corrections         │ ◄───── │  CORS · endpoints                         │
└──────────────────────┘  JSON  └────────────────────┬──────────────────────┘
                                                     │
                                  ┌──────────────────▼───────────────────┐
                                  │        MealAnalysisPipeline          │
                                  │  taxonomy → portion → nutrition →    │
                                  │  uncertainty        (+ knowledge)    │
                                  └───────┬──────────────────────┬───────┘
                                          │                      │
                       ┌──────────────────▼───────┐    ┌───────────▼────────────┐
                       │     Model adapters       │    │          Data          │
                       │ mock · vLLM (Qwen-VL)    │    │ 72-dish taxonomy       │
                       │ remote GPU · CLIP · SAM 2 │    │ IFCT-based records     │
                       └──────────────────────────┘    │ knowledge base         │
                                                       └────────────────────────┘
```

### System components

```mermaid
flowchart LR
    subgraph CLIENT["Client"]
        UI["React 18 + Vite UI<br/>upload, results, corrections"]
    end

    subgraph API["API layer: FastAPI"]
        EP["Endpoints<br/>analyze, correct, taxonomy,<br/>nutrition, rag, models"]
        SEC["Request safeguards<br/>image validation, URL checks,<br/>configurable CORS, local rate limit"]
    end

    subgraph CORE["Core engine: nutrify package"]
        PIPE["MealAnalysisPipeline"]
        TAX["Taxonomy resolver<br/>72 dishes, Hindi and regional names"]
        PORT["Portion estimator<br/>model grams or plate geometry"]
        NUT["Nutrition calculator<br/>per 100 g x grams / 100"]
        UNC["Uncertainty engine<br/>record + portion + recognition"]
        RAG["Knowledge lookup<br/>identity, recipe, nutrition, dietary"]
    end

    subgraph ML["Model adapters: ml.adapters"]
        direction TB
        MOCK["Mock adapter<br/>demo mode, CPU"]
        VLLM["vLLM client<br/>Qwen2.5-VL"]
        REMOTE["Remote GPU service"]
    end

    subgraph DATA["Data"]
        DB1[("Dish taxonomy")]
        DB2[("IFCT-based<br/>composition records")]
        DB3[("Food knowledge base")]
    end

    UI -->|HTTP JSON| EP
    EP --> SEC --> PIPE
    PIPE -->|"selects by MODEL_MODE"| ML
    ML -->|"candidates"| PIPE
    PIPE --> TAX --> PORT --> NUT --> UNC
    PIPE --> RAG
    TAX -.-> DB1
    NUT -.-> DB2
    RAG -.-> DB3
    UNC -->|"MealAnalysis"| EP
    EP --> UI
```

### Request flow

What happens when you upload a photo, and when you correct a result:

```mermaid
sequenceDiagram
    actor User
    participant UI as React UI
    participant API as FastAPI
    participant P as Pipeline
    participant AD as Model adapter
    participant NC as Nutrition calculator

    User->>UI: Upload meal photo
    UI->>API: POST /analyze
    API->>API: Validate image, rate limit
    API->>P: analyze
    P->>AD: analyze image
    AD-->>P: Dish candidates with confidence and grams
    P->>P: Match taxonomy, estimate portions
    P->>NC: Calculate nutrition
    NC-->>P: Macros and uncertainty ranges
    P-->>API: MealAnalysis
    API-->>UI: Items, totals, warnings
    UI-->>User: Results with editable dishes and grams

    opt User corrects a dish or weight
        User->>UI: Edit dish or grams
        UI->>API: POST /correct
        API->>NC: Recalculate only
        NC-->>API: Updated totals
        API-->>UI: New totals
    end
```

### Portion and nutrition pipeline

```mermaid
flowchart TD
    A["Dish candidate<br/>name, confidence, grams?"] --> B["Resolve to canonical dish"]
    B --> C{"Model gave grams?"}
    C -->|yes| D["Use model grams<br/>default range plus or minus 35%"]
    C -->|no| E["Geometry heuristic<br/>mask area x plate size x depth x density"]
    D --> F["Portion in grams with range"]
    E --> F
    F --> G["Nutrition = per 100 g record x grams / 100"]
    G --> H["Item uncertainty<br/>record variance, portion range,<br/>recognition confidence"]
    H --> I["Meal total<br/>sum of items, combined range"]
    I --> J["User correction?"]
    J -->|"edit dish or grams"| B
```

Nutrition amounts are calculated as the stored per-100 g value multiplied by portion grams and divided by 100, then summed across items. The table contains 72 records labelled in code as `verified_ifct` or `composite_recipe_ifct`; however, `code_verified` is false for all records, so the lookup API reports their official codes as unverified. Per-item ranges combine record variance, portion-range assumptions and identification confidence; meal ranges propagate item deltas by root-sum-squares. These are assumption-based ranges, not calibrated statistical confidence intervals. Missing records or portions produce no item nutrition.

### Pluggable model adapters

Every AI model sits behind a common interface, so switching backends is a one-line config change (`MODEL_MODE`) and the rest of the app never changes.

```mermaid
classDiagram
    class BaseAdapter {
        +initialize()
        +get_status()
        +close()
    }
    class VisionLanguageAdapter {
        +analyze_image(image, prompt)
    }
    class SegmentationAdapter {
        +segment_image(image, boxes, points)
    }
    class EmbeddingAdapter {
        +encode_image(image)
        +encode_text(texts)
    }
    class MockNutrifyAdapter
    class VLLMClientAdapter
    class RemoteNutrifyAdapter
    class SAM2Adapter
    class CLIPEmbeddingAdapter

    BaseAdapter <|-- VisionLanguageAdapter
    BaseAdapter <|-- SegmentationAdapter
    BaseAdapter <|-- EmbeddingAdapter
    VisionLanguageAdapter <|-- MockNutrifyAdapter
    VisionLanguageAdapter <|-- VLLMClientAdapter
    VisionLanguageAdapter <|-- RemoteNutrifyAdapter
    SegmentationAdapter <|-- SAM2Adapter
    EmbeddingAdapter <|-- CLIPEmbeddingAdapter
```

### Key design decisions

1. **Perception and arithmetic are separate.** The AI model only decides *what the food is* and *roughly how much*. Nutrition numbers are plain arithmetic over a data table, so they are reproducible and easy to audit.
2. **Adapters, not hard-wired models.** Demo mode, hosted GPU inference and vLLM all implement the same interface. Large model weights are never loaded at startup.
3. **Uncertainty is part of the output.** Results are shown as ranges, not false-precision single numbers.
4. **Humans stay in the loop.** Corrections only re-run the cheap deterministic steps, so editing feels instant.

---

## 🧰 Tech stack

| Layer | Tools |
| :--- | :--- |
| Frontend | React 18, Vite |
| Backend | Python, FastAPI, Pydantic |
| AI adapters | Qwen2.5-VL-7B via vLLM, remote GPU service, CLIP embeddings, SAM 2 segmentation |
| Fine-tuning (offline experiment; adapter not wired into the app) | Qwen2.5-VL-3B-Instruct, PyTorch, Transformers, PEFT (LoRA/QLoRA), bitsandbytes |
| Data | IFCT-based Indian food composition records, custom dish taxonomy |
| Quality | unittest suites, nutrition-data audit script, ruff, GitHub Actions CI |
| Packaging | Docker, Docker Compose, Makefile |

---

## 🚀 Quickstart

Requirements: Python 3.10+ and Node 18+. No GPU needed.

**macOS / Linux**

```bash
git clone https://github.com/ansh62949/Nutrify.git
cd Nutrify

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env

# Terminal 1: API on http://localhost:8000
uvicorn backend.main:app --reload

# Terminal 2: UI on http://localhost:5173
cd frontend
npm install
npm run dev
```

**Windows (PowerShell)**

```powershell
git clone https://github.com/ansh62949/Nutrify.git
cd Nutrify

python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env

# Terminal 1
uvicorn backend.main:app --reload

# Terminal 2
cd frontend
npm install
npm run dev
```

**Docker** (provided, not yet covered by CI)

```bash
docker compose up --build
```

**Run the tests and data audit**

```bash
python -m unittest discover -s tests -v
python -m unittest discover -s tests/backend -v
python tools/audit_nutrition_data.py
```

`make install`, `make test`, `make lint`, `make audit`, `make run-api` and `make run-web` are also available.

The UI defaults to the `mock` adapter, which returns fixed sample-thali fixtures and ignores uploaded image pixels. The offline Qwen2.5-VL-3B fine-tuned adapter is not loaded by the application. The app's vLLM client is a separate serving integration and defaults to Qwen2.5-VL-7B-Instruct; the CLIP and SAM 2 adapters are not exposed as meal-analysis modes.

---

## 🔌 API

| Method | Endpoint | What it does |
| :--- | :--- | :--- |
| `GET` | `/health` | Service status and active mode |
| `POST` | `/analyze` | Analyze a meal image: dishes, portions, nutrition |
| `POST` | `/correct` | Recalculate after the user edits dishes or grams |
| `GET` | `/taxonomy/foods` | Browse dishes (filter by category or search) |
| `GET` | `/taxonomy/categories` | List dish categories |
| `GET` | `/nutrition/lookup/{canonical_id}` | Per-100 g record with source and verification status |
| `POST` | `/rag/retrieve` | Food knowledge lookup |
| `GET` | `/models/status` | Active adapter and GPU info |

Interactive docs are available at `http://localhost:8000/docs` while the API runs.

### Security notes

- `/analyze` accepts only HTTPS image URLs, rejects localhost and resolved loopback/private/link-local/multicast/reserved addresses, disallows redirects, and applies a 5-second HTTP timeout. DNS is checked before a separate HTTP client request, so this is not a guarantee against DNS changes between check and connection. Remote response size is checked against 15 MiB after the response is read.
- Base64 image input is capped at 15,000,000 characters; Pillow validation permits JPEG, PNG and WEBP and rejects dimensions above 4096 pixels per side.
- `CORS_ORIGINS` defaults to the two local Vite origins. It is configurable, and setting it to `*` enables wildcard origins; credentials are disabled. The middleware permits GET, POST and OPTIONS, with any request header.
- `RATE_LIMIT_PER_MINUTE` defaults to 60 requests per 60-second rolling window per client IP, and is applied to `/analyze` only. State is in memory in each process; production should use a shared gateway or limiter.
- The backend security tests cover image validation, selected URL blocks and rate-limit enforcement. There is no CORS behavior test in the listed backend suite.
- CI configures Ruff with `ruff check --select E,F,W --ignore E501,E402 ...`; this check passed locally during this audit.

**Example response (abridged, from demo mode)**

```json
{
  "model_mode": "mock",
  "is_simulated": true,
  "items": [
    {
      "canonical_id": "steamed_rice",
      "quantity_grams": 150.0,
      "quantity_range_grams": [97.5, 202.5]
    }
  ],
  "nutrition": {
    "total": { "calories_kcal": 1073.1 },
    "total_uncertainty": { "calories_min": 854.0, "calories_max": 1292.2 }
  }
}
```

---

## 📁 Project structure

```
Nutrify/
├── backend/        FastAPI app, validation, rate limiting
├── nutrify/        Core logic: pipeline, nutrition, taxonomy, portions, knowledge lookup
├── ml/             adapters (mock, vLLM, remote, CLIP, SAM 2), datasets, evaluation, serving
├── frontend/       React + Vite UI
├── tools/          Data prep, CLIP/Qwen/SAM 2 experiment scripts, validators
├── configs/        Fine-tuning config (Qwen QLoRA)
├── results/        Measured CLIP results and photo-free figures
├── tests/          Unit and API tests
├── docs/           How it works, uncertainty model, data verification
└── notebooks/      Experiment and Colab runbook notebooks
```

---

## Fine-tuning (scoped to a free T4)

The T4 experiment scripts are in `tools/`. The CLIP and Qwen runs have result JSONs
listed above. The Qwen adapter is not wired into the app. SAM 2 was used only for a
visual overlay check, without an accuracy metric.

See [HOW IT WORKS](docs/HOW_IT_WORKS.md) for the pipeline, glossary, interview
walkthrough, verified-status rules, and limits.

The label file has 638 images in 635 filename-derived recipe groups. Grouped splitting keeps each group together rather than removing those images; images from the same website still share a photo style.

### Reproduce on a free Colab T4

Run the notebook stages in this order; supply the recipe-thumbnail archive as
`/content/archive.zip`. The scripts need the archive and labels, and the model
stages download their checkpoints:

```bash
git clone https://github.com/ansh62949/Nutrify.git
cd Nutrify
pip install -r requirements.txt
pip install -r requirements-finetune.txt
python -c "import huggingface_hub, transformers; print('huggingface_hub', huggingface_hub.__version__); print('transformers', transformers.__version__)"
python tools/build_labeled_subset.py --zip /content/archive.zip --out results/labels.csv
PYTHONPATH=/content/Nutrify python tools/eval_clip_zero_shot.py --zip /content/archive.zip --labels results/labels.csv
python tools/clip_linear_probe.py --zip /content/archive.zip --labels results/labels.csv --smoke --seed 0
python tools/clip_linear_probe.py --zip /content/archive.zip --labels results/labels.csv --seed 0
python tools/finetune_qwen_qlora_dish.py --zip /content/archive.zip --labels results/labels.csv --smoke --seed 0
python tools/finetune_qwen_qlora_dish.py --zip /content/archive.zip --labels results/labels.csv --seed 0
python tools/finetune_qwen_qlora_dish.py --zip /content/archive.zip --labels results/labels.csv --seed 0 --max_pixels 401408
python tools/finetune_qwen_qlora_dish.py --zip /content/archive.zip --labels results/labels.csv --seed 0 --epochs 4
pip install -q git+https://github.com/facebookresearch/sam2.git
mkdir -p checkpoints
wget -q -O checkpoints/sam2.1_hiera_large.pt https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt
python tools/sam2_visual_check.py --zip /content/archive.zip --labels results/labels.csv --seed 0
```

build_labeled_subset.py and eval_clip_zero_shot.py overwrite the committed results/labels.csv and
results/clip_zero_shot_results.*; skip them unless you want to regenerate those files. Each Qwen run
overwrites results/qlora_dish_results.json, so copy it (for example to
results/qlora_run2_maxpix401408.json) before the next run. results/qwen_sample_predictions.csv was
produced in a Colab cell from the saved adapter and is not generated by a script in this repository.

Notebook 10's separate nutrition demo command:

```bash
PYTHONPATH=/content/Nutrify python tools/demo_image_to_nutrition.py --zip /content/archive.zip --labels results/labels_reviewed.csv --out results/demo
```

| Script | Recorded status |
|---|---|
| `clip_linear_probe.py` | Holdout and 5-fold CV results recorded in `linear_probe_cv.json` |
| `finetune_qwen_qlora_dish.py` | Three Qwen runs recorded; the Qwen adapter is not wired into the app |
| `sam2_visual_check.py` | Six-image visual overlay check recorded; no accuracy or IoU |

---

## Limitations

- Demo mode shows a fixed sample thali and does **not** analyze the uploaded image.
- Labels are keyword-derived and contain errors: `karela-dahi-puri` is labelled `puri`, and a jowar upma is labelled `rava_upma`.
- Each configuration has one seed.
- Evaluation uses single-dish thumbnails only; it does not cover multi-dish meals or portion estimation.
- Images from the same website share a photo style, which may make results optimistic.
- The fine-tuned Qwen model is not wired into the app.
- SAM 2 has no ground-truth masks and was not scored.
- In the 5-fold CV, six of the 40 classes had zero probe recall (aloo_paratha, butter_chicken, curd_rice, dal_tadka, tamarind_rice, ven_pongal), so the aggregate hides weak classes.

## What I would do next

- [ ] Not done: audit a sample of labels by hand.
- [ ] Not done: use a validation split to choose settings.
- [ ] Not done: run a second seed with a matching CLIP split.
- [ ] Not done: wire the best-supported model into the app.

---

## 🙏 Acknowledgements

Built on ideas and code from FoodLMM, Segment Anything / SAM 2 and LLaVA. The earlier vendored scaffold is preserved at git tag `full-foodlmm-scaffold`, not in the working tree. Nutrition data is based on the Indian Food Composition Tables (IFCT 2017), ICMR-National Institute of Nutrition.

## 📄 License

Apache-2.0. See [LICENSE](LICENSE).

> **Disclaimer:** Nutrify is a software project for demonstration and learning. It does not provide medical or dietary advice. Consult a qualified professional for health decisions.

## Earlier zero-shot evaluation (637 images, 72 candidates)

These numbers differ from the CLIP zero-shot row in Results at a glance. Here CLIP ranks all 72 taxonomy dishes on all 637 images (0.498). In Results at a glance it ranks only the 40 labelled classes on the 125 held-out images (0.608). On all 637 images with the 40 labelled classes, the 5-fold run recorded 0.576 in results/linear_probe_cv.json.

### Zero-shot dish recognition (CLIP ViT-L/14, one T4 GPU)

Evaluated on web recipe thumbnails (400x320, one dish per image). Each image is ranked
against 72 candidate dishes from the Nutrify taxonomy with the prompt
"a photo of {name}, an Indian dish". No training or fine-tuning was involved.

| Label set | Images | Dishes | recall@1 (95% CI) | recall@3 | recall@5 |
|---|---|---|---|---|---|
| Title-matched | 637 | 40 | 0.498 (0.457-0.534) | 0.738 | 0.815 |
| Title-matched, filtered by title rules | 561 | 34 | 0.520 (0.480-0.563) | 0.765 | 0.845 |

Chance recall@1 is 0.014. The two rows are statistically
indistinguishable, and the filtered set omits dishes that fell below 5 images (butter_chicken, chicken_tikka, gulab_jamun, masala_dosa, paneer_tikka, tamarind_rice).
Frequent confusions: pakora as medu vada, chole as kala chana, rasam and sambar for each
other, and the lentil dals for one another. Per-dish numbers are in
`results/clip_zero_shot_results.md` and `results/reviewed/`.

![Per-dish recall@1](results/figures/per_dish_recall.png)

### Image to dish to estimated nutrition (demo)

For each image, CLIP's top dish is looked up in the Nutrify nutrition table and scaled to
that dish's typical serving. **Portion size is not estimated from the image**, so every
image of a dish gets the same serving. The table shows how far the nutrition estimate is
from the labeled dish's value when CLIP picks the wrong dish, compared with picking a
random dish (561 images, same typical-serving assumption).

| Per typical serving | Mean abs. error (CLIP dish) | Mean abs. error (random dish) |
|---|---|---|
| Calories (kcal) | 48.3 | 134.8 |
| Protein (g) | 1.8 | 8.7 |
| Carbohydrates (g) | 6.4 | 18.0 |
| Fat (g) | 2.7 | 8.8 |
| Fiber (g) | 1.3 | 3.3 |

Calories were within 20% of the labeled dish's value for 64.2% of images.
A random sample of 12 images with predicted dish and nutrition is in `results/demo/demo_results.md`.
These are estimates for software development, not medical or dietary advice.

![Sample predictions](results/figures/demo_prediction_cards.png)

![Top confusions](results/figures/top_confusions.png)

### Limitations of this evaluation

- Labels were derived by keyword-matching recipe titles and were not checked image by image.
  The filter rules were written after inspecting a sample of labels.
- Images are single-dish web thumbnails, not photographs of full meals.
- The images come from a third-party archive of recipe-site thumbnails. Rights remain with
  the original publishers, and the images are not included in this repository.
- These results do not measure multi-dish detection, segmentation, portion estimation or
  nutrition accuracy against measured meals. Those remain planned work.

Full run with outputs: `notebooks/10_clip_eval_and_nutrition_demo.ipynb`. Reproduce with `tools/build_labeled_subset.py`, `tools/eval_clip_zero_shot.py`,
`tools/demo_image_to_nutrition.py` (all need the image archive, which you must supply).

