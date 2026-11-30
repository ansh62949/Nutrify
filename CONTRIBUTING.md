# Contributing to Nutrify

Thank you for your interest in contributing to **Nutrify: Indian Food Intelligence & Nutrition Estimation System**.

Nutrify is an open research and engineering project committed to technical rigor, scientific honesty, reproducible code, and traceable nutritional science.

---

## Code of Conduct & Core Policies

1. **CPU Reproducibility First**:
   All core application features (FastAPI backend, deterministic nutrition math, taxonomy discovery, interactive corrections, RAG search, and mock inference) MUST remain fully runnable on CPU without downloading multi-gigabyte neural network weights.

2. **Zero Fabricated Results**:
   Never commit unmeasured accuracy, latency, or calorie-error numbers. If reporting future or projected metrics, explicitly label them as *"Projected estimate, not measured"*.

3. **Traceable Nutrition Provenance**:
   All nutritional data must reference the Indian Food Composition Tables (IFCT 2017) published by ICMR-NIN. Unverified records must be explicitly marked as `code_verified = False` per `docs/DATA_VERIFICATION.md`.

4. **Security by Design**:
   Never allow client-controlled server-side request forgery (SSRF), never return raw stack traces to clients, and validate all base64 and image file payloads strictly.

---

## Local Development Setup

### 1. Prerequisites
- Python 3.10+ (Python 3.11 or 3.12 recommended)
- Node.js 18+ and npm
- Git

### 2. Quick Setup
```bash
# Clone the repository
git clone https://github.com/your-username/nutrify.git
cd nutrify

# Create and activate virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

# Install CPU dependencies
pip install -r requirements.txt

# Run full test suite
python -m unittest discover -s tests
python -m unittest discover -s tests/backend
```

### 3. Frontend Setup
```bash
cd frontend
npm install
npm run dev
```

---

## Pre-Commit Checklist

Before opening a pull request, run:
```bash
# 1. Compile all Python sources
python -m compileall -q nutrify backend ml tools tests

# 2. Lint changed code with Ruff
ruff check --select E,F,W --ignore E501,E402 backend nutrify ml/adapters tools tests

# 3. Run all test suites
python -m unittest discover -s tests
python -m unittest discover -s tests/backend

# 4. Run data and notebook validation scripts
python tools/audit_nutrition_data.py
python tools/validate_configs.py
python tools/validate_indian_dataset.py
python tools/validate_notebooks.py

# 5. Verify frontend production build
cd frontend && npm run build
```

---

## Pull Request Guidelines

- **Atomic Commits**: Group related changes into small, reviewable commits with clear imperative commit messages.
- **Test Coverage**: Every bug fix, new adapter, or schema change must include corresponding unit tests in `tests/` or `tests/backend/`.
- **No Weights in Git**: Never commit `.pt`, `.pth`, `.bin`, `.safetensors`, `.onnx`, or raw multi-megabyte image datasets to Git.
