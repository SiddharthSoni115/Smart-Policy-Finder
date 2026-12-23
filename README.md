<div align="center">
  <img src="https://img.shields.io/badge/Python-3.13-blue?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/LangGraph-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white" alt="LangGraph" />
  <img src="https://img.shields.io/badge/ChromaDB-Vector_DB-FF6F00?style=for-the-badge" alt="ChromaDB" />
  <img src="https://img.shields.io/badge/LightGBM-ML_Cost_Model-2E8B57?style=for-the-badge" alt="LightGBM" />
  <img src="https://img.shields.io/badge/Pydantic-E92063?style=for-the-badge&logo=pydantic&logoColor=white" alt="Pydantic" />
  <img src="https://img.shields.io/badge/Pytest-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white" alt="Pytest" />
</div>

<br />

<div align="center">
  <h1 align="center">Smart Policy Finder</h1>
  <p align="center">
    <strong>A multi-agent health insurance comparison and 5-year cost recommendation engine combining page-aware RAG over Indian policy PDFs (ChromaDB), LightGBM medical cost prediction, Claim Settlement Ratio reliability scoring, and plain-English advisory synthesis.</strong>
  </p>
</div>

---

## System Architecture

Smart Policy Finder pairs a page-aware PDF ingestion & ChromaDB retrieval pipeline with a sequential **4-Agent LangGraph** workflow (`Profile -> Comparison -> Stats -> Advisor`) and a **LightGBM** 5-year hospitalization cost predictor, exposed via **FastAPI**.

```mermaid
flowchart LR
    User(["User / Client"]) -->|POST /upload-policies| Upload["PDF Ingestion (app/rag/pdf_loader.py)"]
    Upload --> Chroma[("ChromaDB (data/chroma_db)")]
    User -->|POST /compare| API["FastAPI Backend (app/api/main.py)"]

    subgraph LangGraph["4-Agent LangGraph Pipeline (app/agents/workflow.py)"]
        API --> Profile["1. Profile Agent (profile_agent.py)"]
        Profile -->|Tier1/2/3 + PEDs| Compare["2. Policy Comparison Agent (comparison_agent.py)"]
        Compare -->|Page-Cited PolicyTrapReport| Stats["3. Stats & Prediction Agent (stats_agent.py)"]
        Stats -->|5-Yr Cost + CSR Risk| Advisor["4. Advisor Agent (advisor_agent.py)"]
    end

    Compare <-->|Top-k Clause Retrieval| Chroma
    Compare <-.->|Optional LLM Extraction| Gemini["Gemini API (gemini-3.5-flash-lite)"]
    Stats -->|predict_5yr_bill| ML["LightGBM Cost Model (app/ml/cost_model.pkl)"]
    Advisor -->|Plain-English Report| API
```

## Core Technologies

* **Agent 1 — Profile Validation (`app/agents/profile_agent.py`):** Validates raw user JSON into `UserProfile`, normalizes Indian cities to `Tier1` / `Tier2` / `Tier3` (`Delhi` / `Mumbai` -> `Tier1`), and deduplicates pre-existing conditions.
* **Agent 2 — Policy Comparison (`app/agents/comparison_agent.py`):** Queries persistent local [ChromaDB](https://www.trychroma.com/) (`data/chroma_db`) per policy with strict metadata filtering (`policy_name`, `page_number`). Supports deterministic offline regex extraction and optional **Gemini API** extraction (`use_llm=True`), returning `"Not specified"` whenever a clause is absent.
* **Agent 3 — Stats & Prediction (`app/agents/stats_agent.py` & `app/ml/`):** Trains a 5-fold CV tuned **LightGBM Regressor** (`app/ml/train_cost_model.py` -> `cost_model.pkl`, validation RMSE `₹78,126.58`, R2 `0.9185`, 5-fold CV R2 `0.9270`) on synthetic Indian medical costs, exposes `predict_5yr_bill(age, city, pre_existing_conditions)`, and ranks policies by **Real 5-Year Expected Cost** factoring in co-pay %, room rent cap penalties, excluded consumables, and Claim Settlement Ratio (CSR) reliability risk.
* **Agent 4 — Plain-English Advisor (`app/agents/advisor_agent.py`):** Turns `PolicyTrapReport` and 5-year math into 3–4 jargon-free bullets for the top pick, a side-by-side trap comparison table, and an explicit **"What is NOT covered"** warning list.
* **Orchestration & API (`app/agents/workflow.py`, `app/api/main.py`):** Wired sequentially with [LangGraph](https://langchain-ai.github.io/langgraph/) `StateGraph` and served via **FastAPI** (`GET /health`, `POST /upload-policies`, `POST /compare`).
* **Build Documentation (`scripts/generate_workflow_pdf.py`):** Generates [workflow.pdf](workflow.pdf) documenting every implementation step (What, Why, and How).

---

## How to Run Locally

### Prerequisites
1. **Python 3.11+** (tested on Python 3.13)
2. Copy `.env.example` to `.env` (set `GEMINI_API_KEY` if using live Gemini extraction):
   ```bash
   cp .env.example .env
   ```

### Local Setup & Start Server
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pip install -r requirements.txt

# Generate sample Indian policy PDFs and train the LightGBM 5-year cost model
python data/generate_sample_policies.py
python -m app.ml.train_cost_model

# Start FastAPI server
uvicorn app.api.main:app --reload
```

Open **http://127.0.0.1:8000/docs** in your browser for interactive Swagger UI.

---

## API Endpoints, Pipeline & Testing

```bash
# 1. Index sample PDFs and print extracted PolicyTrapReport JSON
python scripts/test_comparison_agent.py

# 2. Run all unit & integration tests (39 tests)
pytest -v

# 3. Run linter
ruff check .

# 4. Run 15-case golden dataset evaluation (extraction accuracy & citation faithfulness)
python evals/run_evals.py

# 5. Regenerate workflow.pdf
python scripts/generate_workflow_pdf.py
```

---

## Sample Request to Test (`POST /compare`)

```bash
curl -X POST http://127.0.0.1:8000/compare \
  -H "Content-Type: application/json" \
  -d '{
    "age": 55,
    "city": "Delhi",
    "family_size": 1,
    "pre_existing_conditions": ["Diabetes"],
    "annual_budget": 25000.0
  }'
```

**What it returns:**
* `normalized_profile`: `city_tier: "Tier1"`, `pre_existing_conditions: ["diabetes"]`
* `trap_reports`: Page-cited co-pay %, room rent limit, PED waiting period, disease sub-limits, and consumables coverage
* `cost_rankings`: Policies ranked lowest-to-highest by `real_5yr_expected_cost` with `reliability_risk_score`
* `recommendation`: Best policy pick + 3–4 plain-English bullets, side-by-side trap table, and `"What is NOT covered"` warnings

---

## Automated Evaluation

Evaluated across **15 ground-truth cases** in `evals/golden_dataset.json` via `evals/run_evals.py`:
* **Extraction Accuracy** (co-pay, waiting period, premium): **100.00% (45/45)**
* **Citation Faithfulness** (exact PDF page + quoted rule text grounded): **100.00% (90/90)**
* **Hallucinations Flagged**: **0**

---

## ML Cost Model Optimization ($R^2$ Progression)

Iterative improvements applied to `app/ml/train_cost_model.py` on realistic right-skewed Indian hospitalization claims:

| Step | Change Applied | Holdout $R^2$ | Validation RMSE |
|---:|---|---:|---:|
| Baseline | 3 features (`age`, `city_tier`, `pre_existing_count`) + realistic skewed claim variance (1,000 rows) | `0.7295` | `₹103,800.53` |
| 1 | Added 7 stronger clinical & utilization features (`has_cardiac`, `has_diabetes`, `has_renal`, `past_claims_count`, `family_size`, `sum_insured_lakhs`, `hospital_tier`) | `0.8924` | `₹95,368.62` |
| 2 | Log-transformed target (`np.log1p` / `np.expm1`) via `TransformedTargetRegressor` | `0.8894` | `₹96,666.68` |
| 3 | Engineered domain interaction features (`age_x_ped`, `is_senior`) | `0.8972` | `₹93,210.37` |
| 4 | Scaled dataset (`1,000 -> 10,000` rows) + 99.5th-percentile training target winsorization | `0.9158` | `₹79,416.64` |
| 5 | 5-fold CV hyperparameter tuning (`RandomizedSearchCV` over trees, depth, leaves, LR, subsample, colsample) | **`0.9185`** *(CV: `0.9270`)* | **`₹78,126.58`** |

<div align="center">
  <i>Built with LangGraph, FastAPI, ChromaDB, LightGBM, Pydantic, and Gemini.</i>
</div>
