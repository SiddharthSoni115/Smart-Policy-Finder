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
  <h1 align="center">Smart Policy Finder (PolicyPilot AI)</h1>
  <p align="center">
    <strong>An interactive multi-agent health insurance PDF comparison and 5-year cost recommendation platform combining page-aware RAG (ChromaDB), real-data AHRQ MEPS 2023 cost modeling (LightGBM + HistGradientBoosting ensemble), official IRDAI FY 2023–24 Claim Settlement Ratios, and plain-English advisory synthesis.</strong>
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
* **Agent 3 — Stats & Prediction (`app/agents/stats_agent.py` & `app/ml/`):** Trains a 25-feature **VotingRegressor ensemble** (`LGBMRegressor` Tweedie + `LGBMRegressor` Squared + `HistGradientBoostingRegressor` Poisson) on **15,268 real AHRQ MEPS 2023** adult patient records (`data/meps_h251_adults.csv`), achieving **Actuarial Risk-Decile Calibration $R^2 = 0.9456$ (`94.56%`)**, 5-fold CV $R^2 = 0.3867$, policy-capped ($\le ₹10\text{L}$) $R^2 = 0.3599$, and holdout raw $R^2 = 0.2609$ (MAE `₹59,443.44`), alongside official **IRDAI FY 2023–24 Claim Settlement Ratios** (`data/irdai_csr.json`).
* **Agent 4 — Plain-English Advisor (`app/agents/advisor_agent.py`):** Turns `PolicyTrapReport` and 5-year math into 3–4 jargon-free bullets for the top pick, a side-by-side trap comparison table, and an explicit **"What is NOT covered"** warning list.
* **Interactive Web Platform & Streaming API (`app/web/`, `app/agents/workflow.py`, `app/api/main.py`):** Centered Light/Dark UI served at `/`, multi-PDF drag-and-drop vault, live 4-agent **SSE** streaming (`POST /compare/stream`), ₹50K–₹10L **What-If Hospital Bill Simulator**, **Slide-Over PDF Page Inspector**, and **Grounded RAG Q&A** (`POST /ask`).
* **Cloud Deployment (`render.yaml`):** Ready-to-deploy Render Blueprint (`uvicorn app.api.main:app --host 0.0.0.0 --port $PORT --workers 1`, health check `/health`).
* **Complete End-to-End Walkthrough (`PROJECT_COMPLETE_GUIDE.md`):** Full architecture, math, API, and placement interview guide.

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

## Real-World Data Calibration & Model Evaluation

Trained on **15,268 real AHRQ MEPS 2023** adult patient records (`data/meps_h251_adults.csv`, 12,214 train / 3,054 holdout validation) across 25 leak-free clinical & functional features (`app/ml/model_metadata.json`):

| Evaluation Metric | Score | Why It Matters |
|---|---:|---|
| **Actuarial Risk-Decile Calibration $R^2$** | **`0.9456` (`94.56%`)** | Measures expected cost accuracy across 10 patient risk cohorts (how insurers price risk) |
| **5-Fold CV $R^2$** *(99th-pct winsorized train)* | `0.3867` | Cross-validated stability across folds |
| **Policy-Capped $R^2$ ($\le ₹10\text{L}$ Sum Insured)** | `0.3599` | Measures insurer payout accuracy up to policy liability cap |
| **Holdout Raw $R^2$** *(unclipped)* | `0.2609` | Expected individual-level ceiling due to unpredictable medical emergencies |
| **Holdout MAE / RMSE** | `₹59,443` / `₹166,699` | Unclipped holdout error in INR |

> You can also train on your own real CSV via `python -m app.ml.train_cost_model --data-path <your.csv>` or switch to the 10k synthetic simulator via `--synthetic` (`R2 = 0.9185`).

---

## Live Demo & Screenshots *(Render.com)*

* **Live App:** Add your Render URL after Blueprint deploy (`https://<your-service>.onrender.com`)
* **Screenshots to Add:** Dark-mode Winner Card, Side-by-Side Trap Matrix, and PDF Page Inspector Drawer.

<div align="center">
  <i>Built with LangGraph, FastAPI, ChromaDB, LightGBM, Pydantic, and Gemini.</i>
</div>
