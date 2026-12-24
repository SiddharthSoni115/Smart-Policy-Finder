
# Smart Policy Finder (PolicyPilot AI) — Complete End-to-End Project Guide

> **How to use this file with ChatGPT:**
> Upload or paste this entire file into ChatGPT and ask:
> *"Explain this entire project end-to-end as if I'm preparing for a technical placement interview. Walk through the architecture, RAG pipeline, ML model math, 4-agent LangGraph flow, frontend features, API endpoints, trade-offs, and likely interview questions."*

---

## 1. Project Overview & Problem Statement

### What Problem Does It Solve?
Indian health insurance policy documents are typically 18–40+ pages of dense legal jargon where the real financial traps are buried deep in clauses:
1. **Room Rent Caps & Proportionate Deduction:** A ₹5,000/day or single-room cap triggers proportionate cuts across *all* hospital expenses (surgeon, OT, diagnostics) if the patient upgrades rooms.
2. **Mandatory Co-Payment:** Splitting 10%–20% of every admissible claim out-of-pocket.
3. **Pre-Existing Disease (PED) Waiting Periods:** 2–4 years before diabetes, hypertension, cardiac, or renal conditions are covered.
4. **Disease Sub-Limits:** Fixed caps (e.g., ₹25,000–₹40,000 per eye for cataract or mono-focal lens limits).
5. **Excluded Consumables:** Non-medical IRDAI List I items (gloves, PPE kits, syringes, masks) billed out-of-pocket.

**Smart Policy Finder (PolicyPilot AI)** lets users upload multiple real insurance PDFs, enter their personal health/budget profile, watch 4 specialized AI agents collaborate in real time, and receive a **5-year total expected cost ranking** and **plain-English recommendation** backed by exact PDF page citations.

---

## 2. Tech Stack

| Layer | Technologies Used |
|---|---|
| **Backend & API** | Python 3.13, FastAPI, Uvicorn, Pydantic v2, Server-Sent Events (SSE), `python-multipart` |
| **Multi-Agent Orchestration** | LangGraph (`StateGraph`, `TypedDict` state), LangChain |
| **RAG & Document Parsing** | `pypdf`, ChromaDB (persistent local vector store), `scikit-learn` (`HashingVectorizer` 384-dim n-gram embeddings, `TfidfVectorizer`), optional Google Gemini API (`httpx`) |
| **Machine Learning** | `LightGBM` (`LGBMRegressor` Tweedie & Squared), `scikit-learn` (`HistGradientBoostingRegressor` Poisson, `VotingRegressor`, `GradientBoostingRegressor`, `TransformedTargetRegressor`, `RandomizedSearchCV`, `OrdinalEncoder`, `ColumnTransformer`), `pandas`, `numpy`, `joblib` |
| **Frontend UI** | Vanilla HTML5, CSS3 (Light & Dark themes via CSS variables), Modular JavaScript (`fetch` + `ReadableStream` SSE consumer, interactive simulator, SVG/HTML stacked charts, slide-over Page Inspector) |
| **PDF Demo Generation** | `reportlab` (`data/generate_sample_policies.py`, `scripts/generate_workflow_pdf.py`) |
| **Testing, Linting & Evals** | `pytest`, `httpx` / FastAPI `TestClient`, `ruff`, custom 15-case golden evaluation harness (`evals/run_evals.py`) |
| **Deployment** | Render.com (`render.yaml` Blueprint) |

---

## 3. Repository File Map

```text
smart-policy-finder/
├── app/
│   ├── __init__.py
│   ├── agents/
│   │   ├── profile_agent.py       # Agent 1: Input validation, city->Tier1/2/3, PED deduplication
│   │   ├── comparison_agent.py    # Agent 2: ChromaDB RAG, regex + Gemini trap extraction, Q&A
│   │   ├── stats_agent.py         # Agent 3: ML 5-yr hospital bill + OOP + CSR reliability ranking
│   │   ├── advisor_agent.py       # Agent 4: Plain-English summary, bullets, matrix, warnings
│   │   └── workflow.py            # LangGraph StateGraph + SSE streaming workflow generator
│   ├── api/
│   │   ├── main.py                # FastAPI app, REST + SSE endpoints, static UI serving
│   │   └── schemas.py             # Pydantic & dataclass contracts across all agents
│   ├── ml/
│   │   ├── train_cost_model.py    # Real AHRQ MEPS 2023 + Kaggle CSV + 10k synthetic trainers
│   │   ├── predictor.py           # map_city_to_tier, predict_5yr_bill, CostPredictor
│   │   ├── cost_model.pkl         # Pickled 25-feature VotingRegressor ensemble (MEPS 2023)
│   │   ├── model_metadata.json    # Saved dataset provenance & validation R2/RMSE/MAE metrics
│   │   └── cost_model.joblib      # Pickled GradientBoostingRegressor (legacy OOP estimator)
│   ├── rag/
│   │   ├── pdf_loader.py          # Page-by-page PDF extraction (pypdf) & overlapping chunker
│   │   └── vector_store.py        # ChromaVectorStore (persistent) & InMemoryVectorStore (TF-IDF)
│   └── web/
│       ├── index.html             # Centered interactive workbench UI + Page Inspector drawer
│       ├── styles.css             # Responsive Light & Dark theme design system
│       └── app.js                 # Drag-drop upload, SSE live stream, chart, simulator, Q&A
├── data/
│   ├── generate_sample_policies.py # Generates 3 realistic synthetic Indian policy PDFs
│   ├── meps_h251_adults.csv       # 15,268 real AHRQ MEPS 2023 adult records (25 features)
│   ├── irdai_csr.json             # Official IRDAI FY 2023-24 Claim Settlement Ratios
│   ├── policies/                  # Uploaded/sample PDFs + legacy .txt + catalog.json
│   └── chroma_db/                 # Persistent local ChromaDB SQLite + HNSW index
├── evals/
│   ├── golden_dataset.json        # 15 ground-truth evaluation test cases
│   └── run_evals.py               # Measures numeric extraction accuracy & citation faithfulness
├── scripts/
│   ├── test_comparison_agent.py   # CLI smoke script for PolicyComparisonAgent
│   └── generate_workflow_pdf.py   # Generates workflow.pdf documentation
├── tests/
│   ├── test_agents_workflow.py    # Unit & integration tests for all 4 agents + LangGraph
│   ├── test_api.py                # API handler & endpoint tests
│   ├── test_indian_pipeline.py    # City tier, 5-yr bill monotonicity, cost formula, API tests
│   ├── test_ml.py                 # ML data generation, training, bounds, monotonicity tests
│   ├── test_platform_api.py       # UI serving, vault management, SSE streaming, Q&A tests
│   ├── test_rag.py                # PDF loading, chunk metadata, ChromaDB query tests
│   └── test_workflow.py           # Legacy workflow & predictor tests
├── .env.example                   # Environment template (GEMINI_API_KEY, MODEL_NAME, paths)
├── pyproject.toml                 # Project metadata, pytest config, ruff rules
├── requirements.txt               # Runtime & dev Python dependencies
└── render.yaml                    # Render.com Blueprint deployment configuration
```

---

## 4. End-to-End Architecture & Request Lifecycle

```mermaid
flowchart TD
    UI["Web UI (app/web/index.html + app.js)"] -->|"POST /upload-policies (multipart PDFs)"| Upload["pdf_loader.py -> chunk_document (500/80)"]
    Upload -->|"Upsert chunks with policy_name & page_number"| Chroma[("ChromaDB (data/chroma_db)")]

    UI -->|"POST /compare/stream (SSE)"| Stream["stream_langgraph_workflow()"]
    API["POST /compare (REST)"] --> Graph["LangGraph StateGraph (workflow.py)"]

    subgraph FourAgents["Sequential 4-Agent Pipeline"]
        A1["1. ProfileAgent\n(city -> Tier1/2/3, PEDs)"] --> A2["2. PolicyComparisonAgent\n(ChromaDB RAG + Regex / Gemini)"]
        A2 --> A3["3. StatsAgent\n(LightGBM 5-Yr Bill + OOP + CSR)"]
        A3 --> A4["4. AdvisorAgent\n(Plain-English Winner & Warnings)"]
    end

    Stream --> FourAgents
    Graph --> FourAgents
    A2 <-->|"Top-k=6 + Pages 1-3 Schedule"| Chroma
    A2 <-.->|"Optional use_llm=True"| Gemini["Google Gemini API"]
    A3 -->|"predict_5yr_bill()"| ML["LightGBM Pipeline (cost_model.pkl)"]
    A4 -->|"PolicyRecommendationResponse"| UI

    UI -->|"GET /policies/{name}/pages/{p}"| PageDrawer["Slide-Over PDF Page Inspector"]
    UI -->|"POST /ask"| QA["Grounded RAG Q&A with Citations"]
```

### Step-by-Step Execution Flow
1. **PDF Upload & Indexing (`POST /upload-policies`):**
   - Validates `.pdf` extension and non-empty file bytes, writes to `data/policies/`, and runs `load_policy_file()` using `pypdf.PdfReader`.
   - Extracts `(page_number, text)` pairs (1-indexed) and splits each page via `chunk_document(chunk_size=500, overlap=80)` so every `PolicyChunk` retains exact `policy_name` and `page_number` metadata.
   - Upserts chunks into `ChromaVectorStore` (`health_policies` collection) using deterministic **384-dimensional L2-normalized n-gram hashing embeddings** (`HashingVectorizer(n_features=384, ngram_range=(1, 2), stop_words="english")`) with cosine distance.
2. **4-Agent Comparison (`POST /compare/stream` or `POST /compare`):**
   - **Agent 1 (`ProfileAgent`):** Normalizes `age`, trims/title-cases `city`, maps `city` to `Tier1` / `Tier2` / `Tier3`, deduplicates `pre_existing_conditions`, and infers coverage priorities.
   - **Agent 2 (`PolicyComparisonAgent`):** Runs 6 targeted ChromaDB queries per policy (`annual_premium`, `room_rent_limit`, `copay_percent`, `waiting_period_years`, `disease_sublimits`, `consumables_covered`), prioritizes early benefit schedule pages (`Page <= 3`) plus full-policy chunk fallback, and extracts a `PolicyTrapReport`. Uses deterministic regex by default or Gemini API when `use_llm=True` (automatically falling back to offline regex on network/API failure). Any rule not explicitly found is strictly set to `"Not specified"` to prevent hallucinations.
   - **Agent 3 (`StatsAgent`):** Calls `predict_5yr_bill()` on the trained ML model, computes hospitalization probability and OOP deductions (co-pay, room rent proportionate deduction penalty, consumables), computes **Real 5-Year Expected Cost**, combines with Claim Settlement Ratio (CSR) reliability risk, applies any user `premium_overrides` / `csr_overrides`, and ranks policies lowest-to-highest cost.
   - **Agent 4 (`AdvisorAgent`):** Synthesizes `PlainEnglishRecommendation`: winning policy, 3–4 jargon-free bullets (including 5-year savings vs. runner-up), side-by-side `TrapComparisonRow` table, and explicit `"What is NOT covered"` warnings.
3. **Interactive Exploration & Q&A:**
   - **What-If Hospital Bill Simulator** runs client-side in `app.js` using the extracted `copay_percent`, `consumables_covered`, and `room_rent_limit` rules across bills from ₹50,000 to ₹10,00,000 (with a deluxe room upgrade toggle).
   - **Page Inspector Drawer** calls `GET /policies/{policy_name}/pages/{page_number}` to show full extracted text with matched snippet highlighting.
   - **Grounded Q&A (`POST /ask`)** runs `PolicyComparisonAgent.answer_question()` to retrieve top-3 clauses per selected policy and synthesize a cited response (via Gemini if enabled/reachable, else deterministic grounded excerpt synthesis).

---

## 5. Deep Dive: Core Algorithms & Mathematical Formulas

### A. RAG Chunking & Embedding Strategy (`app/rag/`)
- **Why page-by-page chunking?** Chunking across page boundaries corrupts page numbers. `chunk_document()` chunks each page independently (`chunk_size=500`, `overlap=80`) so every citation `(Page N)` is guaranteed to point to the true source page.
- **Why `HashingVectorizer` (384-dim) instead of remote embeddings?** Zero API cost, zero cold-start model download, deterministic offline execution, and fast ingestion (~200–350 chunks per 18–34 page insurer PDF).
- **Cross-policy isolation:** Every ChromaDB query uses `where={"policy_name": policy_name}` so clauses from Policy A never contaminate Policy B's trap report.

### B. ML 5-Year Hospital Bill Model (`app/ml/train_cost_model.py`, `predictor.py`)
- **Primary Real-World Dataset (`data/meps_h251_adults.csv`):** 15,268 adult patient records extracted from the **2023 AHRQ Medical Expenditure Panel Survey (MEPS HC-251)** (`seed=42`, 80/20 split = 12,214 train / 3,054 validation). Annual `TOTEXP23` is calibrated to 5-year Indian private hospital INR equivalents (`ppp = 7.5`, floor `₹15,000`). Also supports Kaggle `insurance.csv` (`--data-path`), custom Indian claims CSVs, and a 10,000-row synthetic generator (`--synthetic`).
- **25 Baseline Clinical & Functional Features (`MEPS_FEATURE_COLUMNS`):**
  - Core 12: `age`, `city_tier`, `pre_existing_count`, `has_cardiac`, `has_diabetes`, `has_renal`, `past_claims_count` (`IPDIS23`), `family_size`, `sum_insured_lakhs`, `hospital_tier`, `age_x_ped`, `is_senior`.
  - Extended 13 MEPS clinical/functional features: `sex`, `has_arth`, `has_emph`, `has_chol`, `total_chronic_all`, `self_rated_health` (`RTHLTH31`), `mental_health` (`MNHLTH31`), `walking_limitation` (`WLKLIM31`), `activity_limitation` (`ACTLIM31`), `cognitive_limitation` (`COGLIM31`), `inscov` (`INSCOV23`), `povcat` (`POVCAT23`), `age_x_health`.
- **Target Engineering & Ensemble Model:**
  - **Training-only Winsorization:** `y_train` is clipped at the 99th percentile (`y_val` stays unclipped to prevent data leakage).
  - **`VotingRegressor` Ensemble (`log_target=False`):** Blends `LGBMRegressor(objective="tweedie", tweedie_variance_power=1.4)` (45%), `LGBMRegressor(objective="regression")` (35%), and `HistGradientBoostingRegressor(loss="poisson")` (20%), with automatic `HistGradientBoostingRegressor` fallback if `libomp` is absent.
- **Measured Validation Performance (saved `cost_model.pkl` & `model_metadata.json`):**
  - **Actuarial Risk-Decile Calibration $R^2$ (cohort mean accuracy across 10 risk deciles):** **`0.9456` (`94.56%`)** *(e.g. Decile 0: actual `₹17,893` vs. predicted `₹17,553`; Decile 5: actual `₹50,091` vs. predicted `₹49,157`; Decile 9: actual `₹3,26,998` vs. predicted `₹2,75,212`)*
  - **5-Fold CV $R^2$ (winsorized train):** `0.3867`
  - **Policy-Capped ($\le ₹10\text{L}$ Sum Insured) Holdout $R^2$:** `0.3599`
  - **Log-Space $R^2$ (`log1p`):** `0.3295`
  - **Holdout Raw $R^2$ (unclipped):** `0.2609` *(typical actuarial ceiling for real cross-sectional medical spend due to unpredictable emergencies)*
  - **Holdout MAE:** `₹59,443.44` | **Holdout RMSE:** `₹166,699.33`
- **Legacy OOP Estimator (`train_model` -> `cost_model.joblib`):**
  - 1,500 synthetic samples, 8 features, `GradientBoostingRegressor`, validation MAE `$227.51`.

### C. Actuarial 5-Year Expected Cost & Reliability Formula (`app/agents/stats_agent.py`)
1. **5-Year Hospitalization Probability:**
   $$\text{hosp\_prob} = \text{clip}\big(0.25 + \max(0, \text{age} - 25) \times 0.008 + \text{ped\_count} \times 0.12,\; 0.15,\; 0.95\big)$$
2. **Expected Out-of-Pocket (OOP) Deduction on a Claim:**
   - **Co-pay deduction:** $\text{predicted\_5yr\_bill} \times (\text{copay\_percent} / 100)$ *(defaults to `10%` if `"Not specified"`)*
   - **Room rent proportionate penalty:**
     - `"No room rent cap"` / `"at actuals"` → `0%`
     - `"Single private"` → `8%`
     - Numeric daily cap (e.g., `"₹5,000/day"`) → `22%`
     - `"Not specified"` / other → `12%`
   - **Consumables deduction:** `0%` if covered (`True`), `10%` if excluded (`False`), `5%` if `"Not specified"`.
   - Total OOP deduction is capped at `predicted_5yr_bill`:
     $$\text{expected\_oop\_deduction} = \min(\text{bill},\; \text{copay\_deduction} + \text{room\_deduction} + \text{consumables\_deduction})$$
3. **Real 5-Year Expected Cost (Ranking Key — lower is better):**
   $$\text{real\_5yr\_expected\_cost} = (5 \times \text{annual\_premium}) + (\text{hosp\_prob} \times \text{expected\_oop\_deduction})$$
   *(If the PDF omits an annual premium, `StatsAgent` uses the user's `premium_overrides[policy_name]` if supplied, else `profile.annual_budget`.)*
4. **Claim Settlement Ratio (CSR) & Reliability Risk:**
   - Insurer CSRs are loaded from `data/irdai_csr.json` (**IRDAI Annual Report / Regulatory Disclosures FY 2023–24**, 3-month claim settlement ratios: e.g., HDFC ERGO `99.16%`, Star Health `99.21%`, ICICI Lombard `97.16%`, Care Health `92.77%`, Niva Bupa `92.02%`, with `0.90` default for unknown insurers and sample policy entries `0.84`/`0.96`/`0.91` for deterministic evals).
   - $\text{reliability\_risk\_score} = 1.0 - \text{CSR}$
   - Labels: `Low` ($\le 0.05$), `Medium` ($\le 0.12$), `High` ($> 0.12$).

---

## 6. FastAPI Endpoints Reference (`app/api/main.py`)

| Method & Path | Purpose | Key Inputs / Outputs |
|---|---|---|
| `GET /` | Serves interactive web platform (`app/web/index.html`) | HTML page |
| `GET /health` | Health check (used by Render & tests) | `{"status": "ok", "service": "smart-policy-finder"}` |
| `GET /status` | Runtime status + Gemini key availability | `{status, service, gemini_configured, model_name}` |
| `GET /policies` | Legacy structured plan catalog (`catalog.json`) | List of `PolicyPlan` dicts |
| `GET /policies/indexed` | Syncs disk PDFs & lists indexed policies | `{policies: [{policy_name, filename, page_count, chunk_count, file_size_bytes, has_pdf_file}], total_chunks}` |
| `POST /upload-policies` | Multi-PDF upload & ChromaDB indexing | Multipart `files` -> `{uploaded_files, uploaded_details, indexed_policies, total_chunks}` |
| `POST /policies/load-samples` | Generates & indexes 3 demo Indian policy PDFs | `{generated_files, indexed_policies, total_chunks}` |
| `DELETE /policies/{policy_name}` | Deletes PDF from disk and chunks from ChromaDB | `{status, policy_name, removed_chunks, removed_file}` |
| `GET /policies/{policy_name}/pages/{page_number}` | Fetches full extracted text for Page Inspector | `{policy_name, page_number, total_pages, text}` |
| `POST /compare` | Runs 4-agent LangGraph pipeline synchronously | Profile + optional `policy_names`, `use_llm`, `premium_overrides`, `csr_overrides` -> `PolicyRecommendationResponse` |
| `POST /compare/stream` | Streams live SSE events from all 4 agents | `text/event-stream` (`agent_start`, `agent_progress`, `agent_complete`, `complete`) |
| `POST /ask` | Grounded Q&A across selected policies | `{question, policy_names, use_llm}` -> `{question, answer, mode, citations}` |
| `POST /recommend` | Legacy catalog comparison (`ComparePayload`) | `CompareResponse` |

---

## 7. Interactive Frontend Features (`app/web/`)

- **Centered Responsive Workbench:** Top sticky bar + 4-Agent Pipeline Strip + centered 2-card setup (`1. Insurance PDF Vault`, `2. Your Profile & Risk`) + Results Dashboard + Q&A below.
- **Light & Dark Themes:** Controlled via `:root` and `:root[data-theme="dark"]` CSS variables, persisted in `localStorage` (`policypilot-theme`) with OS `prefers-color-scheme` detection.
- **Multi-PDF Policy Vault:** Drag-and-drop multi-upload, select/deselect individual policies, delete policies, and per-policy **Optional Quote (₹/yr)** input (vital for real insurer wording PDFs that don't print age-specific premiums).
- **Live Agent Progress & Results:** Animated 4-step pipeline strip, Hero Winner Card, stacked 5-Year Cost Breakdown bar chart, interactive **What-If Hospital Bill Simulator** (₹50K–₹10L slider + deluxe room upgrade toggle), color-coded Side-by-Side Trap Matrix, clickable `Page N` citations opening the **Slide-Over Page Inspector Drawer**, `"What Is NOT Covered"` warnings, and **Grounded PDF Q&A**.

---

## 8. Testing, Evaluation & Linting

- **Unit & Integration Tests (`tests/`):**
  - `tests/test_platform_api.py`: UI serving, `/status`, `/policies/load-samples`, page inspection, delete, multipart upload, `/compare/stream` SSE + `premium_overrides`, `/ask` Q&A.
  - `tests/test_ml.py`: Synthetic bounds, `GradientBoostingRegressor`, 12-feature LightGBM/fallback training, `predict_5yr_bill` monotonicity.
  - `tests/test_agents_workflow.py`, `tests/test_api.py`, `tests/test_indian_pipeline.py`, `tests/test_rag.py`, `tests/test_workflow.py`: Profile normalization, ChromaDB page metadata, trap extraction, `"Not specified"` behavior, 5-yr cost formula, LangGraph end-to-end execution.
  *(Note: Tests that copy `Policy_A_BudgetCare.pdf` etc. from `data/policies/` expect sample PDFs to be generated first via `python data/generate_sample_policies.py`.)*
- **Golden Dataset Evaluation (`evals/run_evals.py` & `evals/golden_dataset.json`):**
  - Evaluated across 15 ground-truth cases on the 3 sample PDFs:
    - **Extraction Accuracy (co-pay, waiting period, premium):** `100.00% (45/45)`
    - **Citation Faithfulness (exact PDF page + rule quote verified on page):** `100.00% (90/90)`
    - **Hallucinations Flagged:** `0`
- **Code Quality:** `ruff check .` configured in `pyproject.toml` (`line-length = 100`, Python 3.11+).

---

## 9. Deployment (`render.yaml`) & Production Trade-Offs

### Render Blueprint (`render.yaml`)
- **Build Command:** `pip install --upgrade pip && pip install -r requirements.txt && python -m app.ml.train_cost_model`
- **Start Command:** `uvicorn app.api.main:app --host 0.0.0.0 --port $PORT --workers 1`
- **Health Check:** `/health`
- **Environment Variables:** `PYTHON_VERSION=3.13.2`, `MODEL_NAME=gemini-2.5-flash`, `GEMINI_API_KEY` (prompted securely with `sync: false`).

### Known Limitations & How to Scale in Production
1. **Single Uvicorn Worker (`--workers 1`):** Local ChromaDB uses SQLite (`chroma.sqlite3`), which isn't safe for multi-process concurrent writes. *Fix:* Move to a standalone Chroma server, `pgvector`, or Qdrant.
2. **Ephemeral Free-Tier Disk:** Uploaded PDFs reset on free-tier container restarts. *Fix:* Attach a Render persistent disk (`Starter` plan) or store PDFs in S3/GCS.
3. **Text-Only PDFs:** `pypdf` cannot read scanned image-only PDFs (returns 400 error cleanly). *Fix:* Add an OCR step (Tesseract / Document AI).
4. **Synthetic ML Data & Static CSR Lookup:** The ML predictor is trained on synthetic distributions and CSR uses a static dict with `0.90` fallback. *Fix:* Train on anonymized historical claims and pull IRDAI annual CSR tables dynamically.

---

## 10. Placement CV Bullet Points (Ready to Copy)

- **Architected a 4-agent LangGraph pipeline (`Profile → Comparison → Stats → Advisor`) across 10+ FastAPI REST & SSE endpoints**, streaming live agent progress to compare multi-PDF policies by 5-year total cost and official IRDAI FY 2023–24 Claim Settlement Ratios (CSR).
- **Trained a 5-year medical cost ensemble (`VotingRegressor` blending LightGBM Tweedie, LightGBM Squared, and HistGradientBoosting Poisson) on 15,268 real AHRQ MEPS 2023 patient records across 25 clinical/functional features**, achieving **actuarial risk-decile calibration $R^2 = 0.9456$ (`94.56%`)**, **5-fold CV $R^2 = 0.3867$**, and **policy-capped ($\le ₹10\text{L}$) $R^2 = 0.3599$** (holdout MAE `₹59,443`) with zero target leakage.
- **Built a page-aware RAG pipeline (ChromaDB + `pypdf`, 500-char chunks, 80-char overlap, 384-dim n-gram embeddings)** with strict `policy_name` metadata filtering to extract 6 core policy rules (room rent caps, co-pay %, PED waiting periods, sub-limits, consumables) with exact page citations.
- **Achieved 100% extraction accuracy (45/45 fields), 100% citation faithfulness (90/90 quotes), and 0 hallucinations** on a 15-case golden evaluation suite (`evals/run_evals.py`), combining deterministic regex extraction with optional Gemini API fallback.
- **Developed a responsive full-stack web platform and deployed via Render (`render.yaml`)**, featuring multi-PDF upload, Light/Dark themes, a ₹50K–₹10L real-time claim simulator, 5-year cost breakdown charts, a PDF page inspector, and grounded Q&A.
