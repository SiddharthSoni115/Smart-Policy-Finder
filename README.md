# Smart Policy Finder

A multi-agent health insurance comparison and cost recommendation system combining page-aware RAG over policy PDFs (ChromaDB), ML-based 5-year medical cost estimation (LightGBM), and specialized reasoning agents.

## Project Structure

```text
smart-policy-finder/
├── app/
│   ├── agents/
│   │   ├── profile_agent.py      # Extracts & normalizes user profile and coverage priorities
│   │   ├── comparison_agent.py   # Retrieves & extracts page-cited policy traps via ChromaDB RAG
│   │   ├── stats_agent.py        # Computes Real 5-Year Expected Cost, CSR reliability & rankings
│   │   ├── advisor_agent.py      # Synthesizes ranked plan recommendations & rationale
│   │   └── workflow.py           # Multi-agent orchestration pipeline
│   ├── rag/
│   │   ├── pdf_loader.py         # Page-aware PDF ingestion & chunking (policy_name + page_number)
│   │   └── vector_store.py       # Persistent local ChromaDB store (offline hashing embeddings)
│   ├── ml/
│   │   ├── train_cost_model.py   # Trains LightGBM 5-yr Indian hospital bill model (cost_model.pkl)
│   │   └── predictor.py          # Loads cost_model.pkl & exposes predict_5yr_bill()
│   └── api/
│       ├── schemas.py            # Pydantic & typed data contracts (UserProfile, PolicyTrapReport, PolicyCostRanking)
│       └── main.py               # FastAPI service & endpoint handlers
├── data/
│   ├── generate_sample_policies.py  # Generates 3 sample IRDAI-style Indian policy PDFs
│   ├── policies/                    # Health insurance policy PDFs, text files, and catalog.json
│   └── chroma_db/                   # Persistent local ChromaDB index
├── scripts/
│   ├── test_comparison_agent.py     # Indexes sample PDFs & prints extracted PolicyTrapReport JSON
│   └── generate_workflow_pdf.py     # Generates workflow.pdf documenting the build process
├── evals/
│   ├── golden_dataset.json       # Benchmark profiles and expected recommendation checks
│   └── run_evals.py              # Evaluation runner
└── tests/                        # Unit and integration tests
```

## Quick Start

1. Create and activate the virtual environment, then install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pip install -r requirements.txt
```

2. Configure environment variables:

```bash
cp .env.example .env
```

3. Generate sample Indian policy PDFs and train the LightGBM 5-year cost model:

```bash
python data/generate_sample_policies.py
python -m app.ml.train_cost_model
```

4. Run the policy trap comparison script, tests, linter, and evaluations:

```bash
python scripts/test_comparison_agent.py
pytest -q
ruff check .
python -m evals.run_evals
```

5. Start the API server:

```bash
uvicorn app.api.main:app --reload
```
