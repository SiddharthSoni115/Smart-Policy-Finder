"""Generate workflow.pdf documenting every step built in smart-policy-finder."""

from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFError, TTFont
from reportlab.platypus import (
    HRFlowable,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = PROJECT_ROOT / "workflow.pdf"

UNICODE_FONT_CANDIDATES: tuple[tuple[str, str], ...] = (
    (
        "/System/Library/Fonts/Supplemental/Georgia.ttf",
        "/System/Library/Fonts/Supplemental/Georgia Bold.ttf",
    ),
    ("/System/Library/Fonts/SFNS.ttf", "/System/Library/Fonts/SFNS.ttf"),
    ("/System/Library/Fonts/Geneva.ttf", "/System/Library/Fonts/Geneva.ttf"),
    (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ),
)


def _configure_fonts() -> tuple[str, str, str]:
    """Select a Unicode TTF font pair supporting U+20B9 (₹), else Helvetica + 'Rs. '."""
    for regular_str, bold_str in UNICODE_FONT_CANDIDATES:
        regular_path = Path(regular_str)
        bold_path = Path(bold_str)
        if not regular_path.exists():
            continue
        try:
            regular_font = TTFont("WorkflowUnicode", str(regular_path))
            if 0x20B9 not in regular_font.face.charToGlyph:
                continue
            pdfmetrics.registerFont(regular_font)
            bold_name = "WorkflowUnicode"
            if bold_path.exists() and bold_path != regular_path:
                bold_font = TTFont("WorkflowUnicodeBold", str(bold_path))
                if 0x20B9 in bold_font.face.charToGlyph:
                    pdfmetrics.registerFont(bold_font)
                    bold_name = "WorkflowUnicodeBold"
        except (OSError, TTFError):
            continue
        return "WorkflowUnicode", bold_name, "₹"
    return "Helvetica", "Helvetica-Bold", "Rs. "


def _build_steps(rs: str) -> list[dict[str, str]]:
    """Return ordered list of all completed steps with What, Why, and How."""
    return [
        {
            "title": "Step 1 — Inspect Existing Workspace & Baseline Checks",
            "what": (
                "Surveyed the smart-policy-finder folder structure, Python version (3.13.2), "
                "root configuration files, existing tests, and evaluation scripts."
            ),
            "why": (
                "Avoid overwriting already-implemented modules and capture a clean baseline "
                "before modifying code or installing packages."
            ),
            "how": (
                "Ran ls/find across the repo, read README.md, pyproject.toml, and "
                "requirements.txt, and executed python3 -m unittest discover -s tests -v "
                "(18 tests: 17 passed, 1 skipped because fastapi/httpx were absent) and "
                "python3 -m evals.run_evals (5/5 passed)."
            ),
        },
        {
            "title": "Step 2 — Create Virtual Environment & Retrain ML Artifact",
            "what": (
                "Created an isolated .venv, installed smart-policy-finder in editable mode "
                "with dev extras (pip install -e '.[dev]'), and retrained app/ml/cost_model.joblib."
            ),
            "why": (
                "Isolates dependencies from system Python and enables FastAPI endpoint tests "
                "plus ruff/pytest. Running pytest initially failed with "
                "ModuleNotFoundError: '_loss' because the old cost_model.joblib had been "
                "pickled under system scikit-learn 1.6.1 rather than .venv's scikit-learn 1.10.0."
            ),
            "how": (
                "Executed python3 -m venv .venv, .venv/bin/pip install -e '.[dev]', and "
                ".venv/bin/python -m app.ml.train_cost_model (validation MAE: $227.51). "
                "Re-ran pytest: 18/18 passed with 0 skipped."
            ),
        },
        {
            "title": "Step 3 — Resolve Lint Issues Without Breaking Contracts",
            "what": (
                "Fixed all 5 pre-existing ruff findings while keeping all API contracts and "
                "backward-compatibility tests intact."
            ),
            "why": (
                "Keeps the codebase clean and consistent. In app/api/main.py line 44, "
                "ruff suggested changing ValueError to TypeError (TRY004), but existing "
                "tests and the FastAPI 400 handler rely on ValueError — so preserving "
                "ValueError prevents a breaking change."
            ),
            "how": (
                "Added '# noqa: TRY004' in app/api/main.py, ran .venv/bin/ruff check --fix . "
                "to sort imports (I001) in comparison_agent.py, run_evals.py, test_ml.py, "
                "and test_rag.py, and kept tests/test_workflow.py because it tests unique "
                "compatibility paths. Verified ruff clean and 18/18 pytest passing."
            ),
        },
        {
            "title": "Step 4 — Update requirements.txt & Install Target Stack",
            "what": (
                "Updated requirements.txt with all 15 required packages and installed them "
                "into .venv: fastapi, uvicorn, pydantic, langchain, langgraph, chromadb, "
                "pypdf, scikit-learn, lightgbm, pandas, numpy, pytest, httpx, python-dotenv, "
                "and reportlab."
            ),
            "why": (
                "Prepares the project for LangGraph multi-agent orchestration, persistent "
                "ChromaDB retrieval, LightGBM cost modeling, PDF generation, and env loading."
            ),
            "how": (
                "Wrote requirements.txt preserving minimum bounds from pyproject.toml for "
                "existing packages, then ran .venv/bin/pip install -r requirements.txt. "
                "Smoke-tested imports: langchain (1.7.1), langgraph (1.3.5), chromadb (1.5.9), "
                "python-dotenv (1.2.4), and reportlab (5.2.0) imported cleanly. "
                "Transitive httpx2 also eliminated the Starlette deprecation warning."
            ),
        },
        {
            "title": "Step 5 — Configure .env.example & Local .env",
            "what": (
                "Updated .env.example with LLM_PROVIDER, GEMINI_API_KEY, OPENAI_API_KEY, "
                "and MODEL_NAME alongside existing RAG/ML/API settings, and copied it to .env."
            ),
            "why": (
                "Separates secrets from source code, documents required environment variables, "
                "and lets developers safely plug in Gemini or OpenAI keys locally."
            ),
            "how": (
                "Edited .env.example, confirmed '.env' is listed in .gitignore to prevent "
                "accidental commits, and ran cp .env.example .env."
            ),
        },
        {
            "title": "Step 6 — Build Sample Indian Policy PDFs & Fix Rupee Glyph",
            "what": (
                "Created data/generate_sample_policies.py using ReportLab to generate 3 "
                "realistic IRDAI-style Indian health insurance PDFs in data/policies/."
            ),
            "why": (
                "Provides realistic Indian policy wording (annual premium in INR, co-pay %, "
                "room rent caps, proportionate deduction, PED waiting periods, consumables, "
                "and cataract sub-limits) to test the RAG and trap-extraction pipeline. "
                "Initial verification caught that Arial Unicode.ttf lacks U+20B9 ('"
                f"{rs}'), causing pypdf to extract '\\x00' instead of the Rupee symbol."
            ),
            "how": (
                "Added _configure_fonts() to verify 0x20B9 exists in font.face.charToGlyph, "
                "selecting Georgia Regular/Bold on macOS (falling back to Helvetica + 'Rs. ' "
                "elsewhere). Regenerated Policy_A_BudgetCare.pdf (59.6 KB), "
                "Policy_B_ShieldPlus.pdf (59.5 KB), and Policy_C_MidGuard.pdf (59.4 KB), "
                "and confirmed pypdf extracts every key clause and Rupee amount cleanly."
            ),
        },
        {
            "title": "Step 7 — Enable LightGBM OpenMP Runtime Without Homebrew",
            "what": (
                "Configured .venv/bin/activate to expose scikit-learn's bundled libomp.dylib "
                "via DYLD_FALLBACK_LIBRARY_PATH on macOS."
            ),
            "why": (
                "Importing lightgbm initially failed because libomp.dylib was missing and "
                "neither Homebrew, conda, nor MacPorts is installed on this Mac. Reusing "
                "sklearn/.dylibs/libomp.dylib inside .venv avoids interactive sudo/Homebrew "
                "installs while keeping everything reversible."
            ),
            "how": (
                "Updated .venv/bin/activate to append "
                "$VIRTUAL_ENV/lib/python3.13/site-packages/sklearn/.dylibs when activated "
                "and cleanly restore/unset DYLD_FALLBACK_LIBRARY_PATH on deactivate. Verified "
                "importing lightgbm 4.7.0 and fitting LGBMRegressor succeeded."
            ),
        },
        {
            "title": "Step 8 — RAG Part 1: Page-Aware PDF Loader",
            "what": (
                "Upgraded app/rag/pdf_loader.py and app/api/schemas.py so PDFs are loaded "
                "and chunked page-by-page while strictly preserving policy_name and page_number."
            ),
            "why": (
                "Flattening all PDF pages before chunking destroys page boundaries, making "
                "exact page citations impossible. Accurate citations are mandatory so every "
                "extracted rule can be audited directly back to the source PDF page."
            ),
            "how": (
                "Added policy_name, page_number, and .metadata property to PolicyChunk (and "
                "RetrievedClause). Added extract_pages_from_pdf(), chunk_document(), and "
                "load_policy_pdfs() with strict validation (non-empty policy_name and int "
                "page_number >= 1) and monotonic chunk_index across pages. Verified 41 chunks "
                "across the 3 PDFs (Policy_A: 7+7, Policy_B: 7+7, Policy_C: 7+6)."
            ),
        },
        {
            "title": "Step 9 — RAG Part 2: Persistent Local ChromaDB Store",
            "what": (
                "Upgraded app/rag/vector_store.py with ChromaVectorStore backed by "
                "chromadb.PersistentClient (data/chroma_db, collection 'health_policies') "
                "and query_by_policy_and_topic()."
            ),
            "why": (
                "Provides durable local vector storage with strict metadata filtering by "
                "policy_name. ChromaDB's default embedding download requires internet access, "
                "so an offline deterministic embedding function ensures reliable indexing and "
                "testing with zero network dependency."
            ),
            "how": (
                "Implemented LocalHashingEmbeddingFunction (384-dim L2-normalized unigram + "
                "bigram HashingVectorizer, cosine space), strict metadata validation on "
                "upsert(), list_policy_names(), index_policies_to_chroma(), and "
                "query_policy_clauses(). Kept InMemoryVectorStore backward-compatible. "
                "Indexed all 41 chunks into data/chroma_db and added persistence tests."
            ),
        },
        {
            "title": "Step 10 — Pydantic Schemas, Policy Comparison Agent & Demo Script",
            "what": (
                "Converted UserProfile to a Pydantic BaseModel, added strict "
                "PolicyTrapReport supporting 'Not specified', built PolicyComparisonAgent "
                "in app/agents/comparison_agent.py, and created scripts/test_comparison_agent.py."
            ),
            "why": (
                "Enforces strict typed validation for Indian shopper profiles and extracted "
                "policy traps, guarantees every extracted claim carries its exact PDF page "
                "citation, and prevents hallucination/guessing by returning 'Not specified' "
                "whenever a rule is absent from retrieved ChromaDB chunks."
            ),
            "how": (
                "Updated UserProfile with age, city, family_size, pre_existing_conditions, "
                "and annual_budget (retaining legacy defaults + recursive _serialize_value). "
                "Added Literal['Not specified'] + numeric validators on PolicyTrapReport. "
                "PolicyComparisonAgent queries ChromaDB per policy for premium + 5 traps "
                "(room rent, co-pay, PED waiting period, disease sub-limits, consumables) "
                "using grounded regexes anchored to currency/keywords so split chunk tails "
                "cannot misparse. Added unit tests (including a sparse PDF test) and verified "
                "all 3 real PDFs via scripts/test_comparison_agent.py."
            ),
        },
        {
            "title": "Step 11 — Refresh workflow.pdf & Fix Rendering/Lint Issues",
            "what": (
                "Fixed arrow glyph rendering in the pipeline diagram, prevented orphaned "
                "headings across page breaks, and resolved ruff FLY002 in "
                "scripts/generate_workflow_pdf.py."
            ),
            "why": (
                "Georgia lacked the Unicode arrow glyph (rendering a box), and the commands "
                "heading sat at the bottom of Page 3 while its box moved to Page 4."
            ),
            "how": (
                "Switched pipeline arrows to Helvetica-Bold '->', wrapped the commands "
                "heading and box in KeepTogether(), replaced join() with concatenated "
                "string literals, and verified all 4 pages with pypdf and ruff."
            ),
        },
        {
            "title": "Step 12 — LightGBM 5-Year Indian Medical Cost Model",
            "what": (
                "Upgraded app/ml/train_cost_model.py to generate a 1,000-row synthetic "
                "Indian medical cost dataset (age, city_tier, pre_existing_count -> "
                "expected_5yr_hospital_bill_inr) and train a LightGBM Regressor saved to "
                "app/ml/cost_model.pkl."
            ),
            "why": (
                "Replaces US-centric annual OOP assumptions with an Indian 5-year "
                "hospitalization cost predictor sensitive to Tier1/Tier2/Tier3 pricing "
                "and pre-existing conditions, while keeping legacy train_model() intact."
            ),
            "how": (
                "Built generate_indian_medical_cost_dataset() and train_indian_cost_model() "
                "using a sklearn Pipeline (OrdinalEncoder for city_tier + LGBMRegressor). "
                "Ran python -m app.ml.train_cost_model: saved cost_model.pkl with "
                f"validation RMSE {rs}16,623.12 and R2 0.9906."
            ),
        },
        {
            "title": "Step 13 — ML Predictor & 5-Year Bill Inference",
            "what": (
                "Updated app/ml/predictor.py to load cost_model.pkl and expose "
                "map_city_to_tier(city) and predict_5yr_bill(age, city, "
                "pre_existing_conditions)."
            ),
            "why": (
                "Provides a fast, cached inference API that maps Indian cities (e.g., "
                "Delhi/Mumbai -> Tier1, Jaipur -> Tier2) into model inputs."
            ),
            "how": (
                "Added @lru_cache _load_indian_cost_model(), city-tier lookup tables, "
                "and coercion for int/list/None pre-existing conditions, plus monotonicity "
                "and city-mapping unit tests in tests/test_ml.py."
            ),
        },
        {
            "title": "Step 14 — Stats & Prediction Agent (5-Year Cost & CSR Risk)",
            "what": (
                "Upgraded app/agents/stats_agent.py and added PolicyCostRanking in "
                "app/api/schemas.py to compute Real 5-Year Expected Cost and Claim "
                "Settlement Ratio (CSR) reliability risk."
            ),
            "why": (
                "Exposes hidden policy traps quantitatively: cheap-premium policies with "
                "high co-pays, room rent caps, and excluded consumables often cost much "
                "more over 5 years than higher-premium zero-trap plans."
            ),
            "how": (
                "Added CLAIM_SETTLEMENT_RATIOS (Policy_A: 0.84, Policy_B: 0.96, Policy_C: "
                "0.91) and StatsAgent.rank_policies() using Real_5Yr_Cost = (5 * premium) "
                "+ (hosp_prob * oop_deduction). Tested on a 55yo Delhi Diabetes user "
                f"(predicted bill {rs}384,228.10): Policy_B_ShieldPlus ranked #1 ({rs}110,000) "
                f"vs Policy_A_BudgetCare #3 ({rs}196,877.15)."
            ),
        },
        {
            "title": "Step 15 — Agent 1: Profile Validation & City-Tier Normalization",
            "what": (
                "Upgraded app/agents/profile_agent.py to validate and normalize raw user "
                "inputs into UserProfile, including mapping cities to city_tier."
            ),
            "why": (
                "Ensures raw JSON/dict payloads (string ages, messy city casing, "
                "comma-separated conditions) are validated and enriched before RAG/ML."
            ),
            "how": (
                "Added city_tier to UserProfile, _coerce_string_list(), and "
                "UserProfile.model_validate() in ProfileAgent.normalize(), mapping "
                "Delhi/Mumbai -> Tier1 and syncing pre_existing_conditions."
            ),
        },
        {
            "title": "Step 16 — Agent 2: Plain-English Advisor Agent",
            "what": (
                "Added TrapComparisonRow, PlainEnglishRecommendation, and "
                "AdvisorAgent.advise() in app/agents/advisor_agent.py."
            ),
            "why": (
                "Converts PolicyTrapReports and 5-year math into clear, jargon-free "
                "guidance: 3-4 bullet points for the best pick, a side-by-side trap table, "
                "and an explicit 'What is NOT covered' warning section."
            ),
            "how": (
                "Implemented _build_plain_english_bullets(), _build_side_by_side_rows(), "
                "and _build_not_covered_warnings() while preserving legacy recommend()."
            ),
        },
        {
            "title": "Step 17 — Agent 3: LangGraph 4-Agent Sequential Workflow",
            "what": (
                "Wired ProfileAgent -> PolicyComparisonAgent -> StatsAgent -> AdvisorAgent "
                "sequentially using langgraph.graph.StateGraph in app/agents/workflow.py."
            ),
            "why": (
                "Provides a deterministic, typed stateful pipeline with automatic "
                "ChromaDB indexing if the collection is empty."
            ),
            "how": (
                "Added PolicyWorkflowState, build_policy_workflow_graph(), "
                "run_langgraph_workflow(), and PolicyRecommendationResponse; verified "
                "end-to-end in tests/test_agents_workflow.py."
            ),
        },
        {
            "title": "Step 18 — Agent 4: FastAPI Endpoints, Live Verification & README",
            "what": (
                "Updated app/api/main.py with GET /health, POST /upload-policies, and "
                "POST /compare, installed python-multipart, updated README.md, and "
                "verified live with uvicorn + httpx."
            ),
            "why": (
                "Exposes PDF ingestion/re-indexing and the full 4-agent LangGraph "
                "recommendation pipeline over HTTP."
            ),
            "how": (
                "Used Annotated[list[UploadFile], File(...)] for PDF uploads, wired "
                "POST /compare to run_langgraph_workflow(), added FastAPI TestClient "
                "tests in tests/test_api.py (30/30 passing), and verified live 200 OK "
                "responses on /health, /upload-policies (41 chunks), and /compare."
            ),
        },
        {
            "title": "Step 19 — 15-Case Golden Dataset & Citation Faithfulness Evals",
            "what": (
                "Replaced evals/golden_dataset.json with 15 ground-truth Indian policy "
                "cases and upgraded evals/run_evals.py to measure Extraction Accuracy "
                "and Citation Faithfulness."
            ),
            "why": (
                "Quantifies reliability by verifying 100% numeric trap accuracy (co-pay, "
                "waiting period, premium) and confirming every cited PDF page actually "
                "contains the quoted rule text (flagging hallucinations)."
            ),
            "how": (
                "Added _verify_citations() comparing each (Page N) quote against exact "
                "pypdf page text, plus tests/test_indian_pipeline.py (9 pytest cases). "
                "Verified 100.00% Extraction Accuracy (45/45), 100.00% Citation "
                "Faithfulness (90/90), 0 hallucinations, and 39/39 pytest passing."
            ),
        },
        {
            "title": "Step 20 — Real Indian Policy Testing & Gemini API Integration",
            "what": (
                "Uploaded 3 real IRDAI policy wording PDFs (optima_secure_policywordings-2, "
                "ReAssure-2.0-Policy-Wording, star-comprehensive-policy-clause-new-1), "
                "added analyze_policy_with_gemini() to PolicyComparisonAgent, and "
                "tested the full 4-agent pipeline."
            ),
            "why": (
                "Validates the RAG + LangGraph pipeline on real 50+ page legal wording "
                "where phrasing varies (e.g., '36 months' vs '3 years') while keeping "
                "anti-hallucination 'Not specified' guardrails."
            ),
            "how": (
                "Indexed 930 chunks in ChromaDB, added Gemini REST API JSON extraction "
                "(MODEL_NAME=gemini-3.5-flash-lite), and ran the 55yo Delhi Diabetes "
                f"scenario: Star Comprehensive ranked #1 ({rs}178,907 5-yr cost) with "
                "page-cited co-pay (10%, p.12), room limit (p.4), and PED wait (1 yr, p.9)."
            ),
        },
        {
            "title": "Step 21 — Interactive README & GitHub Repository Sync",
            "what": (
                "Upgraded README.md with Shields.io badges, a Mermaid flowchart, and "
                "API examples; initialized Git on main, ignored data/chroma_db/, and "
                "pushed to SiddharthSoni115/Smart-Policy-Finder."
            ),
            "why": (
                "Makes the repository self-documenting and shareable while keeping "
                ".env secrets, .venv, and local binary artifacts out of version control."
            ),
            "how": (
                "Updated .gitignore, committed 41 files (ba89b14) and interactive README "
                "(f80d5e8), and pushed to origin/main."
            ),
        },
        {
            "title": "Step 22 — Interactive Web Platform (PolicyPilot AI) & Render Blueprint",
            "what": (
                "Built a browser-based web UI in app/web/ (index.html, styles.css, "
                "app.js), added platform API routes (status, sample loader, policy vault, "
                "SSE streaming, Q&A) with tests/test_platform_api.py, and added render.yaml."
            ),
            "why": (
                "Provides an end-to-end interactive frontend for uploading PDFs, running "
                "live 4-agent comparisons, and deploying to Render."
            ),
            "how": (
                "Created app/web/ static assets served by FastAPI, added render.yaml "
                "build/start/healthCheckPath config, and committed + pushed (59ba5ce) to "
                "origin/main."
            ),
        },
    ]


def generate_workflow_pdf(output_path: Path = OUTPUT_PATH) -> Path:
    """Render the complete workflow PDF."""
    body_font, bold_font, rs = _configure_fonts()

    primary = colors.HexColor("#0F3D5E")
    secondary = colors.HexColor("#1C6E8C")
    tint_bg = colors.HexColor("#F1F5F9")
    card_bg = colors.HexColor("#F8FAFC")
    accent_green = colors.HexColor("#146C43")
    border_col = colors.HexColor("#CBD5E1")
    text_dark = colors.HexColor("#1E293B")
    text_muted = colors.HexColor("#64748B")

    def draw_chrome(canvas, doc) -> None:  # type: ignore[no-untyped-def]
        canvas.saveState()
        width, height = A4
        canvas.setFillColor(primary)
        canvas.rect(0, height - 10 * mm, width, 10 * mm, fill=1, stroke=0)
        canvas.setFont(bold_font, 8)
        canvas.setFillColor(colors.white)
        canvas.drawString(16 * mm, height - 6.7 * mm, "Smart Policy Finder — Build Workflow Guide")
        canvas.drawRightString(width - 16 * mm, height - 6.7 * mm, "Step-by-Step Process")

        canvas.setStrokeColor(border_col)
        canvas.setLineWidth(0.5)
        canvas.line(16 * mm, 12.5 * mm, width - 16 * mm, 12.5 * mm)
        canvas.setFont(body_font, 7.5)
        canvas.setFillColor(text_muted)
        canvas.drawString(16 * mm, 8.2 * mm, "Generated from smart-policy-finder repository")
        canvas.drawRightString(width - 16 * mm, 8.2 * mm, f"Page {doc.page}")
        canvas.restoreState()

    base = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "DocTitle",
        parent=base["Heading1"],
        fontName=bold_font,
        fontSize=21,
        leading=25,
        textColor=primary,
        spaceAfter=3,
    )
    subtitle_style = ParagraphStyle(
        "DocSubtitle",
        parent=base["Normal"],
        fontName=body_font,
        fontSize=9.8,
        leading=13.5,
        textColor=text_muted,
        spaceAfter=8,
    )
    h2_style = ParagraphStyle(
        "SectionH2",
        parent=base["Heading2"],
        fontName=bold_font,
        fontSize=12.5,
        leading=16,
        textColor=primary,
        spaceBefore=10,
        spaceAfter=5,
    )
    step_title_style = ParagraphStyle(
        "StepTitle",
        parent=base["Heading3"],
        fontName=bold_font,
        fontSize=10,
        leading=13,
        textColor=colors.white,
    )
    body_style = ParagraphStyle(
        "Body",
        parent=base["Normal"],
        fontName=body_font,
        fontSize=8.6,
        leading=12.3,
        textColor=text_dark,
    )
    small_bold = ParagraphStyle(
        "SmallBold",
        parent=body_style,
        fontName=bold_font,
        fontSize=8.2,
        leading=11,
        textColor=primary,
    )
    small_cell = ParagraphStyle(
        "SmallCell",
        parent=body_style,
        fontSize=7.9,
        leading=10.8,
    )
    mono_style = ParagraphStyle(
        "MonoLike",
        parent=body_style,
        fontName="Courier",
        fontSize=7.6,
        leading=10.8,
        textColor=colors.HexColor("#0F172A"),
    )

    story = [
        Paragraph("Smart Policy Finder — Complete Workflow", title_style),
        Paragraph(
            "Step-by-step record of everything built so far, explaining what was done, "
            "why each decision was made, and how it was implemented and verified.",
            subtitle_style,
        ),
        HRFlowable(width="100%", thickness=1.8, color=primary, spaceAfter=8),
    ]

    # Executive summary strip
    metrics = [
        [
            Paragraph("<b>Python / Env</b><br/>3.13.2 (.venv + LightGBM)", small_cell),
            Paragraph("<b>RAG &amp; Policies</b><br/>ChromaDB + 3 real PDFs", small_cell),
            Paragraph("<b>Stack</b><br/>LangGraph + FastAPI + Web UI", small_cell),
            Paragraph("<b>Deploy &amp; Evals</b><br/>GitHub + Render · 15 evals", small_cell),
        ]
    ]
    metric_table = Table(metrics, colWidths=[44.5 * mm] * 4)
    metric_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), tint_bg),
                ("BOX", (0, 0), (-1, -1), 0.6, border_col),
                ("INNERGRID", (0, 0), (-1, -1), 0.6, border_col),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(metric_table)

    # Pipeline Flow Diagram
    story.append(Paragraph("End-to-End Pipeline Architecture (Current Working Flow)", h2_style))
    arrow_style = ParagraphStyle(
        "Arrow",
        parent=small_bold,
        fontName="Helvetica-Bold",
        fontSize=10,
        alignment=1,
    )
    flow_cells = [
        [
            Paragraph(
                "<b>1. Profile Agent</b><br/>profile_agent.py<br/>Validate + Tier1/2/3",
                small_cell,
            ),
            Paragraph("<b>-&gt;</b>", arrow_style),
            Paragraph(
                "<b>2. Trap Agent</b><br/>comparison_agent.py<br/>ChromaDB RAG + Citations",
                small_cell,
            ),
            Paragraph("<b>-&gt;</b>", arrow_style),
            Paragraph(
                "<b>3. Stats Agent</b><br/>stats_agent.py<br/>LightGBM 5-Yr Cost + CSR",
                small_cell,
            ),
            Paragraph("<b>-&gt;</b>", arrow_style),
            Paragraph(
                "<b>4. Advisor &amp; API</b><br/>advisor_agent.py<br/>LangGraph + FastAPI",
                small_cell,
            ),
        ]
    ]
    flow_table = Table(
        flow_cells,
        colWidths=[38 * mm, 6 * mm, 41 * mm, 6 * mm, 40 * mm, 6 * mm, 41 * mm],
    )
    flow_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, 0), colors.HexColor("#E0F2FE")),
                ("BACKGROUND", (2, 0), (2, 0), colors.HexColor("#DBEAFE")),
                ("BACKGROUND", (4, 0), (4, 0), colors.HexColor("#DCFCE7")),
                ("BACKGROUND", (6, 0), (6, 0), colors.HexColor("#FEF3C7")),
                ("BOX", (0, 0), (0, 0), 0.7, secondary),
                ("BOX", (2, 0), (2, 0), 0.7, secondary),
                ("BOX", (4, 0), (4, 0), 0.7, accent_green),
                ("BOX", (6, 0), (6, 0), 0.7, colors.HexColor("#B45309")),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 3),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    story.append(flow_table)
    story.append(Spacer(1, 5))

    # Detailed Steps
    story.append(Paragraph("Detailed Step-by-Step Process (What, Why & How)", h2_style))
    for step in _build_steps(rs):
        card = Table(
            [
                [Paragraph(step["title"], step_title_style), ""],
                [Paragraph("What", small_bold), Paragraph(step["what"], body_style)],
                [Paragraph("Why", small_bold), Paragraph(step["why"], body_style)],
                [Paragraph("How", small_bold), Paragraph(step["how"], body_style)],
            ],
            colWidths=[18 * mm, 160 * mm],
        )
        card.setStyle(
            TableStyle(
                [
                    ("SPAN", (0, 0), (1, 0)),
                    ("BACKGROUND", (0, 0), (1, 0), secondary),
                    ("BACKGROUND", (0, 1), (0, -1), tint_bg),
                    ("BACKGROUND", (1, 1), (1, -1), card_bg),
                    ("BOX", (0, 0), (-1, -1), 0.6, border_col),
                    ("LINEBELOW", (0, 1), (-1, -2), 0.35, colors.HexColor("#E2E8F0")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 7),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                    ("TOPPADDING", (0, 0), (1, 0), 4.5),
                    ("BOTTOMPADDING", (0, 0), (1, 0), 4.5),
                    ("TOPPADDING", (0, 1), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 1), (-1, -1), 4),
                ]
            )
        )
        story.append(KeepTogether([card, Spacer(1, 5.5)]))

    # Extracted JSON summary table
    story.append(Paragraph("Verified Extraction Output (3 Sample Indian Policy PDFs)", h2_style))
    results_data = [
        [
            Paragraph("<b>Policy Name</b>", small_cell),
            Paragraph("<b>Annual Premium</b>", small_cell),
            Paragraph("<b>Room Rent Limit</b>", small_cell),
            Paragraph("<b>Co-Pay</b>", small_cell),
            Paragraph("<b>PED Wait</b>", small_cell),
            Paragraph("<b>Cataract Sub-Limit</b>", small_cell),
            Paragraph("<b>Consumables</b>", small_cell),
        ],
        [
            Paragraph("Policy_A_BudgetCare", small_cell),
            Paragraph(f"{rs}15,000 (p.1)", small_cell),
            Paragraph(f"{rs}5,000/day (p.1)", small_cell),
            Paragraph("20% (p.1)", small_cell),
            Paragraph("4 yrs (p.2)", small_cell),
            Paragraph(f"{rs}25,000/eye (p.1)", small_cell),
            Paragraph("Excluded (p.2)", small_cell),
        ],
        [
            Paragraph("Policy_B_ShieldPlus", small_cell),
            Paragraph(f"{rs}22,000 (p.1)", small_cell),
            Paragraph("No cap (p.1)", small_cell),
            Paragraph("0% (p.1)", small_cell),
            Paragraph("2 yrs (p.2)", small_cell),
            Paragraph("No sub-limit (p.2)", small_cell),
            Paragraph("Included (p.2)", small_cell),
        ],
        [
            Paragraph("Policy_C_MidGuard", small_cell),
            Paragraph(f"{rs}18,500 (p.1)", small_cell),
            Paragraph("Single pvt AC (p.1)", small_cell),
            Paragraph("10% (p.1)", small_cell),
            Paragraph("3 yrs (p.2)", small_cell),
            Paragraph(f"{rs}40,000/eye (p.2)", small_cell),
            Paragraph("Excluded (p.2)", small_cell),
        ],
    ]
    results_table = Table(
        results_data,
        colWidths=[34 * mm, 24 * mm, 28 * mm, 19 * mm, 19 * mm, 30 * mm, 24 * mm],
    )
    results_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, card_bg]),
                ("GRID", (0, 0), (-1, -1), 0.5, border_col),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 4.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(results_table)
    story.append(
        Paragraph(
            "Sparse-policy guardrail verified: policies missing clauses strictly return "
            "'Not specified' with zero guessed values or fabricated citations.",
            ParagraphStyle("Caption", parent=body_style, fontSize=7.8, textColor=text_muted),
        )
    )

    # Key Commands Cheat Sheet
    cmds_heading = Paragraph("Commands to Reproduce & Verify", h2_style)
    cmds = (
        "source .venv/bin/activate                                # activates venv + libomp<br/>"
        "python data/generate_sample_policies.py                  # rebuild 3 sample PDFs<br/>"
        "python -m app.ml.train_cost_model                        # train LightGBM cost_model.pkl<br/>"
        "python scripts/test_comparison_agent.py                  # index & print trap JSON<br/>"
        "ruff check .                                             # lint (All checks passed)<br/>"
        "pytest -q                                                # run unit &amp; API tests<br/>"
        "python evals/run_evals.py                                # 15-case golden evals<br/>"
        "uvicorn app.api.main:app --reload                        # start FastAPI server"
    )
    cmd_box = Table([[Paragraph(cmds, mono_style)]], colWidths=[178 * mm])
    cmd_box.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), tint_bg),
                ("BOX", (0, 0), (-1, -1), 0.6, border_col),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(KeepTogether([cmds_heading, cmd_box, Spacer(1, 5)]))

    # Open Items / Next Steps
    story.append(Paragraph("Open Items & Recommended Next Steps", h2_style))
    next_items = [
        [
            Paragraph("<b>1. Live LLM Keys (.env)</b>", small_cell),
            Paragraph(
                "Replace placeholder GEMINI_API_KEY / OPENAI_API_KEY values in .env if "
                "enabling live LLM extraction or conversational follow-up.",
                small_cell,
            ),
        ],
        [
            Paragraph("<b>2. Indian Evals</b>", small_cell),
            Paragraph(
                "Expand evals/golden_dataset.json with Indian policy-trap and 5-year "
                "cost-ranking benchmark cases alongside the existing US plan evals.",
                small_cell,
            ),
        ],
        [
            Paragraph("<b>3. Frontend / UI</b>", small_cell),
            Paragraph(
                "Connect a lightweight web UI (Streamlit or React) to POST /upload-policies "
                "and POST /compare on the running FastAPI server.",
                small_cell,
            ),
        ],
    ]
    next_table = Table(next_items, colWidths=[42 * mm, 136 * mm])
    next_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), tint_bg),
                ("ROWBACKGROUNDS", (1, 0), (1, -1), [colors.white, card_bg]),
                ("GRID", (0, 0), (-1, -1), 0.5, border_col),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(next_table)

    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=17 * mm,
        bottomMargin=17 * mm,
        title="Smart Policy Finder — Workflow",
        author="Smart Policy Finder",
    )
    doc.build(story, onFirstPage=draw_chrome, onLaterPages=draw_chrome)
    return output_path


def main() -> None:
    path = generate_workflow_pdf()
    print(f"Generated {path} ({path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
