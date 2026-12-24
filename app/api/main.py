"""FastAPI service and pure-Python handlers for Smart Policy Finder."""

import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any

from dotenv import load_dotenv

from app.agents.comparison_agent import PolicyComparisonAgent
from app.agents.workflow import (
    DEFAULT_POLICIES_DIR,
    PolicyComparisonWorkflow,
    load_policy_catalog,
    run_langgraph_workflow,
    stream_langgraph_workflow,
)
from app.api.schemas import CompareRequest, CompareResponse, PolicyPlan, UserProfile
from app.rag.pdf_loader import chunk_document, extract_pages_from_pdf, load_policy_file
from app.rag.vector_store import DEFAULT_CHROMA_DIR, ChromaVectorStore

WEB_DIR = Path(__file__).resolve().parents[1] / "web"

_workflow: PolicyComparisonWorkflow | None = None


def get_workflow() -> PolicyComparisonWorkflow:
    """Return a lazily initialized shared `PolicyComparisonWorkflow` instance."""
    global _workflow
    if _workflow is None:
        _workflow = PolicyComparisonWorkflow()
    return _workflow


def health_check() -> dict[str, str]:
    """Return service health status."""
    return {"status": "ok", "service": "smart-policy-finder"}


def list_policies() -> list[dict[str, Any]]:
    """Return all configured default policy plans as dictionaries."""
    plans = load_policy_catalog()
    return [asdict(plan) for plan in plans]


def compare_policies(
    request: CompareRequest,
    workflow: PolicyComparisonWorkflow | None = None,
) -> CompareResponse:
    """Run policy comparison for a typed `CompareRequest`."""
    active_workflow = workflow or get_workflow()
    return active_workflow.run(request)


def compare_policies_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Parse a JSON-compatible dictionary payload and run the multi-agent workflow."""
    raw_profile = payload.get("profile")
    if not isinstance(raw_profile, dict):
        raise ValueError("Request payload must include a 'profile' object.")  # noqa: TRY004

    profile = UserProfile(**raw_profile)
    raw_plans = payload.get("plans") or []
    plans = [PolicyPlan(**plan_data) for plan_data in raw_plans]
    query = str(payload.get("query", ""))

    response = compare_policies(
        CompareRequest(profile=profile, plans=plans, query=query)
    )
    return response.to_dict()


def create_app(
    policies_dir: str | Path = DEFAULT_POLICIES_DIR,
    chroma_dir: str | Path = DEFAULT_CHROMA_DIR,
) -> Any:
    """Create and configure the FastAPI application if FastAPI is installed."""
    try:
        from fastapi import FastAPI, File, HTTPException, UploadFile
        from fastapi.responses import FileResponse, StreamingResponse
        from fastapi.staticfiles import StaticFiles
        from pydantic import BaseModel, Field
    except ImportError:
        return None

    resolved_policies_dir = Path(policies_dir)
    resolved_chroma_dir = Path(chroma_dir)

    class ProfilePayload(BaseModel):
        age: int = Field(..., ge=0, le=120)
        city: str = ""
        family_size: int = Field(default=1, ge=1)
        pre_existing_conditions: list[str] = Field(default_factory=list)
        annual_budget: float = Field(default=25000.0, ge=0.0)
        household_size: int = Field(default=1, ge=1)
        monthly_budget: float = Field(default=500.0, ge=0.0)
        expected_doctor_visits: int = Field(default=2, ge=0)
        chronic_conditions: list[str] = Field(default_factory=list)
        preferred_providers: list[str] = Field(default_factory=list)
        risk_tolerance: str = "medium"
        coverage_priorities: list[str] = Field(default_factory=list)
        policy_names: list[str] | None = None
        use_llm: bool = False
        premium_overrides: dict[str, float] | None = None
        csr_overrides: dict[str, float] | None = None

    class PlanPayload(BaseModel):
        plan_id: str
        name: str
        insurer: str
        monthly_premium: float = Field(..., ge=0.0)
        deductible: float = Field(..., ge=0.0)
        out_of_pocket_max: float = Field(..., ge=0.0)
        coinsurance_rate: float = Field(default=0.2, ge=0.0, le=1.0)
        copay_primary: float = Field(default=30.0, ge=0.0)
        network_type: str = "PPO"
        covered_benefits: list[str] = Field(default_factory=list)
        exclusions: list[str] = Field(default_factory=list)
        summary_text: str = ""

    class ComparePayload(BaseModel):
        profile: ProfilePayload
        plans: list[PlanPayload] = Field(default_factory=list)
        query: str = ""

    class AskPayload(BaseModel):
        question: str = Field(..., min_length=2)
        policy_names: list[str] | None = None
        use_llm: bool = False

    api = FastAPI(
        title="Smart Policy Finder API",
        version="0.2.0",
        description="Interactive multi-agent health insurance PDF comparison and advisory platform.",
    )

    if WEB_DIR.exists():
        api.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    def _sync_disk_pdfs(store: ChromaVectorStore) -> None:
        """Index any PDF files present in `resolved_policies_dir` not yet in ChromaDB."""
        if not resolved_policies_dir.exists():
            return
        existing = set(store.list_policy_names())
        for pdf_path in sorted(resolved_policies_dir.glob("*.pdf")):
            if not pdf_path.is_file() or pdf_path.stem in existing:
                continue
            doc = load_policy_file(pdf_path)
            chunks = chunk_document(doc, chunk_size=500, overlap=80)
            store.add_chunks(chunks)

    def _default_policy_targets(store: ChromaVectorStore) -> list[str] | None:
        """Prefer PDFs currently present on disk in `policies_dir`, else all indexed policies."""
        if resolved_policies_dir.exists():
            disk_names = sorted(
                p.stem for p in resolved_policies_dir.glob("*.pdf") if p.is_file()
            )
            if disk_names:
                return disk_names
        names = store.list_policy_names()
        return names or None

    @api.get("/")
    def index_endpoint() -> Any:
        index_file = WEB_DIR / "index.html"
        if index_file.exists():
            return FileResponse(str(index_file))
        return health_check()

    @api.get("/health")
    def health_endpoint() -> dict[str, str]:
        return health_check()

    @api.get("/status")
    def status_endpoint() -> dict[str, Any]:
        load_dotenv()
        key = os.getenv("GEMINI_API_KEY", "").strip()
        has_gemini = bool(key and key != "your_gemini_api_key_here")
        meta_path = Path(__file__).resolve().parents[1] / "ml" / "model_metadata.json"
        model_meta: dict[str, Any] = {}
        if meta_path.exists():
            try:
                model_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except ValueError:
                model_meta = {}
        return {
            **health_check(),
            "gemini_configured": has_gemini,
            "model_name": os.getenv("MODEL_NAME", "gemini-2.5-flash").strip(),
            "ml_model": model_meta,
            "csr_source": "IRDAI FY 2023-24",
        }

    @api.get("/policies")
    def policies_endpoint() -> list[dict[str, Any]]:
        return list_policies()

    @api.get("/policies/indexed")
    def indexed_policies_endpoint() -> dict[str, Any]:
        store = ChromaVectorStore(persist_dir=resolved_chroma_dir)
        _sync_disk_pdfs(store)
        stats = store.get_policy_stats()

        disk_pdfs: dict[str, Path] = {}
        if resolved_policies_dir.exists():
            for pdf_path in sorted(resolved_policies_dir.glob("*.pdf")):
                if pdf_path.is_file():
                    disk_pdfs[pdf_path.stem] = pdf_path

        items: list[dict[str, Any]] = []
        seen: set[str] = set()
        for stem, pdf_path in disk_pdfs.items():
            seen.add(stem)
            st = stats.get(stem, {})
            items.append(
                {
                    "policy_name": stem,
                    "filename": pdf_path.name,
                    "page_count": int(st.get("max_page", 0)),
                    "chunk_count": int(st.get("chunk_count", 0)),
                    "file_size_bytes": pdf_path.stat().st_size,
                    "has_pdf_file": True,
                }
            )

        # Include indexed-only entries only when no disk PDFs exist, or mark clearly
        for name, st in sorted(stats.items()):
            if name in seen:
                continue
            items.append(
                {
                    "policy_name": name,
                    "filename": f"{name}.pdf",
                    "page_count": int(st.get("max_page", 0)),
                    "chunk_count": int(st.get("chunk_count", 0)),
                    "file_size_bytes": 0,
                    "has_pdf_file": False,
                }
            )

        return {
            "policies": items,
            "total_chunks": store.size,
        }

    @api.post("/policies/load-samples")
    def load_samples_endpoint() -> dict[str, Any]:
        from data.generate_sample_policies import generate_sample_policies

        generated = generate_sample_policies(output_dir=resolved_policies_dir)
        store = ChromaVectorStore(persist_dir=resolved_chroma_dir)
        for pdf_path in generated:
            doc = load_policy_file(pdf_path)
            store.add_chunks(chunk_document(doc, chunk_size=500, overlap=80))
        return {
            "status": "ok",
            "generated_files": [p.name for p in generated],
            "indexed_policies": store.list_policy_names(),
            "total_chunks": store.size,
        }

    @api.delete("/policies/{policy_name}")
    def delete_policy_endpoint(policy_name: str) -> dict[str, Any]:
        safe_name = Path(policy_name).name
        if not safe_name or safe_name != policy_name:
            raise HTTPException(status_code=400, detail="Invalid policy name.")

        store = ChromaVectorStore(persist_dir=resolved_chroma_dir)
        removed_chunks = store.delete_policy(safe_name)
        removed_file = False
        pdf_path = resolved_policies_dir / f"{safe_name}.pdf"
        if pdf_path.exists() and pdf_path.is_file():
            pdf_path.unlink()
            removed_file = True

        if removed_chunks == 0 and not removed_file:
            raise HTTPException(status_code=404, detail=f"Policy '{safe_name}' not found.")

        return {
            "status": "ok",
            "policy_name": safe_name,
            "removed_chunks": removed_chunks,
            "removed_file": removed_file,
        }

    @api.get("/policies/{policy_name}/pages/{page_number}")
    def policy_page_endpoint(policy_name: str, page_number: int) -> dict[str, Any]:
        if page_number < 1:
            raise HTTPException(status_code=400, detail="page_number must be >= 1.")
        safe_name = Path(policy_name).name
        pdf_path = resolved_policies_dir / f"{safe_name}.pdf"
        if pdf_path.exists() and pdf_path.is_file():
            pages = extract_pages_from_pdf(pdf_path)
            page_map = dict(pages)
            if page_number not in page_map:
                raise HTTPException(
                    status_code=404,
                    detail=f"Page {page_number} not found in '{safe_name}'.",
                )
            return {
                "policy_name": safe_name,
                "page_number": page_number,
                "total_pages": len(pages),
                "text": page_map[page_number],
            }

        store = ChromaVectorStore(persist_dir=resolved_chroma_dir)
        chunks = store.get_policy_chunks(safe_name)
        page_chunks = [c for c in chunks if c.page_number == page_number]
        if not page_chunks:
            raise HTTPException(
                status_code=404,
                detail=f"Page {page_number} not found for '{safe_name}'.",
            )
        total_pages = max((c.page_number for c in chunks), default=page_number)
        return {
            "policy_name": safe_name,
            "page_number": page_number,
            "total_pages": total_pages,
            "text": "\n\n".join(c.text for c in page_chunks),
        }

    @api.post("/upload-policies")
    async def upload_policies_endpoint(
        files: Annotated[list[UploadFile], File(...)],
    ) -> dict[str, Any]:
        if not files:
            raise HTTPException(status_code=400, detail="No PDF files were uploaded.")

        resolved_policies_dir.mkdir(parents=True, exist_ok=True)
        saved_files: list[str] = []
        uploaded_details: list[dict[str, Any]] = []
        store = ChromaVectorStore(persist_dir=resolved_chroma_dir)

        for upload in files:
            filename = Path(upload.filename or "").name
            if not filename.lower().endswith(".pdf"):
                raise HTTPException(
                    status_code=400,
                    detail=f"Only PDF files are supported (got '{filename or 'unnamed'}').",
                )
            content = await upload.read()
            if not content:
                raise HTTPException(
                    status_code=400,
                    detail=f"Uploaded file '{filename}' is empty.",
                )
            dest = resolved_policies_dir / filename
            dest.write_bytes(content)
            saved_files.append(filename)

            doc = load_policy_file(dest)
            chunks = chunk_document(doc, chunk_size=500, overlap=80)
            if not chunks:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Could not extract readable text from '{filename}'. "
                        "Scanned image-only PDFs are not supported without OCR."
                    ),
                )
            store.delete_policy(doc.policy_name)
            store.add_chunks(chunks)
            uploaded_details.append(
                {
                    "policy_name": doc.policy_name,
                    "filename": filename,
                    "page_count": len(doc.pages),
                    "chunk_count": len(chunks),
                    "file_size_bytes": len(content),
                }
            )

        _sync_disk_pdfs(store)
        return {
            "status": "ok",
            "uploaded_files": saved_files,
            "uploaded_details": uploaded_details,
            "indexed_policies": store.list_policy_names(),
            "total_chunks": store.size,
        }

    @api.post("/compare")
    def compare_endpoint(payload: ProfilePayload) -> dict[str, Any]:
        try:
            store = ChromaVectorStore(persist_dir=resolved_chroma_dir)
            _sync_disk_pdfs(store)
            targets = payload.policy_names or _default_policy_targets(store)
            result = run_langgraph_workflow(
                raw_profile=payload.model_dump(
                    exclude={"policy_names", "use_llm", "premium_overrides", "csr_overrides"}
                ),
                policy_names=targets,
                vector_store=store,
                policies_dir=resolved_policies_dir,
                use_llm=payload.use_llm,
                premium_overrides=payload.premium_overrides,
                csr_overrides=payload.csr_overrides,
            )
            return result.to_dict()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/compare/stream")
    def compare_stream_endpoint(payload: ProfilePayload) -> StreamingResponse:
        store = ChromaVectorStore(persist_dir=resolved_chroma_dir)
        _sync_disk_pdfs(store)
        targets = payload.policy_names or _default_policy_targets(store)
        raw_profile = payload.model_dump(
            exclude={"policy_names", "use_llm", "premium_overrides", "csr_overrides"}
        )

        def event_generator():
            try:
                for event in stream_langgraph_workflow(
                    raw_profile=raw_profile,
                    policy_names=targets,
                    vector_store=store,
                    policies_dir=resolved_policies_dir,
                    use_llm=payload.use_llm,
                    premium_overrides=payload.premium_overrides,
                    csr_overrides=payload.csr_overrides,
                ):
                    yield f"data: {json.dumps(event)}\n\n"
            except Exception as exc:  # noqa: BLE001
                yield f"data: {json.dumps({'event': 'error', 'detail': str(exc)})}\n\n"

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @api.post("/ask")
    def ask_endpoint(payload: AskPayload) -> dict[str, Any]:
        store = ChromaVectorStore(persist_dir=resolved_chroma_dir)
        _sync_disk_pdfs(store)
        targets = payload.policy_names or _default_policy_targets(store)
        agent = PolicyComparisonAgent(vector_store=store)
        return agent.answer_question(
            question=payload.question,
            policy_names=targets,
            use_llm=payload.use_llm,
        )

    @api.post("/recommend")
    def recommend_endpoint(payload: ComparePayload) -> dict[str, Any]:
        try:
            return compare_policies_payload(payload.model_dump())
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return api


app = create_app()
