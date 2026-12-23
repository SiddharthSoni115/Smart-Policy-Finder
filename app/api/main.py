"""FastAPI service and pure-Python handlers for Smart Policy Finder."""

from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any

from app.agents.workflow import (
    DEFAULT_POLICIES_DIR,
    PolicyComparisonWorkflow,
    load_policy_catalog,
    run_langgraph_workflow,
)
from app.api.schemas import CompareRequest, CompareResponse, PolicyPlan, UserProfile
from app.rag.vector_store import (
    DEFAULT_CHROMA_DIR,
    ChromaVectorStore,
    index_policies_to_chroma,
)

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

    api = FastAPI(
        title="Smart Policy Finder API",
        version="0.1.0",
        description="Multi-agent health insurance comparison and cost estimation service.",
    )

    @api.get("/health")
    def health_endpoint() -> dict[str, str]:
        return health_check()

    @api.get("/policies")
    def policies_endpoint() -> list[dict[str, Any]]:
        return list_policies()

    @api.post("/upload-policies")
    async def upload_policies_endpoint(
        files: Annotated[list[UploadFile], File(...)],
    ) -> dict[str, Any]:
        if not files:
            raise HTTPException(status_code=400, detail="No PDF files were uploaded.")

        resolved_policies_dir.mkdir(parents=True, exist_ok=True)
        saved_files: list[str] = []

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

        store = index_policies_to_chroma(
            policies_dir=resolved_policies_dir,
            persist_dir=resolved_chroma_dir,
        )
        return {
            "status": "ok",
            "uploaded_files": saved_files,
            "indexed_policies": store.list_policy_names(),
            "total_chunks": store.size,
        }

    @api.post("/compare")
    def compare_endpoint(payload: ProfilePayload) -> dict[str, Any]:
        try:
            store = ChromaVectorStore(persist_dir=resolved_chroma_dir)
            result = run_langgraph_workflow(
                raw_profile=payload.model_dump(),
                vector_store=store,
                policies_dir=resolved_policies_dir,
            )
            return result.to_dict()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/recommend")
    def recommend_endpoint(payload: ComparePayload) -> dict[str, Any]:
        try:
            return compare_policies_payload(payload.model_dump())
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return api


app = create_app()
