"""Shared data contracts for agents, RAG, ML cost prediction, and the API."""

from dataclasses import dataclass, field, fields, is_dataclass
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


def _serialize_value(value: Any) -> Any:
    """Recursively convert dataclasses and Pydantic models into plain Python objects."""
    if isinstance(value, BaseModel):
        return value.model_dump()
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: _serialize_value(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, list):
        return [_serialize_value(item) for item in value]
    if isinstance(value, dict):
        return {k: _serialize_value(v) for k, v in value.items()}
    return value


class UserProfile(BaseModel):
    """Pydantic health insurance shopper profile (Indian policy fields + legacy defaults)."""

    age: int = Field(..., ge=0, le=120)
    city: str = Field(default="", description="City of residence (e.g., Mumbai, Bengaluru)")
    city_tier: str = Field(default="", description="Normalized city tier (Tier1, Tier2, Tier3)")
    family_size: int = Field(default=1, ge=1, description="Number of members to insure")
    pre_existing_conditions: list[str] = Field(
        default_factory=list,
        description="Declared pre-existing diseases/conditions",
    )
    annual_budget: float = Field(
        default=25000.0,
        ge=0.0,
        description="Target annual premium budget in INR",
    )

    # Legacy fields retained for backward compatibility with existing agents, ML model, and evals
    household_size: int = Field(default=1, ge=1)
    monthly_budget: float = Field(default=500.0, ge=0.0)
    expected_doctor_visits: int = Field(default=2, ge=0)
    chronic_conditions: list[str] = Field(default_factory=list)
    preferred_providers: list[str] = Field(default_factory=list)
    risk_tolerance: str = "medium"
    coverage_priorities: list[str] = Field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the profile to a plain dictionary."""
        return self.model_dump()


class PolicyTrapReport(BaseModel):
    """Structured extraction of key policy limits, traps, and page-cited clauses.

    Any rule not explicitly found in the retrieved PDF chunks is marked ``"Not specified"``.
    """

    policy_name: str = Field(..., min_length=1, description="Policy identifier or file stem")
    annual_premium: float | Literal["Not specified"] = Field(
        default="Not specified",
        description="Annual base premium in INR, or 'Not specified'",
    )
    room_rent_limit: str = Field(
        default="Not specified",
        min_length=1,
        description="Room rent cap summary, or 'Not specified'",
    )
    copay_percent: float | Literal["Not specified"] = Field(
        default="Not specified",
        description="Mandatory co-payment percentage (0-100), or 'Not specified'",
    )
    waiting_period_years: float | Literal["Not specified"] = Field(
        default="Not specified",
        description="Pre-existing disease (PED) waiting period in years, or 'Not specified'",
    )
    disease_sublimits: list[str] = Field(
        default_factory=lambda: ["Not specified"],
        description="Named disease/procedure sub-limits, or ['Not specified']",
    )
    consumables_covered: bool | Literal["Not specified"] = Field(
        default="Not specified",
        description="Whether IRDAI List I consumables are covered, or 'Not specified'",
    )
    citations_with_page_numbers: list[str] = Field(
        default_factory=list,
        description="Supporting citations including exact policy name and page number",
    )

    @field_validator("annual_premium", "waiting_period_years")
    @classmethod
    def _validate_non_negative(
        cls, value: float | Literal["Not specified"]
    ) -> float | Literal["Not specified"]:
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value < 0:
            raise ValueError("Value must be >= 0")
        return value

    @field_validator("copay_percent")
    @classmethod
    def _validate_copay_range(
        cls, value: float | Literal["Not specified"]
    ) -> float | Literal["Not specified"]:
        if (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and (value < 0 or value > 100)
        ):
            raise ValueError("copay_percent must be between 0 and 100")
        return value

    def to_dict(self) -> dict[str, Any]:
        """Serialize the trap report to a plain dictionary."""
        return self.model_dump()


class PolicyCostRanking(BaseModel):
    """5-year expected cost and claim-settlement reliability ranking for one policy."""

    policy_name: str
    rank: int = Field(..., ge=1)
    annual_premium: float = Field(..., ge=0.0)
    predicted_5yr_bill_inr: float = Field(..., ge=0.0)
    hospitalization_prob: float = Field(..., ge=0.0, le=1.0)
    expected_out_of_pocket_deduction: float = Field(..., ge=0.0)
    real_5yr_expected_cost: float = Field(..., ge=0.0)
    claim_settlement_ratio: float = Field(..., ge=0.0, le=1.0)
    reliability_risk_score: float = Field(..., ge=0.0, le=1.0)
    reliability_risk_label: Literal["Low", "Medium", "High"]
    oop_breakdown: dict[str, float] = Field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the ranking entry to a plain dictionary."""
        return self.model_dump()


class TrapComparisonRow(BaseModel):
    """Side-by-side comparison row for one policy's traps and 5-year math."""

    policy_name: str
    rank: int = Field(..., ge=1)
    annual_premium: str
    real_5yr_expected_cost: str
    claim_settlement_ratio: str
    room_rent_limit: str
    copay_percent: str
    waiting_period_years: str
    consumables_covered: str
    disease_sublimits: list[str] = Field(default_factory=list)


class PlainEnglishRecommendation(BaseModel):
    """Plain-English advisory output combining trap reports and 5-year cost math."""

    best_policy: str
    why_best_bullets: list[str] = Field(..., min_length=3, max_length=4)
    side_by_side_comparison: list[TrapComparisonRow]
    what_is_not_covered_warnings: list[str]
    plain_english_summary: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize the recommendation to a plain dictionary."""
        return self.model_dump()


class PolicyRecommendationResponse(BaseModel):
    """End-to-end response from the 4-agent LangGraph policy workflow."""

    normalized_profile: UserProfile
    trap_reports: list[PolicyTrapReport]
    cost_rankings: list[PolicyCostRanking]
    recommendation: PlainEnglishRecommendation

    def to_dict(self) -> dict[str, Any]:
        """Serialize the full workflow response to a plain dictionary."""
        return self.model_dump()


@dataclass
class PolicyPlan:
    """Structured health insurance policy metadata."""

    plan_id: str
    name: str
    insurer: str
    monthly_premium: float
    deductible: float
    out_of_pocket_max: float
    coinsurance_rate: float = 0.2
    copay_primary: float = 30.0
    network_type: str = "PPO"
    covered_benefits: list[str] = field(default_factory=list)
    exclusions: list[str] = field(default_factory=list)
    summary_text: str = ""


@dataclass
class PolicyChunk:
    """A chunk of text extracted from a policy document."""

    chunk_id: str
    plan_id: str
    source: str
    text: str
    chunk_index: int
    policy_name: str = ""
    page_number: int = 1

    @property
    def metadata(self) -> dict[str, Any]:
        """Return structured metadata preserved with this chunk."""
        return {
            "policy_name": self.policy_name or self.plan_id,
            "page_number": self.page_number,
            "plan_id": self.plan_id,
            "source": self.source,
            "chunk_index": self.chunk_index,
        }


@dataclass
class RetrievedClause:
    """A policy text chunk returned by vector retrieval."""

    chunk_id: str
    plan_id: str
    source: str
    text: str
    score: float
    policy_name: str = ""
    page_number: int = 1


@dataclass
class PolicyComparisonItem:
    """Normalized plan comparison entry produced by the comparison agent."""

    plan_id: str
    name: str
    insurer: str
    network_type: str
    monthly_premium: float
    deductible: float
    out_of_pocket_max: float
    coinsurance_rate: float
    copay_primary: float
    matched_clauses: list[RetrievedClause] = field(default_factory=list)
    coverage_highlights: list[str] = field(default_factory=list)
    gaps: list[str] = field(default_factory=list)


@dataclass
class CostPrediction:
    """Annual cost estimate and quantitative scores for a policy plan."""

    plan_id: str
    annual_premium: float
    estimated_oop_cost: float
    estimated_total_annual_cost: float
    worst_case_annual_cost: float
    budget_fit_score: float
    value_score: float


@dataclass
class PlanRecommendation:
    """Final ranked recommendation produced by the advisor agent."""

    plan_id: str
    plan_name: str
    rank: int
    overall_score: float
    estimated_total_annual_cost: float
    worst_case_annual_cost: float
    pros: list[str] = field(default_factory=list)
    cons: list[str] = field(default_factory=list)
    rationale: str = ""


@dataclass
class CompareRequest:
    """Request payload for running a multi-agent policy comparison."""

    profile: UserProfile
    plans: list[PolicyPlan] = field(default_factory=list)
    query: str = ""


@dataclass
class CompareResponse:
    """Response payload containing agent outputs and ranked recommendations."""

    normalized_profile: UserProfile
    comparisons: list[PolicyComparisonItem]
    cost_predictions: list[CostPrediction]
    recommendations: list[PlanRecommendation]
    summary: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize the full response to plain dictionaries."""
        return _serialize_value(self)
