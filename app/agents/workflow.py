"""Multi-agent orchestration workflow for health insurance policy comparison."""

import json
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from app.agents.advisor_agent import AdvisorAgent
from app.agents.comparison_agent import ComparisonAgent, PolicyComparisonAgent
from app.agents.profile_agent import ProfileAgent
from app.agents.stats_agent import StatsAgent
from app.api.schemas import (
    CompareRequest,
    CompareResponse,
    PlainEnglishRecommendation,
    PolicyCostRanking,
    PolicyPlan,
    PolicyRecommendationResponse,
    PolicyTrapReport,
    UserProfile,
)
from app.rag.vector_store import ChromaVectorStore, index_policies_to_chroma

DEFAULT_POLICIES_DIR = Path(__file__).resolve().parents[2] / "data" / "policies"
DEFAULT_CATALOG_PATH = DEFAULT_POLICIES_DIR / "catalog.json"


def load_policy_catalog(catalog_path: str | Path | None = None) -> list[PolicyPlan]:
    """Load structured `PolicyPlan` entries from the JSON catalog."""
    path = Path(catalog_path) if catalog_path is not None else DEFAULT_CATALOG_PATH
    if not path.exists():
        return []
    raw_items = json.loads(path.read_text(encoding="utf-8"))
    return [PolicyPlan(**item) for item in raw_items]


def get_default_plans() -> list[PolicyPlan]:
    """Return a baseline 3-plan catalog (Bronze, Silver, Gold) for quick comparisons."""
    catalog = load_policy_catalog()
    if len(catalog) >= 3:
        return catalog[:3]
    return [
        PolicyPlan(
            plan_id="bronze_hdhp_hsa",
            name="Horizon Bronze HDHP Saver",
            insurer="Horizon Health",
            monthly_premium=280.0,
            deductible=6500.0,
            out_of_pocket_max=8500.0,
            coinsurance_rate=0.3,
            copay_primary=45.0,
            network_type="EPO",
            covered_benefits=["preventive care", "hsa eligible", "telehealth"],
            exclusions=["out-of-network non-emergency care"],
            summary_text="Low monthly premium HSA-eligible EPO plan.",
        ),
        PolicyPlan(
            plan_id="silver_hmo_essential",
            name="CareFirst Silver HMO Essential",
            insurer="CareFirst Mutual",
            monthly_premium=420.0,
            deductible=2500.0,
            out_of_pocket_max=6200.0,
            coinsurance_rate=0.2,
            copay_primary=25.0,
            network_type="HMO",
            covered_benefits=["preventive care", "primary care", "maternity", "pediatric"],
            exclusions=["out-of-network care"],
            summary_text="Balanced HMO plan with maternity and pediatric benefits.",
        ),
        PolicyPlan(
            plan_id="gold_ppo_premier",
            name="Aegis Gold PPO Premier",
            insurer="Aegis National",
            monthly_premium=590.0,
            deductible=1000.0,
            out_of_pocket_max=4200.0,
            coinsurance_rate=0.15,
            copay_primary=20.0,
            network_type="PPO",
            covered_benefits=["preventive care", "specialist visits", "chronic care"],
            exclusions=["cosmetic procedures"],
            summary_text="Broad PPO network with low deductible and chronic care.",
        ),
    ]


class PolicyComparisonWorkflow:
    """Coordinates Profile, Comparison (RAG), Stats (ML), and Advisor agents."""

    def __init__(
        self,
        profile_agent: ProfileAgent | None = None,
        comparison_agent: ComparisonAgent | None = None,
        stats_agent: StatsAgent | None = None,
        advisor_agent: AdvisorAgent | None = None,
        default_plans: list[PolicyPlan] | None = None,
        policies_dir: str | Path | None = DEFAULT_POLICIES_DIR,
    ) -> None:
        self.profile_agent = profile_agent or ProfileAgent()
        self.comparison_agent = comparison_agent or ComparisonAgent(policies_dir=policies_dir)
        self.stats_agent = stats_agent or StatsAgent()
        self.advisor_agent = advisor_agent or AdvisorAgent()
        if default_plans is not None:
            self.default_plans = default_plans
        elif policies_dir is None:
            self.default_plans = get_default_plans()
        else:
            self.default_plans = load_policy_catalog() or get_default_plans()

    def run(self, request: CompareRequest) -> CompareResponse:
        """Execute the end-to-end multi-agent comparison pipeline."""
        normalized_profile = self.profile_agent.normalize(request.profile)
        plans = request.plans if request.plans else self.default_plans
        if not plans:
            raise ValueError("No policy plans available for comparison.")

        search_query = self.profile_agent.build_search_query(
            normalized_profile, user_query=request.query
        )
        comparisons = self.comparison_agent.compare(
            profile=normalized_profile,
            plans=plans,
            query=search_query,
        )
        cost_predictions = self.stats_agent.evaluate(
            profile=normalized_profile,
            plans=plans,
        )
        recommendations, summary = self.advisor_agent.recommend(
            profile=normalized_profile,
            comparisons=comparisons,
            cost_predictions=cost_predictions,
        )

        return CompareResponse(
            normalized_profile=normalized_profile,
            comparisons=comparisons,
            cost_predictions=cost_predictions,
            recommendations=recommendations,
            summary=summary,
        )


PolicyFinderWorkflow = PolicyComparisonWorkflow


class PolicyWorkflowState(TypedDict, total=False):
    """State passed sequentially through the 4-agent LangGraph pipeline."""

    raw_profile: UserProfile | dict[str, Any]
    policy_names: list[str]
    use_llm: bool
    premium_overrides: dict[str, float]
    csr_overrides: dict[str, float]
    normalized_profile: UserProfile
    trap_reports: list[PolicyTrapReport]
    cost_rankings: list[PolicyCostRanking]
    recommendation: PlainEnglishRecommendation


def build_policy_workflow_graph(
    profile_agent: ProfileAgent | None = None,
    comparison_agent: PolicyComparisonAgent | None = None,
    stats_agent: StatsAgent | None = None,
    advisor_agent: AdvisorAgent | None = None,
    vector_store: ChromaVectorStore | None = None,
    policies_dir: str | Path | None = DEFAULT_POLICIES_DIR,
) -> Any:
    """Build and compile the sequential 4-agent LangGraph workflow."""
    p_agent = profile_agent or ProfileAgent()
    s_agent = stats_agent or StatsAgent()
    a_agent = advisor_agent or AdvisorAgent()

    if comparison_agent is not None:
        c_agent = comparison_agent
    else:
        store = vector_store or ChromaVectorStore()
        if not store.list_policy_names() and policies_dir is not None:
            store = index_policies_to_chroma(
                policies_dir=policies_dir,
                persist_dir=store.persist_dir,
                collection_name=store.collection_name,
            )
        c_agent = PolicyComparisonAgent(vector_store=store)

    def profile_node(state: PolicyWorkflowState) -> PolicyWorkflowState:
        normalized = p_agent.normalize(state["raw_profile"])
        return {"normalized_profile": normalized}

    def comparison_node(state: PolicyWorkflowState) -> PolicyWorkflowState:
        names = state.get("policy_names") or c_agent.vector_store.list_policy_names()
        if not names:
            raise ValueError("No indexed policies found in ChromaDB for comparison.")
        reports = c_agent.compare_policies(
            policy_names=names,
            use_llm=bool(state.get("use_llm", False)),
        )
        return {"trap_reports": reports}

    def stats_node(state: PolicyWorkflowState) -> PolicyWorkflowState:
        rankings = s_agent.rank_policies(
            profile=state["normalized_profile"],
            trap_reports=state["trap_reports"],
            premium_overrides=state.get("premium_overrides"),
            csr_overrides=state.get("csr_overrides"),
        )
        return {"cost_rankings": rankings}

    def advisor_node(state: PolicyWorkflowState) -> PolicyWorkflowState:
        advice = a_agent.advise(
            profile=state["normalized_profile"],
            trap_reports=state["trap_reports"],
            cost_rankings=state["cost_rankings"],
        )
        return {"recommendation": advice}

    graph = StateGraph(PolicyWorkflowState)
    graph.add_node("profile_agent", profile_node)
    graph.add_node("comparison_agent", comparison_node)
    graph.add_node("stats_agent", stats_node)
    graph.add_node("advisor_agent", advisor_node)

    graph.add_edge(START, "profile_agent")
    graph.add_edge("profile_agent", "comparison_agent")
    graph.add_edge("comparison_agent", "stats_agent")
    graph.add_edge("stats_agent", "advisor_agent")
    graph.add_edge("advisor_agent", END)

    return graph.compile()


def run_langgraph_workflow(
    raw_profile: UserProfile | dict[str, Any],
    policy_names: list[str] | None = None,
    vector_store: ChromaVectorStore | None = None,
    policies_dir: str | Path | None = DEFAULT_POLICIES_DIR,
    use_llm: bool = False,
    premium_overrides: dict[str, float] | None = None,
    csr_overrides: dict[str, float] | None = None,
) -> PolicyRecommendationResponse:
    """Execute the compiled 4-agent LangGraph pipeline and return typed results."""
    compiled = build_policy_workflow_graph(
        vector_store=vector_store,
        policies_dir=policies_dir,
    )
    initial_state: PolicyWorkflowState = {
        "raw_profile": raw_profile,
        "use_llm": use_llm,
    }
    if policy_names:
        initial_state["policy_names"] = policy_names
    if premium_overrides:
        initial_state["premium_overrides"] = premium_overrides
    if csr_overrides:
        initial_state["csr_overrides"] = csr_overrides
    final_state = compiled.invoke(initial_state)
    return PolicyRecommendationResponse(
        normalized_profile=final_state["normalized_profile"],
        trap_reports=final_state["trap_reports"],
        cost_rankings=final_state["cost_rankings"],
        recommendation=final_state["recommendation"],
    )


def stream_langgraph_workflow(
    raw_profile: UserProfile | dict[str, Any],
    policy_names: list[str] | None = None,
    vector_store: ChromaVectorStore | None = None,
    policies_dir: str | Path | None = DEFAULT_POLICIES_DIR,
    use_llm: bool = False,
    premium_overrides: dict[str, float] | None = None,
    csr_overrides: dict[str, float] | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield live progress events as each of the 4 agents executes in sequence."""
    p_agent = ProfileAgent()
    s_agent = StatsAgent()
    a_agent = AdvisorAgent()

    store = vector_store or ChromaVectorStore()
    if not store.list_policy_names() and policies_dir is not None:
        store = index_policies_to_chroma(
            policies_dir=policies_dir,
            persist_dir=store.persist_dir,
            collection_name=store.collection_name,
        )
    c_agent = PolicyComparisonAgent(vector_store=store)

    # 1. Profile Agent
    t0 = time.perf_counter()
    yield {
        "event": "agent_start",
        "agent": "profile_agent",
        "step": 1,
        "title": "Profile & Risk Agent",
        "detail": "Validating demographics, mapping city tier, and normalizing conditions...",
    }
    normalized_profile = p_agent.normalize(raw_profile)
    yield {
        "event": "agent_complete",
        "agent": "profile_agent",
        "step": 1,
        "duration_ms": round((time.perf_counter() - t0) * 1000, 1),
        "summary": (
            f"Age {normalized_profile.age} • {normalized_profile.city or 'India'} "
            f"({normalized_profile.city_tier}) • {len(normalized_profile.pre_existing_conditions)} PED(s)"
        ),
    }

    # 2. Comparison Agent (RAG + Trap Extractor)
    targets = policy_names or c_agent.vector_store.list_policy_names()
    if not targets:
        raise ValueError("No indexed policies found in ChromaDB for comparison.")

    t1 = time.perf_counter()
    mode_label = "Gemini Deep AI" if use_llm else "Offline RAG + Clause Scanner"
    yield {
        "event": "agent_start",
        "agent": "comparison_agent",
        "step": 2,
        "title": "Policy Comparison Agent",
        "detail": f"Scanning {len(targets)} PDF(s) via ChromaDB ({mode_label})...",
    }

    trap_reports: list[PolicyTrapReport] = []
    for idx, pname in enumerate(targets, start=1):
        yield {
            "event": "agent_progress",
            "agent": "comparison_agent",
            "step": 2,
            "current": idx,
            "total": len(targets),
            "policy_name": pname,
            "detail": f"Extracting room rent, co-pay, waiting periods & sub-limits from {pname}...",
        }
        if use_llm:
            try:
                report = c_agent.analyze_policy_with_gemini(pname)
            except Exception:  # noqa: BLE001
                report = c_agent.analyze_policy(pname)
        else:
            report = c_agent.analyze_policy(pname)
        trap_reports.append(report)

    total_citations = sum(len(r.citations_with_page_numbers) for r in trap_reports)
    yield {
        "event": "agent_complete",
        "agent": "comparison_agent",
        "step": 2,
        "duration_ms": round((time.perf_counter() - t1) * 1000, 1),
        "summary": (
            f"Extracted traps across {len(trap_reports)} policies with {total_citations} page-cited clauses"
        ),
    }

    # 3. Stats & ML Cost Agent
    t2 = time.perf_counter()
    yield {
        "event": "agent_start",
        "agent": "stats_agent",
        "step": 3,
        "title": "Stats & ML Predictor Agent",
        "detail": "Forecasting 5-year hospital bill and simulating out-of-pocket deductions...",
    }
    cost_rankings = s_agent.rank_policies(
        profile=normalized_profile,
        trap_reports=trap_reports,
        premium_overrides=premium_overrides,
        csr_overrides=csr_overrides,
    )
    top_rank = cost_rankings[0]
    yield {
        "event": "agent_complete",
        "agent": "stats_agent",
        "step": 3,
        "duration_ms": round((time.perf_counter() - t2) * 1000, 1),
        "summary": (
            f"Predicted 5-yr hospital bill: ₹{top_rank.predicted_5yr_bill_inr:,.0f} • "
            f"Lowest total 5-yr cost: {top_rank.policy_name} (₹{top_rank.real_5yr_expected_cost:,.0f})"
        ),
    }

    # 4. Advisor Agent
    t3 = time.perf_counter()
    yield {
        "event": "agent_start",
        "agent": "advisor_agent",
        "step": 4,
        "title": "Plain-English Advisor Agent",
        "detail": "Synthesizing clear recommendation, side-by-side matrix, and exclusion warnings...",
    }
    recommendation = a_agent.advise(
        profile=normalized_profile,
        trap_reports=trap_reports,
        cost_rankings=cost_rankings,
    )
    yield {
        "event": "agent_complete",
        "agent": "advisor_agent",
        "step": 4,
        "duration_ms": round((time.perf_counter() - t3) * 1000, 1),
        "summary": f"Recommended best policy: {recommendation.best_policy}",
    }

    response = PolicyRecommendationResponse(
        normalized_profile=normalized_profile,
        trap_reports=trap_reports,
        cost_rankings=cost_rankings,
        recommendation=recommendation,
    )
    yield {
        "event": "complete",
        "data": response.to_dict(),
    }
