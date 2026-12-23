"""Pytest suite for Indian ML predictor, 5-year cost formula, and FastAPI endpoints."""

import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.agents.stats_agent import StatsAgent
from app.api.main import create_app
from app.api.schemas import PolicyTrapReport, UserProfile
from app.ml.predictor import map_city_to_tier, predict_5yr_bill


@pytest.mark.parametrize(
    ("city", "expected_tier"),
    [
        ("Delhi", "Tier1"),
        ("Mumbai", "Tier1"),
        ("Bengaluru", "Tier1"),
        ("Jaipur", "Tier2"),
        ("Lucknow", "Tier2"),
        ("Shimla", "Tier3"),
    ],
)
def test_map_city_to_tier(city: str, expected_tier: str) -> None:
    assert map_city_to_tier(city) == expected_tier


def test_ml_predictor_5yr_bill_monotonicity() -> None:
    young_tier3 = predict_5yr_bill(age=28, city="Shimla", pre_existing_conditions=[])
    senior_tier1_ped = predict_5yr_bill(
        age=55,
        city="Delhi",
        pre_existing_conditions=["Diabetes", "Hypertension"],
    )
    same_with_int = predict_5yr_bill(age=55, city="Delhi", pre_existing_conditions=2)

    assert young_tier3 > 0.0
    assert senior_tier1_ped > young_tier3
    assert senior_tier1_ped == pytest.approx(same_with_int, rel=1e-6)


def test_5yr_cost_formula_and_ranking() -> None:
    profile = UserProfile(
        age=55,
        city="Delhi",
        family_size=1,
        pre_existing_conditions=["Diabetes"],
        annual_budget=25000.0,
    )
    reports = [
        PolicyTrapReport(
            policy_name="Policy_A_BudgetCare",
            annual_premium=15000.0,
            room_rent_limit="₹5,000/day",
            copay_percent=20.0,
            waiting_period_years=4.0,
            disease_sublimits=["Cataract: ₹25,000 per eye"],
            consumables_covered=False,
        ),
        PolicyTrapReport(
            policy_name="Policy_B_ShieldPlus",
            annual_premium=22000.0,
            room_rent_limit="No room rent cap",
            copay_percent=0.0,
            waiting_period_years=2.0,
            disease_sublimits=["Cataract: No sub-limit"],
            consumables_covered=True,
        ),
    ]

    rankings = StatsAgent().rank_policies(profile, reports)
    assert [r.rank for r in rankings] == [1, 2]
    assert rankings[0].real_5yr_expected_cost <= rankings[1].real_5yr_expected_cost

    for r in rankings:
        expected_cost = round(
            (5.0 * r.annual_premium)
            + (r.hospitalization_prob * r.expected_out_of_pocket_deduction),
            2,
        )
        assert r.real_5yr_expected_cost == pytest.approx(expected_cost, abs=0.01)
        assert r.reliability_risk_score == pytest.approx(1.0 - r.claim_settlement_ratio, abs=1e-4)

    shield = next(r for r in rankings if r.policy_name == "Policy_B_ShieldPlus")
    budget = next(r for r in rankings if r.policy_name == "Policy_A_BudgetCare")
    assert shield.expected_out_of_pocket_deduction == 0.0
    assert budget.oop_breakdown["copay_deduction"] > 0.0
    assert budget.oop_breakdown["room_rent_penalty"] > 0.0
    assert budget.oop_breakdown["consumables_deduction"] > 0.0


def test_fastapi_health_and_compare_endpoints(tmp_path: Path) -> None:
    sample_dir = Path(__file__).resolve().parents[1] / "data" / "policies"
    policies_dir = tmp_path / "policies"
    chroma_dir = tmp_path / "chroma"
    policies_dir.mkdir(parents=True, exist_ok=True)
    for pdf_name in ("Policy_A_BudgetCare.pdf", "Policy_B_ShieldPlus.pdf", "Policy_C_MidGuard.pdf"):
        shutil.copy(sample_dir / pdf_name, policies_dir / pdf_name)

    app = create_app(policies_dir=policies_dir, chroma_dir=chroma_dir)
    client = TestClient(app)

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json() == {"status": "ok", "service": "smart-policy-finder"}

    compare_resp = client.post(
        "/compare",
        json={
            "age": 55,
            "city": "Delhi",
            "family_size": 1,
            "pre_existing_conditions": ["Diabetes"],
            "annual_budget": 25000.0,
        },
    )
    assert compare_resp.status_code == 200
    data = compare_resp.json()
    assert data["normalized_profile"]["city_tier"] == "Tier1"
    assert len(data["trap_reports"]) == 3
    assert len(data["cost_rankings"]) == 3
    assert data["recommendation"]["best_policy"] == data["cost_rankings"][0]["policy_name"]
    assert 3 <= len(data["recommendation"]["why_best_bullets"]) <= 4
    assert len(data["recommendation"]["side_by_side_comparison"]) == 3
    assert len(data["recommendation"]["what_is_not_covered_warnings"]) > 0

    invalid_resp = client.post("/compare", json={"age": 150, "city": "Delhi"})
    assert invalid_resp.status_code == 422
