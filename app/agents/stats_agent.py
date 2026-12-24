"""Stats agent: computes actuarial exposure, 5-year expected cost, and reliability risk."""

import json
import re
from functools import lru_cache
from pathlib import Path

from app.api.schemas import (
    CostPrediction,
    PolicyCostRanking,
    PolicyPlan,
    PolicyTrapReport,
    UserProfile,
)
from app.ml.predictor import CostPredictor, predict_5yr_bill

DEFAULT_IRDAI_CSR_PATH = Path(__file__).resolve().parents[2] / "data" / "irdai_csr.json"

CLAIM_SETTLEMENT_RATIOS: dict[str, float] = {
    "Policy_A_BudgetCare": 0.84,
    "Policy_B_ShieldPlus": 0.96,
    "Policy_C_MidGuard": 0.91,
    "Policy_A": 0.84,
    "Policy_B": 0.96,
    "Policy_C": 0.91,
}

DEFAULT_CLAIM_SETTLEMENT_RATIO = 0.90


@lru_cache(maxsize=2)
def _load_irdai_csr_aliases(path_str: str) -> list[tuple[str, float]]:
    """Load `(alias_lower, csr)` pairs from `data/irdai_csr.json`."""
    path = Path(path_str)
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    insurers = payload.get("insurers") or {}
    pairs: list[tuple[str, float]] = []
    for entry in insurers.values():
        csr = float(entry["csr"])
        for alias in entry.get("aliases") or []:
            clean = str(alias).strip().lower()
            if clean:
                pairs.append((clean, csr))
    # Match longest alias first for precision.
    pairs.sort(key=lambda item: len(item[0]), reverse=True)
    return pairs


def get_claim_settlement_ratio(policy_name: str) -> float:
    """Return the Claim Settlement Ratio (CSR) for a policy or insurer name."""
    if policy_name in CLAIM_SETTLEMENT_RATIOS:
        return CLAIM_SETTLEMENT_RATIOS[policy_name]
    for prefix, ratio in CLAIM_SETTLEMENT_RATIOS.items():
        if policy_name.startswith(prefix):
            return ratio

    lower_name = policy_name.lower()
    for alias, ratio in _load_irdai_csr_aliases(str(DEFAULT_IRDAI_CSR_PATH)):
        if alias in lower_name:
            return ratio
    return DEFAULT_CLAIM_SETTLEMENT_RATIO


def estimate_hospitalization_probability(profile: UserProfile) -> float:
    """Estimate 5-year hospitalization probability from age and pre-existing conditions."""
    ped_count = len(profile.pre_existing_conditions) or len(profile.chronic_conditions)
    raw_prob = 0.25 + max(0, profile.age - 25) * 0.008 + ped_count * 0.12
    return round(max(0.15, min(0.95, raw_prob)), 4)


def _room_rent_penalty_rate(room_rent_limit: str) -> float:
    """Estimate proportionate deduction risk rate from the policy's room rent limit."""
    lower = room_rent_limit.strip().lower()
    if lower in {"", "not specified"}:
        return 0.12
    if "no cap" in lower or "no room rent" in lower or "at actuals" in lower:
        return 0.0
    if "single" in lower or "private" in lower:
        return 0.08
    if re.search(r"\d", lower):
        return 0.22
    return 0.12


def _reliability_risk_label(risk_score: float) -> str:
    if risk_score <= 0.05:
        return "Low"
    if risk_score <= 0.12:
        return "Medium"
    return "High"


class StatsAgent:
    """Evaluates quantitative cost exposure, 5-year expected cost, and CSR reliability."""

    def __init__(self, predictor: CostPredictor | None = None) -> None:
        self.predictor = predictor or CostPredictor()

    def evaluate(
        self,
        profile: UserProfile,
        plans: list[PolicyPlan],
    ) -> list[CostPrediction]:
        """Run ML cost prediction and actuarial exposure scoring for each plan."""
        return [self.predictor.predict_plan_cost(profile, plan) for plan in plans]

    def rank_policies(
        self,
        profile: UserProfile,
        trap_reports: list[PolicyTrapReport],
        premium_overrides: dict[str, float] | None = None,
        csr_overrides: dict[str, float] | None = None,
    ) -> list[PolicyCostRanking]:
        """Rank policies from lowest to highest Real 5-Year Expected Cost."""
        peds = profile.pre_existing_conditions or profile.chronic_conditions
        predicted_5yr_bill = predict_5yr_bill(
            age=profile.age,
            city=profile.city,
            pre_existing_conditions=peds,
        )
        hosp_prob = estimate_hospitalization_probability(profile)
        resolved_premium_overrides = premium_overrides or {}
        resolved_csr_overrides = csr_overrides or {}

        scored: list[PolicyCostRanking] = []
        for report in trap_reports:
            if report.policy_name in resolved_premium_overrides:
                annual_premium = max(0.0, float(resolved_premium_overrides[report.policy_name]))
            elif isinstance(report.annual_premium, (int, float)):
                annual_premium = float(report.annual_premium)
            else:
                annual_premium = float(profile.annual_budget)
            copay_rate = (
                float(report.copay_percent) / 100.0
                if isinstance(report.copay_percent, (int, float))
                else 0.10
            )
            room_rate = _room_rent_penalty_rate(report.room_rent_limit)
            if report.consumables_covered is True:
                consumables_rate = 0.0
            elif report.consumables_covered is False:
                consumables_rate = 0.10
            else:
                consumables_rate = 0.05

            copay_deduction = predicted_5yr_bill * copay_rate
            room_deduction = predicted_5yr_bill * room_rate
            consumables_deduction = predicted_5yr_bill * consumables_rate
            expected_oop_deduction = round(
                min(predicted_5yr_bill, copay_deduction + room_deduction + consumables_deduction),
                2,
            )

            real_5yr_cost = round(
                (5.0 * annual_premium) + (hosp_prob * expected_oop_deduction),
                2,
            )

            if report.policy_name in resolved_csr_overrides:
                raw_csr = float(resolved_csr_overrides[report.policy_name])
                csr = round(max(0.0, min(1.0, raw_csr / 100.0 if raw_csr > 1.0 else raw_csr)), 4)
            else:
                csr = get_claim_settlement_ratio(report.policy_name)
            risk_score = round(max(0.0, min(1.0, 1.0 - csr)), 4)

            scored.append(
                PolicyCostRanking(
                    policy_name=report.policy_name,
                    rank=1,
                    annual_premium=round(annual_premium, 2),
                    predicted_5yr_bill_inr=predicted_5yr_bill,
                    hospitalization_prob=hosp_prob,
                    expected_out_of_pocket_deduction=expected_oop_deduction,
                    real_5yr_expected_cost=real_5yr_cost,
                    claim_settlement_ratio=csr,
                    reliability_risk_score=risk_score,
                    reliability_risk_label=_reliability_risk_label(risk_score),  # type: ignore[arg-type]
                    oop_breakdown={
                        "copay_deduction": round(copay_deduction, 2),
                        "room_rent_penalty": round(room_deduction, 2),
                        "consumables_deduction": round(consumables_deduction, 2),
                    },
                )
            )

        scored.sort(key=lambda item: item.real_5yr_expected_cost)
        return [item.model_copy(update={"rank": idx}) for idx, item in enumerate(scored, start=1)]
