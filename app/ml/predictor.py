"""Predict expected medical bills and out-of-pocket costs for health plans."""

import pickle
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from app.api.schemas import CostPrediction, PolicyPlan, UserProfile
from app.ml.train_cost_model import (
    DEFAULT_MEPS_CSV_PATH,
    DEFAULT_MODEL_PATH,
    INDIAN_MODEL_PATH,
    train_indian_cost_model,
    train_indian_cost_model_from_csv,
    train_model,
)

_TIER1_CITIES = {
    "mumbai",
    "delhi",
    "new delhi",
    "ncr",
    "bengaluru",
    "bangalore",
    "hyderabad",
    "chennai",
    "kolkata",
    "pune",
    "ahmedabad",
    "gurgaon",
    "gurugram",
    "noida",
}

_TIER2_CITIES = {
    "jaipur",
    "lucknow",
    "chandigarh",
    "kochi",
    "indore",
    "surat",
    "nagpur",
    "coimbatore",
    "vadodara",
    "visakhapatnam",
    "bhopal",
    "patna",
    "bhubaneswar",
    "thiruvananthapuram",
    "mysuru",
    "mysore",
    "nashik",
    "rajkot",
    "madurai",
}


def map_city_to_tier(city: str) -> str:
    """Normalize a city name or tier label into Tier1, Tier2, or Tier3."""
    normalized = city.strip().lower()
    if normalized in {"tier1", "tier 1", "t1"}:
        return "Tier1"
    if normalized in {"tier2", "tier 2", "t2"}:
        return "Tier2"
    if normalized in {"tier3", "tier 3", "t3"}:
        return "Tier3"
    if normalized in _TIER1_CITIES:
        return "Tier1"
    if normalized in _TIER2_CITIES:
        return "Tier2"
    return "Tier3"


@lru_cache(maxsize=2)
def _load_indian_cost_model(resolved_path: str) -> Any:
    """Load the pickled 5-year cost model, training on MEPS (or synthetic) if absent."""
    path = Path(resolved_path)
    if path.exists():
        try:
            with path.open("rb") as fh:
                return pickle.load(fh)
        except OSError:
            pass
    if DEFAULT_MEPS_CSV_PATH.exists():
        model, _ = train_indian_cost_model_from_csv(
            csv_path=DEFAULT_MEPS_CSV_PATH,
            output_path=None,
            tune=False,
        )
        return model
    model, _ = train_indian_cost_model(output_path=None, n_samples=1000)
    return model


def _extract_condition_flags(
    pre_existing_conditions: int | Sequence[str] | None,
) -> tuple[int, int, int, int]:
    """Return (ped_count, has_cardiac, has_diabetes, has_renal) from conditions input."""
    if pre_existing_conditions is None:
        return 0, 0, 0, 0
    if isinstance(pre_existing_conditions, int) and not isinstance(pre_existing_conditions, bool):
        return max(0, pre_existing_conditions), 0, 0, 0

    cleaned = [str(item).strip().lower() for item in pre_existing_conditions if str(item).strip()]
    joined = " ".join(cleaned)
    has_cardiac = int(any(kw in joined for kw in ("cardiac", "heart", "coronary", "cad")))
    has_diabetes = int("diabet" in joined)
    has_renal = int(any(kw in joined for kw in ("renal", "kidney", "ckd")))
    return len(cleaned), has_cardiac, has_diabetes, has_renal


def predict_5yr_bill(
    age: int,
    city: str,
    pre_existing_conditions: int | Sequence[str] | None = None,
    model_path: str | Path | None = None,
    *,
    family_size: int = 1,
    past_claims_count: int = 0,
    sum_insured_lakhs: float = 10.0,
    hospital_tier: str | None = None,
) -> float:
    """Predict expected 5-year hospital bill in INR using the LightGBM cost model."""
    resolved = Path(model_path) if model_path is not None else INDIAN_MODEL_PATH
    model = _load_indian_cost_model(str(resolved))

    ped_count, has_cardiac, has_diabetes, has_renal = _extract_condition_flags(
        pre_existing_conditions
    )
    city_tier = map_city_to_tier(city)
    resolved_hospital_tier = hospital_tier or (
        "corporate_metro" if city_tier == "Tier1" else "mid_tier"
    )

    clipped_ped = int(min(ped_count, 4))
    joined_cond = (
        " ".join(str(x).lower() for x in pre_existing_conditions)
        if isinstance(pre_existing_conditions, Sequence) and not isinstance(pre_existing_conditions, str)
        else ""
    )
    has_arth = int("arth" in joined_cond)
    has_emph = int(any(kw in joined_cond for kw in ("emph", "copd", "asthma")))
    has_chol = int("chol" in joined_cond)
    total_chronic = clipped_ped + has_arth + has_emph + has_chol
    rth = min(5, 2 + (1 if clipped_ped >= 1 else 0) + (1 if int(age) >= 60 else 0))

    row: dict[str, Any] = {
        "age": int(age),
        "city_tier": city_tier,
        "pre_existing_count": clipped_ped,
        "has_cardiac": has_cardiac,
        "has_diabetes": has_diabetes,
        "has_renal": has_renal,
        "past_claims_count": int(max(0, min(past_claims_count, 4))),
        "family_size": int(max(1, family_size)),
        "sum_insured_lakhs": float(max(1.0, sum_insured_lakhs)),
        "hospital_tier": resolved_hospital_tier,
        "age_x_ped": int(age) * clipped_ped,
        "is_senior": int(int(age) >= 60),
        "sex": 1,
        "has_arth": has_arth,
        "has_emph": has_emph,
        "has_chol": has_chol,
        "total_chronic_all": total_chronic,
        "self_rated_health": rth,
        "mental_health": 2,
        "walking_limitation": 0,
        "activity_limitation": 0,
        "cognitive_limitation": 0,
        "inscov": 1,
        "povcat": 4,
        "age_x_health": int(age) * rth,
    }
    expected_cols = list(getattr(model, "feature_names_in_", []))
    if expected_cols:
        row = {col: row[col] for col in expected_cols if col in row}
    features = pd.DataFrame([row])
    raw_bill = float(model.predict(features)[0])
    return round(max(0.0, raw_bill), 2)


class CostPredictor:
    """Wrapper around the trained regression model with deterministic cost metrics."""

    def __init__(self, model_path: str | Path | None = None) -> None:
        resolved = Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH
        if resolved.exists():
            self._model = joblib.load(resolved)
        else:
            # Train an in-memory baseline when no saved artifact exists yet.
            self._model, _ = train_model(output_path=None, n_samples=800)

    def predict_plan_cost(self, profile: UserProfile, plan: PolicyPlan) -> CostPrediction:
        """Estimate annual out-of-pocket, total, and worst-case costs for one plan."""
        features = np.array(
            [
                [
                    float(profile.age),
                    float(profile.household_size),
                    float(profile.expected_doctor_visits),
                    float(len(profile.chronic_conditions)),
                    float(plan.deductible),
                    float(plan.out_of_pocket_max),
                    float(plan.coinsurance_rate),
                    float(plan.copay_primary),
                ]
            ],
            dtype=float,
        )
        raw_oop = float(self._model.predict(features)[0])
        estimated_oop = float(np.clip(raw_oop, 0.0, plan.out_of_pocket_max))

        annual_premium = round(plan.monthly_premium * 12.0, 2)
        estimated_total = round(annual_premium + estimated_oop, 2)
        worst_case = round(annual_premium + plan.out_of_pocket_max, 2)

        annual_budget = max(profile.monthly_budget * 12.0, 1.0)
        budget_ratio = plan.monthly_premium / max(profile.monthly_budget, 1.0)
        budget_fit_score = round(max(0.0, min(1.0, 1.25 - 0.5 * budget_ratio)), 4)

        # Value score rewards lower expected total cost relative to budget + OOP headroom.
        cost_ratio = estimated_total / (annual_budget + 4000.0)
        value_score = round(max(0.0, min(1.0, 1.15 - 0.45 * cost_ratio)), 4)

        return CostPrediction(
            plan_id=plan.plan_id,
            annual_premium=annual_premium,
            estimated_oop_cost=round(estimated_oop, 2),
            estimated_total_annual_cost=estimated_total,
            worst_case_annual_cost=worst_case,
            budget_fit_score=budget_fit_score,
            value_score=value_score,
        )
