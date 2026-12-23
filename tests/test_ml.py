"""Unit tests for synthetic data generation, ML training, and cost prediction."""

import pickle
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from app.api.schemas import PolicyPlan, UserProfile
from app.ml.predictor import CostPredictor, map_city_to_tier, predict_5yr_bill
from app.ml.train_cost_model import (
    CITY_TIERS,
    INDIAN_FEATURE_COLUMNS,
    INDIAN_TARGET_COLUMN,
    generate_indian_medical_cost_dataset,
    generate_synthetic_training_data,
    train_indian_cost_model,
    train_model,
)


class TestMlCostModel(unittest.TestCase):
    """Verify ML cost model training and prediction invariants."""

    def test_generate_synthetic_training_data_shapes_and_bounds(self) -> None:
        features, target = generate_synthetic_training_data(n_samples=200, seed=7)
        self.assertEqual(features.shape, (200, 8))
        self.assertEqual(target.shape, (200,))
        self.assertTrue((target >= 0.0).all())
        # Target OOP cost must never exceed out_of_pocket_max (column 5)
        self.assertTrue((target <= features[:, 5] + 1e-6).all())

    def test_train_and_load_cost_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "cost_model.joblib"
            _, mae = train_model(output_path=model_path, n_samples=400, seed=11)
            self.assertTrue(model_path.exists())
            self.assertLess(mae, 600.0)

            predictor = CostPredictor(model_path=model_path)
            high_util_profile = UserProfile(
                age=58,
                household_size=2,
                monthly_budget=700.0,
                expected_doctor_visits=14,
                chronic_conditions=["diabetes", "hypertension"],
            )
            bronze = PolicyPlan(
                plan_id="bronze",
                name="Bronze",
                insurer="Test",
                monthly_premium=280.0,
                deductible=6500.0,
                out_of_pocket_max=8500.0,
                coinsurance_rate=0.3,
                copay_primary=45.0,
            )
            platinum = PolicyPlan(
                plan_id="platinum",
                name="Platinum",
                insurer="Test",
                monthly_premium=780.0,
                deductible=300.0,
                out_of_pocket_max=2200.0,
                coinsurance_rate=0.1,
                copay_primary=15.0,
            )

            bronze_pred = predictor.predict_plan_cost(high_util_profile, bronze)
            platinum_pred = predictor.predict_plan_cost(high_util_profile, platinum)

            self.assertGreater(bronze_pred.estimated_oop_cost, platinum_pred.estimated_oop_cost)
            self.assertGreaterEqual(
                bronze_pred.worst_case_annual_cost, bronze_pred.estimated_total_annual_cost
            )
            self.assertGreaterEqual(
                platinum_pred.worst_case_annual_cost, platinum_pred.estimated_total_annual_cost
            )

    def test_indian_dataset_and_lightgbm_model(self) -> None:
        df = generate_indian_medical_cost_dataset(n_samples=1000, seed=42)
        self.assertEqual(len(df), 1000)
        self.assertEqual(
            list(df.columns),
            [*INDIAN_FEATURE_COLUMNS, INDIAN_TARGET_COLUMN],
        )
        self.assertTrue(set(df["city_tier"].unique()).issubset(set(CITY_TIERS)))
        self.assertTrue((df[INDIAN_TARGET_COLUMN] > 0).all())

        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "cost_model.pkl"
            _, metrics = train_indian_cost_model(output_path=model_path, n_samples=1000, seed=42)
            self.assertTrue(model_path.exists())
            self.assertGreater(metrics["r2"], 0.80)
            self.assertGreater(metrics["rmse"], 0.0)

            with model_path.open("rb") as fh:
                loaded_model = pickle.load(fh)

            sample_inputs = pd.DataFrame(
                [
                    {
                        "age": 28,
                        "city_tier": "Tier3",
                        "pre_existing_count": 0,
                        "has_cardiac": 0,
                        "has_diabetes": 0,
                        "has_renal": 0,
                        "past_claims_count": 0,
                        "family_size": 1,
                        "sum_insured_lakhs": 5.0,
                        "hospital_tier": "mid_tier",
                        "age_x_ped": 0,
                        "is_senior": 0,
                    },
                    {
                        "age": 60,
                        "city_tier": "Tier1",
                        "pre_existing_count": 2,
                        "has_cardiac": 1,
                        "has_diabetes": 1,
                        "has_renal": 0,
                        "past_claims_count": 2,
                        "family_size": 3,
                        "sum_insured_lakhs": 25.0,
                        "hospital_tier": "corporate_metro",
                        "age_x_ped": 120,
                        "is_senior": 1,
                    },
                ]
            )
            preds = loaded_model.predict(sample_inputs)
            self.assertGreater(preds[1], preds[0])

    def test_predict_5yr_bill_city_mapping_and_monotonicity(self) -> None:
        self.assertEqual(map_city_to_tier("Mumbai"), "Tier1")
        self.assertEqual(map_city_to_tier("Jaipur"), "Tier2")
        self.assertEqual(map_city_to_tier("Shimla"), "Tier3")

        low_risk_bill = predict_5yr_bill(age=28, city="Shimla", pre_existing_conditions=[])
        high_risk_bill = predict_5yr_bill(
            age=62,
            city="Mumbai",
            pre_existing_conditions=["Diabetes", "Cardiac"],
            past_claims_count=2,
            family_size=3,
            sum_insured_lakhs=25.0,
            hospital_tier="corporate_metro",
        )
        self.assertGreater(low_risk_bill, 0.0)
        self.assertGreater(high_risk_bill, low_risk_bill)


if __name__ == "__main__":
    unittest.main()
