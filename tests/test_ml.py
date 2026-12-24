"""Unit tests for synthetic data generation, ML training, and cost prediction."""

import pickle
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from app.agents.stats_agent import get_claim_settlement_ratio
from app.api.schemas import PolicyPlan, UserProfile
from app.ml.predictor import CostPredictor, map_city_to_tier, predict_5yr_bill
from app.ml.train_cost_model import (
    CITY_TIERS,
    INDIAN_FEATURE_COLUMNS,
    INDIAN_TARGET_COLUMN,
    generate_indian_medical_cost_dataset,
    generate_synthetic_training_data,
    load_real_medical_cost_csv,
    train_indian_cost_model,
    train_indian_cost_model_from_csv,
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

    def test_train_from_real_csv_kaggle_and_indian_schemas(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)

            # 1. Kaggle insurance.csv format (age, sex, bmi, children, smoker, region, charges)
            kaggle_rows = []
            for i in range(60):
                age = 22 + (i % 40)
                smoker = "yes" if i % 3 == 0 else "no"
                bmi = 32.5 if i % 2 == 0 else 23.5
                children = i % 3
                region = ["northeast", "southeast", "southwest", "northwest"][i % 4]
                charges = 3000.0 + age * 140.0 + (18000.0 if smoker == "yes" else 0.0) + bmi * 90.0
                kaggle_rows.append(
                    {
                        "age": age,
                        "sex": "male" if i % 2 == 0 else "female",
                        "bmi": bmi,
                        "children": children,
                        "smoker": smoker,
                        "region": region,
                        "charges": charges,
                    }
                )
            kaggle_csv = tmp / "insurance.csv"
            pd.DataFrame(kaggle_rows).to_csv(kaggle_csv, index=False)

            mapped = load_real_medical_cost_csv(kaggle_csv)
            self.assertEqual(len(mapped), 60)
            self.assertEqual(list(mapped.columns), [*INDIAN_FEATURE_COLUMNS, INDIAN_TARGET_COLUMN])

            k_model_path = tmp / "kaggle_model.pkl"
            _, k_metrics = train_indian_cost_model_from_csv(
                kaggle_csv,
                output_path=k_model_path,
                tune=False,
            )
            self.assertTrue(k_model_path.exists())
            self.assertGreater(k_metrics["r2"], 0.70)

            # 2. Indian claims CSV format
            indian_rows = []
            for i in range(60):
                age = 25 + (i % 45)
                city = ["Mumbai", "Jaipur", "Shimla"][i % 3]
                peds = "diabetes, cardiac" if i % 2 == 0 else "none"
                bill = 50000.0 + age * 2200.0 + (140000.0 if peds != "none" else 0.0)
                indian_rows.append(
                    {
                        "age": age,
                        "city": city,
                        "pre_existing_conditions": peds,
                        "family_size": 1 + (i % 3),
                        "expected_5yr_hospital_bill_inr": bill,
                    }
                )
            indian_csv = tmp / "indian_claims.csv"
            pd.DataFrame(indian_rows).to_csv(indian_csv, index=False)

            i_model_path = tmp / "indian_real.pkl"
            _, i_metrics = train_indian_cost_model_from_csv(
                indian_csv,
                output_path=i_model_path,
                tune=False,
            )
            self.assertTrue(i_model_path.exists())
            self.assertGreater(i_metrics["r2"], 0.80)

    def test_irdai_csr_lookup_for_real_insurers(self) -> None:
        self.assertAlmostEqual(get_claim_settlement_ratio("optima_secure_policywordings-2"), 0.9916)
        self.assertAlmostEqual(get_claim_settlement_ratio("ReAssure-2.0-Policy-Wording"), 0.9202)
        self.assertAlmostEqual(
            get_claim_settlement_ratio("star-comprehensive-policy-clause-new-1"), 0.9921
        )
        self.assertAlmostEqual(get_claim_settlement_ratio("Policy_A_BudgetCare"), 0.84)


if __name__ == "__main__":
    unittest.main()
