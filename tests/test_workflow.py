"""Unit and integration tests for Smart Policy Finder."""

import tempfile
import unittest
from pathlib import Path

from app.agents.profile_agent import ProfileAgent
from app.agents.workflow import PolicyFinderWorkflow, get_default_plans
from app.api.main import compare_policies, health_check
from app.api.schemas import CompareRequest, UserProfile
from app.ml.predictor import CostPredictor
from app.ml.train_cost_model import train_model
from app.rag.pdf_loader import chunk_text, load_policies_from_dir
from app.rag.vector_store import InMemoryVectorStore


class TestProfileAgent(unittest.TestCase):
    def test_normalizes_and_infers_priorities(self) -> None:
        agent = ProfileAgent()
        profile = UserProfile(
            age=45,
            household_size=3,
            monthly_budget=400.0,
            expected_doctor_visits=8,
            chronic_conditions=["asthma"],
            preferred_providers=["Mercy Clinic"],
            risk_tolerance="INVALID",
        )
        normalized = agent.analyze(profile)
        self.assertEqual(normalized.risk_tolerance, "medium")
        self.assertIn("chronic_care_coverage", normalized.coverage_priorities)
        self.assertIn("low_deductible", normalized.coverage_priorities)
        self.assertIn("family_coverage", normalized.coverage_priorities)
        self.assertIn("broad_network", normalized.coverage_priorities)


class TestRagPipeline(unittest.TestCase):
    def test_chunk_and_vector_search(self) -> None:
        chunks = chunk_text(
            "Silver PPO covers specialist visits, preventive screenings, and diabetes supplies.",
            plan_id="silver-ppo",
            chunk_size=45,
            overlap=10,
        )
        self.assertGreater(len(chunks), 1)

        store = InMemoryVectorStore()
        store.add_chunks(chunks)
        store.add_chunks(chunks)  # Verify deduplication by chunk_id
        self.assertEqual(store.size, len(chunks))

        results = store.search("diabetes specialist", top_k=2)
        self.assertTrue(results)
        self.assertEqual(results[0].plan_id, "silver-ppo")

    def test_load_policies_from_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            sample = Path(tmp_dir) / "demo-plan.txt"
            sample.write_text(
                "Demo Plan covers emergency room care and annual physical exams.",
                encoding="utf-8",
            )
            chunks = load_policies_from_dir(tmp_dir)
            self.assertEqual(len(chunks), 1)
            self.assertEqual(chunks[0].plan_id, "demo-plan")


class TestMlCostPredictor(unittest.TestCase):
    def test_train_and_predict(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            model_file = Path(tmp_dir) / "model.joblib"
            _, mae = train_model(output_path=model_file, n_samples=400)
            self.assertTrue(model_file.exists())
            self.assertGreaterEqual(mae, 0.0)

            predictor = CostPredictor(model_path=model_file)
            plan = get_default_plans()[1]
            profile = UserProfile(age=40, household_size=2, monthly_budget=500.0)
            prediction = predictor.predict_plan_cost(profile, plan)
            self.assertEqual(prediction.plan_id, plan.plan_id)
            self.assertGreaterEqual(prediction.estimated_oop_cost, 0.0)
            self.assertLessEqual(prediction.estimated_oop_cost, plan.out_of_pocket_max)
            self.assertEqual(
                prediction.worst_case_annual_cost,
                round(plan.monthly_premium * 12 + plan.out_of_pocket_max, 2),
            )


class TestWorkflowAndApi(unittest.TestCase):
    def test_end_to_end_workflow_and_api_handlers(self) -> None:
        self.assertEqual(health_check()["status"], "ok")

        workflow = PolicyFinderWorkflow(policies_dir=None)
        request = CompareRequest(
            profile=UserProfile(
                age=32,
                household_size=1,
                monthly_budget=320.0,
                expected_doctor_visits=1,
                risk_tolerance="high",
            ),
            query="low premium preventive",
        )
        response = compare_policies(request, workflow=workflow)

        self.assertEqual(len(response.comparisons), 3)
        self.assertEqual(len(response.cost_predictions), 3)
        self.assertEqual(len(response.recommendations), 3)
        self.assertEqual(response.recommendations[0].rank, 1)
        self.assertTrue(response.summary)


if __name__ == "__main__":
    unittest.main()
