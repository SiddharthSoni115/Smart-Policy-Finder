"""Tests for API handlers and FastAPI endpoints (when FastAPI is installed)."""

import importlib.util
import shutil
import tempfile
import unittest
from pathlib import Path

from app.api.main import app, compare_policies_payload, create_app, health_check, list_policies

HAS_FASTAPI = importlib.util.find_spec("fastapi") is not None
HAS_HTTPX = importlib.util.find_spec("httpx") is not None


class TestApiHandlers(unittest.TestCase):
    """Verify API service handlers and serialization."""

    def test_health_and_policies(self) -> None:
        health = health_check()
        self.assertEqual(health["status"], "ok")

        policies = list_policies()
        self.assertGreaterEqual(len(policies), 4)
        self.assertIn("plan_id", policies[0])

    def test_compare_policies_payload(self) -> None:
        payload = {
            "profile": {
                "age": 34,
                "household_size": 4,
                "monthly_budget": 460.0,
                "expected_doctor_visits": 6,
                "risk_tolerance": "medium",
                "coverage_priorities": ["maternity", "pediatric"],
            },
            "query": "maternity pediatric primary care",
        }
        result = compare_policies_payload(payload)
        self.assertEqual(result["recommendations"][0]["plan_id"], "silver_hmo_essential")
        self.assertEqual(len(result["cost_predictions"]), 4)
        self.assertEqual(len(result["comparisons"]), 4)

    def test_compare_policies_payload_requires_profile(self) -> None:
        with self.assertRaises(ValueError):
            compare_policies_payload({"query": "missing profile"})

    @unittest.skipUnless(HAS_FASTAPI and HAS_HTTPX, "fastapi and httpx required for TestClient")
    def test_fastapi_endpoints(self) -> None:
        from fastapi.testclient import TestClient

        client = TestClient(app)
        self.assertEqual(client.get("/health").status_code, 200)
        self.assertEqual(client.get("/policies").status_code, 200)
        resp = client.post(
            "/recommend",
            json={
                "profile": {
                    "age": 27,
                    "monthly_budget": 320.0,
                    "expected_doctor_visits": 1,
                    "risk_tolerance": "high",
                    "coverage_priorities": ["preventive care", "hsa"],
                },
                "query": "HSA preventive",
            },
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["recommendations"][0]["plan_id"], "bronze_hdhp_hsa")

    @unittest.skipUnless(HAS_FASTAPI and HAS_HTTPX, "fastapi and httpx required for TestClient")
    def test_upload_policies_and_compare_langgraph_endpoints(self) -> None:
        from fastapi.testclient import TestClient

        sample_dir = Path(__file__).resolve().parents[1] / "data" / "policies"
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_policies = Path(tmpdir) / "policies"
            tmp_chroma = Path(tmpdir) / "chroma"
            tmp_policies.mkdir(parents=True, exist_ok=True)
            for pdf_name in ("Policy_A_BudgetCare.pdf", "Policy_B_ShieldPlus.pdf"):
                shutil.copy(sample_dir / pdf_name, tmp_policies / pdf_name)

            test_app = create_app(policies_dir=tmp_policies, chroma_dir=tmp_chroma)
            client = TestClient(test_app)

            with (sample_dir / "Policy_C_MidGuard.pdf").open("rb") as fh:
                upload_resp = client.post(
                    "/upload-policies",
                    files=[("files", ("Policy_C_MidGuard.pdf", fh, "application/pdf"))],
                )
            self.assertEqual(upload_resp.status_code, 200)
            upload_data = upload_resp.json()
            self.assertEqual(upload_data["uploaded_files"], ["Policy_C_MidGuard.pdf"])
            self.assertEqual(len(upload_data["indexed_policies"]), 3)
            self.assertGreater(upload_data["total_chunks"], 0)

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
            self.assertEqual(compare_resp.status_code, 200)
            compare_data = compare_resp.json()
            self.assertEqual(compare_data["normalized_profile"]["city_tier"], "Tier1")
            self.assertEqual(len(compare_data["trap_reports"]), 3)
            self.assertEqual(len(compare_data["cost_rankings"]), 3)
            self.assertEqual(
                compare_data["recommendation"]["best_policy"],
                compare_data["cost_rankings"][0]["policy_name"],
            )
            self.assertGreaterEqual(len(compare_data["recommendation"]["why_best_bullets"]), 3)


if __name__ == "__main__":
    unittest.main()
