"""Unit and integration tests for individual agents and the end-to-end workflow."""

import tempfile
import unittest

from app.agents.comparison_agent import PolicyComparisonAgent
from app.agents.profile_agent import ProfileAgent
from app.agents.workflow import PolicyComparisonWorkflow
from app.api.schemas import CompareRequest, PolicyChunk, PolicyTrapReport, UserProfile
from app.rag.vector_store import ChromaVectorStore, index_policies_to_chroma


class TestAgentsAndWorkflow(unittest.TestCase):
    """Verify agent normalization, RAG comparison, ML stats, and advisor ranking."""

    def test_profile_agent_normalizes_and_infers_priorities(self) -> None:
        agent = ProfileAgent()
        raw = UserProfile(
            age=45,
            household_size=3,
            monthly_budget=550.0,
            expected_doctor_visits=8,
            chronic_conditions=[" Diabetes ", "diabetes"],
            preferred_providers=["  Metro Clinic  "],
            risk_tolerance="Conservative",
            coverage_priorities=["Primary Care", "primary care"],
        )
        normalized = agent.normalize(raw)
        self.assertEqual(normalized.risk_tolerance, "low")
        self.assertEqual(normalized.chronic_conditions, ["diabetes"])
        self.assertEqual(normalized.preferred_providers, ["Metro Clinic"])
        self.assertIn("chronic care", normalized.coverage_priorities)
        self.assertIn("prescription drugs", normalized.coverage_priorities)
        self.assertIn("pediatric", normalized.coverage_priorities)
        self.assertIn("low out-of-pocket max", normalized.coverage_priorities)

    def test_profile_agent_rejects_invalid_age(self) -> None:
        agent = ProfileAgent()
        with self.assertRaises(ValueError):
            agent.normalize(UserProfile(age=-1))

    def test_workflow_end_to_end_healthy_vs_chronic(self) -> None:
        workflow = PolicyComparisonWorkflow()

        healthy_req = CompareRequest(
            profile=UserProfile(
                age=26,
                household_size=1,
                monthly_budget=320.0,
                expected_doctor_visits=1,
                risk_tolerance="high",
                coverage_priorities=["preventive care", "hsa"],
            ),
            query="HSA preventive care low premium",
        )
        healthy_res = workflow.run(healthy_req)
        self.assertEqual(len(healthy_res.recommendations), 4)
        self.assertEqual(healthy_res.recommendations[0].plan_id, "bronze_hdhp_hsa")

        chronic_req = CompareRequest(
            profile=UserProfile(
                age=55,
                household_size=1,
                monthly_budget=630.0,
                expected_doctor_visits=12,
                chronic_conditions=["diabetes", "asthma"],
                risk_tolerance="low",
                coverage_priorities=["chronic care", "specialist visits", "prescription drugs"],
            ),
            query="diabetes asthma specialist prescription",
        )
        chronic_res = workflow.run(chronic_req)
        self.assertEqual(chronic_res.recommendations[0].plan_id, "gold_ppo_premier")
        self.assertIn("Top recommendation:", chronic_res.summary)

    def test_policy_comparison_agent_extracts_traps_with_citations(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = index_policies_to_chroma(
                persist_dir=tmpdir,
                collection_name="test_traps",
            )
            agent = PolicyComparisonAgent(vector_store=store)
            reports = {r.policy_name: r for r in agent.compare_policies()}

            self.assertTrue(
                {"Policy_A_BudgetCare", "Policy_B_ShieldPlus", "Policy_C_MidGuard"}.issubset(
                    set(reports.keys())
                )
            )
            for name in ("Policy_A_BudgetCare", "Policy_B_ShieldPlus", "Policy_C_MidGuard"):
                report = reports[name]
                self.assertIsInstance(report, PolicyTrapReport)
                self.assertEqual(len(report.citations_with_page_numbers), 6)
                self.assertTrue(
                    all("Page " in cite for cite in report.citations_with_page_numbers)
                )

            a = reports["Policy_A_BudgetCare"]
            self.assertEqual(a.annual_premium, 15000.0)
            self.assertEqual(a.room_rent_limit, "₹5,000/day")
            self.assertEqual(a.copay_percent, 20.0)
            self.assertEqual(a.waiting_period_years, 4.0)
            self.assertFalse(a.consumables_covered)

            b = reports["Policy_B_ShieldPlus"]
            self.assertEqual(b.annual_premium, 22000.0)
            self.assertEqual(b.room_rent_limit, "No room rent cap")
            self.assertEqual(b.copay_percent, 0.0)
            self.assertEqual(b.waiting_period_years, 2.0)
            self.assertTrue(b.consumables_covered)

            c = reports["Policy_C_MidGuard"]
            self.assertEqual(c.annual_premium, 18500.0)
            self.assertEqual(c.room_rent_limit, "Single private AC room")
            self.assertEqual(c.copay_percent, 10.0)
            self.assertEqual(c.waiting_period_years, 3.0)
            self.assertIn("Cataract: ₹40,000 per eye", c.disease_sublimits)
            self.assertFalse(c.consumables_covered)

    def test_policy_comparison_agent_marks_missing_rules_not_specified(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ChromaVectorStore(persist_dir=tmpdir, collection_name="test_sparse")
            store.add_chunks(
                [
                    PolicyChunk(
                        chunk_id="sparse-0",
                        plan_id="SparsePolicy",
                        source="sparse.pdf",
                        text="General hospitalization terms and claim form submission guidance.",
                        chunk_index=0,
                        policy_name="SparsePolicy",
                        page_number=1,
                    )
                ]
            )
            agent = PolicyComparisonAgent(vector_store=store)
            report = agent.analyze_policy("SparsePolicy")
            self.assertEqual(report.annual_premium, "Not specified")
            self.assertEqual(report.room_rent_limit, "Not specified")
            self.assertEqual(report.copay_percent, "Not specified")
            self.assertEqual(report.waiting_period_years, "Not specified")
            self.assertEqual(report.disease_sublimits, ["Not specified"])
            self.assertEqual(report.consumables_covered, "Not specified")
            self.assertEqual(report.citations_with_page_numbers, [])

    def test_stats_agent_ranks_policies_by_real_5yr_cost(self) -> None:
        from app.agents.stats_agent import StatsAgent
        from app.api.schemas import PolicyTrapReport, UserProfile

        profile = UserProfile(
            age=55,
            city="Mumbai",
            family_size=2,
            pre_existing_conditions=["diabetes", "hypertension"],
            annual_budget=25000.0,
        )
        reports = [
            PolicyTrapReport(
                policy_name="Policy_A_BudgetCare",
                annual_premium=15000.0,
                room_rent_limit="₹5,000/day",
                copay_percent=20.0,
                waiting_period_years=4.0,
                disease_sublimits=["Cataract ₹25,000/eye"],
                consumables_covered=False,
            ),
            PolicyTrapReport(
                policy_name="Policy_B_ShieldPlus",
                annual_premium=22000.0,
                room_rent_limit="No room rent cap",
                copay_percent=0.0,
                waiting_period_years=2.0,
                disease_sublimits=["No sub-limit"],
                consumables_covered=True,
            ),
            PolicyTrapReport(
                policy_name="Policy_C_MidGuard",
                annual_premium=18500.0,
                room_rent_limit="Single private AC room",
                copay_percent=10.0,
                waiting_period_years=3.0,
                disease_sublimits=["Cataract ₹40,000/eye"],
                consumables_covered=False,
            ),
        ]

        rankings = StatsAgent().rank_policies(profile, reports)
        self.assertEqual(len(rankings), 3)
        self.assertEqual([r.rank for r in rankings], [1, 2, 3])
        self.assertLessEqual(
            rankings[0].real_5yr_expected_cost, rankings[1].real_5yr_expected_cost
        )
        self.assertLessEqual(
            rankings[1].real_5yr_expected_cost, rankings[2].real_5yr_expected_cost
        )
        # Policy_B_ShieldPlus has CSR 0.96 -> lowest reliability risk (0.04)
        shield = next(r for r in rankings if r.policy_name == "Policy_B_ShieldPlus")
        budget = next(r for r in rankings if r.policy_name == "Policy_A_BudgetCare")
        self.assertAlmostEqual(shield.claim_settlement_ratio, 0.96)
        self.assertAlmostEqual(shield.reliability_risk_score, 0.04)
        self.assertEqual(shield.reliability_risk_label, "Low")
        self.assertAlmostEqual(budget.claim_settlement_ratio, 0.84)
        self.assertAlmostEqual(budget.reliability_risk_score, 0.16)
        self.assertEqual(budget.reliability_risk_label, "High")

    def test_profile_agent_validates_and_maps_city_tier(self) -> None:
        from app.agents.profile_agent import ProfileAgent

        agent = ProfileAgent()
        delhi_profile = agent.normalize(
            {
                "age": "55",
                "city": "  delhi ",
                "family_size": 2,
                "pre_existing_conditions": "Diabetes,  diabetes , Hypertension",
                "annual_budget": 25000,
            }
        )
        self.assertEqual(delhi_profile.age, 55)
        self.assertEqual(delhi_profile.city, "Delhi")
        self.assertEqual(delhi_profile.city_tier, "Tier1")
        self.assertEqual(delhi_profile.pre_existing_conditions, ["diabetes", "hypertension"])
        self.assertEqual(delhi_profile.chronic_conditions, ["diabetes", "hypertension"])

        mumbai_profile = agent.normalize({"age": 40, "city": "Mumbai"})
        self.assertEqual(mumbai_profile.city_tier, "Tier1")

        jaipur_profile = agent.normalize({"age": 35, "city": "Jaipur"})
        self.assertEqual(jaipur_profile.city_tier, "Tier2")

        with self.assertRaises(ValueError):
            agent.normalize({"age": 150, "city": "Delhi"})

    def test_advisor_agent_plain_english_recommendation(self) -> None:
        from app.agents.advisor_agent import AdvisorAgent
        from app.agents.profile_agent import ProfileAgent
        from app.agents.stats_agent import StatsAgent
        from app.api.schemas import PolicyTrapReport

        profile = ProfileAgent().normalize(
            {
                "age": 55,
                "city": "Delhi",
                "pre_existing_conditions": ["Diabetes"],
                "annual_budget": 25000.0,
            }
        )
        reports = [
            PolicyTrapReport(
                policy_name="Policy_A_BudgetCare",
                annual_premium=15000.0,
                room_rent_limit="₹5,000/day",
                copay_percent=20.0,
                waiting_period_years=4.0,
                disease_sublimits=["Cataract ₹25,000/eye"],
                consumables_covered=False,
            ),
            PolicyTrapReport(
                policy_name="Policy_B_ShieldPlus",
                annual_premium=22000.0,
                room_rent_limit="No room rent cap",
                copay_percent=0.0,
                waiting_period_years=2.0,
                disease_sublimits=["No sub-limit"],
                consumables_covered=True,
            ),
            PolicyTrapReport(
                policy_name="Policy_C_MidGuard",
                annual_premium=18500.0,
                room_rent_limit="Single private AC room",
                copay_percent=10.0,
                waiting_period_years=3.0,
                disease_sublimits=["Cataract ₹40,000/eye"],
                consumables_covered=False,
            ),
        ]

        rankings = StatsAgent().rank_policies(profile, reports)
        advice = AdvisorAgent().advise(profile, reports, rankings)

        self.assertEqual(advice.best_policy, rankings[0].policy_name)
        self.assertGreaterEqual(len(advice.why_best_bullets), 3)
        self.assertLessEqual(len(advice.why_best_bullets), 4)
        self.assertEqual(len(advice.side_by_side_comparison), 3)
        self.assertEqual(
            [row.policy_name for row in advice.side_by_side_comparison],
            [r.policy_name for r in rankings],
        )
        self.assertTrue(
            any("NOT covered" in w for w in advice.what_is_not_covered_warnings)
        )

    def test_langgraph_4_agent_workflow_end_to_end(self) -> None:
        from pathlib import Path

        from app.agents.workflow import run_langgraph_workflow
        from app.rag.vector_store import index_policies_to_chroma

        policies_dir = Path(__file__).resolve().parents[1] / "data" / "policies"
        with tempfile.TemporaryDirectory() as tmpdir:
            store = index_policies_to_chroma(policies_dir=policies_dir, persist_dir=tmpdir)

            result = run_langgraph_workflow(
                raw_profile={
                    "age": 55,
                    "city": "Delhi",
                    "family_size": 1,
                    "pre_existing_conditions": ["Diabetes"],
                    "annual_budget": 25000.0,
                },
                policy_names=[
                    "Policy_A_BudgetCare",
                    "Policy_B_ShieldPlus",
                    "Policy_C_MidGuard",
                ],
                vector_store=store,
            )

            self.assertEqual(result.normalized_profile.city_tier, "Tier1")
            self.assertEqual(len(result.trap_reports), 3)
            self.assertEqual(len(result.cost_rankings), 3)
            self.assertEqual(
                result.recommendation.best_policy,
                result.cost_rankings[0].policy_name,
            )
            self.assertGreaterEqual(len(result.recommendation.why_best_bullets), 3)
            self.assertEqual(len(result.recommendation.side_by_side_comparison), 3)


if __name__ == "__main__":
    unittest.main()
