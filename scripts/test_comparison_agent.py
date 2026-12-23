"""Quick script to run PolicyComparisonAgent on the 3 sample PDFs and print JSON."""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.agents.comparison_agent import PolicyComparisonAgent
from app.rag.vector_store import index_policies_to_chroma

SAMPLE_POLICIES = [
    "Policy_A_BudgetCare",
    "Policy_B_ShieldPlus",
    "Policy_C_MidGuard",
]


def main() -> None:
    store = index_policies_to_chroma()
    agent = PolicyComparisonAgent(vector_store=store)
    reports = agent.compare_policies(policy_names=SAMPLE_POLICIES)
    output = [report.model_dump() for report in reports]
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
