"""Evaluation runner for PolicyComparisonAgent extraction accuracy and citation faithfulness."""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from app.agents.comparison_agent import PolicyComparisonAgent
from app.rag.pdf_loader import extract_pages_from_pdf
from app.rag.vector_store import ChromaVectorStore, index_policies_to_chroma

DEFAULT_DATASET_PATH = Path(__file__).resolve().parent / "golden_dataset.json"
DEFAULT_POLICIES_DIR = Path(__file__).resolve().parents[1] / "data" / "policies"

_CITATION_RE = re.compile(r"\(Page\s+(\d+)\)\s+[—-]\s+\"(.+)\"$")


@dataclass
class CaseEvalResult:
    """Evaluation scores for a single golden dataset test case."""

    case_id: str
    policy_name: str
    numeric_correct: int
    numeric_total: int
    traps_all_match: bool
    citations_faithful: int
    citations_total: int
    hallucinations: list[str]

    @property
    def extraction_accuracy(self) -> float:
        return (self.numeric_correct / self.numeric_total * 100.0) if self.numeric_total else 0.0

    @property
    def citation_faithfulness(self) -> float:
        return (
            (self.citations_faithful / self.citations_total * 100.0)
            if self.citations_total
            else 0.0
        )


def _normalize_ws(text: str) -> str:
    return " ".join(text.split()).lower()


def _load_pdf_pages_map(policies_dir: Path) -> dict[str, dict[int, str]]:
    """Load exact page-number -> normalized page text for every PDF in `policies_dir`."""
    pages_by_policy: dict[str, dict[int, str]] = {}
    for pdf_path in sorted(policies_dir.glob("*.pdf")):
        pages = extract_pages_from_pdf(pdf_path)
        pages_by_policy[pdf_path.stem] = {
            page_num: _normalize_ws(page_text) for page_num, page_text in pages
        }
    return pages_by_policy


def _verify_citations(
    policy_name: str,
    citations: list[str],
    pages_by_policy: dict[str, dict[int, str]],
) -> tuple[int, int, list[str]]:
    """Verify every cited page number exists and contains the cited snippet text."""
    policy_pages = pages_by_policy.get(policy_name, {})
    faithful = 0
    hallucinations: list[str] = []

    for citation in citations:
        match = _CITATION_RE.search(citation.strip())
        if not match:
            hallucinations.append(f"Unparseable citation format: {citation}")
            continue

        page_num = int(match.group(1))
        snippet = _normalize_ws(match.group(2))
        page_text = policy_pages.get(page_num)

        if page_text is None:
            hallucinations.append(
                f"Hallucinated page {page_num} for {policy_name} (page does not exist)"
            )
            continue

        if snippet and snippet in page_text:
            faithful += 1
        else:
            hallucinations.append(
                f"Citation text not found on {policy_name} Page {page_num}: \"{snippet[:60]}...\""
            )

    return faithful, len(citations), hallucinations


def evaluate_dataset(
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    policies_dir: str | Path = DEFAULT_POLICIES_DIR,
) -> tuple[float, float, list[CaseEvalResult]]:
    """Run PolicyComparisonAgent against all golden cases and compute eval metrics."""
    cases = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    resolved_policies = Path(policies_dir)

    store = ChromaVectorStore()
    if store.size == 0:
        store = index_policies_to_chroma(policies_dir=resolved_policies)

    agent = PolicyComparisonAgent(vector_store=store)
    pages_by_policy = _load_pdf_pages_map(resolved_policies)

    # Cache extraction per policy since the agent extracts deterministically from ChromaDB.
    unique_policies = sorted({case["policy_name"] for case in cases})
    reports_by_policy = {
        report.policy_name: report
        for report in agent.compare_policies(policy_names=unique_policies)
    }

    results: list[CaseEvalResult] = []
    total_numeric_correct = 0
    total_numeric_fields = 0
    total_citations_faithful = 0
    total_citations = 0

    for case in cases:
        case_id = case["case_id"]
        policy_name = case["policy_name"]
        expected = case["expected_traps"]
        report = reports_by_policy[policy_name]

        numeric_checks = [
            (
                isinstance(report.copay_percent, (int, float))
                and abs(float(report.copay_percent) - float(expected["copay_percent"])) < 1e-6
            ),
            (
                isinstance(report.waiting_period_years, (int, float))
                and abs(
                    float(report.waiting_period_years) - float(expected["waiting_period_years"])
                )
                < 1e-6
            ),
            (
                isinstance(report.annual_premium, (int, float))
                and abs(float(report.annual_premium) - float(expected["annual_premium"])) < 1e-6
            ),
        ]
        numeric_correct = sum(1 for ok in numeric_checks if ok)
        numeric_total = len(numeric_checks)

        room_ok = (
            expected["room_rent_limit_contains"].lower() in report.room_rent_limit.lower()
        )
        consumables_ok = report.consumables_covered == expected["consumables_covered"]
        traps_all_match = (numeric_correct == numeric_total) and room_ok and consumables_ok

        faithful, cit_total, hallucinations = _verify_citations(
            policy_name=policy_name,
            citations=report.citations_with_page_numbers,
            pages_by_policy=pages_by_policy,
        )

        total_numeric_correct += numeric_correct
        total_numeric_fields += numeric_total
        total_citations_faithful += faithful
        total_citations += cit_total

        results.append(
            CaseEvalResult(
                case_id=case_id,
                policy_name=policy_name,
                numeric_correct=numeric_correct,
                numeric_total=numeric_total,
                traps_all_match=traps_all_match,
                citations_faithful=faithful,
                citations_total=cit_total,
                hallucinations=hallucinations,
            )
        )

    extraction_accuracy = (
        (total_numeric_correct / total_numeric_fields * 100.0) if total_numeric_fields else 0.0
    )
    citation_faithfulness = (
        (total_citations_faithful / total_citations * 100.0) if total_citations else 0.0
    )
    return extraction_accuracy, citation_faithfulness, results


def _print_summary_table(
    extraction_accuracy: float,
    citation_faithfulness: float,
    results: list[CaseEvalResult],
) -> None:
    """Print a clean formatted summary table of per-case and aggregate eval scores."""
    header = (
        f"{'Case ID':<38} | {'Policy':<20} | {'Numeric':<8} | "
        f"{'Traps':<6} | {'Citations':<10} | {'Status'}"
    )
    sep = "-" * len(header)
    print(sep)
    print(header)
    print(sep)

    all_hallucinations: list[str] = []
    for res in results:
        status = "PASS" if (res.traps_all_match and not res.hallucinations) else "FAIL"
        num_str = f"{res.numeric_correct}/{res.numeric_total}"
        cit_str = f"{res.citations_faithful}/{res.citations_total}"
        trap_str = "OK" if res.traps_all_match else "MISS"
        print(
            f"{res.case_id:<38} | {res.policy_name:<20} | {num_str:<8} | "
            f"{trap_str:<6} | {cit_str:<10} | {status}"
        )
        for msg in res.hallucinations:
            all_hallucinations.append(f"[{res.case_id}] {msg}")

    print(sep)
    print(
        f"Extraction Accuracy (co-pay, waiting period, premium): {extraction_accuracy:.2f}% "
        f"({sum(r.numeric_correct for r in results)}/{sum(r.numeric_total for r in results)})"
    )
    print(
        f"Citation Faithfulness (page + rule text grounded):   {citation_faithfulness:.2f}% "
        f"({sum(r.citations_faithful for r in results)}/{sum(r.citations_total for r in results)})"
    )
    print(f"Hallucinations Flagged:                              {len(all_hallucinations)}")
    if all_hallucinations:
        for item in all_hallucinations:
            print(f"  - {item}")


def main() -> int:
    """CLI entry point for running golden dataset evaluations."""
    extraction_accuracy, citation_faithfulness, results = evaluate_dataset()
    _print_summary_table(extraction_accuracy, citation_faithfulness, results)

    all_passed = (
        extraction_accuracy == 100.0
        and citation_faithfulness == 100.0
        and all(r.traps_all_match for r in results)
    )
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
