"""Policy Comparison Agent: ChromaDB trap extraction & legacy plan comparison."""

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Literal

import httpx
from dotenv import load_dotenv

from app.api.schemas import (
    PolicyComparisonItem,
    PolicyPlan,
    PolicyTrapReport,
    RetrievedClause,
    UserProfile,
)
from app.rag.pdf_loader import chunk_text, load_policies_from_dir
from app.rag.vector_store import ChromaVectorStore, InMemoryVectorStore

NOT_SPECIFIED: Literal["Not specified"] = "Not specified"

_GENERIC_TERMS = {"care", "health", "coverage", "plan", "plans", "visits", "low", "max"}

# Targeted ChromaDB queries for annual premium and each of the 5 core policy traps.
_TRAP_QUERIES: dict[str, str] = {
    "annual_premium": "annual premium per year excl GST sum insured schedule",
    "room_rent_limit": (
        "room rent limit cap per day no room rent cap single private AC room proportionate deduction"
    ),
    "copay_percent": "co-payment co-pay mandatory admissible claims percentage",
    "waiting_period_years": "pre-existing disease PED waiting period years months",
    "disease_sublimits": "cataract sub-limit per eye no sub-limit applies disease sub-limits",
    "consumables_covered": (
        "consumables IRDAI List I non-medical disposable excluded included built-in rider"
    ),
}

_PREMIUM_PATTERN = re.compile(
    r"(?:annual\s+premium(?:\s+of)?|priced\s+at)\s*(?:₹|Rs\.?|INR)\s*([\d,]+(?:\.\d+)?)",
    re.IGNORECASE,
)
_PREMIUM_YR_PATTERN = re.compile(
    r"(?:₹|Rs\.?|INR)\s*([\d,]+(?:\.\d+)?)\s*/\s*yr",
    re.IGNORECASE,
)
_COPAY_PATTERN = re.compile(
    r"(\d+(?:\.\d+)?)\s*%\s*(?:mandatory\s+)?co-?pay(?:ment)?\b",
    re.IGNORECASE,
)
_NO_COPAY_PATTERN = re.compile(
    r"\b(?:zero|no)\s+(?:mandatory\s+)?co-?pay(?:ment)?\b|"
    r"co-?pay(?:ment)?[^.\n]{0,40}\bnil\b",
    re.IGNORECASE,
)
_PED_YEARS_PATTERN = re.compile(
    r"(?:pre-?existing\s+diseases?\s*(?:\(\s*ped\s*\))?\s*(?:will\s+be\s+covered\s+after\s+a\s+)?"
    r"waiting\s+period(?:\s+of)?|ped\s+waiting\s+period)[^.\n]{0,60}?(\d+(?:\.\d+)?)\s*-?\s*year(?:s)?\b",
    re.IGNORECASE,
)
_PED_MONTHS_PATTERN = re.compile(
    r"(?:pre-?existing\s+diseases?\s*(?:\(\s*ped\s*\))?\s*(?:will\s+be\s+covered\s+after\s+a\s+)?"
    r"(?:waiting\s+period(?:\s+of)?)?|ped\s+waiting\s+period)[:\s]{0,30}(\d+)\s*-?\s*months?\b",
    re.IGNORECASE,
)
_ROOM_CAP_AMOUNT_PATTERN = re.compile(
    r"room\s+rent(?:\s+limit|\s*\([^)]*\))?(?:\s+is\s+capped\s+at|\s+capped\s+at|\s+cap[:\s]+|\s+)?"
    r"((?:₹|Rs\.?|INR)\s*[\d,]+(?:\.\d+)?\s*/\s*day)",
    re.IGNORECASE,
)
_NO_ROOM_CAP_PATTERN = re.compile(
    r"\bno\s+room\s+rent\s+cap(?:ping)?\b|"
    r"\bwe\s+don[’']?t\s+limit\s+your\s+choice\b|"
    r"\bno\s+capping\s+on\s+room\s+rent\b|"
    r"\broom\s+rent[^.\n]{0,40}\b(?:at\s+actuals|no\s+limit|any\s+room)\b",
    re.IGNORECASE,
)
_ROOM_CATEGORY_PATTERN = re.compile(
    r"\b(single\s+private\s+(?:AC\s+)?room|shared\s+room|twin\s+sharing(?:\s+room)?)\b",
    re.IGNORECASE,
)
_CATARACT_SUBLIMIT_PATTERN = re.compile(
    r"cataract(?:\s+surgery)?(?:\s+sub-?limit)?[:\s]+(?:strictly\s+)?(?:sub-?limited\s+to|capped\s+at)?\s*"
    r"((?:₹|Rs\.?|INR)\s*[\d,]+(?:\.\d+)?(?:\s+per\s+eye)?)",
    re.IGNORECASE,
)
_CATARACT_MONOFOCAL_PATTERN = re.compile(
    r"cataract[^.\n]{0,120}(?:mono-?focal\s+lens|intraocular\s+lens\s+up\s+to)",
    re.IGNORECASE,
)
_NO_CATARACT_SUBLIMIT_PATTERN = re.compile(
    r"(?:cataract\s+sub-?limit\s+no\s+sub-?limit|no\s+sub-?limit\s+applies\s+to\s+cataract)",
    re.IGNORECASE,
)
_CONSUMABLES_INCLUDED_PATTERN = re.compile(
    r"consumables?\s+(?:coverage\s+)?included\b|"
    r"consumables?\s+covered\b|"
    r"irdi?ai\s+list\s+i[^.]{0,80}fully\s+covered|"
    r"consumables?\s+are\s+(?:fully\s+)?covered|"
    r"allowable\s+consumables",
    re.IGNORECASE,
)
_CONSUMABLES_EXCLUDED_PATTERN = re.compile(
    r"consumables?\s+(?:coverage\s+)?excluded\b|"
    r"consumables?\s+(?:are\s+)?(?:strictly\s+)?not\s+(?:payable|covered)|"
    r"do\s+not\s+include\s+cost\s+of\s+pharmacy\s+and\s+consumables|"
    r"non-?medical\s+(?:items|consumables)[^.]{0,80}(?:not\s+payable|excluded)",
    re.IGNORECASE,
)


def _format_snippet(text: str, start: int, end: int, pad: int = 35) -> str:
    """Return a clean short excerpt around a regex match span."""
    left = max(0, start - pad)
    right = min(len(text), end + pad)
    excerpt = " ".join(text[left:right].split())
    return excerpt


def _parse_number(raw: str) -> float:
    return float(raw.replace(",", "").strip())


def _topic_matches(topic: str, text: str) -> bool:
    """Return True when a topic phrase or its distinctive terms appear in text."""
    normalized = topic.replace("_", " ").lower().strip()
    if not normalized:
        return False
    if normalized in text:
        return True
    distinctive = [
        tok for tok in normalized.split() if len(tok) > 2 and tok not in _GENERIC_TERMS
    ]
    if not distinctive:
        return False
    return all(tok in text for tok in distinctive)


class PolicyComparisonAgent:
    """Queries ChromaDB per policy and extracts the 5 key traps into `PolicyTrapReport`."""

    def __init__(
        self,
        vector_store: ChromaVectorStore | None = None,
        top_k: int = 6,
    ) -> None:
        self.vector_store = vector_store or ChromaVectorStore()
        self.top_k = top_k

    def _query_topic(self, policy_name: str, topic_key: str) -> list[RetrievedClause]:
        query = _TRAP_QUERIES[topic_key]
        return self.vector_store.query_by_policy_and_topic(
            topic=query,
            policy_name=policy_name,
            top_k=self.top_k,
        )

    def _extract_annual_premium(
        self, policy_name: str, clauses: list[RetrievedClause]
    ) -> tuple[float | Literal["Not specified"], str | None]:
        for pattern in (_PREMIUM_PATTERN, _PREMIUM_YR_PATTERN):
            for clause in clauses:
                match = pattern.search(clause.text)
                if match:
                    value = _parse_number(match.group(1))
                    snippet = _format_snippet(clause.text, match.start(), match.end())
                    citation = (
                        f"Annual premium: {policy_name} (Page {clause.page_number}) — \"{snippet}\""
                    )
                    return value, citation
        return NOT_SPECIFIED, None

    def _extract_room_rent_limit(
        self, policy_name: str, clauses: list[RetrievedClause]
    ) -> tuple[str, str | None]:
        # Prefer explicit numeric cap or explicit "No room rent cap", then room category.
        for clause in clauses:
            match = _ROOM_CAP_AMOUNT_PATTERN.search(clause.text)
            if match:
                cap = " ".join(match.group(1).split())
                snippet = _format_snippet(clause.text, match.start(), match.end())
                citation = (
                    f"Room rent limit: {policy_name} (Page {clause.page_number}) — \"{snippet}\""
                )
                return cap, citation
        for clause in clauses:
            match = _NO_ROOM_CAP_PATTERN.search(clause.text)
            if match:
                snippet = _format_snippet(clause.text, match.start(), match.end())
                citation = (
                    f"Room rent limit: {policy_name} (Page {clause.page_number}) — \"{snippet}\""
                )
                return "No room rent cap", citation
        for clause in clauses:
            match = _ROOM_CATEGORY_PATTERN.search(clause.text)
            if match:
                prefix = clause.text[max(0, match.start() - 25) : match.start()].lower()
                if "daily cash for" in prefix:
                    continue
                category = " ".join(match.group(1).split())
                # Preserve capitalization cleanly while matching source text.
                normalized = category[0].upper() + category[1:]
                snippet = _format_snippet(clause.text, match.start(), match.end())
                citation = (
                    f"Room rent limit: {policy_name} (Page {clause.page_number}) — \"{snippet}\""
                )
                return normalized, citation
        return NOT_SPECIFIED, None

    def _extract_copay_percent(
        self, policy_name: str, clauses: list[RetrievedClause]
    ) -> tuple[float | Literal["Not specified"], str | None]:
        for clause in clauses:
            match = _COPAY_PATTERN.search(clause.text)
            if match:
                value = _parse_number(match.group(1))
                snippet = _format_snippet(clause.text, match.start(), match.end())
                citation = (
                    f"Co-pay: {policy_name} (Page {clause.page_number}) — \"{snippet}\""
                )
                return value, citation
        for clause in clauses:
            match = _NO_COPAY_PATTERN.search(clause.text)
            if match:
                snippet = _format_snippet(clause.text, match.start(), match.end())
                citation = (
                    f"Co-pay: {policy_name} (Page {clause.page_number}) — \"{snippet}\""
                )
                return 0.0, citation
        return NOT_SPECIFIED, None

    def _extract_waiting_period_years(
        self, policy_name: str, clauses: list[RetrievedClause]
    ) -> tuple[float | Literal["Not specified"], str | None]:
        for clause in clauses:
            match = _PED_YEARS_PATTERN.search(clause.text)
            if match:
                years = _parse_number(match.group(1))
                snippet = _format_snippet(clause.text, match.start(), match.end())
                citation = (
                    f"PED waiting period: {policy_name} (Page {clause.page_number}) — \"{snippet}\""
                )
                return years, citation
        for clause in clauses:
            match = _PED_MONTHS_PATTERN.search(clause.text)
            if match:
                months = _parse_number(match.group(1))
                years = round(months / 12.0, 2)
                snippet = _format_snippet(clause.text, match.start(), match.end())
                citation = (
                    f"PED waiting period: {policy_name} (Page {clause.page_number}) — \"{snippet}\""
                )
                return years, citation
        return NOT_SPECIFIED, None

    def _extract_disease_sublimits(
        self, policy_name: str, clauses: list[RetrievedClause]
    ) -> tuple[list[str], list[str]]:
        sublimits: list[str] = []
        citations: list[str] = []
        for clause in clauses:
            no_limit = _NO_CATARACT_SUBLIMIT_PATTERN.search(clause.text)
            if no_limit:
                label = "Cataract: No sub-limit"
                if label not in sublimits:
                    sublimits.append(label)
                    snippet = _format_snippet(clause.text, no_limit.start(), no_limit.end())
                    citations.append(
                        f"Disease sub-limit: {policy_name} (Page {clause.page_number})"
                        f' — "{snippet}"'
                    )
                continue

            match = _CATARACT_SUBLIMIT_PATTERN.search(clause.text)
            if match:
                amount = " ".join(match.group(1).split())
                label = f"Cataract: {amount}"
                if not any(existing.startswith("Cataract:") for existing in sublimits):
                    sublimits.append(label)
                    snippet = _format_snippet(clause.text, match.start(), match.end())
                    citations.append(
                        f"Disease sub-limit: {policy_name} (Page {clause.page_number})"
                        f' — "{snippet}"'
                    )
                continue

            monofocal = _CATARACT_MONOFOCAL_PATTERN.search(clause.text)
            if monofocal and not any(existing.startswith("Cataract:") for existing in sublimits):
                snippet = _format_snippet(clause.text, monofocal.start(), monofocal.end())
                sublimits.append("Cataract: Mono-focal lens limit")
                citations.append(
                    f"Disease sub-limit: {policy_name} (Page {clause.page_number})"
                    f' — "{snippet}"'
                )

        if not sublimits:
            return [NOT_SPECIFIED], []
        return sublimits, citations

    def _extract_consumables_covered(
        self, policy_name: str, clauses: list[RetrievedClause]
    ) -> tuple[bool | Literal["Not specified"], str | None]:
        for clause in clauses:
            inc = _CONSUMABLES_INCLUDED_PATTERN.search(clause.text)
            if inc:
                snippet = _format_snippet(clause.text, inc.start(), inc.end())
                citation = (
                    f"Consumables: {policy_name} (Page {clause.page_number}) — \"{snippet}\""
                )
                return True, citation
            exc = _CONSUMABLES_EXCLUDED_PATTERN.search(clause.text)
            if exc:
                snippet = _format_snippet(clause.text, exc.start(), exc.end())
                citation = (
                    f"Consumables: {policy_name} (Page {clause.page_number}) — \"{snippet}\""
                )
                return False, citation
        return NOT_SPECIFIED, None

    def _all_policy_chunks(self, policy_name: str) -> list[RetrievedClause]:
        """Return all indexed chunks for `policy_name` if the vector store supports it."""
        getter = getattr(self.vector_store, "get_policy_chunks", None)
        if callable(getter):
            return list(getter(policy_name))
        return []

    def analyze_policy(self, policy_name: str) -> PolicyTrapReport:
        """Query ChromaDB for `policy_name` and build a grounded `PolicyTrapReport`."""
        clauses_by_topic = {
            topic_key: self._query_topic(policy_name, topic_key)
            for topic_key in _TRAP_QUERIES
        }
        all_chunks = self._all_policy_chunks(policy_name)
        early_chunks = [c for c in all_chunks if c.page_number <= 3]

        # Order: semantic topic hits -> early benefit schedule pages (1-3) -> remaining policy pages.
        seen_ids: set[str] = set()
        pool: list[RetrievedClause] = []
        for topic_clauses in clauses_by_topic.values():
            for clause in topic_clauses:
                if clause.chunk_id not in seen_ids:
                    seen_ids.add(clause.chunk_id)
                    pool.append(clause)
        for clause in early_chunks + all_chunks:
            if clause.chunk_id not in seen_ids:
                seen_ids.add(clause.chunk_id)
                pool.append(clause)

        def ordered(topic_key: str) -> list[RetrievedClause]:
            primary = clauses_by_topic[topic_key]
            primary_ids = {c.chunk_id for c in primary}
            # Put early summary schedule pages ahead of general semantic hits from deep pages
            # only after primary semantic matches, so Page 1-3 tables are always checked.
            return primary + [c for c in pool if c.chunk_id not in primary_ids]

        citations: list[str] = []

        annual_premium, prem_cite = self._extract_annual_premium(
            policy_name, ordered("annual_premium")
        )
        if prem_cite:
            citations.append(prem_cite)

        room_rent_limit, room_cite = self._extract_room_rent_limit(
            policy_name, ordered("room_rent_limit")
        )
        if room_cite:
            citations.append(room_cite)

        copay_percent, copay_cite = self._extract_copay_percent(
            policy_name, ordered("copay_percent")
        )
        if copay_cite:
            citations.append(copay_cite)

        waiting_period_years, wait_cite = self._extract_waiting_period_years(
            policy_name, ordered("waiting_period_years")
        )
        if wait_cite:
            citations.append(wait_cite)

        disease_sublimits, sublimit_cites = self._extract_disease_sublimits(
            policy_name, ordered("disease_sublimits")
        )
        citations.extend(sublimit_cites)

        consumables_covered, cons_cite = self._extract_consumables_covered(
            policy_name, ordered("consumables_covered")
        )
        if cons_cite:
            citations.append(cons_cite)

        return PolicyTrapReport(
            policy_name=policy_name,
            annual_premium=annual_premium,
            room_rent_limit=room_rent_limit,
            copay_percent=copay_percent,
            waiting_period_years=waiting_period_years,
            disease_sublimits=disease_sublimits,
            consumables_covered=consumables_covered,
            citations_with_page_numbers=citations,
        )

    def _call_gemini(
        self,
        prompt: str,
        resolved_key: str,
        model_name: str | None = None,
        json_mode: bool = True,
    ) -> str:
        """Call Gemini generateContent with resilient model fallback."""
        configured = (model_name or os.getenv("MODEL_NAME", "gemini-2.5-flash")).strip()
        candidates = list(dict.fromkeys([configured, "gemini-2.5-flash", "gemini-2.0-flash"]))
        gen_config: dict[str, Any] = {"temperature": 0.0}
        if json_mode:
            gen_config["responseMimeType"] = "application/json"

        last_exc: Exception | None = None
        for candidate in candidates:
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{candidate}:generateContent?key={resolved_key}"
            )
            try:
                resp = httpx.post(
                    url,
                    json={
                        "contents": [{"parts": [{"text": prompt}]}],
                        "generationConfig": gen_config,
                    },
                    timeout=40.0,
                )
                if resp.status_code == 404:
                    continue
                resp.raise_for_status()
                payload: dict[str, Any] = resp.json()
                return str(payload["candidates"][0]["content"]["parts"][0]["text"])
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                continue
        if last_exc is not None:
            raise last_exc
        raise RuntimeError("No Gemini model candidate succeeded.")

    def analyze_policy_with_gemini(
        self,
        policy_name: str,
        model_name: str | None = None,
        api_key: str | None = None,
    ) -> PolicyTrapReport:
        """Extract a `PolicyTrapReport` using Gemini API grounded strictly in ChromaDB chunks."""
        load_dotenv()
        resolved_key = api_key or os.getenv("GEMINI_API_KEY", "").strip()
        if not resolved_key or resolved_key == "your_gemini_api_key_here":
            raise ValueError("GEMINI_API_KEY is required for Gemini policy extraction.")

        seen_chunks: set[tuple[int, str]] = set()
        evidence_lines: list[str] = []

        # Include Pages 1-3 (Customer Information Sheet / Benefit Schedule) first
        for clause in self._all_policy_chunks(policy_name):
            if clause.page_number <= 3:
                key = (clause.page_number, clause.chunk_id)
                if key not in seen_chunks and len(evidence_lines) < 12:
                    seen_chunks.add(key)
                    evidence_lines.append(
                        f"[Topic: summary_schedule | Page {clause.page_number}] {clause.text}"
                    )

        for topic, topic_query in _TRAP_QUERIES.items():
            clauses = self.vector_store.query_by_policy_and_topic(
                policy_name=policy_name,
                topic=topic_query,
                top_k=self.top_k,
            )
            for clause in clauses:
                key = (clause.page_number, clause.chunk_id)
                if key in seen_chunks:
                    continue
                seen_chunks.add(key)
                evidence_lines.append(
                    f"[Topic: {topic} | Page {clause.page_number}] {clause.text}"
                )

        if not evidence_lines:
            return PolicyTrapReport(policy_name=policy_name)

        prompt = (
            "You are an insurance policy analyst. Extract ONLY facts explicitly stated in the "
            "provided policy excerpts below. If a field is not explicitly stated in the excerpts, "
            'you MUST return "Not specified" (or ["Not specified"] for disease_sublimits).\n\n'
            f"Policy Name: {policy_name}\n\n"
            "Return valid JSON with these exact keys:\n"
            "- policy_name: string\n"
            '- annual_premium: number (INR) or "Not specified"\n'
            '- room_rent_limit: string summary or "Not specified"\n'
            '- copay_percent: number (0-100) or "Not specified"\n'
            '- waiting_period_years: number (convert months to years, e.g. 36 months -> 3.0) or "Not specified"\n'
            '- disease_sublimits: list of strings or ["Not specified"]\n'
            '- consumables_covered: boolean (true/false) or "Not specified"\n'
            "- citations_with_page_numbers: list of strings formatted as "
            f'"<Topic>: {policy_name} (Page <N>) — \\"<exact short quote from excerpt>\\""\n\n'
            "Excerpts:\n" + "\n\n".join(evidence_lines)
        )

        raw_text = self._call_gemini(
            prompt=prompt,
            resolved_key=resolved_key,
            model_name=model_name,
            json_mode=True,
        )
        parsed = json.loads(raw_text)
        if isinstance(parsed, list) and parsed:
            parsed = parsed[0]
        parsed["policy_name"] = policy_name
        return PolicyTrapReport.model_validate(parsed)

    def compare_policies(
        self,
        policy_names: list[str] | None = None,
        use_llm: bool = False,
        fallback_to_regex: bool = True,
    ) -> list[PolicyTrapReport]:
        """Extract `PolicyTrapReport` entries for each requested (or indexed) policy."""
        targets = policy_names if policy_names is not None else self.vector_store.list_policy_names()
        if not use_llm:
            return [self.analyze_policy(name) for name in targets]

        reports: list[PolicyTrapReport] = []
        for name in targets:
            try:
                reports.append(self.analyze_policy_with_gemini(name))
            except Exception as exc:
                if not fallback_to_regex:
                    raise
                logging.getLogger(__name__).warning(
                    "Gemini extraction failed for %s (%s); falling back to offline extractor.",
                    name,
                    exc,
                )
                reports.append(self.analyze_policy(name))
        return reports

    def answer_question(
        self,
        question: str,
        policy_names: list[str] | None = None,
        use_llm: bool = False,
        top_k_per_policy: int = 3,
    ) -> dict[str, Any]:
        """Answer a user question grounded in the selected indexed policies."""
        targets = policy_names if policy_names is not None else self.vector_store.list_policy_names()
        if not targets:
            return {
                "question": question,
                "answer": "No insurance policy PDFs are currently indexed. Upload PDFs first.",
                "mode": "offline",
                "citations": [],
            }

        citations: list[dict[str, Any]] = []
        evidence_blocks: list[str] = []
        for policy_name in targets:
            matches = self.vector_store.query_by_policy_and_topic(
                topic=question,
                policy_name=policy_name,
                top_k=top_k_per_policy,
            )
            for clause in matches:
                citations.append(
                    {
                        "policy_name": policy_name,
                        "page_number": clause.page_number,
                        "score": clause.score,
                        "excerpt": clause.text,
                    }
                )
                evidence_blocks.append(
                    f"[{policy_name} | Page {clause.page_number}] {clause.text}"
                )

        if not citations:
            return {
                "question": question,
                "answer": "I could not find relevant clauses in the selected policy documents.",
                "mode": "offline",
                "citations": [],
            }

        if use_llm:
            load_dotenv()
            resolved_key = os.getenv("GEMINI_API_KEY", "").strip()
            if resolved_key and resolved_key != "your_gemini_api_key_here":
                try:
                    qa_prompt = (
                        "You are an insurance policy advisor comparing uploaded PDFs. "
                        "Answer the user's question concisely and clearly using ONLY the "
                        "policy excerpts provided below. Cite policy names and page numbers "
                        "like (PolicyName, Page N). If a policy does not specify an answer, "
                        "state that clearly.\n\n"
                        f"Question: {question}\n\n"
                        "Excerpts:\n" + "\n\n".join(evidence_blocks)
                    )
                    llm_answer = self._call_gemini(
                        prompt=qa_prompt,
                        resolved_key=resolved_key,
                        json_mode=False,
                    )
                    return {
                        "question": question,
                        "answer": llm_answer.strip(),
                        "mode": "gemini",
                        "citations": citations,
                    }
                except (httpx.HTTPError, KeyError, IndexError, ValueError, RuntimeError) as exc:
                    logging.getLogger(__name__).warning(
                        "Gemini Q&A failed (%s); falling back to offline synthesis.",
                        exc,
                    )

        # Deterministic offline comparative synthesis
        by_policy: dict[str, list[dict[str, Any]]] = {}
        for item in citations:
            by_policy.setdefault(item["policy_name"], []).append(item)

        lines = [f"Grounded findings across {len(by_policy)} policy document(s):"]
        for policy_name, items in by_policy.items():
            best = items[0]
            snippet = " ".join(best["excerpt"].split())
            if len(snippet) > 220:
                snippet = snippet[:217].rstrip() + "..."
            lines.append(
                f"• {policy_name} (Page {best['page_number']}): \"{snippet}\""
            )

        return {
            "question": question,
            "answer": "\n".join(lines),
            "mode": "offline",
            "citations": citations,
        }


class ComparisonAgent:
    """Retrieves relevant policy clauses and evaluates benefit alignment per plan."""

    def __init__(
        self,
        vector_store: InMemoryVectorStore | None = None,
        policies_dir: str | Path | None = None,
    ) -> None:
        self.vector_store = vector_store or InMemoryVectorStore()
        self._indexed_plan_ids: set[str] = set()
        self._dir_loaded = False
        self._policies_dir = Path(policies_dir) if policies_dir is not None else None

    def ensure_indexed(self, plans: list[PolicyPlan]) -> None:
        """Index policy directory documents and any unseen structured plan summaries."""
        if self._policies_dir is not None and not self._dir_loaded:
            dir_chunks = load_policies_from_dir(self._policies_dir)
            if dir_chunks:
                self.vector_store.add_chunks(dir_chunks)
                self._indexed_plan_ids.update(chunk.plan_id for chunk in dir_chunks)
            self._dir_loaded = True

        new_chunks = []
        for plan in plans:
            if plan.plan_id in self._indexed_plan_ids:
                continue
            rich_text = " ".join(
                part
                for part in [
                    f"{plan.name} by {plan.insurer} ({plan.network_type}).",
                    (
                        f"Monthly premium ${plan.monthly_premium:.0f}, "
                        f"deductible ${plan.deductible:.0f}, "
                        f"out-of-pocket max ${plan.out_of_pocket_max:.0f}."
                    ),
                    (
                        f"Covered benefits: {', '.join(plan.covered_benefits)}."
                        if plan.covered_benefits
                        else ""
                    ),
                    f"Exclusions: {', '.join(plan.exclusions)}." if plan.exclusions else "",
                    plan.summary_text,
                ]
                if part
            )
            new_chunks.extend(
                chunk_text(rich_text, plan_id=plan.plan_id, source=f"catalog:{plan.plan_id}")
            )
            self._indexed_plan_ids.add(plan.plan_id)

        if new_chunks:
            self.vector_store.add_chunks(new_chunks)

    def compare_plan(
        self,
        profile: UserProfile,
        plan: PolicyPlan,
        query: str,
        top_k: int = 3,
    ) -> PolicyComparisonItem:
        """Retrieve relevant clauses and derive coverage highlights and gaps for one plan."""
        clauses: list[RetrievedClause] = self.vector_store.search(
            query=query,
            top_k=top_k,
            plan_id=plan.plan_id,
        )

        searchable_text = " ".join(
            [
                plan.summary_text,
                " ".join(plan.covered_benefits),
                " ".join(c.text for c in clauses),
            ]
        ).lower()
        exclusions_text = " ".join(plan.exclusions).lower()

        highlights: list[str] = []
        gaps: list[str] = []

        # Match priorities & chronic conditions against covered benefits and retrieved clauses
        desired_topics = list(dict.fromkeys(profile.coverage_priorities + profile.chronic_conditions))
        for topic in desired_topics:
            if _topic_matches(topic, exclusions_text):
                gaps.append(f"Potential exclusion or restriction related to '{topic}'")
            elif _topic_matches(topic, searchable_text):
                highlights.append(f"Covers '{topic}' in plan benefits/clauses")
            elif topic in profile.coverage_priorities[:3]:
                gaps.append(f"Limited or unclear coverage for priority '{topic}'")

        # Network & structural checks
        if plan.network_type.upper() == "PPO":
            highlights.append("Broad PPO network with no PCP referral required for specialists")
        elif plan.network_type.upper() == "HMO" and (
            profile.expected_doctor_visits >= 8 or profile.chronic_conditions
        ):
            gaps.append("HMO requires primary care referrals for specialist visits")

        if "out-of-network" in exclusions_text and any(
            "out-of-network" in p or "ppo" in p for p in profile.coverage_priorities
        ):
            gaps.append("Excludes non-emergency out-of-network care")

        if plan.monthly_premium <= profile.monthly_budget:
            highlights.append(
                f"Monthly premium (${plan.monthly_premium:.0f}) fits within "
                f"${profile.monthly_budget:.0f} budget"
            )
        else:
            overage = plan.monthly_premium - profile.monthly_budget
            gaps.append(
                f"Monthly premium (${plan.monthly_premium:.0f}) exceeds budget by ${overage:.0f}/mo"
            )

        if profile.risk_tolerance == "low" and plan.deductible > 3000:
            gaps.append(
                f"High ${plan.deductible:.0f} deductible conflicts with low risk tolerance"
            )
        elif plan.deductible <= 1500:
            highlights.append(f"Low annual deductible (${plan.deductible:.0f})")

        if plan.copay_primary <= 25:
            highlights.append(f"Predictable low primary care copay (${plan.copay_primary:.0f})")

        return PolicyComparisonItem(
            plan_id=plan.plan_id,
            name=plan.name,
            insurer=plan.insurer,
            network_type=plan.network_type,
            monthly_premium=plan.monthly_premium,
            deductible=plan.deductible,
            out_of_pocket_max=plan.out_of_pocket_max,
            coinsurance_rate=plan.coinsurance_rate,
            copay_primary=plan.copay_primary,
            matched_clauses=clauses,
            coverage_highlights=list(dict.fromkeys(highlights)),
            gaps=list(dict.fromkeys(gaps)),
        )

    def compare(
        self,
        profile: UserProfile,
        plans: list[PolicyPlan],
        query: str,
        top_k: int = 3,
    ) -> list[PolicyComparisonItem]:
        """Index and compare all candidate plans for the shopper profile."""
        self.ensure_indexed(plans)
        return [
            self.compare_plan(profile=profile, plan=plan, query=query, top_k=top_k)
            for plan in plans
        ]
