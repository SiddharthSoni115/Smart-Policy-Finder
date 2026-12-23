"""Unit tests for RAG document loading, chunking, and TF-IDF vector retrieval."""

import tempfile
import unittest
from pathlib import Path

from app.rag.pdf_loader import (
    chunk_text,
    load_policies_from_dir,
    load_policy_file,
    load_policy_pdfs,
)
from app.rag.vector_store import (
    ChromaVectorStore,
    InMemoryVectorStore,
    index_policies_to_chroma,
    query_policy_clauses,
)

POLICIES_DIR = Path(__file__).resolve().parents[1] / "data" / "policies"


class TestRagPipeline(unittest.TestCase):
    """Verify policy ingestion, chunking, and vector store search."""

    def test_chunk_text_creates_overlapping_chunks(self) -> None:
        text = " ".join(f"word{i}" for i in range(180))
        chunks = chunk_text(text, plan_id="plan_a", chunk_size=120, overlap=20)
        self.assertGreater(len(chunks), 2)
        self.assertEqual(chunks[0].plan_id, "plan_a")
        self.assertEqual(chunks[0].chunk_index, 0)
        self.assertEqual(chunks[1].chunk_index, 1)

    def test_chunk_text_invalid_params_raise(self) -> None:
        with self.assertRaises(ValueError):
            chunk_text("some text", plan_id="p", chunk_size=0)
        with self.assertRaises(ValueError):
            chunk_text("some text", plan_id="p", chunk_size=100, overlap=100)

    def test_load_policy_file_and_missing_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            policy_path = Path(tmpdir) / "sample_plan.txt"
            policy_path.write_text("Maternity and pediatric care covered.", encoding="utf-8")
            doc = load_policy_file(policy_path)
            self.assertEqual(doc.plan_id, "sample_plan")
            self.assertIn("Maternity", doc.text)

            with self.assertRaises(FileNotFoundError):
                load_policy_file(Path(tmpdir) / "missing.txt")

    def test_load_policies_from_dir_and_search(self) -> None:
        chunks = load_policies_from_dir(POLICIES_DIR, chunk_size=400, overlap=50)
        self.assertGreaterEqual(len(chunks), 4)

        store = InMemoryVectorStore()
        store.add_chunks(chunks)
        self.assertEqual(store.size, len(chunks))

        results = store.search(
            "diabetes asthma chronic condition",
            top_k=3,
            plan_id="gold_ppo_premier",
        )
        self.assertGreater(len(results), 0)
        self.assertEqual(results[0].plan_id, "gold_ppo_premier")

        filtered = store.search("preventive care", top_k=2, plan_id="bronze_hdhp_hsa")
        self.assertGreater(len(filtered), 0)
        self.assertTrue(all(r.plan_id == "bronze_hdhp_hsa" for r in filtered))

    def test_load_policy_pdfs_preserves_policy_name_and_page_number(self) -> None:
        chunks = load_policy_pdfs(POLICIES_DIR, chunk_size=500, overlap=80)
        self.assertGreater(len(chunks), 0)

        policy_names = {chunk.policy_name for chunk in chunks}
        self.assertTrue(
            {"Policy_A_BudgetCare", "Policy_B_ShieldPlus", "Policy_C_MidGuard"}.issubset(
                policy_names
            )
        )

        # Every chunk must strictly carry non-empty policy_name and 1-indexed page_number
        chunk_ids = [chunk.chunk_id for chunk in chunks]
        self.assertEqual(len(chunk_ids), len(set(chunk_ids)))
        for chunk in chunks:
            self.assertTrue(chunk.policy_name)
            self.assertIsInstance(chunk.page_number, int)
            self.assertGreaterEqual(chunk.page_number, 1)
            self.assertEqual(chunk.metadata["policy_name"], chunk.policy_name)
            self.assertEqual(chunk.metadata["page_number"], chunk.page_number)

        # Confirm multi-page PDFs preserve page numbers > 1
        self.assertTrue(any(chunk.page_number > 1 for chunk in chunks))

    def test_chunk_text_validates_metadata(self) -> None:
        with self.assertRaises(ValueError):
            chunk_text("some text", plan_id="p", policy_name="   ")
        with self.assertRaises(ValueError):
            chunk_text("some text", plan_id="p", page_number=0)

    def test_chroma_index_and_query_by_policy_and_topic(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = index_policies_to_chroma(
                policies_dir=POLICIES_DIR,
                persist_dir=tmpdir,
                collection_name="test_policies",
            )
            self.assertGreaterEqual(store.size, 41)
            self.assertTrue(
                {"Policy_A_BudgetCare", "Policy_B_ShieldPlus", "Policy_C_MidGuard"}.issubset(
                    set(store.list_policy_names())
                )
            )

            # Query filtered to a specific policy preserves metadata
            results = query_policy_clauses(
                topic="cataract sub-limit 40,000 per eye",
                policy_name="Policy_C_MidGuard",
                top_k=3,
                persist_dir=tmpdir,
                collection_name="test_policies",
            )
            self.assertGreater(len(results), 0)
            self.assertTrue(all(r.policy_name == "Policy_C_MidGuard" for r in results))
            self.assertTrue(all(r.page_number >= 1 for r in results))
            self.assertTrue(any("40,000" in r.text for r in results))

            # Unfiltered topic search across all policies returns relevant matches
            reloaded = ChromaVectorStore(persist_dir=tmpdir, collection_name="test_policies")
            self.assertEqual(reloaded.size, store.size)
            consumables = reloaded.query_by_policy_and_topic(
                topic="consumables included built-in rider",
                top_k=3,
            )
            self.assertGreater(len(consumables), 0)
            self.assertTrue(any(r.policy_name == "Policy_B_ShieldPlus" for r in consumables))


if __name__ == "__main__":
    unittest.main()
