"""Vector stores (ChromaDB persistent + in-memory TF-IDF) for policy clause retrieval."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import HashingVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.api.schemas import PolicyChunk, RetrievedClause
from app.rag.pdf_loader import DEFAULT_POLICIES_DIR, load_policy_pdfs

DEFAULT_CHROMA_DIR = Path(__file__).resolve().parents[2] / "data" / "chroma_db"
DEFAULT_COLLECTION_NAME = "health_policies"


class InMemoryVectorStore:
    """TF-IDF cosine similarity store over `PolicyChunk` items."""

    def __init__(self) -> None:
        self._chunks: list[PolicyChunk] = []
        self._vectorizer = TfidfVectorizer(stop_words="english")
        self._matrix = None

    @property
    def size(self) -> int:
        """Return the number of indexed policy chunks."""
        return len(self._chunks)

    def add_chunks(self, chunks: list[PolicyChunk]) -> None:
        """Index new policy chunks (deduplicated by chunk_id) and rebuild TF-IDF."""
        existing_ids = {chunk.chunk_id for chunk in self._chunks}
        new_chunks = [chunk for chunk in chunks if chunk.chunk_id not in existing_ids]
        if not new_chunks:
            return
        self._chunks.extend(new_chunks)
        corpus = [chunk.text for chunk in self._chunks]
        self._matrix = self._vectorizer.fit_transform(corpus)

    def clear(self) -> None:
        """Remove all indexed chunks."""
        self._chunks.clear()
        self._matrix = None

    def search(
        self,
        query: str,
        top_k: int = 5,
        plan_id: str | None = None,
        policy_name: str | None = None,
    ) -> list[RetrievedClause]:
        """Return top-k matching clauses ordered by cosine similarity."""
        if not query.strip() or self._matrix is None or not self._chunks or top_k <= 0:
            return []

        query_vec = self._vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self._matrix).ravel()

        ranked_indices = scores.argsort()[::-1]
        results: list[RetrievedClause] = []
        for idx in ranked_indices:
            chunk = self._chunks[int(idx)]
            if plan_id is not None and chunk.plan_id != plan_id:
                continue
            chunk_policy = chunk.policy_name or chunk.plan_id
            if policy_name is not None and chunk_policy != policy_name:
                continue
            results.append(
                RetrievedClause(
                    chunk_id=chunk.chunk_id,
                    plan_id=chunk.plan_id,
                    source=chunk.source,
                    text=chunk.text,
                    score=round(float(scores[int(idx)]), 4),
                    policy_name=chunk_policy,
                    page_number=chunk.page_number,
                )
            )
            if len(results) >= top_k:
                break
        return results

    def query_by_policy_and_topic(
        self,
        topic: str,
        policy_name: str | None = None,
        top_k: int = 5,
    ) -> list[RetrievedClause]:
        """Query indexed clauses filtered by `policy_name` and ranked by `topic`."""
        return self.search(query=topic, top_k=top_k, policy_name=policy_name)


def _create_local_hashing_embedding_function(n_features: int = 384) -> Any:
    """Create a deterministic, offline ChromaDB embedding function using HashingVectorizer."""
    from chromadb.api.types import Documents, EmbeddingFunction, Embeddings

    class LocalHashingEmbeddingFunction(EmbeddingFunction[Documents]):
        """Fixed-dimension L2-normalized n-gram hashing embeddings (no network needed)."""

        def __init__(self, features: int = n_features) -> None:
            self._features = features
            self._vectorizer = HashingVectorizer(
                n_features=features,
                ngram_range=(1, 2),
                alternate_sign=False,
                norm="l2",
                stop_words="english",
            )

        def __call__(self, input: Documents) -> Embeddings:
            if not input:
                return []
            matrix = self._vectorizer.transform(list(input))
            return [row.tolist() for row in matrix.toarray()]

        @staticmethod
        def name() -> str:
            return "local_hashing_ngram"

        def get_config(self) -> dict[str, Any]:
            return {"features": self._features}

        @staticmethod
        def build_from_config(config: dict[str, Any]) -> LocalHashingEmbeddingFunction:
            return LocalHashingEmbeddingFunction(features=int(config.get("features", n_features)))

    return LocalHashingEmbeddingFunction()


class ChromaVectorStore:
    """Persistent local ChromaDB vector store preserving `policy_name` and `page_number`."""

    def __init__(
        self,
        persist_dir: str | Path = DEFAULT_CHROMA_DIR,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        embedding_function: Any | None = None,
    ) -> None:
        import chromadb

        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self._embedding_function = embedding_function or _create_local_hashing_embedding_function()
        self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        self._collection = self._get_or_create_collection()

    def _get_or_create_collection(self) -> Any:
        return self._client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=self._embedding_function,
            metadata={"hnsw:space": "cosine"},
        )

    @property
    def size(self) -> int:
        """Return the number of indexed chunks in the ChromaDB collection."""
        return int(self._collection.count())

    def list_policy_names(self) -> list[str]:
        """Return sorted unique `policy_name` values currently indexed."""
        if self.size == 0:
            return []
        payload = self._collection.get(include=["metadatas"])
        names = {
            str(meta["policy_name"])
            for meta in (payload.get("metadatas") or [])
            if meta and meta.get("policy_name")
        }
        return sorted(names)

    def get_policy_stats(self) -> dict[str, dict[str, Any]]:
        """Return chunk counts, max page counts, and source paths per indexed policy."""
        if self.size == 0:
            return {}
        payload = self._collection.get(include=["metadatas"])
        stats: dict[str, dict[str, Any]] = {}
        for meta in payload.get("metadatas") or []:
            if not meta or not meta.get("policy_name"):
                continue
            name = str(meta["policy_name"])
            page = int(meta.get("page_number", 1))
            source = str(meta.get("source", ""))
            entry = stats.setdefault(
                name,
                {"policy_name": name, "chunk_count": 0, "max_page": 0, "source": source},
            )
            entry["chunk_count"] += 1
            entry["max_page"] = max(entry["max_page"], page)
            if source and not entry["source"]:
                entry["source"] = source
        return stats

    def get_policy_chunks(self, policy_name: str) -> list[RetrievedClause]:
        """Return all stored chunks for a given `policy_name`, ordered by page & index."""
        if self.size == 0:
            return []
        payload = self._collection.get(
            where={"policy_name": policy_name},
            include=["documents", "metadatas"],
        )
        ids = payload.get("ids") or []
        docs = payload.get("documents") or []
        metas = payload.get("metadatas") or []
        rows: list[tuple[int, int, RetrievedClause]] = []
        for chunk_id, doc_text, meta in zip(ids, docs, metas, strict=False):
            meta_dict = meta or {}
            page_num = int(meta_dict.get("page_number", 1))
            chunk_idx = int(meta_dict.get("chunk_index", 0))
            rows.append(
                (
                    page_num,
                    chunk_idx,
                    RetrievedClause(
                        chunk_id=str(chunk_id),
                        plan_id=str(meta_dict.get("plan_id") or policy_name),
                        source=str(meta_dict.get("source", "")),
                        text=str(doc_text),
                        score=1.0,
                        policy_name=str(meta_dict.get("policy_name") or policy_name),
                        page_number=page_num,
                    ),
                )
            )
        rows.sort(key=lambda item: (item[0], item[1]))
        return [item[2] for item in rows]

    def delete_policy(self, policy_name: str) -> int:
        """Delete all chunks belonging to `policy_name` from ChromaDB and return removed count."""
        if self.size == 0:
            return 0
        existing = self._collection.get(where={"policy_name": policy_name}, include=[])
        ids = existing.get("ids") or []
        if ids:
            self._collection.delete(where={"policy_name": policy_name})
        return len(ids)

    def add_chunks(self, chunks: list[PolicyChunk]) -> None:
        """Upsert policy chunks into ChromaDB with strict `policy_name` and `page_number`."""
        if not chunks:
            return

        ids: list[str] = []
        documents: list[str] = []
        metadatas: list[dict[str, str | int]] = []
        for chunk in chunks:
            policy_name = (chunk.policy_name or chunk.plan_id).strip()
            if not policy_name:
                raise ValueError(f"Chunk {chunk.chunk_id} is missing non-empty policy_name")
            if not isinstance(chunk.page_number, int) or chunk.page_number < 1:
                raise ValueError(f"Chunk {chunk.chunk_id} has invalid page_number")
            ids.append(chunk.chunk_id)
            documents.append(chunk.text)
            metadatas.append(
                {
                    "policy_name": policy_name,
                    "page_number": chunk.page_number,
                    "plan_id": chunk.plan_id,
                    "source": chunk.source,
                    "chunk_index": int(chunk.chunk_index),
                }
            )

        self._collection.upsert(ids=ids, documents=documents, metadatas=metadatas)

    def clear(self) -> None:
        """Delete and recreate the ChromaDB collection."""
        self._client.delete_collection(name=self.collection_name)
        self._collection = self._get_or_create_collection()

    def index_policy_pdfs(
        self,
        policies_dir: str | Path = DEFAULT_POLICIES_DIR,
        chunk_size: int = 500,
        overlap: int = 80,
    ) -> int:
        """Load PDFs from `policies_dir`, index them into ChromaDB, and return chunk count."""
        chunks = load_policy_pdfs(policies_dir, chunk_size=chunk_size, overlap=overlap)
        self.add_chunks(chunks)
        return len(chunks)

    def query_by_policy_and_topic(
        self,
        topic: str,
        policy_name: str | None = None,
        top_k: int = 5,
    ) -> list[RetrievedClause]:
        """Query ChromaDB by `topic` and optional `policy_name` metadata filter."""
        if not topic.strip() or self.size == 0 or top_k <= 0:
            return []

        where_filter: dict[str, str] | None = (
            {"policy_name": policy_name} if policy_name is not None else None
        )
        n_results = min(top_k, self.size)
        raw = self._collection.query(
            query_texts=[topic],
            n_results=n_results,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

        ids = (raw.get("ids") or [[]])[0]
        documents = (raw.get("documents") or [[]])[0]
        metadatas = (raw.get("metadatas") or [[]])[0]
        distances = (raw.get("distances") or [[]])[0]

        results: list[RetrievedClause] = []
        for chunk_id, doc_text, meta, distance in zip(
            ids, documents, metadatas, distances, strict=False
        ):
            meta_dict = meta or {}
            similarity = max(0.0, 1.0 - float(distance))
            resolved_policy = str(meta_dict.get("policy_name", ""))
            results.append(
                RetrievedClause(
                    chunk_id=str(chunk_id),
                    plan_id=str(meta_dict.get("plan_id") or resolved_policy),
                    source=str(meta_dict.get("source", "")),
                    text=str(doc_text),
                    score=round(similarity, 4),
                    policy_name=resolved_policy,
                    page_number=int(meta_dict.get("page_number", 1)),
                )
            )
        return results

    def search(
        self,
        query: str,
        top_k: int = 5,
        plan_id: str | None = None,
        policy_name: str | None = None,
    ) -> list[RetrievedClause]:
        """Unified search interface matching `InMemoryVectorStore.search`."""
        resolved_policy = policy_name
        if resolved_policy is None and plan_id is not None:
            # Support callers filtering by plan_id directly in ChromaDB
            if not query.strip() or self.size == 0 or top_k <= 0:
                return []
            raw = self._collection.query(
                query_texts=[query],
                n_results=min(top_k, self.size),
                where={"plan_id": plan_id},
                include=["documents", "metadatas", "distances"],
            )
            ids = (raw.get("ids") or [[]])[0]
            documents = (raw.get("documents") or [[]])[0]
            metadatas = (raw.get("metadatas") or [[]])[0]
            distances = (raw.get("distances") or [[]])[0]
            return [
                RetrievedClause(
                    chunk_id=str(cid),
                    plan_id=str((meta or {}).get("plan_id", plan_id)),
                    source=str((meta or {}).get("source", "")),
                    text=str(text),
                    score=round(max(0.0, 1.0 - float(dist)), 4),
                    policy_name=str((meta or {}).get("policy_name", plan_id)),
                    page_number=int((meta or {}).get("page_number", 1)),
                )
                for cid, text, meta, dist in zip(ids, documents, metadatas, distances, strict=False)
            ]
        return self.query_by_policy_and_topic(
            topic=query,
            policy_name=resolved_policy,
            top_k=top_k,
        )


def index_policies_to_chroma(
    policies_dir: str | Path = DEFAULT_POLICIES_DIR,
    persist_dir: str | Path = DEFAULT_CHROMA_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    embedding_function: Any | None = None,
    chunk_size: int = 500,
    overlap: int = 80,
) -> ChromaVectorStore:
    """Index all PDFs from `policies_dir` into a local persistent ChromaDB collection."""
    store = ChromaVectorStore(
        persist_dir=persist_dir,
        collection_name=collection_name,
        embedding_function=embedding_function,
    )
    store.index_policy_pdfs(policies_dir=policies_dir, chunk_size=chunk_size, overlap=overlap)
    return store


def query_policy_clauses(
    topic: str,
    policy_name: str | None = None,
    top_k: int = 5,
    persist_dir: str | Path = DEFAULT_CHROMA_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    embedding_function: Any | None = None,
) -> list[RetrievedClause]:
    """Query the persistent local ChromaDB collection by `policy_name` and `topic`."""
    store = ChromaVectorStore(
        persist_dir=persist_dir,
        collection_name=collection_name,
        embedding_function=embedding_function,
    )
    return store.query_by_policy_and_topic(topic=topic, policy_name=policy_name, top_k=top_k)
