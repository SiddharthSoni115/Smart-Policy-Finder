"""Load and chunk health insurance policy documents while preserving page metadata."""

from dataclasses import dataclass, field
from pathlib import Path

from app.api.schemas import PolicyChunk

DEFAULT_POLICIES_DIR = Path(__file__).resolve().parents[2] / "data" / "policies"


@dataclass
class PolicyDocument:
    """Raw loaded policy document with per-page text before chunking."""

    plan_id: str
    source: str
    text: str
    policy_name: str = ""
    pages: list[tuple[int, str]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.policy_name:
            self.policy_name = self.plan_id
        if not self.pages and self.text.strip():
            self.pages = [(1, self.text.strip())]


def extract_pages_from_pdf(pdf_path: Path) -> list[tuple[int, str]]:
    """Extract 1-indexed `(page_number, text)` pairs from a PDF file using pypdf."""
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise ImportError(
            "pypdf is required to parse PDF policy documents. Install it with `pip install pypdf`."
        ) from exc

    reader = PdfReader(str(pdf_path))
    pages: list[tuple[int, str]] = []
    for page_number, page in enumerate(reader.pages, start=1):
        extracted = (page.extract_text() or "").strip()
        if extracted:
            pages.append((page_number, extracted))
    return pages


def extract_text_from_pdf(pdf_path: Path) -> str:
    """Extract combined text from all pages of a PDF file using pypdf."""
    return "\n".join(text for _, text in extract_pages_from_pdf(pdf_path)).strip()


def load_policy_file(
    file_path: str | Path,
    plan_id: str | None = None,
    policy_name: str | None = None,
) -> PolicyDocument:
    """Load a single `.pdf`, `.txt`, or `.md` policy file preserving page metadata."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Policy file not found: {path}")

    resolved_plan_id = plan_id or path.stem
    resolved_policy_name = (policy_name or resolved_plan_id).strip()
    if not resolved_policy_name:
        raise ValueError("policy_name must be a non-empty string")

    suffix = path.suffix.lower()
    if suffix == ".pdf":
        pages = extract_pages_from_pdf(path)
        text = "\n".join(page_text for _, page_text in pages).strip()
    elif suffix in {".txt", ".md"}:
        text = path.read_text(encoding="utf-8").strip()
        pages = [(1, text)] if text else []
    else:
        raise ValueError(f"Unsupported policy file extension: {suffix}")

    return PolicyDocument(
        plan_id=resolved_plan_id,
        policy_name=resolved_policy_name,
        source=str(path),
        text=text,
        pages=pages,
    )


def chunk_text(
    text: str,
    plan_id: str,
    source: str = "inline",
    chunk_size: int = 500,
    overlap: int = 80,
    policy_name: str | None = None,
    page_number: int = 1,
    start_index: int = 0,
) -> list[PolicyChunk]:
    """Split text into overlapping chunks and strictly attach `policy_name` and `page_number`."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")

    resolved_policy_name = (policy_name if policy_name is not None else plan_id).strip()
    if not resolved_policy_name:
        raise ValueError("policy_name must be a non-empty string")
    if not isinstance(page_number, int) or isinstance(page_number, bool) or page_number < 1:
        raise ValueError("page_number must be an integer >= 1")

    chunks: list[PolicyChunk] = []
    step = chunk_size - overlap
    start = 0
    idx = start_index
    while start < len(cleaned):
        end = start + chunk_size
        segment = cleaned[start:end].strip()
        if segment:
            chunks.append(
                PolicyChunk(
                    chunk_id=f"{plan_id}-chunk-{idx}",
                    plan_id=plan_id,
                    source=source,
                    text=segment,
                    chunk_index=idx,
                    policy_name=resolved_policy_name,
                    page_number=page_number,
                )
            )
            idx += 1
        start += step
    return chunks


def chunk_document(
    document: PolicyDocument,
    chunk_size: int = 500,
    overlap: int = 80,
) -> list[PolicyChunk]:
    """Chunk a `PolicyDocument` page by page so `page_number` stays exact for every chunk."""
    resolved_policy_name = document.policy_name.strip()
    if not resolved_policy_name:
        raise ValueError("document.policy_name must be a non-empty string")

    chunks: list[PolicyChunk] = []
    next_index = 0
    for page_number, page_text in document.pages:
        page_chunks = chunk_text(
            page_text,
            plan_id=document.plan_id,
            source=document.source,
            chunk_size=chunk_size,
            overlap=overlap,
            policy_name=resolved_policy_name,
            page_number=page_number,
            start_index=next_index,
        )
        chunks.extend(page_chunks)
        next_index += len(page_chunks)
    return chunks


def load_policy_pdfs(
    directory: str | Path = DEFAULT_POLICIES_DIR,
    chunk_size: int = 500,
    overlap: int = 80,
) -> list[PolicyChunk]:
    """Load and chunk all PDF policy files from `directory` preserving page/policy metadata."""
    root = Path(directory)
    if not root.exists():
        return []

    all_chunks: list[PolicyChunk] = []
    for path in sorted(root.glob("*.pdf")):
        if not path.is_file():
            continue
        doc = load_policy_file(path)
        all_chunks.extend(chunk_document(doc, chunk_size=chunk_size, overlap=overlap))
    return all_chunks


def load_policies_from_dir(
    directory: str | Path = DEFAULT_POLICIES_DIR,
    chunk_size: int = 500,
    overlap: int = 80,
) -> list[PolicyChunk]:
    """Load and chunk all supported policy files in a directory."""
    root = Path(directory)
    if not root.exists():
        return []

    supported_suffixes = {".pdf", ".txt", ".md"}
    all_chunks: list[PolicyChunk] = []
    for path in sorted(root.iterdir()):
        if path.is_file() and path.suffix.lower() in supported_suffixes:
            doc = load_policy_file(path)
            all_chunks.extend(chunk_document(doc, chunk_size=chunk_size, overlap=overlap))
    return all_chunks
