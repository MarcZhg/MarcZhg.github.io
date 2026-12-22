from pathlib import Path
import yaml
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from ai_twin.config import CHUNK_OVERLAP, CHUNK_SIZE, EMBEDDING_MODEL, KNOWLEDGE_DIR, RAG_TOP_K


COLLECTION_NAME = "knowledge"
TODO_PREFIX = "> TODO("
HEADERS_TO_SPLIT_ON = [("#", "h1"), ("##", "h2"), ("###", "h3")]


def parse_markdown(text: str) -> tuple[dict, str]:
    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) == 3:
            return yaml.safe_load(parts[1]) or {}, parts[2].lstrip("\n")
    return {}, text


def strip_todos(body: str) -> str:
    """Drop the `> TODO(Marc): ...` notes: they are questions for me, not facts for the twin."""
    return "\n".join(line for line in body.splitlines() if not line.lstrip().startswith(TODO_PREFIX))


def _metadata(frontmatter: dict, relative: Path) -> dict:
    return {
        "source": relative.as_posix(),
        "doc_type": frontmatter.get("type") or relative.parts[0].split("-", 1)[-1],
        "title": frontmatter.get("title") or relative.stem,
        "tags": ", ".join(frontmatter.get("tags") or []),
        "status": frontmatter.get("status", ""),
    }


def load_knowledge(root: Path = KNOWLEDGE_DIR) -> list[Document]:
    docs = []
    for path in sorted(root.rglob("*.md")):
        if path.name == "README.md":
            continue
        frontmatter, body = parse_markdown(path.read_text(encoding="utf-8"))
        docs.append(Document(
            page_content=strip_todos(body).strip(),
            metadata=_metadata(frontmatter, path.relative_to(root)),
        ))
    return docs


def split_documents(
    docs: list[Document],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[Document]:
    header_splitter = MarkdownHeaderTextSplitter(HEADERS_TO_SPLIT_ON, strip_headers=True)
    size_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = []
    for doc in docs:
        sections = header_splitter.split_text(doc.page_content)
        for section in sections:
            section.metadata = {**doc.metadata, **section.metadata}
        for index, chunk in enumerate(size_splitter.split_documents(sections)):
            if not chunk.page_content.strip():
                continue
            path = [chunk.metadata["title"], chunk.metadata.get("h2"), chunk.metadata.get("h3")]
            breadcrumb = " > ".join(part for part in path if part)
            chunk.metadata["section"] = breadcrumb
            chunk.metadata["chunk_id"] = f"{chunk.metadata['source']}#{index}"
            chunk.page_content = f"{breadcrumb}\n\n{chunk.page_content}"
            chunks.append(chunk)
    return chunks


class FastEmbedEmbeddings(Embeddings):
    """Embeddings computed on CPU with ONNX Runtime (fastembed), without torch.

    torch is left out on purpose: on a ZeroGPU Space, the `spaces` package patches it
    and the Space no longer starts. The model is the same all-MiniLM-L6-v2, exported to ONNX.
    """

    def __init__(self, model_name: str = EMBEDDING_MODEL):
        from fastembed import TextEmbedding
        self.model = TextEmbedding(model_name=model_name, cuda=False)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self.model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self.model.query_embed(text))).tolist()


def create_embeddings(model_name: str = EMBEDDING_MODEL) -> Embeddings:
    return FastEmbedEmbeddings(model_name)


def build_vector_store(chunks: list[Document], embeddings: Embeddings) -> Chroma:
    store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        collection_metadata={"hnsw:space": "cosine"},
    )
    store.reset_collection()
    store.add_documents(chunks, ids=[chunk.metadata["chunk_id"] for chunk in chunks])
    return store


def build_index(root: Path = KNOWLEDGE_DIR, embeddings: Embeddings | None = None) -> Chroma:
    chunks = split_documents(load_knowledge(root))
    return build_vector_store(chunks, embeddings or create_embeddings())


def search(store: Chroma, query: str, k: int = RAG_TOP_K) -> list[tuple[Document, float]]:
    return store.similarity_search_with_relevance_scores(query, k=k)


def format_results(results: list[tuple[Document, float]]) -> str:
    if not results:
        return "No passage found."
    return "\n\n---\n\n".join(f"[{doc.metadata['source']}]\n{doc.page_content}" for doc, _ in results)