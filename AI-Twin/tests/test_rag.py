from langchain_core.documents import Document

from ai_twin.rag import (
    build_vector_store,
    format_results,
    load_knowledge,
    parse_markdown,
    search,
    split_documents,
    strip_todos,
)
from conftest import KeywordEmbeddings


def test_parse_markdown_separates_frontmatter_and_body():
    frontmatter, body = parse_markdown("---\ntitle: T\ntags: [a, b]\n---\n\n# Body\n")
    assert frontmatter == {"title": "T", "tags": ["a", "b"]}
    assert body == "# Body\n"


def test_parse_markdown_without_frontmatter_keeps_the_text():
    assert parse_markdown("# Just a body\n") == ({}, "# Just a body\n")


def test_strip_todos_drops_only_todo_notes():
    assert strip_todos("I built it.\n> TODO(Marc): check this\n> A real quote") == "I built it.\n> A real quote"


def test_load_knowledge_skips_readme_and_reads_metadata(knowledge):
    docs = load_knowledge(knowledge)

    assert [doc.metadata["source"] for doc in docs] == [
        "10-education/mines.md",
        "20-experience/buyco/classifier.md",
        "60-interests/music.md",
    ]
    mines = docs[0]
    assert mines.metadata["title"] == "Mines Paris"
    assert mines.metadata["doc_type"] == "education"
    assert mines.metadata["tags"] == "engineering, school"
    assert "---" not in mines.page_content
    assert "TODO" not in mines.page_content


def test_load_knowledge_falls_back_to_the_path_without_frontmatter(knowledge):
    music = load_knowledge(knowledge)[2]
    assert music.metadata["title"] == "music"
    assert music.metadata["doc_type"] == "interests"


def test_split_documents_prefixes_each_chunk_with_its_breadcrumb(knowledge):
    chunks = split_documents(load_knowledge(knowledge))

    classifier = next(c for c in chunks if c.metadata["source"].endswith("classifier.md"))
    assert classifier.metadata["section"] == "Document classifier > Model"
    assert classifier.page_content.startswith("Document classifier > Model\n\n")
    assert classifier.metadata["doc_type"] == "experience"


def test_split_documents_respects_chunk_size_and_ids_are_unique():
    long_text = "# Title\n\n## Section\n\n" + " ".join(["word"] * 400)
    doc = Document(page_content=long_text, metadata={"source": "a.md", "title": "A"})

    chunks = split_documents([doc], chunk_size=200, chunk_overlap=20)

    assert len(chunks) > 1
    breadcrumb = len("A > Section\n\n")
    assert all(len(c.page_content) <= 200 + breadcrumb for c in chunks)
    assert len({c.metadata["chunk_id"] for c in chunks}) == len(chunks)


def test_search_returns_the_relevant_chunk_first(knowledge):
    store = build_vector_store(split_documents(load_knowledge(knowledge)), KeywordEmbeddings())

    results = search(store, "Which framework for the classifier? PyTorch?", k=2)

    best, score = results[0]
    assert best.metadata["source"] == "20-experience/buyco/classifier.md"
    assert 0 <= score <= 1


def test_building_twice_does_not_duplicate_chunks(knowledge):
    chunks = split_documents(load_knowledge(knowledge))

    build_vector_store(chunks, KeywordEmbeddings())
    store = build_vector_store(chunks, KeywordEmbeddings())

    assert len(store.get()["ids"]) == len(chunks)


def test_format_results_names_the_source_of_each_chunk(knowledge):
    store = build_vector_store(split_documents(load_knowledge(knowledge)), KeywordEmbeddings())

    text = format_results(search(store, "pytorch classifier", k=1))

    assert text.startswith("[20-experience/buyco/classifier.md]\n")
    assert "PyTorch" in text


def test_format_results_says_when_nothing_was_found():
    assert format_results([]) == "No passage found."
