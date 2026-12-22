import re

import pytest
from langchain_core.embeddings import Embeddings


class KeywordEmbeddings(Embeddings):
    """A tiny, offline stand-in for a real model: one dimension per vocabulary word."""

    VOCABULARY = ["pytorch", "classifier", "school", "mines", "piano", "music"]

    def _embed(self, text: str) -> list[float]:
        words = re.findall(r"\w+", text.lower())
        vector = [float(words.count(word)) for word in self.VOCABULARY]
        return vector if any(vector) else [1e-6] * len(vector)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.fixture
def knowledge(tmp_path):
    write(tmp_path / "README.md", "# How this folder works")
    write(tmp_path / "10-education" / "mines.md", (
        "---\ntitle: Mines Paris\ntype: education\ntags: [engineering, school]\nstatus: draft\n---\n\n"
        "# Mines Paris\n\n## Overview\n\nI study at Mines, an engineering school.\n\n"
        "> TODO(Marc): Add the courses.\n"
    ))
    write(tmp_path / "20-experience" / "buyco" / "classifier.md", (
        "---\ntitle: Document classifier\ntype: experience\n---\n\n"
        "# Document classifier\n\n## Model\n\nI trained the classifier with PyTorch.\n"
    ))
    write(tmp_path / "60-interests" / "music.md", "# Music\n\nI play the piano, music matters to me.\n")
    return tmp_path
