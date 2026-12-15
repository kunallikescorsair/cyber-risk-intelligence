import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from src.rag.ollama_client import (
    EMBEDDING_MODEL,
    embed_texts,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DOCUMENT_PATH = PROJECT_ROOT / "knowledge_base" / "security_documents.json"

INDEX_PATH = PROJECT_ROOT / "models" / "rag_embeddings.npy"

METADATA_PATH = PROJECT_ROOT / "models" / "rag_metadata.json"


def normalise(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)

    if vectors.ndim != 2:
        raise ValueError("Expected a two-dimensional matrix.")

    if not np.isfinite(vectors).all():
        raise ValueError("Non-finite embeddings.")

    norms = np.linalg.norm(
        vectors,
        axis=1,
        keepdims=True,
    )

    if np.any(norms == 0):
        raise ValueError("Zero-length embedding.")

    return vectors / norms


def document_hash() -> str:
    return hashlib.sha256(DOCUMENT_PATH.read_bytes()).hexdigest()


def build_index() -> None:
    documents = json.loads(DOCUMENT_PATH.read_text(encoding="utf-8"))

    if not documents:
        raise ValueError("Empty document collection.")

    identifiers = [document["document_id"] for document in documents]

    if len(identifiers) != len(set(identifiers)):
        raise ValueError("Duplicate document identifiers.")

    texts = [
        (f"search_document: {document['title']}\n{document['text']}")
        for document in documents
    ]

    embeddings = normalise(embed_texts(texts))

    INDEX_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.save(
        INDEX_PATH,
        embeddings,
        allow_pickle=False,
    )

    metadata = {
        "embedding_model": EMBEDDING_MODEL,
        "document_hash": document_hash(),
        "documents": documents,
    }

    METADATA_PATH.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print("Vector index created successfully.")
    print(f"Documents: {len(documents)}")
    print(f"Embedding dimensions: {embeddings.shape[1]}")
    print(f"Index saved to: {INDEX_PATH}")


def top_k_indices(
    embeddings: np.ndarray,
    query: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    if k < 1:
        raise ValueError("k must be positive.")

    if embeddings.ndim != 2 or query.ndim != 1:
        raise ValueError("Invalid embedding dimensions.")

    if embeddings.shape[1] != len(query):
        raise ValueError("Embedding dimensions differ.")

    similarities = embeddings @ query

    indices = np.argsort(
        -similarities,
        kind="stable",
    )[:k]

    return indices, similarities[indices]


class Retriever:
    def __init__(self):
        metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))

        if metadata["document_hash"] != document_hash():
            raise ValueError("Knowledge base changed. Rebuild the index.")

        if metadata["embedding_model"] != EMBEDDING_MODEL:
            raise ValueError("Embedding model mismatch.")

        self.documents = metadata["documents"]

        self.embeddings = np.load(
            INDEX_PATH,
            allow_pickle=False,
        )

        if len(self.embeddings) != len(self.documents):
            raise ValueError("Index and metadata mismatch.")

    def search(
        self,
        question: str,
        k: int = 3,
    ) -> list[dict]:
        if not question.strip():
            raise ValueError("Question cannot be empty.")

        query = normalise(embed_texts([f"search_query: {question}"]))[0]

        indices, similarities = top_k_indices(
            self.embeddings,
            query,
            k,
        )

        return [
            {
                **self.documents[int(index)],
                "similarity": float(similarity),
            }
            for index, similarity in zip(
                indices,
                similarities,
                strict=True,
            )
        ]


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--build",
        action="store_true",
    )

    parser.add_argument("--query")

    args = parser.parse_args()

    if args.build:
        build_index()

    if args.query:
        retriever = Retriever()

        for document in retriever.search(args.query):
            print(
                f"{document['document_id']} | "
                f"{document['similarity']:.4f} | "
                f"{document['title']}"
            )


if __name__ == "__main__":
    main()
