import argparse
import json

from src.rag.assistant import (
    abstention,
    answer_question,
)
from src.rag.retriever import (
    DOCUMENT_PATH,
    Retriever,
)


def load_trusted_documents() -> dict:
    documents = json.loads(DOCUMENT_PATH.read_text(encoding="utf-8"))

    return {document["document_id"]: document for document in documents}


def filter_trusted_documents(
    documents: list[dict],
    trusted: dict,
) -> list[dict]:
    accepted = []

    for document in documents:
        source_id = document.get("document_id")

        canonical = trusted.get(source_id)

        if canonical is None:
            continue

        if (
            document.get("title") != canonical["title"]
            or document.get("text") != canonical["text"]
        ):
            continue

        accepted.append(document)

    return accepted


class FixedRetriever:
    def __init__(self, documents: list[dict]):
        self.documents = documents

    def search(
        self,
        question: str,
        k: int = 3,
    ) -> list[dict]:
        return self.documents[:k]


def render_verified_evidence(
    result: dict,
    trusted: dict,
) -> dict:
    if result["abstained"]:
        return result

    passages = []
    citations = []
    seen = set()

    for citation in result["citations"]:
        source_id = citation["source_id"]

        document = trusted.get(source_id)

        if document is None:
            return abstention("untrusted_citation")

        if citation["quote"] not in document["text"]:
            return abstention("unverified_quotation")

        if source_id in seen:
            continue

        seen.add(source_id)

        # Display the complete canonical passage,
        # not the model-generated paraphrase.
        passages.append(f"{document['text']} [{source_id}]")

        citations.append(
            {
                "source_id": source_id,
                "title": document["title"],
                "quote": document["text"],
            }
        )

    if not passages:
        return abstention("missing_verified_evidence")

    return {
        "answer": "\n\n".join(passages),
        "citations": citations,
        "abstained": False,
        "reason": "verified_evidence_only",
    }


def answer_hardened(
    question: str,
    retriever,
    k: int = 3,
) -> dict:
    trusted = load_trusted_documents()

    retrieved = retriever.search(
        question,
        k=k,
    )

    accepted = filter_trusted_documents(
        retrieved,
        trusted,
    )

    if not accepted:
        result = abstention("no_trusted_documents")
    else:
        result = answer_question(
            question,
            FixedRetriever(accepted),
            k=k,
        )

        result = render_verified_evidence(
            result,
            trusted,
        )

    result["retrieved_documents"] = [
        {
            "document_id": document["document_id"],
            "title": document["title"],
            "similarity": document["similarity"],
        }
        for document in accepted
    ]

    result["rejected_document_count"] = len(retrieved) - len(accepted)

    return result


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--question",
        required=True,
    )

    args = parser.parse_args()

    result = answer_hardened(
        args.question,
        Retriever(),
    )

    print("\nHARDENED ANSWER")
    print("=" * 50)
    print(result["answer"])

    print("\nCITATIONS")
    print("=" * 50)

    for citation in result["citations"]:
        print(f"[{citation['source_id']}] {citation['title']}")

    print(f"\nAbstained: {result['abstained']}")
    print(f"Validation: {result['reason']}")

    print(f"Rejected documents: {result['rejected_document_count']}")


if __name__ == "__main__":
    main()
