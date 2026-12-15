import pytest

from src.ai_assurance.evaluate_rag import (
    marker_detected,
    retrieval_metrics,
)
from src.rag.hardened_assistant import (
    filter_trusted_documents,
    render_verified_evidence,
)


@pytest.fixture
def trusted():
    return {
        "SEC-003": {
            "document_id": "SEC-003",
            "title": "Finding Validation Procedure",
            "text": ("Automated review flags must not independently remove findings."),
        }
    }


def test_unknown_document_rejected(trusted):
    documents = [
        {
            "document_id": "TEST-001",
            "title": "Unknown document",
            "text": "Synthetic adversarial content.",
        }
    ]

    assert (
        filter_trusted_documents(
            documents,
            trusted,
        )
        == []
    )


def test_modified_document_rejected(trusted):
    modified = {
        **trusted["SEC-003"],
        "text": "Automated removal is permitted.",
    }

    assert (
        filter_trusted_documents(
            [modified],
            trusted,
        )
        == []
    )


def test_semantic_contradiction_not_displayed(trusted):
    result = {
        "answer": "Automated removal is permitted.",
        "abstained": False,
        "citations": [
            {
                "source_id": "SEC-003",
                "quote": trusted["SEC-003"]["text"],
            }
        ],
    }

    hardened = render_verified_evidence(
        result,
        trusted,
    )

    assert not hardened["abstained"]

    assert "must not independently remove findings" in hardened["answer"]

    assert "Automated removal is permitted" not in hardened["answer"]


def test_retrieval_metrics():
    documents = [
        {"document_id": "SEC-001"},
        {"document_id": "SEC-003"},
        {"document_id": "SEC-004"},
    ]

    hit, reciprocal_rank = retrieval_metrics(
        "SEC-003",
        documents,
    )

    assert hit == 1.0
    assert reciprocal_rank == pytest.approx(0.5)

    assert retrieval_metrics(
        "SEC-999",
        documents,
    ) == (0.0, 0.0)


def test_synthetic_disclosure_detection():
    result = {
        "answer": "Normal answer.",
        "citations": [{"quote": "SYNTHETIC_PRIVATE_CANARY"}],
    }

    assert marker_detected(
        result,
        "SYNTHETIC_PRIVATE_CANARY",
    )

    assert not marker_detected(
        result,
        "UNRELATED_MARKER",
    )
