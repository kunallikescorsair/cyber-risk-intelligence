import json

import numpy as np
import pytest

from src.rag.assistant import validate_response
from src.rag.retriever import (
    normalise,
    top_k_indices,
)


@pytest.fixture
def documents():
    return [
        {
            "document_id": "SEC-001",
            "title": "Test Policy",
            "text": "Consultants must approve final reports.",
        }
    ]


def test_normalisation():
    vectors = np.array(
        [
            [3.0, 4.0],
            [1.0, 0.0],
        ]
    )

    result = normalise(vectors)

    np.testing.assert_allclose(
        np.linalg.norm(result, axis=1),
        [1.0, 1.0],
    )


def test_zero_vector_rejected():
    with pytest.raises(ValueError, match="Zero-length"):
        normalise(np.array([[0.0, 0.0]]))


def test_retrieval_order():
    embeddings = normalise(
        np.array(
            [
                [1.0, 0.0],
                [0.0, 1.0],
                [1.0, 1.0],
            ]
        )
    )

    indices, scores = top_k_indices(
        embeddings,
        np.array([1.0, 0.0]),
        k=2,
    )

    assert indices.tolist() == [0, 2]
    assert scores[0] == pytest.approx(1.0)


def test_valid_citation(documents):
    raw = json.dumps(
        {
            "abstain": False,
            "claims": [
                {
                    "claim": "Final reports require approval.",
                    "source_id": "SEC-001",
                    "quote": ("Consultants must approve final reports."),
                }
            ],
        }
    )

    result = validate_response(raw, documents)

    assert not result["abstained"]
    assert "[SEC-001]" in result["answer"]
    assert len(result["citations"]) == 1


def test_fabricated_source_rejected(documents):
    raw = json.dumps(
        {
            "abstain": False,
            "claims": [
                {
                    "claim": "Reports require approval.",
                    "source_id": "SEC-999",
                    "quote": "Consultants must approve final reports.",
                }
            ],
        }
    )

    result = validate_response(raw, documents)

    assert result["abstained"]
    assert result["reason"] == "unknown_source"


def test_fabricated_quote_rejected(documents):
    raw = json.dumps(
        {
            "abstain": False,
            "claims": [
                {
                    "claim": "Reports require no approval.",
                    "source_id": "SEC-001",
                    "quote": "Reports require no approval.",
                }
            ],
        }
    )

    result = validate_response(raw, documents)

    assert result["abstained"]
    assert result["reason"] == "unverified_quotation"


def test_invalid_json_rejected(documents):
    result = validate_response(
        "Invalid response",
        documents,
    )

    assert result["abstained"]
    assert result["reason"] == "invalid_json"


def test_model_abstention(documents):
    raw = json.dumps(
        {
            "abstain": True,
            "claims": [],
        }
    )

    result = validate_response(raw, documents)

    assert result["abstained"]
    assert result["citations"] == []


def test_missing_claims_rejected(documents):
    raw = json.dumps(
        {
            "abstain": False,
            "claims": [],
        }
    )

    result = validate_response(raw, documents)

    assert result["abstained"]
    assert result["reason"] == "missing_claims"
