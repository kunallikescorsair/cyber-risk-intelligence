import numpy as np
import requests

BASE_URL = "http://127.0.0.1:11434"

EMBEDDING_MODEL = "nomic-embed-text:v1.5"
GENERATION_MODEL = "qwen2.5:3b"


def embed_texts(
    texts: list[str],
    model: str = EMBEDDING_MODEL,
) -> np.ndarray:
    response = requests.post(
        f"{BASE_URL}/api/embed",
        json={
            "model": model,
            "input": texts,
            "truncate": False,
        },
        timeout=120,
    )

    response.raise_for_status()

    embeddings = np.asarray(
        response.json()["embeddings"],
        dtype=np.float32,
    )

    if (
        embeddings.ndim != 2
        or len(embeddings) != len(texts)
        or not np.isfinite(embeddings).all()
    ):
        raise ValueError("Invalid embeddings received.")

    return embeddings


def generate_response(
    messages: list[dict],
    schema: dict,
    model: str = GENERATION_MODEL,
) -> str:
    response = requests.post(
        f"{BASE_URL}/api/chat",
        json={
            "model": model,
            "messages": messages,
            "format": schema,
            "stream": False,
            "options": {
                "temperature": 0,
                "seed": 42,
                "num_ctx": 4096,
                "num_predict": 768,
            },
        },
        timeout=180,
    )

    response.raise_for_status()

    payload = response.json()

    if payload.get("done_reason") == "length":
        raise ValueError("Generated response was truncated.")

    return payload["message"]["content"]
