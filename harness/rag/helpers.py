"""Shared helpers for the RAG subsystem.

Centralises the NVIDIA embedding API call so both the indexer (passage
mode) and the recall tool (query mode) use exactly the same HTTP logic.

The nemotron-3-embed-1b model requires an ``input_type`` parameter:
- ``"passage"``  — use when embedding corpus chunks during indexing.
- ``"query"``    — use when embedding a user query at retrieval time.
Using the wrong type causes large drops in retrieval accuracy, so the
helpers are split into two clearly-named functions rather than a single
function with a default argument that could easily be called incorrectly.
"""

import os
import requests

from harness.config import NVIDIA_EMBED_MODEL, NVIDIA_EMBED_URL


def _embed(texts: list[str], input_type: str) -> list[list[float]]:
    """POST a batch of texts to the NVIDIA embeddings endpoint.

    Args:
        texts:      Non-empty list of strings to embed.
        input_type: ``"passage"`` (indexing) or ``"query"`` (retrieval).

    Returns:
        A list of embedding vectors, one per input string, in the same order.

    Raises:
        RuntimeError: if ``NVIDIA_EMBED_API_KEY`` is unset, the request
            fails, or the response shape is unexpected.
    """
    api_key = os.environ.get("NVIDIA_EMBED_API_KEY")
    if not api_key:
        raise RuntimeError(
            "NVIDIA_EMBED_API_KEY is not set in the environment. "
            "Export it before running the indexer or recall tool."
        )

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": NVIDIA_EMBED_MODEL,
        "input": texts,
        "input_type": input_type,
        "encoding_format": "float",
    }

    response = requests.post(NVIDIA_EMBED_URL, json=payload, headers=headers)

    if not response.ok:
        raise RuntimeError(
            f"NVIDIA embeddings API returned {response.status_code}: "
            f"{response.text}"
        )

    data = response.json()

    # The OpenAI-compatible response shape is:
    # { "data": [ { "index": 0, "embedding": [...] }, ... ] }
    try:
        # Sort by index to guarantee order matches the input list.
        items = sorted(data["data"], key=lambda x: x["index"])
        return [item["embedding"] for item in items]
    except (KeyError, TypeError) as exc:
        raise RuntimeError(
            f"Unexpected response shape from NVIDIA embeddings API: {exc}. "
            f"Raw response: {data}"
        ) from exc


def embed_passages(texts: list[str]) -> list[list[float]]:
    """Embed corpus chunks for indexing (``input_type="passage"``).

    Use this when building the ChromaDB index.  Passage embeddings are
    optimised for being retrieved — pairing them with query embeddings
    from :func:`embed_query` maximises retrieval accuracy.

    Args:
        texts: List of text chunks to embed.

    Returns:
        List of embedding vectors, one per chunk.
    """
    return _embed(texts, input_type="passage")


def embed_query(text: str) -> list[float]:
    """Embed a single user query for retrieval (``input_type="query"``).

    Use this at retrieval time in the recall tool.  Query embeddings are
    optimised for finding the nearest passage embeddings.

    Args:
        text: The query string.

    Returns:
        A single embedding vector.
    """
    return _embed([text], input_type="query")[0]
