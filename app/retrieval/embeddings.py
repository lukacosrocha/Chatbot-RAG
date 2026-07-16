"""
Embeddings wrapper – supports Bosch Model Farm and public OpenAI.

Batches texts to respect API limits and returns float vectors.
The provider is selected via MODEL_PROVIDER in the environment.
"""

from typing import List

import httpx
import openai

from app.config import (
    MODEL_PROVIDER,
    MODEL_FARM_API_KEY,
    MODEL_FARM_BASE_URL,
    MODEL_FARM_HEADER_NAME,
    API_VERSION,
    PX_PROXY_URL,
    OPENAI_API_KEY,
    EMBEDDING_MODEL,
)
from app.logger import logger

_client = None


def _get_client() -> openai.OpenAI:
    """Initialise the OpenAI-compatible client for the configured provider."""
    global _client
    if _client is not None:
        return _client

    if MODEL_PROVIDER == "bosch_model_farm":
        if not MODEL_FARM_API_KEY:
            raise RuntimeError(
                "MODEL_FARM_API_KEY is not set. "
                "Add it to your .env file to use the Bosch Model Farm."
            )
        logger.info(
            f"Embedding provider: Bosch Model Farm | base_url={MODEL_FARM_BASE_URL} | "
            f"model={EMBEDDING_MODEL}"
        )
        _client = openai.AzureOpenAI(
            api_key="bosch-farm",
            azure_endpoint=MODEL_FARM_BASE_URL,
            api_version=API_VERSION,
            default_headers={
                MODEL_FARM_HEADER_NAME: MODEL_FARM_API_KEY,
            },
            http_client=httpx.Client(proxy=PX_PROXY_URL),
        )
    else:
        if not OPENAI_API_KEY:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. "
                "Add it to your .env file to use the public OpenAI API."
            )
        logger.info(f"Embedding provider: OpenAI | model={EMBEDDING_MODEL}")
        _client = openai.OpenAI(api_key=OPENAI_API_KEY)

    return _client


def get_embedding(text: str) -> List[float]:
    """Embed a single text string."""
    client = _get_client()
    try:
        resp = client.embeddings.create(model=EMBEDDING_MODEL, input=text)
        return resp.data[0].embedding
    except openai.AuthenticationError as exc:
        raise RuntimeError(
            f"Embedding auth failed – check API key / header: {exc}"
        ) from exc
    except openai.NotFoundError as exc:
        raise RuntimeError(
            f"Embedding model not found – check EMBEDDING_MODEL='{EMBEDDING_MODEL}' "
            f"and MODEL_FARM_BASE_URL: {exc}"
        ) from exc
    except openai.APIConnectionError as exc:
        raise RuntimeError(
            f"Cannot reach embedding endpoint – check MODEL_FARM_BASE_URL='{MODEL_FARM_BASE_URL}': {exc}"
        ) from exc


def get_embeddings_batch(
    texts: List[str], batch_size: int = 64
) -> List[List[float]]:
    """Embed a list of texts in batches."""
    client = _get_client()
    all_embeddings: List[List[float]] = []

    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        resp = client.embeddings.create(model=EMBEDDING_MODEL, input=batch)
        batch_embs = [d.embedding for d in sorted(resp.data, key=lambda x: x.index)]
        all_embeddings.extend(batch_embs)

    logger.debug(f"Embedded {len(texts)} text(s) via {EMBEDDING_MODEL}")
    return all_embeddings
