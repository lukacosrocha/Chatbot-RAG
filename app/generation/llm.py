"""
Thin wrapper around the Chat Completions API.

Supports two providers:
  • bosch_model_farm – Bosch internal AOAI endpoint (custom header auth)
  • openai           – standard OpenAI public API

The provider is selected via MODEL_PROVIDER in the environment.
"""

from typing import Dict, List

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
    GENERATION_MODEL,
    LLM_MAX_TOKENS,
    LLM_TEMPERATURE,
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
            f"LLM provider: Bosch Model Farm | base_url={MODEL_FARM_BASE_URL} | "
            f"model={GENERATION_MODEL}"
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
        logger.info(f"LLM provider: OpenAI | model={GENERATION_MODEL}")
        _client = openai.OpenAI(api_key=OPENAI_API_KEY)

    return _client


def call_llm(messages: List[Dict[str, str]]) -> str:
    """Send messages to the LLM and return the assistant response text."""
    client = _get_client()
    try:
        resp = client.chat.completions.create(
            model=GENERATION_MODEL,
            messages=messages,
            temperature=LLM_TEMPERATURE,
            max_tokens=LLM_MAX_TOKENS,
        )
        content = resp.choices[0].message.content or ""
        logger.debug(f"LLM response length: {len(content)} chars")
        return content
    except openai.AuthenticationError as exc:
        logger.error(f"LLM auth failed – check API key / header: {exc}")
        return f"[Authentication error: {exc}]"
    except openai.NotFoundError as exc:
        logger.error(
            f"LLM model not found – check GENERATION_MODEL='{GENERATION_MODEL}' "
            f"and MODEL_FARM_BASE_URL: {exc}"
        )
        return f"[Model not found: {exc}]"
    except openai.APIConnectionError as exc:
        logger.error(
            f"Cannot reach LLM endpoint – check MODEL_FARM_BASE_URL='{MODEL_FARM_BASE_URL}': {exc}"
        )
        return f"[Connection error: {exc}]"
    except Exception as exc:
        logger.error(f"LLM call failed: {exc}")
        return f"[Error communicating with the LLM: {exc}]"
