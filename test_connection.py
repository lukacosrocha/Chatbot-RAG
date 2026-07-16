#!/usr/bin/env python3
"""
Connectivity test for the Bosch Model Farm (or OpenAI) API.

Tests:
  1. Environment variable validation
  2. One minimal Chat Completions call (generation)
  3. One minimal Embeddings call

Run:
    python test_connection.py
"""

import sys
import os

# ensure project root is on path
sys.path.insert(0, os.path.dirname(__file__))

from dotenv import load_dotenv
load_dotenv()


def _header(msg: str) -> None:
    print(f"\n{'─' * 60}")
    print(f"  {msg}")
    print(f"{'─' * 60}")


def check_env_vars() -> bool:
    """Validate that all required environment variables are set."""
    _header("1. Checking environment variables")

    provider = os.getenv("MODEL_PROVIDER", "bosch_model_farm")
    print(f"  MODEL_PROVIDER     = {provider}")

    ok = True

    if provider == "bosch_model_farm":
        required = {
            "MODEL_FARM_API_KEY": os.getenv("MODEL_FARM_API_KEY", ""),
            "MODEL_FARM_BASE_URL": os.getenv("MODEL_FARM_BASE_URL", ""),
            "MODEL_FARM_HEADER_NAME": os.getenv("MODEL_FARM_HEADER_NAME", ""),
        }
        for key, val in required.items():
            status = "✅" if val else "❌ MISSING"
            display_val = f"{val[:8]}…" if val and key == "MODEL_FARM_API_KEY" else val
            print(f"  {key:<25} = {display_val or '(empty)'} {status}")
            if not val:
                ok = False
    else:
        api_key = os.getenv("OPENAI_API_KEY", "")
        status = "✅" if api_key else "❌ MISSING"
        print(f"  OPENAI_API_KEY          = {'***' if api_key else '(empty)'} {status}")
        if not api_key:
            ok = False

    embedding_model = os.getenv("EMBEDDING_MODEL", "")
    gen_model = os.getenv("GENERATION_MODEL", "")
    print(f"  EMBEDDING_MODEL        = {embedding_model or '(default)'}")
    print(f"  GENERATION_MODEL       = {gen_model or '(default)'}")

    if ok:
        print("\n  ✅ All required variables are set.")
    else:
        print("\n  ❌ Some required variables are missing. Fix your .env file.")
    return ok


def test_generation() -> bool:
    """Test a minimal Chat Completions call."""
    _header("2. Testing generation (Chat Completions)")

    import httpx
    import openai
    from app.config import (
        MODEL_PROVIDER, MODEL_FARM_API_KEY, MODEL_FARM_BASE_URL,
        MODEL_FARM_HEADER_NAME, API_VERSION, PX_PROXY_URL,
        OPENAI_API_KEY, GENERATION_MODEL,
    )

    try:
        if MODEL_PROVIDER == "bosch_model_farm":
            client = openai.AzureOpenAI(
                api_key="bosch-farm",
                azure_endpoint=MODEL_FARM_BASE_URL,
                api_version=API_VERSION,
                default_headers={MODEL_FARM_HEADER_NAME: MODEL_FARM_API_KEY},
                http_client=httpx.Client(proxy=PX_PROXY_URL),
            )
            print(f"  Provider:  Bosch Model Farm (Azure OpenAI)")
            print(f"  Endpoint:  {MODEL_FARM_BASE_URL}")
            print(f"  API ver:   {API_VERSION}")
            print(f"  Header:    {MODEL_FARM_HEADER_NAME}")
        else:
            client = openai.OpenAI(api_key=OPENAI_API_KEY)
            print(f"  Provider:  OpenAI")

        print(f"  Model:     {GENERATION_MODEL}")
        print(f"  Sending:   'Say hello in one word.'")

        resp = client.chat.completions.create(
            model=GENERATION_MODEL,
            messages=[{"role": "user", "content": "Say hello in one word."}],
            max_tokens=10,
            temperature=0.0,
        )

        content = resp.choices[0].message.content or ""
        print(f"  Response:  \"{content.strip()}\"")
        print(f"\n  ✅ Generation test PASSED")
        return True

    except openai.AuthenticationError as exc:
        print(f"\n  ❌ AUTHENTICATION ERROR")
        print(f"     The API key or custom header is wrong.")
        print(f"     Check MODEL_FARM_API_KEY and MODEL_FARM_HEADER_NAME.")
        print(f"     Detail: {exc}")
        return False

    except openai.NotFoundError as exc:
        print(f"\n  ❌ MODEL NOT FOUND")
        print(f"     Model '{GENERATION_MODEL}' is not available at this endpoint.")
        print(f"     Check GENERATION_MODEL in your .env file.")
        print(f"     Detail: {exc}")
        return False

    except openai.APIConnectionError as exc:
        print(f"\n  ❌ CONNECTION ERROR")
        print(f"     Cannot reach the endpoint.")
        print(f"     Check MODEL_FARM_BASE_URL='{MODEL_FARM_BASE_URL}'.")
        print(f"     Are you connected to the Bosch network / VPN?")
        print(f"     Detail: {exc}")
        return False

    except Exception as exc:
        print(f"\n  ❌ UNEXPECTED ERROR: {type(exc).__name__}: {exc}")
        return False


def test_embedding() -> bool:
    """Test a minimal Embeddings call."""
    _header("3. Testing embeddings")

    import httpx
    import openai
    from app.config import (
        MODEL_PROVIDER, MODEL_FARM_API_KEY, MODEL_FARM_BASE_URL,
        MODEL_FARM_HEADER_NAME, API_VERSION, PX_PROXY_URL,
        OPENAI_API_KEY, EMBEDDING_MODEL,
    )

    try:
        if MODEL_PROVIDER == "bosch_model_farm":
            client = openai.AzureOpenAI(
                api_key="bosch-farm",
                azure_endpoint=MODEL_FARM_BASE_URL,
                api_version=API_VERSION,
                default_headers={MODEL_FARM_HEADER_NAME: MODEL_FARM_API_KEY},
                http_client=httpx.Client(proxy=PX_PROXY_URL),
            )
        else:
            client = openai.OpenAI(api_key=OPENAI_API_KEY)

        print(f"  Model:     {EMBEDDING_MODEL}")
        print(f"  Sending:   'test embedding'")

        resp = client.embeddings.create(
            model=EMBEDDING_MODEL,
            input="test embedding",
        )

        vector = resp.data[0].embedding
        print(f"  Dimension: {len(vector)}")
        print(f"  First 5:   {vector[:5]}")
        print(f"\n  ✅ Embedding test PASSED")
        return True

    except openai.AuthenticationError as exc:
        print(f"\n  ❌ AUTHENTICATION ERROR")
        print(f"     Check API key / header for embedding endpoint.")
        print(f"     Detail: {exc}")
        return False

    except openai.NotFoundError as exc:
        print(f"\n  ❌ MODEL NOT FOUND")
        print(f"     Model '{EMBEDDING_MODEL}' is not available at this endpoint.")
        print(f"     Check EMBEDDING_MODEL in your .env file.")
        print(f"     Detail: {exc}")
        return False

    except openai.APIConnectionError as exc:
        print(f"\n  ❌ CONNECTION ERROR")
        print(f"     Cannot reach the embedding endpoint.")
        print(f"     Check MODEL_FARM_BASE_URL and VPN connection.")
        print(f"     Detail: {exc}")
        return False

    except Exception as exc:
        print(f"\n  ❌ UNEXPECTED ERROR: {type(exc).__name__}: {exc}")
        return False


def main() -> None:
    print("=" * 60)
    print("  CDQ 0301 RAG Chatbot – Connectivity Test")
    print("=" * 60)

    env_ok = check_env_vars()
    if not env_ok:
        print("\n⛔ Fix the missing environment variables before testing API calls.")
        sys.exit(1)

    gen_ok = test_generation()
    emb_ok = test_embedding()

    _header("SUMMARY")
    print(f"  Environment variables:  {'✅' if env_ok else '❌'}")
    print(f"  Generation (LLM):       {'✅' if gen_ok else '❌'}")
    print(f"  Embeddings:             {'✅' if emb_ok else '❌'}")

    if gen_ok and emb_ok:
        print("\n  🎉 All connectivity tests PASSED. Ready to use the chatbot.")
        print("     Next steps:")
        print("       python main.py --ingest    # ingest documents")
        print("       python main.py --ui        # launch Streamlit UI")
    else:
        print("\n  ⚠️  Some tests FAILED. Check the errors above.")
        if not gen_ok:
            print("     - Generation failed: verify GENERATION_MODEL and API access")
        if not emb_ok:
            print("     - Embedding failed: verify EMBEDDING_MODEL and API access")
        sys.exit(1)


if __name__ == "__main__":
    main()
