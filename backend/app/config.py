"""Provider auto-detection and shared model factories.

The guide's rule: one key is enough. If OPENAI_API_KEY is set we use OpenAI;
otherwise if GOOGLE_API_KEY is set we use Gemini (free tier, no card).
Embeddings and the collection name follow the provider so vector dimensions
never clash (OpenAI text-embedding-3-small = 1536, Gemini text-embedding-004 = 768).
"""

import os
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()


def provider() -> str:
    if os.getenv("OPENAI_API_KEY"):
        return "openai"
    if os.getenv("GOOGLE_API_KEY"):
        return "google"
    raise RuntimeError(
        "No model provider configured. Set OPENAI_API_KEY or GOOGLE_API_KEY in .env "
        "(free Gemini key: https://aistudio.google.com/apikey)"
    )


@lru_cache(maxsize=1)
def get_llm(temperature: float = 0.0):
    """Chat model used for generation and (with structured output) for grading."""
    if provider() == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
                          temperature=temperature)
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(model=os.getenv("GOOGLE_CHAT_MODEL", "gemini-2.0-flash"),
                                  temperature=temperature)


@lru_cache(maxsize=1)
def get_vision_llm():
    """Vision-capable model for captioning images found inside PDFs."""
    # Both default chat models above are multimodal, so reuse the factory.
    return get_llm()


@lru_cache(maxsize=1)
def get_embeddings():
    if provider() == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model="text-embedding-3-small")  # dim 1536
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    return GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")  # dim 768


def collection_name() -> str:
    """Separate collection per provider so embedding dimensions always match."""
    return f"rag_docs_{provider()}"


def embedding_dim() -> int:
    return 1536 if provider() == "openai" else 768
