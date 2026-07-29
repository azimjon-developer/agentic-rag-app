"""Qdrant vector store.

QDRANT_URL blank -> embedded local mode (files under ./qdrant_data, no server).
QDRANT_URL set   -> remote Qdrant (e.g. Qdrant Cloud free tier), with QDRANT_API_KEY.
"""

import os
from functools import lru_cache

from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams

from .config import collection_name, embedding_dim, get_embeddings


@lru_cache(maxsize=1)
def get_client() -> QdrantClient:
    url = os.getenv("QDRANT_URL", "").strip()
    if url:
        return QdrantClient(url=url, api_key=os.getenv("QDRANT_API_KEY") or None)
    return QdrantClient(path=os.getenv("QDRANT_PATH", "./qdrant_data"))


def _ensure_collection(client: QdrantClient) -> None:
    name = collection_name()
    if not client.collection_exists(name):
        client.create_collection(
            collection_name=name,
            vectors_config=VectorParams(size=embedding_dim(), distance=Distance.COSINE),
        )


@lru_cache(maxsize=1)
def get_vectorstore() -> QdrantVectorStore:
    client = get_client()
    _ensure_collection(client)
    return QdrantVectorStore(
        client=client,
        collection_name=collection_name(),
        embedding=get_embeddings(),
    )


def get_retriever(k: int = 4):
    """Step 4 of the guide: top-K retriever over the vector store."""
    return get_vectorstore().as_retriever(search_kwargs={"k": k})
