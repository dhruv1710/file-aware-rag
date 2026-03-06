from __future__ import annotations

import os

from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode
from qdrant_client import QdrantClient, models


def _load_env() -> None:
    load_dotenv()


def get_google_api_key() -> str:
    _load_env()
    return os.getenv("GOOGLE_API_KEY") or os.getenv("GOOGLE_KEY") or ""


def get_dense_embedding_model() -> str:
    return os.getenv("GOOGLE_EMBEDDING_MODEL", "models/gemini-embedding-001")


def get_sparse_embedding_model() -> str:
    return os.getenv("QDRANT_SPARSE_MODEL", "Qdrant/bm25")


def get_qdrant_url() -> str:
    _load_env()
    return os.getenv("QDRANT_URL", "")


def get_qdrant_api_key() -> str:
    _load_env()
    return os.getenv("QDRANT_API_KEY", "")


def validate_required_config() -> tuple[bool, str]:
    google_key = get_google_api_key()
    qdrant_url = get_qdrant_url()
    qdrant_key = get_qdrant_api_key()

    if not google_key:
        return False, "Missing GOOGLE_KEY/GOOGLE_API_KEY in environment or .env."
    if not qdrant_url:
        return False, "Missing QDRANT_URL in environment or .env."
    if not qdrant_key:
        return False, "Missing QDRANT_API_KEY in environment or .env."
    return True, ""


def make_dense_embeddings() -> GoogleGenerativeAIEmbeddings:
    return GoogleGenerativeAIEmbeddings(
        model=get_dense_embedding_model(),
        google_api_key=get_google_api_key(),
    )


def make_sparse_embeddings() -> FastEmbedSparse:
    return FastEmbedSparse(model_name=get_sparse_embedding_model())


def make_qdrant_client() -> QdrantClient:
    return QdrantClient(url=get_qdrant_url(), api_key=get_qdrant_api_key())


def collection_exists(collection_name: str) -> bool:
    client = make_qdrant_client()
    collections = client.get_collections().collections
    return any(c.name == collection_name for c in collections)


def delete_collection_if_exists(collection_name: str) -> None:
    client = make_qdrant_client()
    collections = client.get_collections().collections
    if any(c.name == collection_name for c in collections):
        client.delete_collection(collection_name=collection_name)


def get_file_collection_name(chunk_collection_name: str) -> str:
    return f"{chunk_collection_name}_files"


def ensure_keyword_payload_index(collection_name: str, field_name: str) -> None:
    client = make_qdrant_client()
    client.create_payload_index(
        collection_name=collection_name,
        field_name=field_name,
        field_schema=models.PayloadSchemaType.KEYWORD,
        wait=True,
    )


def upsert_hybrid_documents(docs: list, collection_name: str) -> None:
    QdrantVectorStore.from_documents(
        docs,
        embedding=make_dense_embeddings(),
        sparse_embedding=make_sparse_embeddings(),
        url=get_qdrant_url(),
        api_key=get_qdrant_api_key(),
        collection_name=collection_name,
        retrieval_mode=RetrievalMode.HYBRID,
    )


def get_hybrid_vectorstore(collection_name: str) -> QdrantVectorStore:
    return QdrantVectorStore.from_existing_collection(
        embedding=make_dense_embeddings(),
        sparse_embedding=make_sparse_embeddings(),
        url=get_qdrant_url(),
        api_key=get_qdrant_api_key(),
        collection_name=collection_name,
        retrieval_mode=RetrievalMode.HYBRID,
    )
