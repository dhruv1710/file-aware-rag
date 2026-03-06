from __future__ import annotations

import argparse
import json

from qdrant_client import models

try:
    from ..constants import (
        DEFAULT_CHUNK_SCORE_THRESHOLD,
        DEFAULT_COLLECTION_NAME,
        DEFAULT_FILE_SCORE_THRESHOLD,
    )
    from .qdrant_hybrid import (
        get_file_collection_name,
        get_hybrid_vectorstore,
        validate_required_config,
    )
except ImportError:
    from constants import (
        DEFAULT_CHUNK_SCORE_THRESHOLD,
        DEFAULT_COLLECTION_NAME,
        DEFAULT_FILE_SCORE_THRESHOLD,
    )
    from qdrant_hybrid import (
        get_file_collection_name,
        get_hybrid_vectorstore,
        validate_required_config,
    )


def _filter_by_score(results: list[tuple], min_score: float) -> list[tuple]:
    return [item for item in results if float(item[1]) >= min_score]


def _extract_result(doc, score: float) -> dict[str, str | float]:
    return {
        "chunk": doc.page_content,
        "file_id": doc.metadata.get("file_id") or "",
        "file_path": doc.metadata.get("file_path") or doc.metadata.get("source") or "",
        "score": float(score),
    }


def query_chunks(
    query: str,
    collection_name: str,
    *,
    file_collection_name: str | None = None,
    k_files: int = 1,
    k_chunks: int = 4,
    file_score_threshold: float = DEFAULT_FILE_SCORE_THRESHOLD,
    chunk_score_threshold: float = DEFAULT_CHUNK_SCORE_THRESHOLD,
) -> dict[str, list[dict[str, str | float]]]:
    ok, message = validate_required_config()
    if not ok:
        raise ValueError(message)

    file_collection = file_collection_name or get_file_collection_name(collection_name)
    file_store = get_hybrid_vectorstore(collection_name=file_collection)
    file_results = file_store.similarity_search_with_score(query, k=k_files)
    filtered_file_results = _filter_by_score(file_results, file_score_threshold)
    selected_files: list[dict[str, str | float]] = [
        {
            "file_id": doc.metadata.get("file_id") or "",
            "file_path": doc.metadata.get("file_path")
            or doc.metadata.get("source")
            or "",
            "score": float(score),
            "summary": doc.page_content,
        }
        for doc, score in filtered_file_results
    ]

    if not selected_files:
        return {"files": [], "chunks": []}

    file_paths = [
        str(item["file_path"]) for item in selected_files if item["file_path"]
    ]
    path_conditions = [
        models.FieldCondition(
            key="metadata.file_path",
            match=models.MatchValue(value=file_path),
        )
        for file_path in file_paths
    ]
    chunk_filter = models.Filter(should=path_conditions) if path_conditions else None

    chunk_store = get_hybrid_vectorstore(collection_name=collection_name)
    chunk_results = chunk_store.similarity_search_with_score(
        query,
        k=k_chunks,
        filter=chunk_filter,
    )
    filtered_chunk_results = _filter_by_score(chunk_results, chunk_score_threshold)

    chunks = [_extract_result(doc, score) for doc, score in filtered_chunk_results]
    return {"files": selected_files, "chunks": chunks}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Query persisted vector DB and return chunks with source file path."
    )
    parser.add_argument("query", help="Query string")
    parser.add_argument(
        "--collection",
        default=DEFAULT_COLLECTION_NAME,
        help=f"Qdrant collection name (default: {DEFAULT_COLLECTION_NAME})",
    )
    parser.add_argument(
        "--k-files",
        type=int,
        default=1,
        help="Number of files to retrieve in file stage (default: 1)",
    )
    parser.add_argument(
        "--k-chunks",
        type=int,
        default=4,
        help="Number of chunks to return after file filtering (default: 4)",
    )
    parser.add_argument(
        "--file-score-threshold",
        type=float,
        default=DEFAULT_FILE_SCORE_THRESHOLD,
        help=f"Minimum file-stage score to keep (default: {DEFAULT_FILE_SCORE_THRESHOLD})",
    )
    parser.add_argument(
        "--chunk-score-threshold",
        type=float,
        default=DEFAULT_CHUNK_SCORE_THRESHOLD,
        help=f"Minimum chunk-stage score to keep (default: {DEFAULT_CHUNK_SCORE_THRESHOLD})",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    data = query_chunks(
        query=args.query,
        collection_name=args.collection,
        k_files=args.k_files,
        k_chunks=args.k_chunks,
        file_score_threshold=args.file_score_threshold,
        chunk_score_threshold=args.chunk_score_threshold,
    )
    print(json.dumps(data, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
