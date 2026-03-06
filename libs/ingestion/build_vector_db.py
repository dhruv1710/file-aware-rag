from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

try:
    from ..constants import (
        DEFAULT_CHUNK_OVERLAP,
        DEFAULT_CHUNK_SIZE,
        DEFAULT_COLLECTION_NAME,
        DEFAULT_SOURCE_DIR,
    )
    from .qdrant_hybrid import (
        ensure_keyword_payload_index,
        get_file_collection_name,
        upsert_hybrid_documents,
        validate_required_config,
    )
except ImportError:
    from constants import (
        DEFAULT_CHUNK_OVERLAP,
        DEFAULT_CHUNK_SIZE,
        DEFAULT_COLLECTION_NAME,
        DEFAULT_SOURCE_DIR,
    )
    from qdrant_hybrid import (
        ensure_keyword_payload_index,
        get_file_collection_name,
        upsert_hybrid_documents,
        validate_required_config,
    )


def _to_display_path(path_str: str) -> str:
    path = Path(path_str).expanduser().resolve()
    try:
        return f"./{path.relative_to(Path.cwd())}"
    except ValueError:
        return str(path)


def _make_file_id(file_path: str) -> str:
    return hashlib.sha1(file_path.encode("utf-8")).hexdigest()[:16]


def _build_file_summary(file_path: str, content: str) -> str:
    filename = Path(file_path).name
    non_empty_lines = [line.strip() for line in content.splitlines() if line.strip()]
    preview = ", ".join(non_empty_lines[:3])[:220]

    words = re.findall(r"[a-zA-Z][a-zA-Z0-9_-]{2,}", content.lower())
    stop_words = {
        "and",
        "the",
        "with",
        "for",
        "that",
        "this",
        "from",
        "list",
        "items",
    }
    freq: dict[str, int] = {}
    for word in words:
        if word in stop_words:
            continue
        freq[word] = freq.get(word, 0) + 1
    top_terms = ", ".join(
        term
        for term, _ in sorted(freq.items(), key=lambda item: (-item[1], item[0]))[:10]
    )

    return (
        f"File: {filename}\n"
        f"Path: {file_path}\n"
        f"Summary: {preview or 'Text notes and list content.'}\n"
        f"Key terms: {top_terms or 'n/a'}"
    )


def build_vector_db(
    source_dir: Path,
    collection_name: str,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> int:
    loader = DirectoryLoader(
        str(source_dir),
        glob="**/*",
        recursive=True,
        show_progress=True,
        use_multithreading=True,
        silent_errors=True,
        loader_cls=TextLoader,
        loader_kwargs={"autodetect_encoding": True},
    )
    docs = loader.load()

    if not docs:
        print(f"No readable text files found in: {source_dir}")
        return 1

    file_docs: list[Document] = []
    for doc in docs:
        source = doc.metadata.get("source")
        if source:
            file_path = _to_display_path(source)
            file_id = _make_file_id(file_path)
            doc.metadata["file_path"] = file_path
            doc.metadata["file_id"] = file_id

            file_docs.append(
                Document(
                    page_content=_build_file_summary(file_path, doc.page_content),
                    metadata={
                        "file_id": file_id,
                        "file_path": file_path,
                        "source": source,
                    },
                )
            )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(docs)
    chunk_indices_by_file: dict[str, int] = {}
    for idx, chunk in enumerate(chunks):
        source = chunk.metadata.get("source")
        if source and "file_path" not in chunk.metadata:
            chunk.metadata["file_path"] = _to_display_path(source)
        file_path = chunk.metadata.get("file_path", "")
        file_id = chunk.metadata.get("file_id") or _make_file_id(file_path)
        chunk.metadata["file_id"] = file_id
        chunk_idx = chunk_indices_by_file.get(file_id, 0)
        chunk_indices_by_file[file_id] = chunk_idx + 1
        chunk.metadata["chunk_index"] = chunk_idx
        chunk.metadata["global_chunk_index"] = idx

    ok, message = validate_required_config()
    if not ok:
        print(message)
        return 1

    file_collection = get_file_collection_name(collection_name)
    upsert_hybrid_documents(file_docs, collection_name=file_collection)
    upsert_hybrid_documents(chunks, collection_name=collection_name)
    ensure_keyword_payload_index(file_collection, "metadata.file_path")
    ensure_keyword_payload_index(file_collection, "metadata.file_id")
    ensure_keyword_payload_index(collection_name, "metadata.file_path")
    ensure_keyword_payload_index(collection_name, "metadata.file_id")

    print(
        f"Indexed {len(docs)} documents into {len(file_docs)} file records and {len(chunks)} chunks."
    )
    print(f"Hybrid vectors upserted to Qdrant file collection: {file_collection}")
    print(f"Hybrid vectors upserted to Qdrant collection: {collection_name}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Load a directory and persist a vector database to disk."
    )
    parser.add_argument(
        "source_dir",
        nargs="?",
        default=DEFAULT_SOURCE_DIR,
        help=f"Directory containing files to index (default: {DEFAULT_SOURCE_DIR})",
    )
    parser.add_argument(
        "--collection",
        default=DEFAULT_COLLECTION_NAME,
        help=f"Qdrant collection name (default: {DEFAULT_COLLECTION_NAME})",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help=f"Chunk size for split (default: {DEFAULT_CHUNK_SIZE})",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=DEFAULT_CHUNK_OVERLAP,
        help=f"Chunk overlap for split (default: {DEFAULT_CHUNK_OVERLAP})",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source_dir = Path(args.source_dir).expanduser().resolve()
    if not source_dir.exists() or not source_dir.is_dir():
        print(f"Source directory does not exist or is not a directory: {source_dir}")
        return 1

    return build_vector_db(
        source_dir,
        args.collection,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )


if __name__ == "__main__":
    raise SystemExit(main())
