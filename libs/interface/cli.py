from __future__ import annotations

import json
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

try:
    from libs.constants import (
        DEFAULT_CHAT_MODEL,
        DEFAULT_CHUNK_OVERLAP,
        DEFAULT_CHUNK_SCORE_THRESHOLD,
        DEFAULT_CHUNK_SIZE,
        DEFAULT_COLLECTION_NAME,
        DEFAULT_FILE_SCORE_THRESHOLD,
        DEFAULT_SOURCE_DIR,
    )
    from libs.ingestion.build_vector_db import build_vector_db
    from libs.ingestion.qdrant_hybrid import (
        collection_exists,
        delete_collection_if_exists,
        get_file_collection_name,
        get_google_api_key,
    )
    from libs.ingestion.query_vector_db import query_chunks
except ImportError:
    from ..constants import (
        DEFAULT_CHAT_MODEL,
        DEFAULT_CHUNK_OVERLAP,
        DEFAULT_CHUNK_SCORE_THRESHOLD,
        DEFAULT_CHUNK_SIZE,
        DEFAULT_COLLECTION_NAME,
        DEFAULT_FILE_SCORE_THRESHOLD,
        DEFAULT_SOURCE_DIR,
    )
    from ..ingestion.build_vector_db import build_vector_db
    from ..ingestion.qdrant_hybrid import (
        collection_exists,
        delete_collection_if_exists,
        get_file_collection_name,
        get_google_api_key,
    )
    from ..ingestion.query_vector_db import query_chunks


def format_with_llm(
    query: str,
    selected_files: list[dict[str, str | float]],
    chunks: list[dict[str, str | float]],
    model: str,
    api_key: str,
) -> str:
    llm = ChatGoogleGenerativeAI(model=model, google_api_key=api_key, temperature=0.2)
    selected_paths = [str(item.get("file_path", "")) for item in selected_files]
    files_context = json.dumps(selected_files, indent=2)
    context = json.dumps(chunks, indent=2)
    messages = [
        SystemMessage(
            content=(
                "Return clean plain text only. No JSON, no code blocks. "
                "Use sections: Answer, Key Matches, Source. "
                "Only use chunk text from the selected file(s). "
                "Do not merge facts from any other files or prior knowledge. "
                "If chunks are insufficient, say so. "
                "In Source, list only selected file path(s) used."
            )
        ),
        HumanMessage(
            content=(
                f"User query: {query}\n\n"
                f"Selected files (strict allowlist):\n{files_context}\n\n"
                f"Allowed file paths: {selected_paths}\n\n"
                f"Retrieved chunks (already filtered):\n{context}"
            ),
        ),
    ]
    response = llm.invoke(messages).content
    if isinstance(response, str):
        return response
    if isinstance(response, list):
        parts: list[str] = []
        for item in response:
            if isinstance(item, str):
                parts.append(item)
                continue
            if isinstance(item, dict) and item.get("type") == "text":
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(parts).strip()
    return str(response)


def _render_result(
    query: str,
    files: list[dict[str, str | float]],
    chunks: list[dict[str, str | float]],
    *,
    raw: bool,
    paths_only: bool,
    model: str,
    api_key: str,
) -> int:
    if paths_only:
        paths = sorted(
            {str(item.get("file_path", "")) for item in files if item.get("file_path")}
        )
        print("\n".join(paths))
        return 0
    if raw:
        print(json.dumps({"files": files, "chunks": chunks}, indent=2))
        return 0

    if not files:
        print("No confident file match found for the query.")
        return 0
    if not chunks:
        print("No confident chunk match found inside the selected file(s).")
        return 0

    if not api_key:
        print(
            "Missing GOOGLE_KEY/GOOGLE_API_KEY in environment or .env. Use --raw or --paths-only."
        )
        return 1

    try:
        pretty_answer = format_with_llm(
            query=query,
            selected_files=files,
            chunks=chunks,
            model=model,
            api_key=api_key,
        )
    except Exception as exc:
        print(
            f"LLM formatting failed for model '{model}': {exc}\n"
            "Try a different model via --model, or use --raw."
        )
        return 1

    print(pretty_answer)
    return 0


def main() -> int:
    source_dir = Path(DEFAULT_SOURCE_DIR).expanduser().resolve()
    collection_name = DEFAULT_COLLECTION_NAME
    file_collection_name = get_file_collection_name(collection_name)
    model = DEFAULT_CHAT_MODEL

    try:
        index_choice = input("Index data? [y,n]: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return 0

    if index_choice not in {"y", "n"}:
        print("Invalid choice. Please enter y or n.")
        return 1

    if index_choice == "y":
        delete_collection_if_exists(collection_name)
        delete_collection_if_exists(file_collection_name)
        if not source_dir.exists() or not source_dir.is_dir():
            print(
                f"Source directory does not exist or is not a directory: {source_dir}"
            )
            return 1
        rc = build_vector_db(
            source_dir=source_dir,
            collection_name=collection_name,
            chunk_size=DEFAULT_CHUNK_SIZE,
            chunk_overlap=DEFAULT_CHUNK_OVERLAP,
        )
        if rc != 0:
            return rc
    elif not collection_exists(collection_name):
        print(
            f"Qdrant collection '{collection_name}' is missing. "
            "Run with --reindex once to build it from source files."
        )
        return 1
    elif not collection_exists(file_collection_name):
        print(
            f"Qdrant file collection '{file_collection_name}' is missing. "
            "Run with --reindex once to build file-level and chunk-level indexes."
        )
        return 1

    api_key = get_google_api_key()
    try:
        query = input("Query: ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return 0
    if not query:
        print("Empty query.")
        return 1

    retrieval = query_chunks(
        query=query,
        collection_name=collection_name,
        file_collection_name=file_collection_name,
        k_files=1,
        k_chunks=4,
        file_score_threshold=DEFAULT_FILE_SCORE_THRESHOLD,
        chunk_score_threshold=DEFAULT_CHUNK_SCORE_THRESHOLD,
    )
    return _render_result(
        query,
        retrieval["files"],
        retrieval["chunks"],
        raw=False,
        paths_only=False,
        model=model,
        api_key=api_key,
    )


if __name__ == "__main__":
    raise SystemExit(main())
