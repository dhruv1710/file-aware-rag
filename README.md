## Changes
I changed the system from chunk-first retrieval to a two-stage grounded retrieval pipeline.

Old flow:
- query -> retrieve chunks from everywhere -> LLM merges chunks

New flow:
- query -> retrieve top file(s) first -> retrieve chunks only inside selected file(s) -> LLM answers using only those chunks

Why this works:
- Reduces cross-file leakage (wrong semantically similar files)
- Improves precision for directory-style datasets
- Keeps answers tied to a real source path

## Core Approach
1. File-level retrieval
- Each file is indexed as its own vector record with:
  - `file_id`
  - `file_path`
  - file summary text (filename + title)
- File records are stored in a separate Qdrant collection: `<chunk_collection>_files`

2. Better chunking
- Chunking is set to:
  - `chunk_size = 200`
  - `chunk_overlap = 30`

3. File-constrained chunk retrieval
- After selecting file(s), chunk search is filtered by `metadata.file_path`.
- This prevents chunks from unrelated files from entering context.

4. Score thresholds
- Weak matches are discarded:
  - file threshold: `0.35`
  - chunk threshold: `0.35`

5. Grounded answer generation
- LLM prompt is constrained to selected-file chunks only.
- Output includes source path(s).

## Project Structure
- `main.py` -> interactive entrypoint
- `libs/interface/cli.py` -> main user flow
- `libs/ingestion/build_vector_db.py` -> ingestion + file/chunk indexing
- `libs/ingestion/query_vector_db.py` -> two-stage retrieval
- `libs/ingestion/qdrant_hybrid.py` -> Qdrant + embedding helpers
- `libs/constants.py` -> defaults

## Prerequisites
- Python 3.12+
- `uv`
- Qdrant instance (cloud or local)
- Google API key for Gemini embeddings/chat

## Install With uv
```bash
uv sync
```

## Environment Variables
Create `.env` in the project root:
```env
GOOGLE_API_KEY=your_google_key
QDRANT_URL=your_qdrant_url
QDRANT_API_KEY=your_qdrant_api_key
# optional
GOOGLE_EMBEDDING_MODEL=models/gemini-embedding-001
QDRANT_SPARSE_MODEL=Qdrant/bm25
```

## Run Main (Interactive)
```bash
uv run python main.py
```

You will be prompted:
1. `Index data? [y,n]:`
- Enter `y` to rebuild index from `data/sample_data`
- Enter `n` to query existing index

2. `Query:`
- Example: `list grocery items`

Expected behavior:
- System selects the best file first
- Retrieves chunks only from that file
- Returns answer + source path

## Optional: Direct Retrieval Debug
```bash
uv run python libs/ingestion/query_vector_db.py "list grocery items" --collection sample_data_hybrid --k-files 1 --k-chunks 4
```

## Defaults
From `libs/constants.py`:
- source dir: `data/sample_data`
- collection: `sample_data_hybrid`
- chunk size: `200`
- chunk overlap: `30`
- file score threshold: `0.35`
- chunk score threshold: `0.35`
