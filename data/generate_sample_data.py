from __future__ import annotations

import argparse
import random
import shutil
import string
from pathlib import Path

from langchain_google_genai import ChatGoogleGenerativeAI

try:
    from .constants import DEFAULT_CHAT_MODEL, DEFAULT_SOURCE_DIR
    from .qdrant_hybrid import get_google_api_key
except ImportError:
    from constants import DEFAULT_CHAT_MODEL, DEFAULT_SOURCE_DIR
    from qdrant_hybrid import get_google_api_key

DIRECTORY_POOL = [
    "shopping/groceries",
    "shopping/household",
    "home/kitchen",
    "home/laundry",
    "home/bathroom",
    "personal/care",
    "personal/fitness",
    "travel/packing",
    "work/office",
    "auto/maintenance",
    "outdoors/camping",
    "health/first_aid",
    "pets/supplies",
    "garden/tools",
]

LIST_THEMES = [
    "Grocery items",
    "Kitchen supplies",
    "Travel packing list",
    "Weekend chores",
    "Office desk items",
    "Workout gear",
    "Bathroom essentials",
    "Study materials",
    "Car maintenance items",
    "Camping checklist",
    "Pet care supplies",
    "Garden tools",
    "Breakfast ingredients",
    "Laundry supplies",
    "First aid kit items",
]

FALLBACK_ITEMS = [
    "milk",
    "apple",
    "banana",
    "shampoo",
    "bread",
    "toothpaste",
    "eggs",
    "rice",
    "detergent",
    "soap",
]

EXTENSION = ".txt"


def _random_stem(rng: random.Random, theme: str) -> str:
    base = theme.replace(" ", "_").lower()
    suffix = "".join(rng.choice(string.ascii_lowercase + string.digits) for _ in range(5))
    return f"{base}_{suffix}"


def _response_to_text(response: object) -> str:
    if isinstance(response, str):
        return response
    if isinstance(response, list):
        parts: list[str] = []
        for item in response:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(parts).strip()
    return str(response)


def _generate_with_llm(llm: ChatGoogleGenerativeAI, theme: str) -> str:
    prompt = (
        "Generate plain text only.\n"
        "Format:\n"
        "Line 1: a short title exactly matching this theme: "
        f"{theme}\n"
        "Line 2 onward: 4 to 10 simple item names, one per line.\n"
        "Rules: no bullets, no numbering, no punctuation, no extra commentary."
    )
    content = _response_to_text(llm.invoke(prompt).content).strip()
    if content:
        return content + "\n"
    return f"{theme}\n" + "\n".join(FALLBACK_ITEMS[:4]) + "\n"


def generate(
    output_dir: Path,
    file_count: int,
    seed: int,
    clean: bool,
    model: str,
) -> None:
    rng = random.Random(seed)
    api_key = get_google_api_key()
    if not api_key:
        raise RuntimeError("Missing GOOGLE_KEY/GOOGLE_API_KEY in environment or .env.")

    llm = ChatGoogleGenerativeAI(model=model, google_api_key=api_key, temperature=0.7)

    if clean and output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for _ in range(file_count):
        rel_dir = Path(rng.choice(DIRECTORY_POOL))
        target_dir = output_dir / rel_dir
        target_dir.mkdir(parents=True, exist_ok=True)

        theme = rng.choice(LIST_THEMES)
        file_path = target_dir / f"{_random_stem(rng, theme)}{EXTENSION}"
        while file_path.exists():
            file_path = target_dir / f"{_random_stem(rng, theme)}{EXTENSION}"
        try:
            content = _generate_with_llm(llm=llm, theme=theme)
        except Exception:
            content = f"{theme}\n" + "\n".join(FALLBACK_ITEMS[: rng.randint(4, 8)]) + "\n"
        file_path.write_text(content, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate randomized, nested sample documents for ingestion testing."
    )
    parser.add_argument(
        "--output-dir",
        default=DEFAULT_SOURCE_DIR,
        help=f"Target directory for generated files (default: {DEFAULT_SOURCE_DIR})",
    )
    parser.add_argument(
        "--files",
        type=int,
        default=60,
        help="Number of files to generate (default: 60)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed for deterministic output (default: 42)",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_CHAT_MODEL,
        help=f"Google model name for generation (default: {DEFAULT_CHAT_MODEL})",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Delete existing output directory before generation",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir).expanduser().resolve()
    generate(
        output_dir=output_dir,
        file_count=args.files,
        seed=args.seed,
        clean=args.clean,
        model=args.model,
    )
    print(f"Generated {args.files} files under {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
