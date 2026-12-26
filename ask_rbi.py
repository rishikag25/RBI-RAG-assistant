import json
import os
import re
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types

DATA_DIR = Path("data")
CHUNKS_FILE = DATA_DIR / "chunks.json"
EMB_FILE = DATA_DIR / "embeddings.npy"

EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 768
CHAT_MODEL = "gemini-3.5-flash-lite"
TOP_K = 8

MONTH_ALIASES = {
    "january": "Jan", "jan": "Jan",
    "february": "Feb", "feb": "Feb",
    "march": "Mar", "mar": "Mar",
    "april": "Apr", "apr": "Apr",
    "may": "May",
    "june": "Jun", "jun": "Jun",
    "july": "Jul", "jul": "Jul",
    "august": "Aug", "aug": "Aug",
    "september": "Sep", "sept": "Sep", "sep": "Sep",
    "october": "Oct", "oct": "Oct",
    "november": "Nov", "nov": "Nov",
    "december": "Dec", "dec": "Dec",
}

SYSTEM_INSTRUCTION = (
    "You are a research assistant answering questions using ONLY the provided "
    "Reserve Bank of India (RBI) press release excerpts.\n"
    "Rules:\n"
    "1. Cite supporting excerpts inline as [1], [2], etc., matching the excerpt numbers.\n"
    "2. Do not use outside knowledge or fill in missing details.\n"
    "3. If the provided excerpts do not contain enough information to answer, "
    "state clearly that it is not covered in the saved RBI releases."
)


def load_index():
    if not CHUNKS_FILE.exists() or not EMB_FILE.exists():
        raise RuntimeError(
            "Index files not found. Run fetch_rbi.py and build_index.py first."
        )
    chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
    matrix = np.load(EMB_FILE)
    return chunks, matrix


def get_client() -> genai.Client:
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not found. Check your .env file.")
    return genai.Client(api_key=api_key)


def extract_month_filters(question: str) -> list[tuple[str, str | None]]:
    """Find explicit months mentioned in the question, e.g. [('Oct', '2026'), ('Dec', '2026')]."""
    pattern = re.compile(
        r"\b("
        r"january|february|march|april|may|june|july|august|september|october|november|december|"
        r"jan|feb|mar|apr|jun|jul|aug|sept|sep|oct|nov|dec"
        r")\.?(?:\s+(20\d{2}))?\b",
        re.IGNORECASE,
    )
    found: dict[str, str | None] = {}
    for match in pattern.finditer(question):
        raw_month = match.group(1).lower()
        year = match.group(2)
        if raw_month == "may" and not year:
            continue
        abbr = MONTH_ALIASES[raw_month]
        if abbr not in found or (found[abbr] is None and year is not None):
            found[abbr] = year
    return list(found.items())


def matches_month(date_str: str, abbr: str, year: str | None) -> bool:
    if not re.search(rf"\b{abbr}", date_str, re.IGNORECASE):
        return False
    return year is None or year in date_str


def pick_diverse(
    scored: list[tuple[float, dict]],
    limit: int,
    max_per_prid: int,
    exclude_keys: set[tuple[int, int]] | None = None,
) -> list[tuple[float, dict]]:
    picked = []
    skipped = []
    per_prid: dict[int, int] = {}
    used = set(exclude_keys) if exclude_keys else set()

    for item in scored:
        key = (item[1]["prid"], item[1]["chunk_index"])
        if key in used:
            continue
        prid = item[1]["prid"]
        if per_prid.get(prid, 0) < max_per_prid:
            picked.append(item)
            used.add(key)
            per_prid[prid] = per_prid.get(prid, 0) + 1
            if len(picked) >= limit:
                return picked
        else:
            skipped.append(item)

    # Fallback pass: fill leftover slots if diversity cap left room
    for item in skipped:
        if len(picked) >= limit:
            break
        key = (item[1]["prid"], item[1]["chunk_index"])
        if key not in used:
            picked.append(item)
            used.add(key)
    return picked


def retrieve_chunks(
    client: genai.Client,
    question: str,
    chunks: list[dict],
    matrix: np.ndarray,
    top_k: int = TOP_K,
    diverse: bool = True,
) -> list[tuple[float, dict]]:
    resp = client.models.embed_content(
        model=EMBED_MODEL,
        contents=question,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=EMBED_DIM,
        ),
    )
    q_vec = np.array(resp.embeddings[0].values, dtype=np.float32)
    norm = np.linalg.norm(q_vec)
    if norm > 0:
        q_vec = q_vec / norm

    scores = matrix @ q_vec
    order = np.argsort(scores)[::-1]
    all_scored = [(float(scores[i]), chunks[i]) for i in order]

    k = min(top_k, len(all_scored))
    if not diverse:
        return all_scored[:k]

    month_filters = extract_month_filters(question)
    selected: list[tuple[float, dict]] = []
    used_keys: set[tuple[int, int]] = set()

    if len(month_filters) >= 2:
        per_month = max(2, k // len(month_filters))
        for abbr, year in month_filters:
            bucket = [
                item for item in all_scored
                if matches_month(item[1].get("date", ""), abbr, year)
            ]
            picks = pick_diverse(bucket, per_month, max_per_prid=2, exclude_keys=used_keys)
            selected.extend(picks)
            used_keys.update((c["prid"], c["chunk_index"]) for _, c in picks)
    elif len(month_filters) == 1:
        abbr, year = month_filters[0]
        bucket = [
            item for item in all_scored
            if matches_month(item[1].get("date", ""), abbr, year)
        ]
        if bucket:
            picks = pick_diverse(bucket, k, max_per_prid=3, exclude_keys=used_keys)
            selected.extend(picks)
            used_keys.update((c["prid"], c["chunk_index"]) for _, c in picks)

    if len(selected) < k:
        cap = 2 if len(month_filters) >= 2 else 3
        extras = pick_diverse(
            all_scored, k - len(selected), max_per_prid=cap, exclude_keys=used_keys
        )
        selected.extend(extras)

    selected.sort(key=lambda item: item[0], reverse=True)
    return selected[:k]


def answer_question(
    client: genai.Client,
    question: str,
    retrieved: list[tuple[float, dict]],
) -> str:
    context_blocks = []
    for rank, (_, chunk) in enumerate(retrieved, 1):
        context_blocks.append(
            f"[{rank}] Title: {chunk['title']}\n"
            f"Date: {chunk['date']}\n"
            f"Excerpt: {chunk['text']}"
        )
    prompt = (
        "RBI EXCERPTS:\n\n"
        + "\n\n---\n\n".join(context_blocks)
        + f"\n\nQUESTION: {question}"
    )

    interaction = client.interactions.create(
        model=CHAT_MODEL,
        system_instruction=SYSTEM_INSTRUCTION,
        input=prompt,
        generation_config={"thinking_level": "low"},
        store=False,
    )
    return interaction.output_text or "(No text returned.)"


def main():
    chunks, matrix = load_index()
    client = get_client()
    print(f"Loaded {len(chunks)} indexed RBI chunks. Type 'quit' to exit.\n")

    while True:
        question = input("Ask RBI > ").strip()
        if not question or question.lower() in {"quit", "exit"}:
            break

        retrieved = retrieve_chunks(client, question, chunks, matrix)
        answer = answer_question(client, question, retrieved)

        print("\nANSWER:")
        print(answer)
        print("\nSOURCES RETRIEVED:")
        for rank, (score, chunk) in enumerate(retrieved, 1):
            print(
                f"  [{rank}] score={score:.3f} | {chunk['date']} "
                f"| {chunk['title']} ({chunk['url']})"
            )
        print("\n" + "=" * 60 + "\n")


if __name__ == "__main__":
    main()