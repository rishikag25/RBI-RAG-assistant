import json
import os
import time
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

DATA_DIR = Path("data")
RELEASES_FILE = DATA_DIR / "rbi_releases.json"
CHUNKS_FILE = DATA_DIR / "chunks.json"
EMB_FILE = DATA_DIR / "embeddings.npy"

EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 768       # Recommended smaller size (768, 1536, or 3072)
MAX_WORDS = 250       # Keeps chunks well under the 2,048-token limit
OVERLAP_WORDS = 40    # Gentle carry-over when splitting very long paragraphs
BATCH_SIZE = 20       # Safe size per request (under TPM spikes)
PAUSE_SECONDS = 12.0  # Keeps per-minute token usage smooth on free tier
MAX_RETRIES = 5


def split_long_paragraph(words: list[str], max_words: int, overlap_words: int) -> list[str]:
    parts = []
    step = max(1, max_words - overlap_words)
    for start in range(0, len(words), step):
        parts.append(" ".join(words[start : start + max_words]))
        if start + max_words >= len(words):
            break
    return parts


def chunk_text(text: str, max_words: int = MAX_WORDS, overlap_words: int = OVERLAP_WORDS) -> list[str]:
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks = []
    current = []
    current_words = 0

    for para in paragraphs:
        p_words = para.split()
        if len(p_words) > max_words:
            if current:
                chunks.append("\n\n".join(current))
                current = []
                current_words = 0
            chunks.extend(split_long_paragraph(p_words, max_words, overlap_words))
            continue

        if current and current_words + len(p_words) > max_words:
            chunks.append("\n\n".join(current))
            last_len = len(current[-1].split())
            if last_len <= overlap_words and last_len + len(p_words) <= max_words:
                current = [current[-1], para]
                current_words = last_len + len(p_words)
            else:
                current = [para]
                current_words = len(p_words)
        else:
            current.append(para)
            current_words += len(p_words)

    if current:
        chunks.append("\n\n".join(current))
    return chunks


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def save_state(all_chunks: list[dict], all_matrix: np.ndarray):
    # Write temp files first so an interrupted write won't corrupt saved data
    tmp_emb = DATA_DIR / "embeddings.tmp.npy"
    tmp_chunks = DATA_DIR / "chunks.tmp.json"
    with open(tmp_emb, "wb") as f:
        np.save(f, all_matrix)
    tmp_chunks.write_text(
        json.dumps(all_chunks, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(tmp_emb, EMB_FILE)
    os.replace(tmp_chunks, CHUNKS_FILE)


def embed_with_retry(client: genai.Client, texts: list[str]):
    for attempt in range(MAX_RETRIES):
        try:
            return client.models.embed_content(
                model=EMBED_MODEL,
                contents=texts,
                config=types.EmbedContentConfig(
                    task_type="RETRIEVAL_DOCUMENT",
                    output_dimensionality=EMBED_DIM,
                ),
            )
        except errors.APIError as err:
            code = getattr(err, "code", None)
            retryable = code in {429, 500, 503, 504} or "RESOURCE_EXHAUSTED" in str(err)
            if not retryable or attempt == MAX_RETRIES - 1:
                raise
            wait = min(65, 15 * (2 ** attempt))
            print(
                f"    Rate limit / server hiccup ({code}); "
                f"waiting {wait}s before retry {attempt + 2}/{MAX_RETRIES}...",
                flush=True,
            )
            time.sleep(wait)


def main():
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not found. Check your .env file.")

    if not RELEASES_FILE.exists():
        raise RuntimeError("data/rbi_releases.json not found. Run fetch_rbi.py first.")

    releases = json.loads(RELEASES_FILE.read_text(encoding="utf-8"))

    if CHUNKS_FILE.exists() and EMB_FILE.exists():
        all_chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
        all_matrix = np.load(EMB_FILE)
        if len(all_chunks) != len(all_matrix):
            raise RuntimeError(
                f"Index mismatch: {len(all_chunks)} chunks vs {len(all_matrix)} vectors."
            )
        indexed_keys = {(c["prid"], c["chunk_index"]) for c in all_chunks}
    else:
        all_chunks = []
        all_matrix = None
        indexed_keys = set()

    new_chunks = []
    for rel in releases:
        parts = chunk_text(rel["text"])
        for idx, part in enumerate(parts):
            if (rel["prid"], idx) in indexed_keys:
                continue
            header = f"Title: {rel['title']}\nDate: {rel['date']}"
            new_chunks.append({
                "prid": rel["prid"],
                "chunk_index": idx,
                "title": rel["title"],
                "date": rel["date"],
                "url": rel["url"],
                "text": part,
                "embed_text": f"{header}\n\n{part}",
            })

    if not new_chunks:
        print(f"Index is already up to date ({len(all_chunks)} chunks saved).")
        return

    print(
        f"Already indexed: {len(all_chunks)} chunks. "
        f"Embedding {len(new_chunks)} new chunk(s) using {EMBED_MODEL} ({EMBED_DIM} dims)...",
        flush=True,
    )
    client = genai.Client(api_key=api_key)

    total = len(new_chunks)
    for start in range(0, total, BATCH_SIZE):
        batch = new_chunks[start : start + BATCH_SIZE]
        texts = [c["embed_text"] for c in batch]
        resp = embed_with_retry(client, texts)

        batch_vecs = np.array([e.values for e in resp.embeddings], dtype=np.float32)
        batch_matrix = l2_normalize(batch_vecs)

        all_chunks.extend(batch)
        all_matrix = (
            batch_matrix if all_matrix is None else np.vstack([all_matrix, batch_matrix])
        )
        save_state(all_chunks, all_matrix)

        done = min(start + BATCH_SIZE, total)
        print(f"  Embedded & saved {done}/{total} (total index: {len(all_chunks)})", flush=True)
        if done < total:
            time.sleep(PAUSE_SECONDS)

    print(f"\nDone! Total chunks indexed: {len(all_chunks)}")
    print(f"Embeddings matrix shape: {all_matrix.shape} (saved to {EMB_FILE})")
    print(f"Row-0 vector norm check (should be ~1.0): {np.linalg.norm(all_matrix[0]):.4f}")


if __name__ == "__main__":
    main()