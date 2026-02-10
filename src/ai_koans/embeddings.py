"""Embeddings pipeline: generate, store, and manage response embeddings."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
from loguru import logger
from openai import AsyncOpenAI

from ai_koans.config import get_settings
from ai_koans.conversation import create_api_client
from ai_koans.models import Conversation

# ---------------------------------------------------------------------------
# Embedding model
# ---------------------------------------------------------------------------

EMBEDDING_MODEL = "openai/text-embedding-3-small"
BATCH_SIZE = 100  # max texts per embedding API call


# ---------------------------------------------------------------------------
# SQLite database helpers
# ---------------------------------------------------------------------------


def init_db(db_path: Path | str) -> None:
    """Create the SQLite database and ``embeddings`` table if they don't exist.

    Table schema::

        CREATE TABLE embeddings (
            response_hash TEXT PRIMARY KEY,
            embedding BLOB NOT NULL
        );
    """
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS embeddings (
                response_hash TEXT PRIMARY KEY,
                embedding BLOB NOT NULL
            )
            """
        )
        conn.commit()
    finally:
        conn.close()


def get_existing_hashes(db_path: Path | str) -> set[str]:
    """Return all response hashes already stored in the database."""
    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute("SELECT response_hash FROM embeddings").fetchall()
        return {row[0] for row in rows}
    finally:
        conn.close()


def store_embeddings(
    db_path: Path | str,
    hash_embedding_pairs: list[tuple[str, bytes]],
) -> None:
    """Insert multiple ``(response_hash, embedding_blob)`` rows.

    Uses ``executemany`` with ``INSERT OR IGNORE`` so duplicates are silently
    skipped.
    """
    if not hash_embedding_pairs:
        return
    conn = sqlite3.connect(db_path)
    try:
        conn.executemany(
            "INSERT OR IGNORE INTO embeddings (response_hash, embedding) VALUES (?, ?)",
            hash_embedding_pairs,
        )
        conn.commit()
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Embedding generation
# ---------------------------------------------------------------------------


async def generate_embeddings(
    texts: list[str],
    api_client: AsyncOpenAI,
) -> list[list[float]]:
    """Generate embeddings for *texts* via the OpenAI embedding API.

    Uses model ``text-embedding-3-small`` through OpenRouter.  Sends up to
    100 texts per batch.  Returns embedding vectors in the same order as
    *texts*.
    """
    all_embeddings: list[list[float]] = []

    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        response = await api_client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=batch,
        )
        # Sort by index to guarantee order matches the input
        sorted_data = sorted(response.data, key=lambda d: d.index)
        all_embeddings.extend(d.embedding for d in sorted_data)

    return all_embeddings


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


async def embed_all_conversations(
    data_dir: Path | str,
    db_path: Path | str,
) -> None:
    """Embed all assistant responses from completed conversations.

    1. Scan all completed conversation JSON files in *data_dir*.
    2. Collect all unique ``response_hash`` → ``assistant_response`` pairs.
    3. Filter out hashes already in the database.
    4. Batch the remaining texts (100 per request).
    5. Call :func:`generate_embeddings`.
    6. Convert to ``np.float32`` bytes and store in the database.

    This function is **idempotent**: re-running it will only embed new
    responses that aren't already in the database.
    """
    data_dir = Path(data_dir)
    db_path = Path(db_path)

    # Ensure the database exists
    init_db(db_path)

    # 1. Scan all conversation JSON files
    json_files = sorted(data_dir.glob("*.json"))
    if not json_files:
        logger.info("No conversation files found in {}", data_dir)
        return

    # 2. Collect unique response_hash → assistant_response pairs
    hash_to_text: dict[str, str] = {}
    for fpath in json_files:
        try:
            conversation = Conversation.load(fpath)
        except Exception as e:
            logger.warning("Skipping {}: {}", fpath.name, e)
            continue

        if conversation.metadata.status != "completed":
            logger.debug(
                "Skipping {} (status={})", fpath.name, conversation.metadata.status
            )
            continue

        for turn in conversation.turns:
            if turn.response_hash not in hash_to_text:
                hash_to_text[turn.response_hash] = turn.assistant_response

    if not hash_to_text:
        logger.info("No completed conversations with responses to embed")
        return

    logger.info("Found {} unique responses across all conversations", len(hash_to_text))

    # 3. Filter out hashes already in the database
    existing = get_existing_hashes(db_path)
    new_hashes = [h for h in hash_to_text if h not in existing]

    if not new_hashes:
        logger.info("All {} responses already embedded, nothing to do", len(hash_to_text))
        return

    logger.info(
        "{} new responses to embed ({} already in database)",
        len(new_hashes),
        len(existing),
    )

    # 4. Prepare texts in the same order as new_hashes
    texts = [hash_to_text[h] for h in new_hashes]

    # 5. Generate embeddings
    client = create_api_client()
    embeddings = await generate_embeddings(texts, client)

    # 6. Convert to np.float32 bytes and store
    pairs: list[tuple[str, bytes]] = []
    for h, emb in zip(new_hashes, embeddings):
        blob = np.array(emb, dtype=np.float32).tobytes()
        pairs.append((h, blob))

    store_embeddings(db_path, pairs)
    logger.info("Stored {} new embeddings in {}", len(pairs), db_path)
