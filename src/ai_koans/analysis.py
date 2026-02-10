"""Analysis pipeline: semantic drift, response length, and lexical diversity."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
from loguru import logger

from ai_koans.config import format_temperature
from ai_koans.models import Conversation, TurnAnalysis

# ---------------------------------------------------------------------------
# Embedding helpers
# ---------------------------------------------------------------------------


def load_embedding(db_path: Path | str, response_hash: str) -> np.ndarray:
    """Load a single embedding vector from the SQLite database.

    Returns a 1-D ``float32`` numpy array.
    """
    conn = sqlite3.connect(str(db_path))
    try:
        row = conn.execute(
            "SELECT embedding FROM embeddings WHERE response_hash = ?",
            (response_hash,),
        ).fetchone()
    finally:
        conn.close()

    if row is None:
        raise KeyError(
            f"No embedding found for response_hash {response_hash!r}"
        )

    return np.frombuffer(row[0], dtype=np.float32)


# ---------------------------------------------------------------------------
# Cosine similarity
# ---------------------------------------------------------------------------


def compute_cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors.

    Returns ``dot(a, b) / (||a|| * ||b||)``.
    """
    dot = float(np.dot(vec_a, vec_b))
    norm_a = float(np.linalg.norm(vec_a))
    norm_b = float(np.linalg.norm(vec_b))

    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0

    return dot / (norm_a * norm_b)


# ---------------------------------------------------------------------------
# Lexical analysis
# ---------------------------------------------------------------------------


def _ensure_nltk_data() -> None:
    """Download the ``punkt_tab`` tokenizer data if it is missing."""
    import nltk

    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        logger.info("Downloading NLTK punkt_tab tokenizer data …")
        nltk.download("punkt_tab", quiet=True)


def compute_lexical_metrics(
    responses: list[str],
    turn_index: int,
) -> tuple[int, int]:
    """Compute lexical diversity metrics for a single turn.

    Parameters
    ----------
    responses:
        All assistant responses in the conversation (ordered by turn).
    turn_index:
        Zero-based index of the current turn to analyse.

    Returns
    -------
    (unique_stems, cumulative_unique_stems):
        * *unique_stems* – number of unique stemmed words in the current
          turn's response.
        * *cumulative_unique_stems* – number of unique stemmed words seen
          across all turns up to and including the current turn.
    """
    from nltk.stem import PorterStemmer
    from nltk.tokenize import word_tokenize

    _ensure_nltk_data()

    stemmer = PorterStemmer()

    def stems_for(text: str) -> set[str]:
        tokens = word_tokenize(text.lower())
        return {stemmer.stem(t) for t in tokens if t.isalpha()}

    # Unique stems for this turn
    current_stems = stems_for(responses[turn_index])
    unique_stems = len(current_stems)

    # Cumulative unique stems across all turns up to and including this one
    cumulative: set[str] = set()
    for i in range(turn_index + 1):
        cumulative |= stems_for(responses[i])
    cumulative_unique_stems = len(cumulative)

    return unique_stems, cumulative_unique_stems


# ---------------------------------------------------------------------------
# Analyse a single conversation
# ---------------------------------------------------------------------------


def analyze_conversation(
    conversation_path: Path | str,
    db_path: Path | str,
    output_dir: Path | str,
) -> list[TurnAnalysis]:
    """Compute all per-turn metrics for one conversation and write to disk.

    Output file: ``output/{model_slug}_{question_hash}_t{temperature}_analysis.json``
    """
    conversation_path = Path(conversation_path)
    db_path = Path(db_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    conversation = Conversation.load(conversation_path)
    meta = conversation.metadata
    turns = conversation.turns

    if not turns:
        logger.warning(f"No turns in {conversation_path.name}, skipping")
        return []

    # Collect all assistant responses for lexical analysis
    responses = [t.assistant_response for t in turns]

    # Load baseline (turn 1) embedding
    baseline_embedding = load_embedding(db_path, turns[0].response_hash)

    analyses: list[TurnAnalysis] = []

    for i, turn in enumerate(turns):
        # -- Semantic drift (cosine similarity vs. turn 1 baseline) --
        if i == 0:
            cosine_sim = 1.0
        else:
            turn_embedding = load_embedding(db_path, turn.response_hash)
            cosine_sim = compute_cosine_similarity(
                baseline_embedding, turn_embedding
            )

        # -- Lexical metrics --
        unique_stems, cumulative_unique_stems = compute_lexical_metrics(
            responses, i
        )

        analyses.append(
            TurnAnalysis(
                turn_number=turn.turn_number,
                cosine_similarity=cosine_sim,
                cumulative_tokens=turn.cumulative_tokens,
                completion_tokens=turn.completion_tokens,
                unique_stems=unique_stems,
                cumulative_unique_stems=cumulative_unique_stems,
                cumulative_cost=turn.cumulative_cost,
            )
        )

    # -- Write analysis JSON --
    out_filename = (
        f"{meta.model_slug}_{meta.question_hash}"
        f"_t{format_temperature(meta.temperature)}_analysis.json"
    )
    out_path = output_dir / out_filename
    out_path.write_text(
        json.dumps(
            [a.model_dump() for a in analyses],
            indent=2,
        )
    )

    logger.info(
        f"Wrote analysis for {meta.model_slug} "
        f"({len(analyses)} turns) → {out_path.name}"
    )

    return analyses


# ---------------------------------------------------------------------------
# Analyse all conversations
# ---------------------------------------------------------------------------


def analyze_all(
    data_dir: Path | str,
    db_path: Path | str,
    output_dir: Path | str,
) -> None:
    """Scan all completed conversations and run analysis for each.

    Skips a conversation if its analysis file already exists and the
    conversation file has not been modified since the analysis was written.
    """
    data_dir = Path(data_dir)
    db_path = Path(db_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    conversation_files = sorted(data_dir.glob("*.json"))

    if not conversation_files:
        logger.warning(f"No conversation JSON files found in {data_dir}")
        return

    analysed = 0
    skipped = 0

    for conv_path in conversation_files:
        # Load conversation to check status and build output filename
        try:
            conversation = Conversation.load(conv_path)
        except Exception as e:
            logger.warning(f"Could not load {conv_path.name}: {e}")
            continue

        if conversation.metadata.status != "completed":
            logger.debug(
                f"Skipping {conv_path.name} (status={conversation.metadata.status})"
            )
            skipped += 1
            continue

        meta = conversation.metadata
        out_filename = (
            f"{meta.model_slug}_{meta.question_hash}"
            f"_t{format_temperature(meta.temperature)}_analysis.json"
        )
        out_path = output_dir / out_filename

        # Skip if analysis is already up-to-date
        if out_path.exists():
            conv_mtime = conv_path.stat().st_mtime
            analysis_mtime = out_path.stat().st_mtime
            if analysis_mtime >= conv_mtime:
                logger.debug(
                    f"Analysis up-to-date for {conv_path.name}, skipping"
                )
                skipped += 1
                continue

        try:
            analyze_conversation(conv_path, db_path, output_dir)
            analysed += 1
        except KeyError as e:
            logger.error(
                f"Missing embedding for {conv_path.name}: {e}. "
                f"Run 'koans embed' first."
            )
        except Exception as e:
            logger.error(f"Analysis failed for {conv_path.name}: {e}")

    logger.info(
        f"Analysis complete: {analysed} processed, {skipped} skipped"
    )
