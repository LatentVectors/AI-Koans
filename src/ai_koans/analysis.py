"""Analysis pipeline: semantic drift, response length, and lexical diversity."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from loguru import logger

from ai_koans.config import format_temperature, get_experiment_name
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
    hash_for_filename = meta.experiment_hash or meta.question_hash
    out_filename = (
        f"{meta.model_slug}_{hash_for_filename}"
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
        hash_for_filename = meta.experiment_hash or meta.question_hash
        out_filename = (
            f"{meta.model_slug}_{hash_for_filename}"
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


# ---------------------------------------------------------------------------
# TF-IDF analysis
# ---------------------------------------------------------------------------


def compute_tfidf_unique_words(
    data_dir: Path | str,
    output_dir: Path | str,
    top_n: int = 20,
) -> None:
    """Compute TF-IDF to find unique words per model and per turn.

    Produces two analyses per experiment:
    - **across-models**: each model's full conversation text is one document.
      Identifies words that are distinctive to each model.
    - **across-turns**: each turn is one document (within a single conversation).
      Identifies turns that introduce truly novel vocabulary.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer

    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Group conversations by experiment hash
    by_experiment: dict[str, list[Conversation]] = {}
    for path in sorted(data_dir.glob("*.json")):
        try:
            convo = Conversation.load(path)
            if convo.metadata.status != "completed":
                continue
            eh = convo.metadata.experiment_hash or convo.metadata.question_hash
            by_experiment.setdefault(eh, []).append(convo)
        except Exception:
            continue

    for experiment_hash, convos in by_experiment.items():
        experiment_name = get_experiment_name(experiment_hash)

        # --- Across models: one doc per model ---
        model_docs: dict[str, str] = {}
        for convo in convos:
            slug = convo.metadata.model_slug
            full_text = " ".join(t.assistant_response for t in convo.turns)
            model_docs[slug] = full_text

        if len(model_docs) < 2:
            continue

        slugs = sorted(model_docs.keys())
        docs = [model_docs[s] for s in slugs]
        vectorizer = TfidfVectorizer(
            stop_words="english", max_features=5000, token_pattern=r"(?u)\b[a-zA-Z]{2,}\b"
        )
        tfidf_matrix = vectorizer.fit_transform(docs)
        feature_names = vectorizer.get_feature_names_out()

        model_results: dict[str, list[dict[str, float]]] = {}
        for i, slug in enumerate(slugs):
            row = tfidf_matrix[i].toarray().flatten()
            top_indices = row.argsort()[-top_n:][::-1]
            model_results[slug] = [
                {"word": feature_names[idx], "tfidf": float(row[idx])}
                for idx in top_indices
                if row[idx] > 0
            ]

        out_path = output_dir / f"{experiment_name}_tfidf_by_model.json"
        out_path.write_text(json.dumps(model_results, indent=2))
        logger.info("Wrote TF-IDF by model: {}", out_path.name)

        # --- Across turns (per conversation): one doc per turn ---
        for convo in convos:
            slug = convo.metadata.model_slug
            turn_docs = [t.assistant_response for t in convo.turns]
            if len(turn_docs) < 2:
                continue

            tv = TfidfVectorizer(
                stop_words="english", max_features=3000, token_pattern=r"(?u)\b[a-zA-Z]{2,}\b"
            )
            turn_matrix = tv.fit_transform(turn_docs)
            turn_features = tv.get_feature_names_out()

            turn_results: list[dict] = []
            for j in range(turn_matrix.shape[0]):
                row = turn_matrix[j].toarray().flatten()
                top_indices = row.argsort()[-10:][::-1]
                turn_results.append({
                    "turn": j + 1,
                    "top_words": [
                        {"word": turn_features[idx], "tfidf": float(row[idx])}
                        for idx in top_indices
                        if row[idx] > 0
                    ],
                })

            out_path = output_dir / f"{slug}_{experiment_name}_tfidf_by_turn.json"
            out_path.write_text(json.dumps(turn_results, indent=2))
            logger.info("Wrote TF-IDF by turn: {}", out_path.name)


# ---------------------------------------------------------------------------
# Response latency
# ---------------------------------------------------------------------------


def compute_latency(conversation: Conversation) -> list[float]:
    """Compute response latency (seconds) between consecutive turns.

    Returns a list the same length as conversation.turns. The first
    element is 0.0 (no prior turn to compare against).
    """
    turns = conversation.turns
    if not turns:
        return []

    latencies = [0.0]
    for i in range(1, len(turns)):
        t_prev = datetime.fromisoformat(turns[i - 1].timestamp)
        t_curr = datetime.fromisoformat(turns[i].timestamp)
        delta = (t_curr - t_prev).total_seconds()
        latencies.append(max(delta, 0.0))

    return latencies


def compute_all_latencies(
    data_dir: Path | str,
    output_dir: Path | str,
) -> None:
    """Compute and write latency data for all completed conversations."""
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for path in sorted(data_dir.glob("*.json")):
        try:
            convo = Conversation.load(path)
        except Exception:
            continue
        if convo.metadata.status != "completed":
            continue

        meta = convo.metadata
        latencies = compute_latency(convo)
        experiment_hash = meta.experiment_hash or meta.question_hash
        experiment_name = get_experiment_name(experiment_hash)

        result = [
            {"turn": i + 1, "latency_seconds": lat}
            for i, lat in enumerate(latencies)
        ]
        out_path = (
            output_dir / f"{meta.model_slug}_{experiment_name}_latency.json"
        )
        out_path.write_text(json.dumps(result, indent=2))
        logger.info("Wrote latency: {}", out_path.name)
