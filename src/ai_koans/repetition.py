"""Repetition onset detection: surface (n-gram) and semantic (embedding)."""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from pathlib import Path

import numpy as np
from loguru import logger

from ai_koans.config import get_experiment_name
from ai_koans.models import Conversation


# ---------------------------------------------------------------------------
# Surface repetition (verbatim n-gram reuse)
# ---------------------------------------------------------------------------


def _extract_ngrams(text: str, n: int) -> list[tuple[str, ...]]:
    """Extract word-level n-grams from text after lowercasing."""
    tokens = text.lower().split()
    tokens = [t.strip(".,!?;:\"'()[]{}") for t in tokens]
    tokens = [t for t in tokens if t]
    if len(tokens) < n:
        return []
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def compute_surface_repetition(
    responses: list[str],
    n_values: tuple[int, ...] = (3, 4),
) -> list[dict]:
    """Compute surface repetition ratio per turn.

    For each turn, measures what fraction of its n-grams have appeared
    in any previous turn. Returns a list of per-turn metrics.
    """
    results: list[dict] = []
    seen_ngrams: dict[int, set[tuple[str, ...]]] = {n: set() for n in n_values}

    for turn_idx, response in enumerate(responses):
        turn_metrics: dict[str, float] = {"turn": turn_idx + 1}

        for n in n_values:
            current_ngrams = _extract_ngrams(response, n)
            if not current_ngrams:
                turn_metrics[f"surface_ratio_{n}gram"] = 0.0
                continue

            repeated = sum(1 for ng in current_ngrams if ng in seen_ngrams[n])
            ratio = repeated / len(current_ngrams)
            turn_metrics[f"surface_ratio_{n}gram"] = round(ratio, 4)

            seen_ngrams[n].update(current_ngrams)

        results.append(turn_metrics)

    return results


def find_top_repeated_ngrams(
    responses: list[str],
    n: int = 3,
    top_k: int = 20,
) -> list[dict[str, object]]:
    """Find the most frequently repeated n-grams across all turns."""
    all_ngrams: Counter[tuple[str, ...]] = Counter()
    for response in responses:
        ngrams = _extract_ngrams(response, n)
        all_ngrams.update(ngrams)

    repeated = [
        {"ngram": " ".join(ng), "count": count}
        for ng, count in all_ngrams.most_common(top_k)
        if count > 1
    ]
    return repeated


# ---------------------------------------------------------------------------
# Semantic repetition (embedding-based)
# ---------------------------------------------------------------------------


def _load_turn_embeddings(
    db_path: Path, response_hashes: list[str]
) -> dict[str, np.ndarray]:
    """Load turn-level embeddings from the SQLite database."""
    conn = sqlite3.connect(str(db_path))
    embeddings: dict[str, np.ndarray] = {}
    try:
        for rh in response_hashes:
            row = conn.execute(
                "SELECT embedding FROM embeddings WHERE response_hash = ?",
                (rh,),
            ).fetchone()
            if row is not None:
                embeddings[rh] = np.frombuffer(row[0], dtype=np.float32)
    finally:
        conn.close()
    return embeddings


def compute_semantic_repetition(
    conversation: Conversation,
    db_path: Path | str,
    window: int = 10,
) -> list[dict]:
    """Compute semantic repetition using turn-level embeddings.

    For each turn, computes the max cosine similarity against a sliding
    window of recent prior turns. High similarity indicates the model is
    restating previous ideas even if the exact words differ.
    """
    db_path = Path(db_path)
    turns = conversation.turns
    hashes = [t.response_hash for t in turns]

    embeddings = _load_turn_embeddings(db_path, hashes)
    if not embeddings:
        logger.warning(
            "No embeddings found for {}; skipping semantic repetition",
            conversation.metadata.model_slug,
        )
        return [
            {"turn": i + 1, "semantic_max_similarity": None}
            for i in range(len(turns))
        ]

    results: list[dict] = []
    for i, turn in enumerate(turns):
        if i == 0 or hashes[i] not in embeddings:
            results.append({"turn": i + 1, "semantic_max_similarity": 0.0})
            continue

        current_vec = embeddings[hashes[i]]
        current_norm = np.linalg.norm(current_vec)
        if current_norm == 0:
            results.append({"turn": i + 1, "semantic_max_similarity": 0.0})
            continue

        max_sim = 0.0
        start = max(0, i - window)
        for j in range(start, i):
            if hashes[j] not in embeddings:
                continue
            prev_vec = embeddings[hashes[j]]
            prev_norm = np.linalg.norm(prev_vec)
            if prev_norm == 0:
                continue
            sim = float(np.dot(current_vec, prev_vec) / (current_norm * prev_norm))
            max_sim = max(max_sim, sim)

        results.append({
            "turn": i + 1,
            "semantic_max_similarity": round(max_sim, 4),
        })

    return results


# ---------------------------------------------------------------------------
# Onset detection
# ---------------------------------------------------------------------------


def _detect_onset(
    values: list[float],
    threshold: float,
    rolling_window: int = 5,
) -> int | None:
    """Detect the first turn where a rolling average exceeds *threshold*.

    Returns the 1-based turn number, or None if threshold is never crossed.
    """
    if len(values) < rolling_window:
        return None
    for i in range(rolling_window - 1, len(values)):
        window_avg = sum(values[i - rolling_window + 1 : i + 1]) / rolling_window
        if window_avg >= threshold:
            return i + 1  # 1-based
    return None


# ---------------------------------------------------------------------------
# Full analysis for one conversation
# ---------------------------------------------------------------------------


def analyze_repetition(
    conversation: Conversation,
    db_path: Path | str | None = None,
) -> dict:
    """Run both surface and semantic repetition analysis for a conversation."""
    responses = [t.assistant_response for t in conversation.turns]

    surface = compute_surface_repetition(responses)
    top_trigrams = find_top_repeated_ngrams(responses, n=3, top_k=20)
    top_4grams = find_top_repeated_ngrams(responses, n=4, top_k=20)

    # Onset detection for surface repetition (using trigram ratio)
    trigram_ratios = [s.get("surface_ratio_3gram", 0.0) for s in surface]
    surface_onset = _detect_onset(trigram_ratios, threshold=0.3)

    # Semantic repetition (needs embeddings)
    semantic: list[dict] = []
    semantic_onset: int | None = None
    if db_path is not None and Path(db_path).exists():
        semantic = compute_semantic_repetition(conversation, db_path)
        sem_values = [
            s["semantic_max_similarity"]
            for s in semantic
            if s["semantic_max_similarity"] is not None
        ]
        semantic_onset = _detect_onset(sem_values, threshold=0.85)

    return {
        "model_slug": conversation.metadata.model_slug,
        "experiment_hash": (
            conversation.metadata.experiment_hash
            or conversation.metadata.question_hash
        ),
        "total_turns": len(responses),
        "surface_onset_turn": surface_onset,
        "semantic_onset_turn": semantic_onset,
        "surface_per_turn": surface,
        "semantic_per_turn": semantic,
        "top_repeated_trigrams": top_trigrams,
        "top_repeated_4grams": top_4grams,
    }


# ---------------------------------------------------------------------------
# Batch runner
# ---------------------------------------------------------------------------


def analyze_all_repetition(
    data_dir: Path | str,
    output_dir: Path | str,
    db_path: Path | str | None = None,
) -> None:
    """Run repetition analysis for all completed conversations."""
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
        experiment_name = get_experiment_name(
            meta.experiment_hash or meta.question_hash
        )

        result = analyze_repetition(convo, db_path=db_path)

        out_path = (
            output_dir / f"{meta.model_slug}_{experiment_name}_repetition.json"
        )
        out_path.write_text(json.dumps(result, indent=2))
        logger.info("Wrote repetition: {}", out_path.name)
