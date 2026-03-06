"""Pydantic data models for conversations, turns, and analysis results."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel


# ---------------------------------------------------------------------------
# Conversation models
# ---------------------------------------------------------------------------


class Turn(BaseModel):
    """A single turn in a conversation."""

    turn_number: int
    timestamp: str
    assistant_response: str
    response_hash: str  # full SHA-256 hex digest of response text
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int
    cache_write_tokens: int
    cumulative_tokens: int
    cost: float
    cumulative_cost: float


class ConversationMetadata(BaseModel):
    """Top-level metadata for a conversation run."""

    model_id: str
    model_slug: str
    question: str
    question_hash: str
    experiment_hash: str | None = None  # hash of question+system_prompt; used for filenames
    system_prompt: str | None = None
    max_turns: int | None = None
    status: Literal["in_progress", "completed", "failed"]
    started_at: str
    completed_at: str | None = None
    temperature: float
    native_context_window: int
    total_turns: int
    total_tokens: int
    total_cost: float


class Conversation(BaseModel):
    """A full conversation: metadata + ordered list of turns."""

    metadata: ConversationMetadata
    turns: list[Turn]

    # -- serialization helpers ------------------------------------------------

    def save(self, path: Path | str) -> None:
        """Write the conversation as JSON to *path*."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2))

    @classmethod
    def load(cls, path: Path | str) -> Conversation:
        """Load a conversation from a JSON file at *path*."""
        return cls.model_validate_json(Path(path).read_text())


# ---------------------------------------------------------------------------
# Analysis models
# ---------------------------------------------------------------------------


class TurnAnalysis(BaseModel):
    """Per-turn analysis metrics."""

    turn_number: int
    cosine_similarity: float
    cumulative_tokens: int
    completion_tokens: int
    unique_stems: int
    cumulative_unique_stems: int
    cumulative_cost: float
