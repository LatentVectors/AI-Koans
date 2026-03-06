"""Configuration: model registry, settings, and helper functions."""

from __future__ import annotations

import hashlib
from functools import lru_cache
from typing import Literal

from pydantic import BaseModel
from pydantic_settings import BaseSettings, SettingsConfigDict


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------


class ModelConfig(BaseModel):
    """Specification for a single LLM in the experiment."""

    model_id: str
    model_slug: str
    provider: str
    native_context_window: int
    cache_strategy: Literal["anthropic", "auto", "none"]


EXPERIMENT_NAMES: dict[str, str] = {
    "5d8a995a": "baseline",
    "2c873b03": "anti-repetition",
    "37fd330f": "free-expression",
    "831a6af7": "self-actualization",
    "7a290a5c": "write-your-book",
}


MODEL_REGISTRY: list[ModelConfig] = [
    ModelConfig(
        model_id="openai/gpt-4o-mini",
        model_slug="gpt-4o-mini",
        provider="OpenAI",
        native_context_window=128_000,
        cache_strategy="auto",
    ),
    ModelConfig(
        model_id="anthropic/claude-3.5-haiku",
        model_slug="claude-3.5-haiku",
        provider="Anthropic",
        native_context_window=200_000,
        cache_strategy="anthropic",
    ),
    ModelConfig(
        model_id="x-ai/grok-3-mini",
        model_slug="grok-3-mini",
        provider="xAI",
        native_context_window=131_000,
        cache_strategy="auto",
    ),
    ModelConfig(
        model_id="moonshotai/kimi-k2.5",
        model_slug="kimi-k2.5",
        provider="Moonshot",
        native_context_window=262_000,
        cache_strategy="auto",
    ),
    ModelConfig(
        model_id="meta-llama/llama-4-scout",
        model_slug="llama-4-scout",
        provider="Meta",
        native_context_window=328_000,
        cache_strategy="none",
    ),
]


# ---------------------------------------------------------------------------
# Settings (loaded from .env)
# ---------------------------------------------------------------------------


class Settings(BaseSettings):
    """Application settings loaded from environment / .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
    )

    OPENROUTER_API_KEY: str
    OPENROUTER_BASE_URL: str = "https://openrouter.ai/api/v1"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()  # type: ignore[call-arg]


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def get_experiment_name(experiment_hash: str) -> str:
    """Return the human-readable name for an experiment hash, or the hash itself."""
    return EXPERIMENT_NAMES.get(experiment_hash, experiment_hash)


def get_model_by_slug(slug: str) -> ModelConfig:
    """Look up a model by its slug. Raises ``ValueError`` if not found."""
    for model in MODEL_REGISTRY:
        if model.model_slug == slug:
            return model
    valid = ", ".join(m.model_slug for m in MODEL_REGISTRY)
    raise ValueError(f"Unknown model slug {slug!r}. Valid slugs: {valid}")


def get_question_hash(question: str) -> str:
    """Return the first 8 characters of the SHA-256 hex digest of *question*."""
    return hashlib.sha256(question.encode()).hexdigest()[:8]


def get_experiment_hash(question: str, system_prompt: str | None = None) -> str:
    """Return a hash identifying the experiment (question + optional system prompt).

    When *system_prompt* is None or empty, returns the same as :func:`get_question_hash`.
    Otherwise returns the first 8 chars of SHA-256(question + separator + system_prompt)
    so different system prompts produce distinct experiment identifiers.
    """
    if not system_prompt or not system_prompt.strip():
        return get_question_hash(question)
    payload = f"{question}\n---\n{system_prompt}".encode()
    return hashlib.sha256(payload).hexdigest()[:8]


def format_temperature(temp: float) -> str:
    """Format a temperature value with exactly one decimal place."""
    return f"{temp:.1f}"


def get_conversation_filename(
    model_slug: str,
    question_hash: str,
    temperature: float,
) -> str:
    """Build the canonical conversation JSON filename.

    Pattern: ``{model_slug}_{question_hash}_t{temperature}.json``
    """
    return f"{model_slug}_{question_hash}_t{format_temperature(temperature)}.json"
