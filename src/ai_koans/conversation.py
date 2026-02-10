"""Conversation loop: run LLMs against a repeated question until context fills."""

from __future__ import annotations

import asyncio
import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from loguru import logger
from openai import AsyncOpenAI

from ai_koans.config import (
    ModelConfig,
    get_conversation_filename,
    get_model_by_slug,
    get_question_hash,
    get_settings,
)
from ai_koans.models import Conversation, ConversationMetadata, Turn

# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------

# progress_callback(model_slug, turn_number, context_used, native_ctx, cumulative_cost, status)
ProgressCallback = Callable[[str, int, int, int, float, str], None] | None


# ---------------------------------------------------------------------------
# API client
# ---------------------------------------------------------------------------


def create_api_client() -> AsyncOpenAI:
    """Return an :class:`AsyncOpenAI` client configured for OpenRouter."""
    settings = get_settings()
    return AsyncOpenAI(
        api_key=settings.OPENROUTER_API_KEY,
        base_url=settings.OPENROUTER_BASE_URL,
        max_retries=0,  # We handle retries ourselves
    )


# ---------------------------------------------------------------------------
# Message building (with Anthropic cache support)
# ---------------------------------------------------------------------------


def build_messages(
    question: str,
    turns: list[Turn],
    model_config: ModelConfig,
) -> list[dict[str, Any]]:
    """Construct the message list for the next API call.

    Pattern: ``[user: Q, assistant: A1, user: Q, assistant: A2, ..., user: Q]``

    **Anthropic cache support** (``cache_strategy == "anthropic"``):

    * All message ``content`` fields use the multipart array format
      ``[{"type": "text", "text": "..."}]`` instead of plain strings.
    * A ``cache_control`` breakpoint is placed on the **last content part of
      the last assistant message** so everything up to that point becomes the
      cached prefix.  Only one breakpoint is used; it moves forward each turn.
    * On turn 1 (no prior assistant messages) the list is simply
      ``[{"role": "user", "content": [{"type": "text", "text": question}]}]``
      with **no** ``cache_control``, since there is nothing to cache yet.

    For non-Anthropic models, ``content`` is a plain string.
    """
    is_anthropic = model_config.cache_strategy == "anthropic"
    messages: list[dict[str, Any]] = []

    for i, turn in enumerate(turns):
        # --- User message (the question) ---
        if is_anthropic:
            messages.append({
                "role": "user",
                "content": [{"type": "text", "text": question}],
            })
        else:
            messages.append({"role": "user", "content": question})

        # --- Assistant message ---
        is_last_assistant = i == len(turns) - 1

        if is_anthropic:
            content_part: dict[str, Any] = {
                "type": "text",
                "text": turn.assistant_response,
            }
            # Place cache breakpoint on the last content part of the last
            # assistant message (moves forward each turn; only 1 breakpoint).
            if is_last_assistant:
                content_part["cache_control"] = {
                    "type": "ephemeral",
                    "ttl": "1h",
                }
            messages.append({
                "role": "assistant",
                "content": [content_part],
            })
        else:
            messages.append({
                "role": "assistant",
                "content": turn.assistant_response,
            })

    # --- Final user message (the repeated question) ---
    if is_anthropic:
        messages.append({
            "role": "user",
            "content": [{"type": "text", "text": question}],
        })
    else:
        messages.append({"role": "user", "content": question})

    return messages


# ---------------------------------------------------------------------------
# Context-window check
# ---------------------------------------------------------------------------


def should_continue(
    last_prompt_tokens: int,
    last_completion_tokens: int,
    question_tokens: int,
    native_context_window: int,
) -> bool:
    """Return ``True`` if the next turn is estimated to fit in the context.

    Estimates ``next_input ≈ last_prompt_tokens + last_completion_tokens +
    question_tokens`` and returns ``False`` when it exceeds 99 % of the
    model's native context window.
    """
    next_input = last_prompt_tokens + last_completion_tokens + question_tokens
    return next_input < 0.99 * native_context_window


# ---------------------------------------------------------------------------
# Helpers: error detection & response parsing
# ---------------------------------------------------------------------------


def _is_context_overflow_error(error: Exception) -> bool:
    """Return ``True`` if *error* signals a context-length overflow."""
    msg = str(error).lower()
    indicators = [
        "context length",
        "context_length",
        "maximum context",
        "token limit",
        "too many tokens",
        "max_tokens",
        "context window",
        "prompt is too long",
        "input too long",
        "request too large",
    ]
    return any(ind in msg for ind in indicators)


def _extract_cost(response: Any) -> float:
    """Pull the actual cost from an OpenRouter chat-completion response.

    OpenRouter may surface the cost in several locations; we try each in
    order and fall back to ``0.0``.
    """
    # 1. response.usage.cost (some providers)
    try:
        usage = getattr(response, "usage", None)
        if usage is not None:
            cost = getattr(usage, "cost", None)
            if cost is not None:
                return float(cost)
            # Pydantic model_extra on the usage object
            extra = getattr(usage, "model_extra", None) or {}
            if "cost" in extra and extra["cost"] is not None:
                return float(extra["cost"])
    except (TypeError, ValueError):
        pass

    # 2. Top-level response.cost or response.model_extra["cost"]
    try:
        cost = getattr(response, "cost", None)
        if cost is not None:
            return float(cost)
        extra = getattr(response, "model_extra", None) or {}
        if "cost" in extra and extra["cost"] is not None:
            return float(extra["cost"])
    except (TypeError, ValueError):
        pass

    return 0.0


def _extract_cache_tokens(usage: Any) -> tuple[int, int]:
    """Return ``(cached_tokens, cache_write_tokens)`` from API usage info."""
    cached_tokens = 0
    cache_write_tokens = 0

    try:
        # OpenAI-style prompt_tokens_details
        details = getattr(usage, "prompt_tokens_details", None)
        if details is not None:
            cached_tokens = int(getattr(details, "cached_tokens", 0) or 0)

        # OpenRouter / Anthropic may report via model_extra
        extra = getattr(usage, "model_extra", None) or {}
        if not cached_tokens:
            cached_tokens = int(extra.get("cached_tokens", 0) or 0)
        cache_write_tokens = int(
            extra.get("cache_creation_input_tokens", 0)
            or extra.get("cache_write_tokens", 0)
            or 0
        )
    except (TypeError, ValueError):
        pass

    return cached_tokens, cache_write_tokens


# ---------------------------------------------------------------------------
# API call with retry
# ---------------------------------------------------------------------------


async def _api_call_with_retry(
    client: AsyncOpenAI,
    model_id: str,
    messages: list[dict[str, Any]],
    temperature: float,
    max_retries: int = 4,
) -> Any:
    """Call the chat-completions API with exponential-backoff retry.

    Context-overflow errors are **not** retried (they are deterministic).
    After *max_retries* total attempts, the last exception is re-raised.
    """
    last_error: Exception | None = None

    for attempt in range(max_retries):
        try:
            return await client.chat.completions.create(
                model=model_id,
                messages=messages,  # type: ignore[arg-type]
                temperature=temperature,
            )
        except Exception as e:
            last_error = e

            if _is_context_overflow_error(e):
                raise

            if attempt < max_retries - 1:
                wait = 2**attempt  # 1 s, 2 s, 4 s
                logger.warning(
                    f"API call failed (attempt {attempt + 1}/{max_retries}), "
                    f"retrying in {wait}s: {e}"
                )
                await asyncio.sleep(wait)
            else:
                logger.error(
                    f"API call failed after {max_retries} attempts: {e}"
                )
                raise

    # Unreachable, but keeps the type checker happy.
    assert last_error is not None
    raise last_error


# ---------------------------------------------------------------------------
# Single conversation loop
# ---------------------------------------------------------------------------


async def run_single_conversation(
    model_config: ModelConfig,
    question: str,
    temperature: float,
    data_dir: Path | str,
    progress_callback: ProgressCallback = None,
) -> Conversation:
    """Run one model against one question until the context window fills.

    * Saves JSON after every successful turn (no work lost on failure).
    * Supports resume: if an in-progress file already exists, continues
      from the last saved turn.
    * On context overflow, marks the conversation **completed** and keeps
      all prior turns.
    * On non-context errors after max retries, marks as **failed** and
      returns what we have.
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    question_hash = get_question_hash(question)
    filename = get_conversation_filename(
        model_config.model_slug, question_hash, temperature
    )
    filepath = data_dir / filename
    client = create_api_client()

    # -- Resume or start fresh ------------------------------------------------

    if filepath.exists():
        conversation = Conversation.load(filepath)
        if conversation.metadata.status == "completed":
            logger.info(f"{model_config.model_slug}: Already completed, skipping")
            if progress_callback:
                last = conversation.turns[-1] if conversation.turns else None
                ctx = (last.prompt_tokens + last.completion_tokens) if last else 0
                progress_callback(
                    model_config.model_slug,
                    conversation.metadata.total_turns,
                    ctx,
                    model_config.native_context_window,
                    conversation.metadata.total_cost,
                    "completed",
                )
            return conversation
        logger.info(
            f"{model_config.model_slug}: Resuming from turn "
            f"{len(conversation.turns)}"
        )
    else:
        conversation = Conversation(
            metadata=ConversationMetadata(
                model_id=model_config.model_id,
                model_slug=model_config.model_slug,
                question=question,
                question_hash=question_hash,
                status="in_progress",
                started_at=datetime.now(timezone.utc).isoformat(),
                temperature=temperature,
                native_context_window=model_config.native_context_window,
                total_turns=0,
                total_tokens=0,
                total_cost=0.0,
            ),
            turns=[],
        )

    # -- Cumulative tracking --------------------------------------------------

    cumulative_tokens = conversation.metadata.total_tokens
    cumulative_cost = conversation.metadata.total_cost

    # Estimate question_tokens from turn 1's prompt_tokens (which is just the
    # question on the first call).
    question_tokens: int | None = None
    if conversation.turns:
        question_tokens = conversation.turns[0].prompt_tokens

    # -- Main loop ------------------------------------------------------------

    try:
        while True:
            turn_number = len(conversation.turns) + 1

            # Context-window gate (skip on turn 1 when we have no estimate yet)
            if conversation.turns and question_tokens is not None:
                last = conversation.turns[-1]
                if not should_continue(
                    last.prompt_tokens,
                    last.completion_tokens,
                    question_tokens,
                    model_config.native_context_window,
                ):
                    logger.info(
                        f"{model_config.model_slug}: Context window ~full "
                        f"after turn {turn_number - 1}, stopping"
                    )
                    break

            # Build the message list
            messages = build_messages(question, conversation.turns, model_config)

            # ---- API call with retry ----------------------------------------
            try:
                response = await _api_call_with_retry(
                    client, model_config.model_id, messages, temperature
                )
            except Exception as e:
                if _is_context_overflow_error(e):
                    # Expected termination -- keep all prior turns
                    logger.info(
                        f"{model_config.model_slug}: Context overflow at turn "
                        f"{turn_number}, keeping {len(conversation.turns)} turns"
                    )
                    break

                # Non-context error after max retries → mark failed
                logger.error(
                    f"{model_config.model_slug}: Failed at turn "
                    f"{turn_number}: {e}"
                )
                conversation.metadata.status = "failed"
                conversation.metadata.total_turns = len(conversation.turns)
                conversation.metadata.total_tokens = cumulative_tokens
                conversation.metadata.total_cost = cumulative_cost
                conversation.save(filepath)
                if progress_callback:
                    last = conversation.turns[-1] if conversation.turns else None
                    ctx = (
                        (last.prompt_tokens + last.completion_tokens)
                        if last
                        else 0
                    )
                    progress_callback(
                        model_config.model_slug,
                        len(conversation.turns),
                        ctx,
                        model_config.native_context_window,
                        cumulative_cost,
                        "failed",
                    )
                return conversation

            # ---- Extract response data --------------------------------------

            choice = response.choices[0]
            assistant_response = choice.message.content or ""

            usage = response.usage
            prompt_tokens = usage.prompt_tokens or 0
            completion_tokens = usage.completion_tokens or 0
            cached_tokens, cache_write_tokens = _extract_cache_tokens(usage)
            cost = _extract_cost(response)

            # Estimate question tokens from turn 1
            if turn_number == 1:
                question_tokens = prompt_tokens

            response_hash = hashlib.sha256(
                assistant_response.encode()
            ).hexdigest()

            # ---- Update cumulative tracking ---------------------------------

            cumulative_tokens += prompt_tokens + completion_tokens
            cumulative_cost += cost

            turn = Turn(
                turn_number=turn_number,
                timestamp=datetime.now(timezone.utc).isoformat(),
                assistant_response=assistant_response,
                response_hash=response_hash,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cached_tokens=cached_tokens,
                cache_write_tokens=cache_write_tokens,
                cumulative_tokens=cumulative_tokens,
                cost=cost,
                cumulative_cost=cumulative_cost,
            )

            conversation.turns.append(turn)
            conversation.metadata.total_turns = len(conversation.turns)
            conversation.metadata.total_tokens = cumulative_tokens
            conversation.metadata.total_cost = cumulative_cost
            conversation.save(filepath)

            logger.debug(
                f"{model_config.model_slug} turn {turn_number}: "
                f"prompt={prompt_tokens} completion={completion_tokens} "
                f"cached={cached_tokens} cost={cost:.6f}"
            )

            if progress_callback:
                progress_callback(
                    model_config.model_slug,
                    turn_number,
                    prompt_tokens + completion_tokens,
                    model_config.native_context_window,
                    cumulative_cost,
                    "running",
                )

    except Exception:
        # Truly unexpected error -- persist what we have and re-raise
        if conversation.metadata.status == "in_progress":
            conversation.metadata.status = "failed"
            conversation.metadata.total_turns = len(conversation.turns)
            conversation.metadata.total_tokens = cumulative_tokens
            conversation.metadata.total_cost = cumulative_cost
            conversation.save(filepath)
        raise

    # -- Mark completed -------------------------------------------------------

    conversation.metadata.status = "completed"
    conversation.metadata.completed_at = datetime.now(timezone.utc).isoformat()
    conversation.metadata.total_turns = len(conversation.turns)
    conversation.metadata.total_tokens = cumulative_tokens
    conversation.metadata.total_cost = cumulative_cost
    conversation.save(filepath)

    if progress_callback:
        last = conversation.turns[-1] if conversation.turns else None
        ctx = (last.prompt_tokens + last.completion_tokens) if last else 0
        progress_callback(
            model_config.model_slug,
            conversation.metadata.total_turns,
            ctx,
            model_config.native_context_window,
            cumulative_cost,
            "completed",
        )

    logger.info(
        f"{model_config.model_slug}: Completed "
        f"{conversation.metadata.total_turns} turns, "
        f"cost=${conversation.metadata.total_cost:.4f}"
    )

    return conversation


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


async def run_conversations(
    model_slugs: list[str],
    question: str,
    temperature: float,
    data_dir: Path | str,
    progress_callback: ProgressCallback = None,
) -> list[Conversation]:
    """Launch concurrent conversations for all specified models.

    Each model runs as an independent :func:`asyncio.Task`.  Returns a
    list of :class:`Conversation` objects when all tasks complete.
    """
    tasks = []
    for slug in model_slugs:
        model_config = get_model_by_slug(slug)
        task = asyncio.create_task(
            run_single_conversation(
                model_config=model_config,
                question=question,
                temperature=temperature,
                data_dir=data_dir,
                progress_callback=progress_callback,
            ),
            name=f"converse-{slug}",
        )
        tasks.append(task)

    results = await asyncio.gather(*tasks, return_exceptions=True)

    conversations: list[Conversation] = []
    for slug, result in zip(model_slugs, results):
        if isinstance(result, BaseException):
            logger.error(f"{slug}: Conversation failed: {result}")
            # Try to load the saved (possibly failed) conversation from disk
            qhash = get_question_hash(question)
            fname = get_conversation_filename(slug, qhash, temperature)
            fpath = Path(data_dir) / fname
            if fpath.exists():
                conversations.append(Conversation.load(fpath))
        else:
            conversations.append(result)

    return conversations
