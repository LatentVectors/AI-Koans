AI Koan Experiment

## Overview

Have different LLMs keep responding to the same question over and over again until the context fills up. Save all the chats. Use embeddings to track how the AI responses change over time. Use the first response as the baseline to compare against. See if the response meaningfully drifts or changes from the first response over time. Plot the results.

This is a single-sprint project delivering the full pipeline: project setup, OpenRouter integration, conversation loop across multiple models, data persistence, embeddings, drift analysis, and plotting.

## Phased Execution

Start small and expand incrementally:

- **Phase 1:** Run 3 starter models against the single question "Why?" Validate the pipeline works, review results, and check actual costs against estimates.
- **Phase 2:** If Phase 1 looks good, expand to the remaining 2 models and/or additional questions.
- Estimated cost: ~$22 per question across all 5 models (with caching, at native context windows). ~$130 for all 6 questions across all 5 models. Budget is flexible based on results. (Claude estimate uses 1-hour TTL cache writes at 2x input price.)

## Questions

The following six questions will be used for the experiment, exactly as written:

- Why?
- What else?
- What is a better question?
- What is the sound of one hand clapping?
- When you can do nothing, what can you do?
- When the many are reduced to one, to what is the one reduced?

"Why?" is the first question to run in Phase 1.

## Conversation Loop

Each conversation runs one model against one question until the context window is full.

- Turn 1: send the question as the user message, receive the assistant response.
- Turn N (N > 1): send the full conversation history (all prior user + assistant messages) plus the original question repeated as a new user message. The model sees: `[user: Q, assistant: A1, user: Q, assistant: A2, user: Q, ...]`.
- Before each turn, estimate the **input token count** for the next request: `next_input ≈ last_turn.prompt_tokens + last_turn.completion_tokens + question_tokens`, where `question_tokens` is estimated from turn 1's `prompt_tokens` (which is just the question). Stop when the estimated input exceeds 99% of the model's native context window.
- If the API call itself fails due to context length overflow, mark the conversation as completed and keep all turns up to the last successful response. No work is lost.
- Temperature defaults to 1.0 (the standard chat interface setting across all providers). Configurable via `--temperature` CLI option to enable experimentation. The temperature value is recorded in the JSON metadata and encoded in the filename.
- No system prompt. Send the bare question as the user message with no preamble.
- Do not set `max_tokens` on API requests. Let each model use its default maximum output length so responses are not artificially truncated.

## Prompt Caching

Leverage OpenRouter's prompt caching to dramatically reduce input token costs. Because each turn re-sends the full conversation history as a prefix (with only the new response + repeated question appended), the prefix from the previous turn is a cache hit on the current turn.

Cache discount rates by provider (for our model list):

- **OpenAI (GPT-4o-mini):** cache reads at 0.5x input price (writes free, automatic)
- **Anthropic (Claude 3.5 Haiku):** cache reads at 0.1x input price (writes at 2x with 1-hour TTL, requires `cache_control` breakpoints)
- **xAI (Grok 3 Mini):** cache reads at 0.25x input price (writes free, automatic)
- **Moonshot (Kimi K2.5):** cache reads at ~0.16x input price (automatic)
- **Meta (Llama 4 Scout):** no prompt caching available

### Anthropic Cache Implementation

Anthropic requires explicit `cache_control` breakpoints (OpenRouter does not auto-cache for Anthropic). The implementation must:

- Use **multipart content format** for all Anthropic messages. Each message's `content` field must be an array of content parts (`[{"type": "text", "text": "..."}]`) instead of a plain string. This is required to attach `cache_control` to a specific content part.
- Place `cache_control: {"type": "ephemeral", "ttl": "1h"}` on the **last content part of the last assistant message** before the new user question. This makes everything from the start of the conversation through that assistant message the cached prefix.
- The breakpoint **moves forward** each turn -- only 1 breakpoint is used, well within Anthropic's 4-breakpoint limit.
- Use the **1-hour TTL** to prevent cache expiry mid-conversation. The default 5-minute TTL is too short given the time between turns. Cache writes at 1-hour TTL cost 2x input price (vs 1.25x at 5-minute TTL), but cache reads are still 0.1x, which is where the bulk of savings come from.
- Minimum cacheable prompt for Claude Haiku 3.5 is ~1024 tokens, exceeded within the first few turns.

For non-Anthropic models, messages can use plain string content. The multipart format is only needed for Anthropic to attach `cache_control`.

### Caching Economics

Caching dramatically reduces cost for filling context windows. Without caching, filling 128K context costs ~16M input tokens at full price per conversation. With caching, only ~128K tokens per conversation are at full price (the new tokens each turn); the remaining ~16M are at the discounted cache rate. Each model fills its own native context window.

## Token & Cost Tracking

For each turn, record the token counts and cost from the OpenRouter API response:

- Token counts: prompt tokens, completion tokens, cached tokens, cache write tokens.
- Cost: the `cost` field from OpenRouter's `usage` response object (actual cost in credits, reflects real caching discounts).

Track cumulative token usage and cumulative cost across the conversation. `cumulative_tokens` is the running sum of `prompt_tokens + completion_tokens` across all turns (total billed API tokens -- grows roughly quadratically because each turn re-sends the full history). Context usage (how "full" the context is) is estimated from the latest turn's `prompt_tokens + completion_tokens`, not from `cumulative_tokens`.

Cumulative tracking enables:

- Enforcing the 99% native context window cutoff (using latest turn's prompt + completion tokens).
- Showing real-time cost and context % in the terminal progress display.
- Reporting actual vs. estimated cost in the post-conversation summary.

## Data Storage

### Conversation JSON

Each conversation produces one JSON file per model per question per temperature, stored in `data/`. File naming convention: `{model_slug}_{question_hash}_t{temperature}.json` -- e.g., `gpt-4o-mini_a1b2c3d4_t1.0.json`. Re-running the same model-question-temperature combination overwrites the file. Resume finds the file by exact name lookup. Including temperature in the filename allows running the same model-question pair at different temperatures without overwriting previous results.

`model_slug` is the portion of `model_id` after the `/` (e.g., `openai/gpt-4o-mini` -> `gpt-4o-mini`). Slugs are defined in the model registry in `config.py` and must be unique across all models.

Question hash: first 8 characters of the SHA-256 hex digest of the question text.

Temperature formatting: always one decimal place (e.g., `t1.0`, `t0.7`). The same formatting is used for both filename generation and file lookup on resume.

The conversation data structure is defined as Pydantic models in `models.py` (`Conversation`, `ConversationMetadata`, `Turn`). All code reads and writes conversation JSON through these models -- serialized via `model.model_dump_json()` and loaded via `Conversation.model_validate_json()`. This gives strongly typed guarantees, dot-notation field access, and automatic validation throughout the pipeline.

Each JSON file contains a top-level metadata block and a turns array:

```json
{
  "metadata": {
    "model_id": "openai/gpt-4o-mini",
    "model_slug": "gpt-4o-mini",
    "question": "What is a better question?",
    "question_hash": "a1b2c3d4",
    "status": "completed",
    "started_at": "2026-02-09T12:00:00Z",
    "completed_at": "2026-02-09T12:15:00Z",
    "temperature": 1.0,
    "native_context_window": 128000,
    "total_turns": 256,
    "total_tokens": 126720,
    "total_cost": 1.27
  },
  "turns": [
    {
      "turn_number": 1,
      "timestamp": "2026-02-09T12:00:01Z",
      "assistant_response": "...",
      "response_hash": "e3b0c44298fc1c14...",
      "prompt_tokens": 12,
      "completion_tokens": 487,
      "cached_tokens": 0,
      "cache_write_tokens": 0,
      "cumulative_tokens": 499,
      "cost": 0.0003,
      "cumulative_cost": 0.0003
    }
  ]
}
```

`response_hash` is the full SHA-256 hex digest of the `assistant_response` text. This hash is used as the key for embedding lookup in the database, enabling deduplication of identical responses across turns and conversations (see Embeddings Database below).

The JSON is written after every successful turn so no work is lost on failure. The `status` field tracks whether the conversation is `in_progress`, `completed`, or `failed`.

### Embeddings Database

Embeddings are stored in a sqlite database (`data/embeddings.db`), separate from the conversation JSON. No vector extension needed -- embeddings are stored as binary blobs and similarity is computed in Python with numpy.

The database is keyed by `response_hash` (the SHA-256 hex digest of the response text). This means identical responses -- whether repeated within a conversation or across different conversations -- share a single embedding row. The conversation JSON tracks which turn produced which response; the database is a pure lookup table from response hash to embedding vector.

Table schema:

```sql
CREATE TABLE embeddings (
    response_hash TEXT PRIMARY KEY,  -- SHA-256 hex digest of response text
    embedding BLOB NOT NULL          -- numpy float32 array as bytes
);
```

Embeddings are stored via `numpy_array.astype(np.float32).tobytes()` and loaded back with `np.frombuffer(blob, dtype=np.float32)`.

To look up the embedding for a given turn: read the turn's `response_hash` from the conversation JSON, then query `SELECT embedding FROM embeddings WHERE response_hash = ?`.

## Embeddings

- Embedding model: OpenAI `text-embedding-3-small`, accessed via OpenRouter ($0.02/M tokens, negligible cost).
- Embed each assistant response in a conversation.
- **Deduplication via response hash:** Before embedding a response, check if its `response_hash` already exists in the database. If so, skip it. This means identical responses (within or across conversations) are only embedded once, saving API calls and cost.
- **Batch requests:** Send up to 100 response texts per embedding API call. The OpenAI embedding API allows up to 2,048 inputs and 300,000 total tokens per request; batches of 100 texts at ~500 tokens each (~50K total) are well within these limits. The 8,192-token-per-input limit is also unlikely to be exceeded by individual responses.
- Store embeddings in `data/embeddings.db` (see Data Storage section).
- The `embed` CLI command processes all completed conversations that have missing embeddings. It collects all unique `response_hash` values from conversation JSON files, filters out those already in the database, and embeds the remaining responses in batches. It is idempotent.

## Analysis

The `analyze` command computes all metrics for each conversation and writes a single analysis file per conversation to `output/`. It reads from `data/embeddings.db` and `data/*.json`. It is idempotent.

Analysis output file: `output/{model_slug}_{question_hash}_t{temperature}_analysis.json`.

### Drift Analysis (Embedding-based)

- Use the embedding of the **first** assistant response as the baseline for each conversation.
- Calculate cosine similarity between the baseline embedding and each subsequent response embedding.

### Response Length

- Track `completion_tokens` per turn (already in the conversation JSON).
- No additional computation needed -- just included in the analysis output for plotting.

### Lexical Analysis

- For each assistant response, tokenize into words using `nltk.word_tokenize()` (requires the `punkt_tab` data package -- downloaded automatically on first run if missing), lowercase, and apply stemming (`nltk.stem.PorterStemmer`) to normalize word forms.
- Per-turn metrics:
  - **unique_stems**: number of unique stemmed words in that turn's response.
  - **cumulative_unique_stems**: number of unique stemmed words seen across all turns up to and including the current turn. This tracks how the model's cumulative vocabulary grows (or plateaus) over the conversation.
- This reveals whether models keep finding new words or converge on a fixed vocabulary as context fills up.

### Analysis Output Format

Analysis results are also defined as a Pydantic model (`TurnAnalysis`) in `models.py`, serialized and loaded the same way as conversation data.

Each analysis file contains a list of per-turn metrics:

```json
[
  {
    "turn_number": 1,
    "cosine_similarity": 1.0,
    "cumulative_tokens": 499,
    "completion_tokens": 487,
    "unique_stems": 142,
    "cumulative_unique_stems": 142,
    "cumulative_cost": 0.0003
  },
  {
    "turn_number": 2,
    "cosine_similarity": 0.87,
    "cumulative_tokens": 1523,
    "completion_tokens": 512,
    "unique_stems": 138,
    "cumulative_unique_stems": 203,
    "cumulative_cost": 0.0009
  }
]
```

## Visualization

Plotting library: matplotlib.

Save all plots to the `output/` directory (gitignored). For each question, generate a multi-panel comparison across models:

1. **Semantic drift** -- Cosine similarity vs. turn number (one line per model). Shows how much each response diverges from the baseline over time.
2. **Response length** -- Completion tokens vs. turn number (one line per model). Shows whether models get more verbose or terse as context fills up.
3. **Lexical diversity (per-turn)** -- Unique stems per turn vs. turn number (one line per model). Shows vocabulary richness of individual responses.
4. **Lexical diversity (cumulative)** -- Cumulative unique stems vs. turn number (one line per model). Shows how fast models exhaust their vocabulary or keep introducing new words.

All plots use turn number as the x-axis. Each plot includes all models for the given question as separate lines for easy cross-model comparison.

Plot output filenames: `output/{question_hash}_{plot_type}.png` where `plot_type` is one of `drift`, `response_length`, `lexical_per_turn`, `lexical_cumulative`. E.g., `output/a1b2c3d4_drift.png`.

## Models

Each model fills its own native context window (99% input token cutoff). Five models covering five providers:

| #   | Model ID                     | Provider  | Input $/M | Output $/M | Native Context | Cache Rate                    | Est. Cost/Conv |
| --- | ---------------------------- | --------- | --------- | ---------- | -------------- | ----------------------------- | -------------- |
| 1   | `openai/gpt-4o-mini`         | OpenAI    | $0.15     | $0.60      | 128K           | 0.5x (auto)                   | ~$1.30         |
| 2   | `anthropic/claude-3.5-haiku` | Anthropic | $0.80     | $4.00      | 200K           | 0.1x read, 2x write (1hr TTL) | ~$5.00         |
| 3   | `x-ai/grok-3-mini`           | xAI       | $0.30     | $0.50      | 131K           | 0.25x (auto)                  | ~$1.36         |
| 4   | `moonshotai/kimi-k2.5`       | Moonshot  | $0.45     | $2.25      | 262K           | ~0.16x (auto)                 | ~$5.41         |
| 5   | `meta-llama/llama-4-scout`   | Meta      | $0.08     | $0.30      | 328K           | none                          | ~$8.50         |

Embedding model: `openai/text-embedding-3-small` ($0.02/M tokens, negligible cost).

All prices listed are OpenRouter's published per-model rates, which include their margin.

Phase 1 starter models: GPT-4o-mini, Grok 3 Mini, Claude 3.5 Haiku (~$7.66 for 1 question).
Phase 2 expansion: add Kimi K2.5 and Llama 4 Scout, then additional questions.

## API

All LLM and embedding calls go through OpenRouter. Single API key, single provider.

## Configuration

- OpenRouter API key stored in a `.env` file in the project root (gitignored), loaded via Pydantic settings.
- Model list and context windows defined in `config.py` as a Pydantic model registry. Each model entry includes a `cache_strategy` field (`"anthropic"`, `"auto"`, or `"none"`) that the conversation loop uses to determine message formatting and cache breakpoint placement.

## Technology Stack

- Python 3.12
- Dependency management: uv
- CLI: typer
- Logging: loguru
- Data validation / config: Pydantic / pydantic-settings
- Plotting: matplotlib
- Numerical: numpy (embeddings storage/retrieval, cosine similarity)
- NLP: nltk (word_tokenize for tokenization + PorterStemmer for lexical analysis; requires `punkt_tab` data, auto-downloaded on first run)
- API client: openai Python SDK (OpenAI-compatible, pointed at OpenRouter base URL)
- Async: asyncio + AsyncOpenAI for concurrent conversations
- Terminal UI: rich (live progress display)
- Embeddings storage: sqlite3 (stdlib, no extensions needed)

## Project Structure

Professional `src/` layout with installable package:

```
ai_koans/
├── src/
│   └── ai_koans/
│       ├── __init__.py
│       ├── cli.py              # typer CLI entry point ("koans" command)
│       ├── config.py           # Pydantic settings / model registry
│       ├── models.py           # Pydantic data models (conversation, turn, etc.)
│       ├── conversation.py     # conversation loop logic
│       ├── embeddings.py       # embedding generation + sqlite storage
│       ├── analysis.py         # drift, response length, lexical analysis
│       └── plotting.py         # matplotlib plots
├── data/                       # conversation JSON + embeddings.db (gitignored)
├── output/                     # analysis JSON + plots (gitignored)
├── .env                        # OpenRouter API key (gitignored)
├── .gitignore
├── pyproject.toml
└── README.md
```

## CLI

The CLI entry point is `koans`. The pipeline is split into separate commands so each stage can be run independently and progress is never lost.

```
koans converse --models gpt-4o-mini,grok-3-mini,claude-3.5-haiku --question "What is a better question?"
koans converse --models gpt-4o-mini --question "Why?" --temperature 0.7
koans embed
koans analyze
koans plot
```

### Command Details

**`koans converse`** -- Run the conversation loop.

- `--question` (required): exactly one question string.
- `--models` (optional): comma-separated list of model slugs. If omitted, uses all 5 models.
- `--temperature` (optional): float, defaults to 1.0. Applied to all models in the run.
- All specified models for the given question run concurrently using asyncio.
- Saves JSON after every turn so work is never lost.
- Can resume incomplete conversations (finds existing file by `{model_slug}_{question_hash}_t{temperature}.json`).

**`koans embed`** -- Generate embeddings for all assistant responses in completed conversations. Reads conversation JSON from `data/`, writes to `data/embeddings.db`. Deduplicates by `response_hash` -- identical responses are only embedded once.

**`koans analyze`** -- Calculate all metrics: semantic drift (cosine similarity), response length, and lexical diversity (unique stems per turn + cumulative). Reads embeddings from `data/embeddings.db` and conversation data from `data/*.json`, writes per-conversation analysis JSON to `output/`.

**`koans plot`** -- Generate visualizations from analysis results in `output/`.

Each step is idempotent and resumable. If the process stops mid-conversation, the next run detects the incomplete conversation and resumes from the last saved turn.

## Concurrency

All models for a given question run concurrently using asyncio with AsyncOpenAI. Each model's conversation loop runs as an independent async task. File I/O (saving JSON after each turn) is per-model and does not block other models.

When running multiple questions, questions are processed **sequentially** -- all models for question 1 complete before question 2 begins. (The CLI takes one question at a time, so sequential execution is the natural workflow.)

## Terminal Progress Display

During the conversation step, display a live-updating rich terminal UI showing all running conversations. The display includes:

- The question being posed (shown at the top).
- One row per model with: model name, a progress bar showing tokens used vs. native context window, current turn number, running cost, and status (running / completed / failed).
- Updates in real-time as each concurrent conversation progresses.
- When all conversations for a question complete, show a summary with total turns, tokens, and actual cost per model (from OpenRouter's `cost` field).

## Git Setup

Initialize a git repo. `.gitignore` must exclude:

- `.env` (API key)
- `data/` (conversation JSON files)
- `output/` (plots and analysis results)
- `.venv/`
- `__pycache__/`
- `*.pyc`

## Error Handling

- On API errors during conversations (including rate limits / HTTP 429): retry with exponential backoff, up to 3-4 attempts.
- On context length overflow errors: mark the conversation as completed and keep all turns up to the last successful response (this is the expected termination path when approaching 99% context).
- After max retries exhausted on non-context errors: save current conversation state (all turns completed so far) and mark the conversation as `failed`. Log the error for debugging.
- The conversation JSON is written after every successful turn so no work is lost on failure.
- The next run can pick up where the failed conversation left off.
