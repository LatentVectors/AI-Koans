# Spec Tasks

## Execution Summary

```
STAGE 1 ─ Scaffolding
[1. Project Setup]
         ↓
STAGE 2 ─ Core Data Layer
[2. Config & Data Models]
         ↓
STAGE 3 ─ Conversation Engine
[3. Conversation Loop] → [4. Anthropic Caching]
         ↓
STAGE 4 ─ CLI & Orchestration
[5. CLI & Terminal Progress Display]
         ↓
STAGE 5 ─ Post-Processing
[6. Embeddings Pipeline || 7. Analysis Pipeline]
         ↓
STAGE 6 ─ Visualization
[8. Plotting]
```

**Notes:**

- Task 4 extends conversation.py from Task 3 with Anthropic-specific message formatting
- Task 5 wires up the `converse` command with async concurrency and rich progress; depends on Tasks 3+4
- Tasks 6 and 7 can be written in parallel, but at runtime `embed` must run before `analyze`
- Task 8 reads analysis output from Task 7

## Tasks

- [x] 1. Project Scaffolding & Dependencies
  - [x] 1.1 Create directory structure: `src/ai_koans/`, `data/`, `output/`, with `__init__.py` in the package
  - [x] 1.2 Create `pyproject.toml` with `[project]` metadata (name=`ai-koans`, python>=3.12), `[project.scripts]` entry (`koans = "ai_koans.cli:app"`), and `[build-system]` using hatchling; add all dependencies: typer, loguru, pydantic, pydantic-settings, matplotlib, numpy, nltk, openai, rich, python-dotenv
  - [x] 1.3 Create `.gitignore` excluding `.env`, `data/`, `output/`, `.venv/`, `__pycache__/`, `*.pyc`
  - [x] 1.4 Create `.env.example` with `OPENROUTER_API_KEY=your-key-here` as a template
  - [x] 1.5 Initialize git repo and make initial commit
  - [x] 1.6 Create virtual environment with `uv venv` and install dependencies with `uv pip install -e ".[dev]"` (or `uv sync`)

- [x] 2. Configuration & Data Models
  - [x] 2.1 Create `config.py`: define a `ModelConfig` Pydantic model with fields `model_id`, `model_slug` (unique), `provider`, `native_context_window`, `cache_strategy` (literal: `"anthropic"` | `"auto"` | `"none"`); define `MODEL_REGISTRY` list with all 5 models and their specs from the models table
  - [x] 2.2 Create `config.py` settings: define a `Settings` class using `pydantic-settings` with `OPENROUTER_API_KEY` loaded from `.env`; include `OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"`; expose a cached `get_settings()` function
  - [x] 2.3 Add helper functions to `config.py`: `get_model_by_slug(slug) -> ModelConfig`, `get_question_hash(question) -> str` (first 8 chars of SHA-256 hex), `format_temperature(temp) -> str` (always one decimal place), `get_conversation_filename(model_slug, question_hash, temperature) -> str`
  - [x] 2.4 Create `models.py`: define `Turn` Pydantic model with fields: `turn_number`, `timestamp`, `assistant_response`, `response_hash` (full SHA-256 hex of response text), `prompt_tokens`, `completion_tokens`, `cached_tokens`, `cache_write_tokens`, `cumulative_tokens`, `cost`, `cumulative_cost`
  - [x] 2.5 Create `models.py`: define `ConversationMetadata` model with fields: `model_id`, `model_slug`, `question`, `question_hash`, `status` (literal: `"in_progress"` | `"completed"` | `"failed"`), `started_at`, `completed_at` (optional), `temperature`, `native_context_window`, `total_turns`, `total_tokens`, `total_cost`
  - [x] 2.6 Create `models.py`: define `Conversation` model with `metadata: ConversationMetadata` and `turns: list[Turn]`; add methods for JSON serialization (`save(path)` using `model_dump_json`) and deserialization (`load(path)` classmethod using `model_validate_json`)
  - [x] 2.7 Create `models.py`: define `TurnAnalysis` Pydantic model with fields: `turn_number`, `cosine_similarity`, `cumulative_tokens`, `completion_tokens`, `unique_stems`, `cumulative_unique_stems`, `cumulative_cost`

- [x] 3. Conversation Loop Core
  - [x] 3.1 Create `conversation.py`: implement `create_api_client()` returning an `AsyncOpenAI` client configured with the OpenRouter base URL and API key from settings
  - [x] 3.2 Implement message building: `build_messages(question, turns, model_config)` that constructs the message list `[user: Q, assistant: A1, user: Q, assistant: A2, ..., user: Q]` from conversation history. For non-Anthropic models, use plain string `content`. Return the messages list ready for the API call
  - [x] 3.3 Implement the context window check: `should_continue(last_prompt_tokens, last_completion_tokens, question_tokens, native_context_window) -> bool` that estimates `next_input ≈ last_prompt_tokens + last_completion_tokens + question_tokens` and returns `False` when it exceeds 99% of the native context window
  - [x] 3.4 Implement `run_single_conversation(model_config, question, temperature, data_dir, progress_callback)`: the main async loop that runs one model against one question. On turn 1, estimate `question_tokens` from the response's `prompt_tokens`. Each turn: call the API (no `max_tokens`, temperature from arg), extract token counts and cost from response, compute `response_hash`, build `Turn`, update cumulative tracking, save the `Conversation` JSON to disk, check context window cutoff. Handle resume by loading existing file and continuing from last turn
  - [x] 3.5 Implement error handling: wrap API calls with retry logic (exponential backoff, 3-4 attempts). On context length overflow errors, mark conversation `completed` and keep all prior turns. On non-context errors after max retries, mark as `failed` and save state. Detect context overflow from the API error response
  - [x] 3.6 Implement `run_conversations(model_slugs, question, temperature, data_dir)`: the async orchestrator that launches `run_single_conversation` as concurrent `asyncio.Task` instances for all specified models. Returns results when all tasks complete

- [x] 4. Anthropic Cache Support
  - [x] 4.1 Extend `build_messages` in `conversation.py` to handle Anthropic models: when `model_config.cache_strategy == "anthropic"`, format all message `content` fields as multipart arrays (`[{"type": "text", "text": "..."}]`) instead of plain strings
  - [x] 4.2 Implement cache breakpoint placement: on the last content part of the last assistant message, attach `"cache_control": {"type": "ephemeral", "ttl": "1h"}`. The breakpoint moves forward each turn. Only 1 breakpoint is used
  - [x] 4.3 Verify that on turn 1 (no assistant messages yet), the message list is just `[{"role": "user", "content": [{"type": "text", "text": question}]}]` with no cache_control, since there is no prior assistant message to cache

- [x] 5. CLI & Terminal Progress Display
  - [x] 5.1 Create `cli.py`: define the typer app with `koans` as the entry point. Implement the `converse` command with options: `--question` (required, str), `--models` (optional, comma-separated slugs, defaults to all), `--temperature` (optional, float, defaults to 1.0)
  - [x] 5.2 In the `converse` command: validate model slugs against the registry, compute question hash, ensure `data/` directory exists, then call `run_conversations` via `asyncio.run()`
  - [x] 5.3 Implement rich live progress display: show the question at the top, one row per model with model name, a progress bar (tokens used vs. native context window), current turn number, running cost, and status (running / completed / failed). Update in real-time via the `progress_callback` from `run_single_conversation`
  - [x] 5.4 Implement completion summary: when all conversations finish, print a table with per-model totals: model name, total turns, total tokens, actual cost (from OpenRouter's cost field)
  - [x] 5.5 Add stub commands for `embed`, `analyze`, and `plot` (to be implemented in later tasks)

- [x] 6. Embeddings Pipeline
  - [x] 6.1 Create `embeddings.py`: implement `init_db(db_path)` that creates the SQLite database and `embeddings` table (`response_hash TEXT PRIMARY KEY, embedding BLOB NOT NULL`) if not exists
  - [x] 6.2 Implement `get_existing_hashes(db_path) -> set[str]` that returns all response hashes already in the database, and `store_embeddings(db_path, hash_embedding_pairs)` that inserts multiple rows using `executemany`
  - [x] 6.3 Implement `generate_embeddings(texts, api_client) -> list[list[float]]`: call the OpenAI embedding API via OpenRouter using model `text-embedding-3-small`, sending up to 100 texts per batch. Return the embedding vectors
  - [x] 6.4 Implement `embed_all_conversations(data_dir, db_path)`: scan all completed conversation JSON files in `data/`, collect all unique `response_hash` → `assistant_response` pairs, filter out hashes already in the database, batch the remaining texts (100 per request), call `generate_embeddings`, convert to `np.float32` bytes, and store in the database. Log progress with loguru
  - [x] 6.5 Wire up the `embed` CLI command in `cli.py`: call `embed_all_conversations` with `data/` and `data/embeddings.db`

- [x] 7. Analysis Pipeline
  - [x] 7.1 Create `analysis.py`: implement `load_embedding(db_path, response_hash) -> np.ndarray` that queries the database and returns the float32 numpy array via `np.frombuffer`
  - [x] 7.2 Implement `compute_cosine_similarity(vec_a, vec_b) -> float` using numpy (dot product / norms). The baseline is always turn 1's embedding
  - [x] 7.3 Implement lexical analysis: `compute_lexical_metrics(responses, turn_index) -> (unique_stems, cumulative_unique_stems)`. Use `nltk.word_tokenize` (auto-download `punkt_tab` if missing), lowercase, `PorterStemmer`. Track per-turn unique stems and a running cumulative set across all turns up to current
  - [x] 7.4 Implement `analyze_conversation(conversation_path, db_path) -> list[TurnAnalysis]`: load the conversation JSON, for each turn compute cosine similarity vs. turn 1, compute lexical metrics, and assemble `TurnAnalysis` objects. Write the result as JSON to `output/{model_slug}_{question_hash}_t{temperature}_analysis.json`
  - [x] 7.5 Implement `analyze_all(data_dir, db_path, output_dir)`: scan all completed conversations, run `analyze_conversation` for each, skip if analysis file already exists and conversation hasn't changed
  - [x] 7.6 Wire up the `analyze` CLI command in `cli.py`: call `analyze_all` with `data/`, `data/embeddings.db`, and `output/`

- [x] 8. Visualization
  - [x] 8.1 Create `plotting.py`: implement helper to load analysis files grouped by question hash, collecting all models' analysis data for each question
  - [x] 8.2 Implement `plot_semantic_drift(question_hash, model_analyses, output_dir)`: cosine similarity vs. turn number, one line per model. Include legend, axis labels, title with question text
  - [x] 8.3 Implement `plot_response_length(question_hash, model_analyses, output_dir)`: completion tokens vs. turn number, one line per model
  - [x] 8.4 Implement `plot_lexical_per_turn(question_hash, model_analyses, output_dir)`: unique stems per turn vs. turn number, one line per model
  - [x] 8.5 Implement `plot_lexical_cumulative(question_hash, model_analyses, output_dir)`: cumulative unique stems vs. turn number, one line per model
  - [x] 8.6 Implement `plot_all(output_dir)`: generate all 4 plot types for each question found in the analysis files. Save as `output/{question_hash}_{plot_type}.png`
  - [x] 8.7 Wire up the `plot` CLI command in `cli.py`: call `plot_all` with `output/`
