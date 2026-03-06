# AI Koans

**[→ Live site: https://latentvectors.github.io/AI-Koans/](https://latentvectors.github.io/AI-Koans/)**

An experiment exploring how LLM responses drift as conversational context fills up.

Different LLMs are posed the same question repeatedly until their context window is full. Embeddings track how responses change over time, using the first response as a baseline. The results are plotted to visualize semantic drift, response length, and lexical diversity across models.

## Setup

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
# Create virtual environment and install
uv venv
uv pip install -e .
```

Create a `.env` file with your OpenRouter API key (see `.env.example`):

```
OPENROUTER_API_KEY=your-key-here
```

## Usage

The pipeline is split into four independent stages, each run as a CLI command:

```bash
# 1. Run conversations (all models fill their context windows concurrently)
koans converse --question "Why?"
koans converse --models gpt-4o-mini,grok-3-mini --question "Why?" --temperature 0.7

# 2. Generate embeddings for all completed conversations
koans embed

# 3. Compute analysis metrics (drift, response length, lexical diversity)
koans analyze

# 4. Generate comparison plots
koans plot
```

Each step is **idempotent and resumable**. If a conversation is interrupted, the next `converse` run picks up from the last saved turn.

## Models

| Model | Provider | Context Window |
| --- | --- | --- |
| `openai/gpt-4o-mini` | OpenAI | 128K |
| `anthropic/claude-3.5-haiku` | Anthropic | 200K |
| `x-ai/grok-3-mini` | xAI | 131K |
| `moonshotai/kimi-k2.5` | Moonshot | 262K |
| `meta-llama/llama-4-scout` | Meta | 328K |

## Project Structure

```
ai_koans/
├── src/ai_koans/
│   ├── cli.py              # typer CLI ("koans" command)
│   ├── config.py           # settings & model registry
│   ├── models.py           # Pydantic data models
│   ├── conversation.py     # conversation loop logic
│   ├── embeddings.py       # embedding generation + sqlite storage
│   ├── analysis.py         # drift, lexical, and length analysis
│   └── plotting.py         # matplotlib plots
├── data/                   # conversation JSON + embeddings.db (gitignored)
├── output/                 # analysis JSON + plots (gitignored)
├── .env                    # OpenRouter API key (gitignored)
├── pyproject.toml
└── README.md
```

## Output

For each question, four comparison plots are generated in `output/`:

- **Semantic drift** — cosine similarity vs. turn number (divergence from first response)
- **Response length** — completion tokens vs. turn number
- **Lexical diversity (per-turn)** — unique stems per turn
- **Lexical diversity (cumulative)** — cumulative unique stems over time

## Website

The repo can also generate a static public website in `docs/` that wraps the analysis outputs in a beginner-friendly project site and includes the conversation viewer.

```bash
# Build the static site
python3 scripts/build_project_site.py

# Preview it locally
python3 -m http.server 8767 --directory docs
```

Open `http://127.0.0.1:8767/` to browse the site locally.

### Free Deployment

The lowest-hassle free hosting option for this repo is **GitHub Pages**:

1. Commit the generated `docs/` site to your repository.
2. In GitHub, open `Settings -> Pages`.
3. Set the source to `Deploy from a branch`.
4. Choose the `main` branch and the `/docs` folder.
5. Save the settings.

After that, every push to `main` that updates `docs/` will automatically redeploy the public site.

### Updating The Site

When you generate new analysis outputs, rebuild the website before committing:

```bash
python3 scripts/build_project_site.py
```
