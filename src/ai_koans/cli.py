"""CLI entry point for the AI Koans experiment."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Optional

import typer
from loguru import logger

app = typer.Typer(
    name="koans",
    help="AI Koans – LLM conversation drift experiment.",
    no_args_is_help=True,
)


# ---------------------------------------------------------------------------
# converse command
# ---------------------------------------------------------------------------


@app.command()
def converse(
    question: str = typer.Option(
        ..., "--question", help="The question to pose to each model."
    ),
    models: Optional[str] = typer.Option(
        None,
        "--models",
        help="Comma-separated model slugs (default: all models).",
    ),
    temperature: float = typer.Option(
        1.0, "--temperature", help="Sampling temperature."
    ),
    data_dir: Path = typer.Option(
        Path("data"), "--data-dir", help="Directory for conversation JSON files."
    ),
    system_prompt: Optional[str] = typer.Option(
        None,
        "--system-prompt",
        help="Optional system prompt to prepend to the conversation.",
    ),
    max_turns: Optional[int] = typer.Option(
        None,
        "--max-turns",
        help="Maximum number of turns (default: run until context fills).",
    ),
    max_concurrent: Optional[int] = typer.Option(
        None,
        "--max-concurrent",
        help="Max models running at once (default: all). Use 1-2 to reduce rate limits.",
    ),
) -> None:
    """Run the conversation loop for one or more models against a question."""
    from rich.console import Console
    from rich.live import Live
    from rich.table import Table
    from rich.text import Text

    from ai_koans.config import (
        MODEL_REGISTRY,
        get_experiment_hash,
        get_model_by_slug,
    )
    from ai_koans.conversation import run_conversations

    console = Console()

    # -- Validate model slugs -------------------------------------------------

    if models:
        model_slugs = [s.strip() for s in models.split(",")]
        for slug in model_slugs:
            get_model_by_slug(slug)  # raises ValueError if invalid
    else:
        model_slugs = [m.model_slug for m in MODEL_REGISTRY]

    experiment_hash = get_experiment_hash(question, system_prompt)
    data_dir.mkdir(parents=True, exist_ok=True)

    console.print(f'\n[bold]Question:[/bold] "{question}"')
    info_parts = [
        f"Hash: {experiment_hash}",
        f"Models: {', '.join(model_slugs)}",
        f"Temperature: {temperature}",
    ]
    if system_prompt:
        info_parts.append("System prompt: yes")
    if max_turns is not None:
        info_parts.append(f"Max turns: {max_turns}")
    if max_concurrent is not None:
        info_parts.append(f"Max concurrent: {max_concurrent}")
    console.print(f"[dim]{' | '.join(info_parts)}[/dim]\n")

    # -- Per-model progress state ---------------------------------------------

    model_state: dict[str, dict] = {}
    for slug in model_slugs:
        mc = get_model_by_slug(slug)
        model_state[slug] = {
            "turn": 0,
            "context_used": 0,
            "native_ctx": mc.native_context_window,
            "cost": 0.0,
            "status": "waiting",
        }

    def _build_table() -> Table:
        table = Table(title=f'Question: "{question}"', expand=True)
        table.add_column("Model", style="cyan", min_width=18)
        table.add_column("Progress", min_width=30)
        table.add_column("Turn", justify="right", min_width=6)
        table.add_column("Cost", justify="right", min_width=10)
        table.add_column("Status", min_width=12)

        for slug in model_slugs:
            state = model_state[slug]
            native_ctx = state["native_ctx"]
            context_used = state["context_used"]
            pct = (
                min(context_used / native_ctx, 1.0) if native_ctx > 0 else 0
            )
            bar_width = 20
            filled = int(pct * bar_width)
            bar = "\u2588" * filled + "\u2591" * (bar_width - filled)
            progress_text = f"{bar} {pct:5.1%}"

            status_val = state["status"]
            if status_val == "running":
                status_text = Text("running", style="green")
            elif status_val == "completed":
                status_text = Text("completed", style="bold green")
            elif status_val == "failed":
                status_text = Text("failed", style="bold red")
            else:
                status_text = Text("waiting", style="dim")

            table.add_row(
                slug,
                progress_text,
                str(state["turn"]),
                f"${state['cost']:.4f}",
                status_text,
            )

        return table

    live_display: Live | None = None

    def _progress_callback(
        model_slug: str,
        turn_number: int,
        context_used: int,
        native_ctx: int,
        cumulative_cost: float,
        status: str,
    ) -> None:
        model_state[model_slug].update({
            "turn": turn_number,
            "context_used": context_used,
            "native_ctx": native_ctx,
            "cost": cumulative_cost,
            "status": status,
        })
        if live_display is not None:
            live_display.update(_build_table())

    # -- Run conversations with live progress ---------------------------------

    logger.disable("ai_koans")
    try:
        with Live(
            _build_table(), console=console, refresh_per_second=4
        ) as live_ctx:
            live_display = live_ctx
            results = asyncio.run(
                run_conversations(
                    model_slugs=model_slugs,
                    question=question,
                    temperature=temperature,
                    data_dir=data_dir,
                    progress_callback=_progress_callback,
                    system_prompt=system_prompt,
                    max_turns=max_turns,
                    max_concurrent=max_concurrent,
                )
            )
    finally:
        logger.enable("ai_koans")

    # -- Completion summary ---------------------------------------------------

    console.print("\n[bold]Summary[/bold]\n")
    summary = Table()
    summary.add_column("Model", style="cyan")
    summary.add_column("Turns", justify="right")
    summary.add_column("Total Tokens", justify="right")
    summary.add_column("Cost", justify="right")
    summary.add_column("Status")

    for conv in results:
        meta = conv.metadata
        status_style = "green" if meta.status == "completed" else "red"
        summary.add_row(
            meta.model_slug,
            str(meta.total_turns),
            f"{meta.total_tokens:,}",
            f"${meta.total_cost:.4f}",
            Text(meta.status, style=status_style),
        )

    console.print(summary)


# ---------------------------------------------------------------------------
# embed command
# ---------------------------------------------------------------------------


@app.command()
def embed(
    data_dir: Path = typer.Option(
        Path("data"),
        "--data-dir",
        help="Directory containing conversation JSON files.",
    ),
    db_path: Path = typer.Option(
        Path("data/embeddings.db"),
        "--db-path",
        help="Path to the embeddings SQLite database.",
    ),
) -> None:
    """Generate embeddings for all assistant responses in completed conversations."""
    from ai_koans.embeddings import embed_all_conversations

    logger.info("Generating embeddings …")
    asyncio.run(embed_all_conversations(data_dir, db_path))
    logger.info("Done.")


# ---------------------------------------------------------------------------
# analyze command
# ---------------------------------------------------------------------------


@app.command()
def analyze(
    data_dir: Path = typer.Option(
        Path("data"),
        "--data-dir",
        help="Directory containing conversation JSON files.",
    ),
    db_path: Path = typer.Option(
        Path("data/embeddings.db"),
        "--db-path",
        help="Path to the embeddings SQLite database.",
    ),
    output_dir: Path = typer.Option(
        Path("output"),
        "--output-dir",
        help="Directory for analysis output files.",
    ),
) -> None:
    """Calculate drift, response length, and lexical diversity metrics."""
    from ai_koans.analysis import analyze_all

    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Running analysis …")
    analyze_all(data_dir, db_path, output_dir)
    logger.info("Done.")


# ---------------------------------------------------------------------------
# plot command
# ---------------------------------------------------------------------------


@app.command()
def plot(
    output_dir: Path = typer.Option(
        Path("output"),
        "--output-dir",
        help="Directory containing analysis JSON files and destination for plots.",
    ),
    data_dir: Path = typer.Option(
        Path("data"),
        "--data-dir",
        help="Directory containing conversation JSON files (for question text in titles).",
    ),
) -> None:
    """Generate visualization plots from analysis results."""
    from ai_koans.plotting import plot_all

    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Generating plots from {}", output_dir)
    plot_all(output_dir, data_dir=data_dir)
    logger.info("Done.")


# ---------------------------------------------------------------------------
# wordcloud command
# ---------------------------------------------------------------------------


@app.command()
def wordcloud(
    data_dir: Path = typer.Option(
        Path("data"),
        "--data-dir",
        help="Directory containing conversation JSON files.",
    ),
    output_dir: Path = typer.Option(
        Path("output"),
        "--output-dir",
        help="Directory for word cloud image output.",
    ),
) -> None:
    """Generate word clouds for all completed conversations."""
    from ai_koans.plotting import plot_all_wordclouds

    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Generating word clouds …")
    plot_all_wordclouds(data_dir, output_dir)
    logger.info("Done.")


# ---------------------------------------------------------------------------
# tfidf command
# ---------------------------------------------------------------------------


@app.command()
def tfidf(
    data_dir: Path = typer.Option(
        Path("data"),
        "--data-dir",
        help="Directory containing conversation JSON files.",
    ),
    output_dir: Path = typer.Option(
        Path("output"),
        "--output-dir",
        help="Directory for TF-IDF output files and plots.",
    ),
) -> None:
    """Compute TF-IDF to find unique words per model and per turn."""
    from ai_koans.analysis import compute_tfidf_unique_words
    from ai_koans.plotting import plot_tfidf_by_model

    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Computing TF-IDF …")
    compute_tfidf_unique_words(data_dir, output_dir)
    plot_tfidf_by_model(output_dir)
    logger.info("Done.")


# ---------------------------------------------------------------------------
# latency command
# ---------------------------------------------------------------------------


@app.command()
def latency(
    data_dir: Path = typer.Option(
        Path("data"),
        "--data-dir",
        help="Directory containing conversation JSON files.",
    ),
    output_dir: Path = typer.Option(
        Path("output"),
        "--output-dir",
        help="Directory for latency output.",
    ),
) -> None:
    """Compute and plot response latency over time."""
    from ai_koans.analysis import compute_all_latencies
    from ai_koans.plotting import plot_latency

    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Computing latency …")
    compute_all_latencies(data_dir, output_dir)
    plot_latency(data_dir, output_dir)
    logger.info("Done.")


# ---------------------------------------------------------------------------
# autocorrelation command
# ---------------------------------------------------------------------------


@app.command()
def autocorrelation(
    output_dir: Path = typer.Option(
        Path("output"),
        "--output-dir",
        help="Directory containing analysis JSON files and destination for plots.",
    ),
    data_dir: Path = typer.Option(
        Path("data"),
        "--data-dir",
        help="Directory containing conversation JSON files.",
    ),
) -> None:
    """Plot autocorrelation of cosine similarity and response length."""
    from ai_koans.plotting import plot_autocorrelation

    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Generating autocorrelation plots …")
    plot_autocorrelation(output_dir, data_dir=data_dir)
    logger.info("Done.")


# ---------------------------------------------------------------------------
# repetition command
# ---------------------------------------------------------------------------


@app.command()
def repetition(
    data_dir: Path = typer.Option(
        Path("data"),
        "--data-dir",
        help="Directory containing conversation JSON files.",
    ),
    output_dir: Path = typer.Option(
        Path("output"),
        "--output-dir",
        help="Directory for repetition output.",
    ),
    db_path: Path = typer.Option(
        Path("data/embeddings.db"),
        "--db-path",
        help="Path to the embeddings SQLite database (for semantic analysis).",
    ),
) -> None:
    """Detect surface (n-gram) and semantic repetition onset."""
    from ai_koans.plotting import plot_repetition
    from ai_koans.repetition import analyze_all_repetition

    output_dir.mkdir(parents=True, exist_ok=True)
    effective_db = db_path if db_path.exists() else None
    if effective_db is None:
        logger.warning(
            "Embeddings DB not found at {}; "
            "semantic analysis will be skipped. Run 'koans embed' first.",
            db_path,
        )
    logger.info("Analysing repetition …")
    analyze_all_repetition(data_dir, output_dir, db_path=effective_db)
    plot_repetition(output_dir)
    logger.info("Done.")


# ---------------------------------------------------------------------------
# trigram-reuse command
# ---------------------------------------------------------------------------


@app.command("trigram-reuse")
def trigram_reuse(
    output_dir: Path = typer.Option(
        Path("output"),
        "--output-dir",
        help="Directory containing repetition output and destination for comparison chart.",
    ),
) -> None:
    """Generate a side-by-side mean trigram reuse comparison chart."""
    from ai_koans.plotting import plot_mean_trigram_reuse_comparison

    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Generating mean trigram reuse comparison chart …")
    plot_mean_trigram_reuse_comparison(output_dir)
    logger.info("Done.")


# ---------------------------------------------------------------------------
# stats command
# ---------------------------------------------------------------------------


@app.command()
def stats(
    data_dir: Path = typer.Option(
        Path("data"),
        "--data-dir",
        help="Directory containing conversation JSON files.",
    ),
    output_dir: Path = typer.Option(
        Path("output"),
        "--output-dir",
        help="Directory for statistics output.",
    ),
) -> None:
    """Run statistical comparisons between models per experiment."""
    from ai_koans.statistics import compute_statistics, print_statistics_summary

    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Computing statistics …")
    compute_statistics(data_dir, output_dir)
    print_statistics_summary(output_dir)
    logger.info("Done.")


# ---------------------------------------------------------------------------
# compare command
# ---------------------------------------------------------------------------


@app.command()
def compare(
    data_dir: Path = typer.Option(
        Path("data"),
        "--data-dir",
        help="Directory containing conversation JSON files.",
    ),
    output_dir: Path = typer.Option(
        Path("output"),
        "--output-dir",
        help="Directory for HTML comparison output.",
    ),
) -> None:
    """Generate side-by-side HTML comparison of model responses."""
    from ai_koans.comparison import generate_all_comparisons

    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Generating side-by-side comparisons …")
    generate_all_comparisons(data_dir, output_dir)
    logger.info("Done.")
