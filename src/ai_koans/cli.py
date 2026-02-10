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
) -> None:
    """Run the conversation loop for one or more models against a question."""
    from rich.console import Console
    from rich.live import Live
    from rich.table import Table
    from rich.text import Text

    from ai_koans.config import MODEL_REGISTRY, get_model_by_slug, get_question_hash
    from ai_koans.conversation import run_conversations

    console = Console()

    # -- Validate model slugs -------------------------------------------------

    if models:
        model_slugs = [s.strip() for s in models.split(",")]
        for slug in model_slugs:
            get_model_by_slug(slug)  # raises ValueError if invalid
    else:
        model_slugs = [m.model_slug for m in MODEL_REGISTRY]

    question_hash = get_question_hash(question)
    data_dir.mkdir(parents=True, exist_ok=True)

    console.print(f'\n[bold]Question:[/bold] "{question}"')
    console.print(
        f"[dim]Hash: {question_hash} | Models: {', '.join(model_slugs)} "
        f"| Temperature: {temperature}[/dim]\n"
    )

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
            )
        )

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
