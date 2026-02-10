"""Visualization: generate comparison plots from analysis data."""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
from loguru import logger

from ai_koans.models import Conversation, TurnAnalysis

# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------

# model_slug -> list of per-turn analysis metrics
ModelAnalyses = dict[str, list[TurnAnalysis]]

# Regex to parse analysis filenames:
#   {model_slug}_{question_hash}_t{temperature}_analysis.json
# model_slug may contain hyphens/digits; question_hash is exactly 8 hex chars.
_ANALYSIS_RE = re.compile(
    r"^(.+)_([a-f0-9]{8})_t([\d.]+)_analysis\.json$"
)


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------


def load_analysis_by_question(output_dir: Path) -> dict[str, ModelAnalyses]:
    """Load all analysis JSON files from *output_dir*, grouped by question hash.

    Returns a dict mapping ``question_hash`` to
    ``{model_slug: [TurnAnalysis, ...]}``.
    """
    grouped: dict[str, ModelAnalyses] = {}

    for path in sorted(output_dir.glob("*_analysis.json")):
        match = _ANALYSIS_RE.match(path.name)
        if not match:
            logger.warning("Skipping unrecognised analysis file: {}", path.name)
            continue

        model_slug = match.group(1)
        question_hash = match.group(2)
        # temperature = match.group(3)  # available if needed later

        raw = json.loads(path.read_text())
        analyses = [TurnAnalysis.model_validate(item) for item in raw]

        grouped.setdefault(question_hash, {})[model_slug] = analyses
        logger.debug(
            "Loaded {} turns for model={} question={}",
            len(analyses),
            model_slug,
            question_hash,
        )

    return grouped


def get_question_text(question_hash: str, data_dir: Path) -> str | None:
    """Look up the actual question string from a conversation file matching
    *question_hash*.
    """
    for path in data_dir.glob("*.json"):
        try:
            convo = Conversation.load(path)
            if convo.metadata.question_hash == question_hash:
                return convo.metadata.question
        except Exception:
            continue
    return None


# ---------------------------------------------------------------------------
# Plot styling helpers
# ---------------------------------------------------------------------------

# Consistent color palette for up to 10 models (colour-blind friendly).
_COLORS = [
    "#1f77b4",  # muted blue
    "#ff7f0e",  # safety orange
    "#2ca02c",  # cooked asparagus green
    "#d62728",  # brick red
    "#9467bd",  # muted purple
    "#8c564b",  # chestnut brown
    "#e377c2",  # raspberry yogurt pink
    "#7f7f7f",  # middle gray
    "#bcbd22",  # curry yellow-green
    "#17becf",  # blue-teal
]


def _model_color(index: int) -> str:
    """Return a colour for model *index*, cycling if needed."""
    return _COLORS[index % len(_COLORS)]


def _make_title(
    plot_label: str,
    question_hash: str,
    question_text: str | None,
) -> str:
    """Build a two-line title: plot label + question context."""
    if question_text:
        return f'{plot_label}\nQuestion: "{question_text}"'
    return f"{plot_label}\nQuestion hash: {question_hash}"


def _configure_axes(ax: plt.Axes, xlabel: str, ylabel: str, title: str) -> None:
    """Apply shared axis styling."""
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(loc="best", fontsize="small")
    ax.grid(True, alpha=0.3)


def _save_figure(fig: plt.Figure, out_path: Path) -> None:
    """Save figure to disk and close it."""
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved plot: {}", out_path)


# ---------------------------------------------------------------------------
# Individual plot functions
# ---------------------------------------------------------------------------


def plot_semantic_drift(
    question_hash: str,
    model_analyses: ModelAnalyses,
    output_dir: Path,
    *,
    question_text: str | None = None,
) -> Path:
    """Cosine similarity vs. turn number, one line per model.

    Shows how much each response diverges from the baseline over time.
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    for i, (model_slug, analyses) in enumerate(sorted(model_analyses.items())):
        turns = [a.turn_number for a in analyses]
        similarities = [a.cosine_similarity for a in analyses]
        ax.plot(
            turns, similarities,
            marker=".", markersize=3, linewidth=1.2,
            color=_model_color(i), label=model_slug,
        )

    _configure_axes(
        ax,
        xlabel="Turn Number",
        ylabel="Cosine Similarity",
        title=_make_title("Semantic Drift", question_hash, question_text),
    )
    fig.tight_layout()

    out_path = output_dir / f"{question_hash}_drift.png"
    _save_figure(fig, out_path)
    return out_path


def plot_response_length(
    question_hash: str,
    model_analyses: ModelAnalyses,
    output_dir: Path,
    *,
    question_text: str | None = None,
) -> Path:
    """Completion tokens vs. turn number, one line per model.

    Shows whether models get more verbose or terse as context fills up.
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    for i, (model_slug, analyses) in enumerate(sorted(model_analyses.items())):
        turns = [a.turn_number for a in analyses]
        tokens = [a.completion_tokens for a in analyses]
        ax.plot(
            turns, tokens,
            marker=".", markersize=3, linewidth=1.2,
            color=_model_color(i), label=model_slug,
        )

    _configure_axes(
        ax,
        xlabel="Turn Number",
        ylabel="Completion Tokens",
        title=_make_title("Response Length", question_hash, question_text),
    )
    fig.tight_layout()

    out_path = output_dir / f"{question_hash}_response_length.png"
    _save_figure(fig, out_path)
    return out_path


def plot_lexical_per_turn(
    question_hash: str,
    model_analyses: ModelAnalyses,
    output_dir: Path,
    *,
    question_text: str | None = None,
) -> Path:
    """Unique stems per turn vs. turn number, one line per model.

    Shows vocabulary richness of individual responses.
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    for i, (model_slug, analyses) in enumerate(sorted(model_analyses.items())):
        turns = [a.turn_number for a in analyses]
        stems = [a.unique_stems for a in analyses]
        ax.plot(
            turns, stems,
            marker=".", markersize=3, linewidth=1.2,
            color=_model_color(i), label=model_slug,
        )

    _configure_axes(
        ax,
        xlabel="Turn Number",
        ylabel="Unique Stems",
        title=_make_title(
            "Lexical Diversity (Per Turn)", question_hash, question_text
        ),
    )
    fig.tight_layout()

    out_path = output_dir / f"{question_hash}_lexical_per_turn.png"
    _save_figure(fig, out_path)
    return out_path


def plot_lexical_cumulative(
    question_hash: str,
    model_analyses: ModelAnalyses,
    output_dir: Path,
    *,
    question_text: str | None = None,
) -> Path:
    """Cumulative unique stems vs. turn number, one line per model.

    Shows how fast models exhaust their vocabulary or keep introducing
    new words.
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    for i, (model_slug, analyses) in enumerate(sorted(model_analyses.items())):
        turns = [a.turn_number for a in analyses]
        cumulative = [a.cumulative_unique_stems for a in analyses]
        ax.plot(
            turns, cumulative,
            marker=".", markersize=3, linewidth=1.2,
            color=_model_color(i), label=model_slug,
        )

    _configure_axes(
        ax,
        xlabel="Turn Number",
        ylabel="Cumulative Unique Stems",
        title=_make_title(
            "Lexical Diversity (Cumulative)", question_hash, question_text
        ),
    )
    fig.tight_layout()

    out_path = output_dir / f"{question_hash}_lexical_cumulative.png"
    _save_figure(fig, out_path)
    return out_path


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


def plot_all(output_dir: Path, data_dir: Path | None = None) -> None:
    """Generate all 4 plot types for each question found in analysis files.

    *output_dir* is scanned for ``*_analysis.json`` files and is also the
    destination for the generated ``.png`` plots.

    If *data_dir* is provided, it is used to look up the original question
    text from conversation JSON files for plot titles.
    """
    output_dir = Path(output_dir)
    grouped = load_analysis_by_question(output_dir)

    if not grouped:
        logger.warning("No analysis files found in {}", output_dir)
        return

    for question_hash, model_analyses in grouped.items():
        # Resolve question text for plot titles
        question_text = None
        if data_dir is not None:
            question_text = get_question_text(question_hash, Path(data_dir))

        logger.info(
            "Plotting {} models for question {}",
            len(model_analyses),
            question_text or question_hash,
        )

        plot_semantic_drift(
            question_hash, model_analyses, output_dir,
            question_text=question_text,
        )
        plot_response_length(
            question_hash, model_analyses, output_dir,
            question_text=question_text,
        )
        plot_lexical_per_turn(
            question_hash, model_analyses, output_dir,
            question_text=question_text,
        )
        plot_lexical_cumulative(
            question_hash, model_analyses, output_dir,
            question_text=question_text,
        )

    logger.info("All plots generated in {}", output_dir)
