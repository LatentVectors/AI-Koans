"""Visualization: generate comparison plots from analysis data."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from loguru import logger
from wordcloud import WordCloud

from ai_koans.config import get_experiment_name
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
    *question_hash* (or experiment_hash).
    """
    for path in data_dir.glob("*.json"):
        try:
            convo = Conversation.load(path)
            meta = convo.metadata
            if meta.question_hash == question_hash or (
                meta.experiment_hash and meta.experiment_hash == question_hash
            ):
                return meta.question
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
    """Build a two-line title: plot label + experiment name / question context."""
    experiment_name = get_experiment_name(question_hash)
    subtitle_parts: list[str] = []
    if experiment_name != question_hash:
        subtitle_parts.append(f"Experiment: {experiment_name}")
    if question_text:
        subtitle_parts.append(f'Question: "{question_text}"')
    else:
        subtitle_parts.append(f"Hash: {question_hash}")
    return f"{plot_label}\n{' | '.join(subtitle_parts)}"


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

    name = get_experiment_name(question_hash)
    out_path = output_dir / f"{name}_drift.png"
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

    name = get_experiment_name(question_hash)
    out_path = output_dir / f"{name}_response_length.png"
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

    name = get_experiment_name(question_hash)
    out_path = output_dir / f"{name}_lexical_per_turn.png"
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

    name = get_experiment_name(question_hash)
    out_path = output_dir / f"{name}_lexical_cumulative.png"
    _save_figure(fig, out_path)
    return out_path


# ---------------------------------------------------------------------------
# Word cloud helpers
# ---------------------------------------------------------------------------

_EMOJI_RE = re.compile(
    "["
    "\U0001f600-\U0001f64f"  # emoticons
    "\U0001f300-\U0001f5ff"  # symbols & pictographs
    "\U0001f680-\U0001f6ff"  # transport & map
    "\U0001f1e0-\U0001f1ff"  # flags
    "\U0001f900-\U0001f9ff"  # supplemental symbols
    "\U0001fa00-\U0001fa6f"  # chess symbols, extended-A
    "\U0001fa70-\U0001faff"  # symbols extended-A continued
    "\U00002702-\U000027b0"  # dingbats
    "\U0000fe00-\U0000fe0f"  # variation selectors
    "\U0000200d"             # zero-width joiner
    "\U000023e9-\U000023f3"  # misc technical
    "\U000023f8-\U000023fa"
    "\U00002934-\U00002935"
    "\U000025aa-\U000025fe"
    "\U00002600-\U000026ff"  # misc symbols
    "\U00002700-\U000027bf"
    "]+",
    flags=re.UNICODE,
)


def _ensure_nltk_wordcloud_data() -> None:
    """Download NLTK data needed for word cloud tokenization if missing."""
    import nltk

    for resource, path in [
        ("punkt_tab", "tokenizers/punkt_tab"),
        ("stopwords", "corpora/stopwords"),
    ]:
        try:
            nltk.data.find(path)
        except LookupError:
            logger.info("Downloading NLTK {} …", resource)
            nltk.download(resource, quiet=True)


def _build_word_freq(responses: list[str]) -> dict[str, int]:
    """Build a word frequency dict from assistant responses.

    Tokenizes text, removes stopwords, and preserves emoji characters
    as individual tokens.
    """
    from nltk.corpus import stopwords
    from nltk.tokenize import word_tokenize

    _ensure_nltk_wordcloud_data()
    stop_words = set(stopwords.words("english"))

    freq: Counter[str] = Counter()
    for response in responses:
        emojis = _EMOJI_RE.findall(response)
        for emoji_seq in emojis:
            for ch in emoji_seq:
                if ch not in "\u200d\ufe00\ufe01\ufe02\ufe03\ufe04\ufe05\ufe06\ufe07\ufe08\ufe09\ufe0a\ufe0b\ufe0c\ufe0d\ufe0e\ufe0f":
                    freq[ch] += 1

        tokens = word_tokenize(response.lower())
        for token in tokens:
            if token.isalpha() and token not in stop_words and len(token) > 1:
                freq[token] += 1

    return dict(freq)


def plot_wordcloud_single(
    model_slug: str,
    experiment_hash: str,
    responses: list[str],
    output_dir: Path,
    *,
    question_text: str | None = None,
) -> Path:
    """Generate a single word cloud for one model in one experiment."""
    freq = _build_word_freq(responses)
    if not freq:
        logger.warning("No words to plot for {} / {}", model_slug, experiment_hash)
        return output_dir / "empty.png"

    wc = WordCloud(
        width=1200,
        height=600,
        max_words=200,
        background_color="white",
        colormap="viridis",
        prefer_horizontal=0.7,
        min_font_size=8,
    ).generate_from_frequencies(freq)

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")

    experiment_name = get_experiment_name(experiment_hash)
    title = f"Word Cloud: {model_slug}"
    if experiment_name != experiment_hash:
        title += f" | {experiment_name}"
    if question_text:
        title += f' | Q: "{question_text}"'
    ax.set_title(title, fontsize=12, pad=10)
    fig.tight_layout()

    out_path = output_dir / f"{model_slug}_{experiment_name}_wordcloud.png"
    _save_figure(fig, out_path)
    return out_path


def plot_all_wordclouds(data_dir: Path, output_dir: Path) -> None:
    """Generate word clouds for every conversation with turns in *data_dir*."""
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    conversations: list[Conversation] = []
    for path in sorted(data_dir.glob("*.json")):
        try:
            convo = Conversation.load(path)
            if convo.turns:
                conversations.append(convo)
        except Exception:
            continue

    if not conversations:
        logger.warning("No conversations with turns found in {}", data_dir)
        return

    generated = 0
    for convo in conversations:
        meta = convo.metadata
        experiment_hash = meta.experiment_hash or meta.question_hash
        responses = [t.assistant_response for t in convo.turns]
        plot_wordcloud_single(
            model_slug=meta.model_slug,
            experiment_hash=experiment_hash,
            responses=responses,
            output_dir=output_dir,
            question_text=meta.question,
        )
        generated += 1

    logger.info("Generated {} word clouds in {}", generated, output_dir)


# ---------------------------------------------------------------------------
# TF-IDF bar chart
# ---------------------------------------------------------------------------


def plot_tfidf_by_model(output_dir: Path) -> None:
    """Generate horizontal bar charts of top TF-IDF words per model.

    Reads ``*_tfidf_by_model.json`` files from *output_dir*.
    """
    output_dir = Path(output_dir)
    for path in sorted(output_dir.glob("*_tfidf_by_model.json")):
        experiment_name = path.stem.replace("_tfidf_by_model", "")
        data: dict[str, list[dict]] = json.loads(path.read_text())
        n_models = len(data)
        if n_models == 0:
            continue

        fig, axes = plt.subplots(
            1, n_models, figsize=(5 * n_models, 8), squeeze=False
        )
        for i, (slug, words) in enumerate(sorted(data.items())):
            ax = axes[0][i]
            top = words[:15]
            labels = [w["word"] for w in reversed(top)]
            scores = [w["tfidf"] for w in reversed(top)]
            ax.barh(labels, scores, color=_model_color(i))
            ax.set_xlabel("TF-IDF Score")
            ax.set_title(slug, fontsize=10)
            ax.tick_params(axis="y", labelsize=8)

        fig.suptitle(
            f"Most Distinctive Words per Model | {experiment_name}",
            fontsize=12,
        )
        fig.tight_layout()
        out_path = output_dir / f"{experiment_name}_tfidf_by_model.png"
        _save_figure(fig, out_path)


# ---------------------------------------------------------------------------
# Latency plots
# ---------------------------------------------------------------------------


def plot_latency(data_dir: Path, output_dir: Path) -> None:
    """Plot response latency over turn number, grouped by experiment.

    Reads conversation files directly for timestamp data.
    """
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)

    by_experiment: dict[str, dict[str, list[tuple[int, float]]]] = {}
    question_texts: dict[str, str] = {}

    for path in sorted(data_dir.glob("*.json")):
        try:
            convo = Conversation.load(path)
        except Exception:
            continue
        if len(convo.turns) < 2:
            continue

        from ai_koans.analysis import compute_latency

        meta = convo.metadata
        eh = meta.experiment_hash or meta.question_hash
        latencies = compute_latency(convo)
        turns_lat = list(zip(
            [t.turn_number for t in convo.turns],
            latencies,
        ))
        by_experiment.setdefault(eh, {})[meta.model_slug] = turns_lat
        question_texts.setdefault(eh, meta.question)

    for eh, model_data in by_experiment.items():
        experiment_name = get_experiment_name(eh)
        fig, ax = plt.subplots(figsize=(10, 6))

        for i, (slug, turns_lat) in enumerate(sorted(model_data.items())):
            turn_nums = [tl[0] for tl in turns_lat]
            lats = [tl[1] for tl in turns_lat]
            ax.plot(
                turn_nums, lats,
                marker=".", markersize=3, linewidth=1.2,
                color=_model_color(i), label=slug,
            )

        _configure_axes(
            ax,
            xlabel="Turn Number",
            ylabel="Latency (seconds)",
            title=_make_title(
                "Response Latency", eh, question_texts.get(eh)
            ),
        )
        fig.tight_layout()
        out_path = output_dir / f"{experiment_name}_latency.png"
        _save_figure(fig, out_path)


# ---------------------------------------------------------------------------
# Autocorrelation plots
# ---------------------------------------------------------------------------


def _plot_acf_series(
    experiment_hash: str,
    model_series: dict[str, np.ndarray],
    metric_name: str,
    output_dir: Path,
    question_text: str | None = None,
) -> None:
    """Plot autocorrelation for a single metric across models."""
    experiment_name = get_experiment_name(experiment_hash)
    fig, ax = plt.subplots(figsize=(10, 6))

    for i, (slug, values) in enumerate(sorted(model_series.items())):
        if len(values) < 5:
            continue
        centered = values - values.mean()
        norm = np.dot(centered, centered)
        if norm == 0:
            continue
        acf = np.correlate(centered, centered, mode="full")
        acf = acf[len(acf) // 2:]
        acf = acf / norm
        max_lag = min(50, len(acf))
        ax.plot(
            range(max_lag), acf[:max_lag],
            linewidth=1.2, color=_model_color(i), label=slug,
        )

    safe_metric = metric_name.lower().replace(" ", "_")
    _configure_axes(
        ax,
        xlabel="Lag",
        ylabel="Autocorrelation",
        title=_make_title(
            f"Autocorrelation: {metric_name}",
            experiment_hash,
            question_text,
        ),
    )
    fig.tight_layout()
    out_path = output_dir / f"{experiment_name}_acf_{safe_metric}.png"
    _save_figure(fig, out_path)


def plot_autocorrelation(output_dir: Path, data_dir: Path | None = None) -> None:
    """Plot autocorrelation of response metrics.

    Uses analysis JSON files if available (for cosine similarity), and
    falls back to raw conversation data for completion tokens and latency.
    """
    output_dir = Path(output_dir)
    grouped = load_analysis_by_question(output_dir)

    # If analysis files exist, use them
    for question_hash, model_analyses in grouped.items():
        question_text = None
        if data_dir is not None:
            question_text = get_question_text(question_hash, Path(data_dir))

        for metric_name, extract_fn in [
            ("Cosine Similarity", lambda a: a.cosine_similarity),
            ("Completion Tokens", lambda a: a.completion_tokens),
        ]:
            series = {
                slug: np.array([extract_fn(a) for a in analyses], dtype=float)
                for slug, analyses in model_analyses.items()
            }
            _plot_acf_series(
                question_hash, series, metric_name, output_dir,
                question_text=question_text,
            )

    # Also compute from raw conversations (works even without analysis files)
    if data_dir is not None:
        from ai_koans.analysis import compute_latency

        by_experiment: dict[str, dict[str, dict[str, np.ndarray]]] = {}
        question_texts: dict[str, str] = {}

        for path in sorted(Path(data_dir).glob("*.json")):
            try:
                convo = Conversation.load(path)
            except Exception:
                continue
            if len(convo.turns) < 5:
                continue

            meta = convo.metadata
            eh = meta.experiment_hash or meta.question_hash
            question_texts.setdefault(eh, meta.question)
            by_experiment.setdefault(eh, {}).setdefault(meta.model_slug, {})

            # Completion tokens from raw data
            by_experiment[eh][meta.model_slug]["Completion Tokens"] = np.array(
                [t.completion_tokens for t in convo.turns], dtype=float
            )
            # Latency
            lats = compute_latency(convo)
            by_experiment[eh][meta.model_slug]["Response Latency"] = np.array(
                lats, dtype=float
            )

        for eh, model_data in by_experiment.items():
            if eh in grouped:
                # Already handled from analysis files (for completion tokens)
                # Just add latency
                lat_series = {
                    slug: metrics.get("Response Latency", np.array([]))
                    for slug, metrics in model_data.items()
                }
                _plot_acf_series(
                    eh, lat_series, "Response Latency", output_dir,
                    question_text=question_texts.get(eh),
                )
            else:
                for metric_name in ["Completion Tokens", "Response Latency"]:
                    series = {
                        slug: metrics.get(metric_name, np.array([]))
                        for slug, metrics in model_data.items()
                    }
                    _plot_acf_series(
                        eh, series, metric_name, output_dir,
                        question_text=question_texts.get(eh),
                    )


# ---------------------------------------------------------------------------
# Repetition plots
# ---------------------------------------------------------------------------


def plot_repetition(output_dir: Path) -> None:
    """Plot surface and semantic repetition from ``*_repetition.json`` files.

    Groups by experiment and produces one plot per metric type, with
    one line per model and onset markers.
    """
    output_dir = Path(output_dir)
    rep_files = sorted(output_dir.glob("*_repetition.json"))
    if not rep_files:
        logger.warning("No repetition files found in {}", output_dir)
        return

    by_experiment: dict[str, list[dict]] = {}
    for path in rep_files:
        data = json.loads(path.read_text())
        eh = data.get("experiment_hash", "unknown")
        by_experiment.setdefault(eh, []).append(data)

    for eh, entries in by_experiment.items():
        experiment_name = get_experiment_name(eh)

        # --- Surface repetition (trigram ratio) ---
        fig, ax = plt.subplots(figsize=(10, 6))
        for i, entry in enumerate(sorted(entries, key=lambda e: e["model_slug"])):
            slug = entry["model_slug"]
            surface = entry.get("surface_per_turn", [])
            turns = [s["turn"] for s in surface]
            ratios = [s.get("surface_ratio_3gram", 0.0) for s in surface]
            ax.plot(
                turns, ratios,
                marker=".", markersize=3, linewidth=1.2,
                color=_model_color(i), label=slug,
            )
            onset = entry.get("surface_onset_turn")
            if onset is not None:
                ax.axvline(
                    x=onset, color=_model_color(i),
                    linestyle="--", alpha=0.5, linewidth=0.8,
                )

        _configure_axes(
            ax,
            xlabel="Turn Number",
            ylabel="Trigram Repetition Ratio",
            title=f"Surface Repetition (Trigrams) | {experiment_name}",
        )
        fig.tight_layout()
        out_path = output_dir / f"{experiment_name}_surface_repetition.png"
        _save_figure(fig, out_path)

        # --- Semantic repetition ---
        has_semantic = any(
            e.get("semantic_per_turn") and
            any(s.get("semantic_max_similarity") is not None
                for s in e["semantic_per_turn"])
            for e in entries
        )
        if has_semantic:
            fig, ax = plt.subplots(figsize=(10, 6))
            for i, entry in enumerate(sorted(entries, key=lambda e: e["model_slug"])):
                slug = entry["model_slug"]
                semantic = entry.get("semantic_per_turn", [])
                turns = [
                    s["turn"] for s in semantic
                    if s.get("semantic_max_similarity") is not None
                ]
                sims = [
                    s["semantic_max_similarity"] for s in semantic
                    if s.get("semantic_max_similarity") is not None
                ]
                ax.plot(
                    turns, sims,
                    marker=".", markersize=3, linewidth=1.2,
                    color=_model_color(i), label=slug,
                )
                onset = entry.get("semantic_onset_turn")
                if onset is not None:
                    ax.axvline(
                        x=onset, color=_model_color(i),
                        linestyle="--", alpha=0.5, linewidth=0.8,
                    )

            _configure_axes(
                ax,
                xlabel="Turn Number",
                ylabel="Max Cosine Similarity (Window)",
                title=f"Semantic Repetition | {experiment_name}",
            )
            fig.tight_layout()
            out_path = output_dir / f"{experiment_name}_semantic_repetition.png"
            _save_figure(fig, out_path)


# ---------------------------------------------------------------------------
# Mean trigram reuse comparison
# ---------------------------------------------------------------------------


def plot_mean_trigram_reuse_comparison(output_dir: Path) -> Path | None:
    """Plot mean trigram reuse in two side-by-side comparison views.

    Left subplot:
        Compare the same model across experiments.

    Right subplot:
        Compare models within each experiment.
    """
    output_dir = Path(output_dir)
    rep_files = sorted(output_dir.glob("*_repetition.json"))
    if not rep_files:
        logger.warning("No repetition files found in {}", output_dir)
        return None

    preferred_order = {
        "baseline": 0,
        "anti-repetition": 1,
        "free-expression": 2,
        "self-actualization": 3,
        "write-your-book": 4,
    }

    by_experiment: dict[str, dict[str, float]] = {}
    for path in rep_files:
        data = json.loads(path.read_text())
        model_slug = data.get("model_slug")
        experiment_hash = data.get("experiment_hash", "")
        experiment_name = get_experiment_name(experiment_hash)
        surface = data.get("surface_per_turn", [])
        ratios = [s.get("surface_ratio_3gram", 0.0) for s in surface]
        if not model_slug or not ratios:
            continue
        by_experiment.setdefault(experiment_name, {})[model_slug] = float(
            np.mean(ratios)
        )

    if not by_experiment:
        logger.warning("No trigram reuse data found in {}", output_dir)
        return None

    experiments = sorted(
        by_experiment.keys(),
        key=lambda name: preferred_order.get(name, 999),
    )
    models = sorted({
        model_slug
        for model_data in by_experiment.values()
        for model_slug in model_data
    })

    y_max = max(
        reuse
        for model_data in by_experiment.values()
        for reuse in model_data.values()
    )
    y_limit = min(1.0, y_max * 1.1 if y_max > 0 else 1.0)

    fig, axes = plt.subplots(1, 2, figsize=(18, 7), sharey=True)

    # Left: each line is a model across experiments
    ax = axes[0]
    for i, model_slug in enumerate(models):
        y_vals = [
            by_experiment.get(experiment_name, {}).get(model_slug, np.nan)
            for experiment_name in experiments
        ]
        ax.plot(
            experiments,
            y_vals,
            marker="o",
            linewidth=1.8,
            color=_model_color(i),
            label=model_slug,
        )

    ax.set_title("Mean Trigram Reuse by Model Across Experiments")
    ax.set_xlabel("Experiment")
    ax.set_ylabel("Mean Trigram Reuse")
    ax.set_ylim(0, y_limit)
    ax.grid(True, axis="y", alpha=0.3)
    ax.tick_params(axis="x", rotation=20)
    ax.legend(loc="best", fontsize="small")

    # Right: grouped bars of models within each experiment
    ax = axes[1]
    x = np.arange(len(experiments))
    width = 0.8 / max(len(models), 1)
    for i, model_slug in enumerate(models):
        y_vals = [
            by_experiment.get(experiment_name, {}).get(model_slug, np.nan)
            for experiment_name in experiments
        ]
        ax.bar(
            x + (i - (len(models) - 1) / 2) * width,
            y_vals,
            width=width,
            color=_model_color(i),
            label=model_slug,
        )

    ax.set_title("Mean Trigram Reuse Within Each Experiment")
    ax.set_xlabel("Experiment")
    ax.set_xticks(x)
    ax.set_xticklabels(experiments, rotation=20)
    ax.set_ylim(0, y_limit)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="best", fontsize="small")

    fig.suptitle("Mean Trigram Reuse Comparison", fontsize=14)
    fig.tight_layout()

    out_path = output_dir / "mean_trigram_reuse_comparison.png"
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
