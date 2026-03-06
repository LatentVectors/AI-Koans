"""Statistical comparisons between models within experiments."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from loguru import logger
from scipy import stats as sp_stats

from ai_koans.config import get_experiment_name
from ai_koans.models import Conversation


# ---------------------------------------------------------------------------
# Metric extraction
# ---------------------------------------------------------------------------


def _extract_metrics(
    conversations: list[Conversation],
) -> dict[str, dict[str, list[float]]]:
    """Extract per-turn metrics from conversations.

    Returns ``{model_slug: {metric_name: [values]}}``.
    """
    result: dict[str, dict[str, list[float]]] = {}
    for convo in conversations:
        slug = convo.metadata.model_slug
        result[slug] = {
            "completion_tokens": [
                float(t.completion_tokens) for t in convo.turns
            ],
        }
    return result


# ---------------------------------------------------------------------------
# Statistical tests
# ---------------------------------------------------------------------------


def kruskal_wallis_test(
    model_values: dict[str, list[float]],
) -> dict | None:
    """Run Kruskal-Wallis H test across all models for a single metric.

    Returns test results or None if fewer than 2 groups.
    """
    groups = [v for v in model_values.values() if len(v) >= 2]
    if len(groups) < 2:
        return None

    try:
        h_stat, p_value = sp_stats.kruskal(*groups)
    except ValueError:
        return None

    return {
        "h_statistic": round(float(h_stat), 4),
        "p_value": round(float(p_value), 6),
        "significant_at_005": bool(p_value < 0.05),
        "n_groups": len(groups),
    }


def pairwise_mann_whitney(
    model_values: dict[str, list[float]],
) -> list[dict]:
    """Run pairwise Mann-Whitney U tests between all model pairs."""
    slugs = sorted(model_values.keys())
    results: list[dict] = []

    for i in range(len(slugs)):
        for j in range(i + 1, len(slugs)):
            a_vals = model_values[slugs[i]]
            b_vals = model_values[slugs[j]]
            if len(a_vals) < 2 or len(b_vals) < 2:
                continue

            try:
                u_stat, p_value = sp_stats.mannwhitneyu(
                    a_vals, b_vals, alternative="two-sided"
                )
            except ValueError:
                continue

            a_med = float(np.median(a_vals))
            b_med = float(np.median(b_vals))

            results.append({
                "model_a": slugs[i],
                "model_b": slugs[j],
                "median_a": round(a_med, 2),
                "median_b": round(b_med, 2),
                "u_statistic": round(float(u_stat), 2),
                "p_value": round(float(p_value), 6),
                "significant_at_005": bool(p_value < 0.05),
            })

    return results


# ---------------------------------------------------------------------------
# Full statistical analysis
# ---------------------------------------------------------------------------


def compute_statistics(
    data_dir: Path | str,
    output_dir: Path | str,
) -> None:
    """Run statistical comparisons for all experiments."""
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    by_experiment: dict[str, list[Conversation]] = {}
    for path in sorted(data_dir.glob("*.json")):
        try:
            convo = Conversation.load(path)
        except Exception:
            continue
        if convo.metadata.status != "completed":
            continue
        eh = convo.metadata.experiment_hash or convo.metadata.question_hash
        by_experiment.setdefault(eh, []).append(convo)

    for eh, convos in by_experiment.items():
        experiment_name = get_experiment_name(eh)
        model_metrics = _extract_metrics(convos)

        results: dict[str, dict] = {}
        for metric_name in ["completion_tokens"]:
            values_by_model = {
                slug: metrics[metric_name]
                for slug, metrics in model_metrics.items()
                if metric_name in metrics
            }
            if len(values_by_model) < 2:
                continue

            kw = kruskal_wallis_test(values_by_model)
            pw = pairwise_mann_whitney(values_by_model)

            results[metric_name] = {
                "kruskal_wallis": kw,
                "pairwise_mann_whitney": pw,
                "descriptive": {
                    slug: {
                        "n": len(vals),
                        "mean": round(float(np.mean(vals)), 2),
                        "median": round(float(np.median(vals)), 2),
                        "std": round(float(np.std(vals)), 2),
                    }
                    for slug, vals in sorted(values_by_model.items())
                },
            }

        # Also compare surface repetition data if available
        rep_values: dict[str, list[float]] = {}
        for path in sorted(output_dir.glob(f"*_{experiment_name}_repetition.json")):
            rep_data = json.loads(path.read_text())
            slug = rep_data.get("model_slug", "")
            surface = rep_data.get("surface_per_turn", [])
            ratios = [s.get("surface_ratio_3gram", 0.0) for s in surface]
            if ratios:
                rep_values[slug] = ratios

        if len(rep_values) >= 2:
            kw = kruskal_wallis_test(rep_values)
            pw = pairwise_mann_whitney(rep_values)
            results["surface_repetition_3gram"] = {
                "kruskal_wallis": kw,
                "pairwise_mann_whitney": pw,
                "descriptive": {
                    slug: {
                        "n": len(vals),
                        "mean": round(float(np.mean(vals)), 4),
                        "median": round(float(np.median(vals)), 4),
                        "std": round(float(np.std(vals)), 4),
                    }
                    for slug, vals in sorted(rep_values.items())
                },
            }

        out_path = output_dir / f"{experiment_name}_statistics.json"
        out_path.write_text(json.dumps(results, indent=2))
        logger.info("Wrote statistics: {}", out_path.name)


def print_statistics_summary(output_dir: Path | str) -> None:
    """Print a Rich table summary of statistical results."""
    from rich.console import Console
    from rich.table import Table

    output_dir = Path(output_dir)
    console = Console()

    for path in sorted(output_dir.glob("*_statistics.json")):
        experiment_name = path.stem.replace("_statistics", "")
        data = json.loads(path.read_text())

        for metric_name, metric_data in data.items():
            table = Table(
                title=f"{experiment_name} | {metric_name}",
                show_lines=True,
            )
            table.add_column("Model", style="cyan")
            table.add_column("N", justify="right")
            table.add_column("Mean", justify="right")
            table.add_column("Median", justify="right")
            table.add_column("Std", justify="right")

            for slug, desc in sorted(
                metric_data.get("descriptive", {}).items()
            ):
                table.add_row(
                    slug,
                    str(desc["n"]),
                    str(desc["mean"]),
                    str(desc["median"]),
                    str(desc["std"]),
                )

            console.print(table)

            kw = metric_data.get("kruskal_wallis")
            if kw:
                sig = "[green]YES[/green]" if kw["significant_at_005"] else "[red]NO[/red]"
                console.print(
                    f"  Kruskal-Wallis: H={kw['h_statistic']}, "
                    f"p={kw['p_value']}, significant={sig}"
                )

            pw = metric_data.get("pairwise_mann_whitney", [])
            sig_pairs = [p for p in pw if p["significant_at_005"]]
            if sig_pairs:
                console.print(f"  Significant pairs ({len(sig_pairs)}):")
                for p in sig_pairs:
                    console.print(
                        f"    {p['model_a']} vs {p['model_b']}: "
                        f"U={p['u_statistic']}, p={p['p_value']}"
                    )
            console.print()
