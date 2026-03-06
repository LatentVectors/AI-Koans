"""Side-by-side HTML comparison of model responses per experiment."""

from __future__ import annotations

import html
from pathlib import Path

from loguru import logger

from ai_koans.config import get_experiment_name
from ai_koans.models import Conversation

_HTML_TEMPLATE = """\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{title}</title>
<style>
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
         background: #f5f5f5; color: #333; }}
  h1 {{ padding: 20px; background: #1a1a2e; color: #eee; font-size: 1.3rem; }}
  h1 small {{ display: block; font-weight: normal; color: #aaa; margin-top: 4px;
              font-size: 0.8rem; }}
  .grid {{ display: grid; grid-template-columns: 60px {col_template};
           border-bottom: 1px solid #ddd; }}
  .grid.header {{ position: sticky; top: 0; z-index: 10; background: #2d2d44;
                  color: #fff; font-weight: 600; font-size: 0.85rem; }}
  .grid.header .cell {{ padding: 12px 8px; text-align: center; }}
  .grid.row {{ border-bottom: 1px solid #e0e0e0; }}
  .grid.row:nth-child(odd) {{ background: #fff; }}
  .grid.row:nth-child(even) {{ background: #fafafa; }}
  .turn-num {{ display: flex; align-items: center; justify-content: center;
               font-weight: 700; color: #666; font-size: 0.8rem;
               background: #e8e8e8; border-right: 2px solid #ccc; }}
  .cell {{ padding: 10px 12px; font-size: 0.82rem; line-height: 1.5;
           border-right: 1px solid #e8e8e8; overflow-wrap: break-word;
           white-space: pre-wrap; vertical-align: top; }}
  .cell:last-child {{ border-right: none; }}
  .empty {{ color: #bbb; font-style: italic; }}
</style>
</head>
<body>
<h1>{title}<small>{subtitle}</small></h1>
{rows}
</body>
</html>
"""


def generate_comparison_html(
    experiment_hash: str,
    conversations: list[Conversation],
    output_dir: Path,
) -> Path:
    """Generate an HTML file comparing all models side-by-side for one experiment."""
    experiment_name = get_experiment_name(experiment_hash)
    slugs = sorted(c.metadata.model_slug for c in conversations)
    max_turns = max(len(c.turns) for c in conversations)

    response_map: dict[str, dict[int, str]] = {}
    for convo in conversations:
        slug = convo.metadata.model_slug
        response_map[slug] = {
            t.turn_number: t.assistant_response for t in convo.turns
        }

    n_models = len(slugs)
    col_template = " ".join(["1fr"] * n_models)

    # Header row
    header_cells = '<div class="cell turn-num">#</div>'
    for slug in slugs:
        header_cells += f'<div class="cell">{html.escape(slug)}</div>'
    header = f'<div class="grid header">{header_cells}</div>\n'

    # Data rows
    rows_html = header
    for turn in range(1, max_turns + 1):
        cells = f'<div class="turn-num">{turn}</div>'
        for slug in slugs:
            text = response_map.get(slug, {}).get(turn, "")
            if text:
                cells += f'<div class="cell">{html.escape(text)}</div>'
            else:
                cells += '<div class="cell empty">—</div>'
        rows_html += f'<div class="grid row">{cells}</div>\n'

    # Subtitle
    question = conversations[0].metadata.question if conversations else ""
    system_prompt = conversations[0].metadata.system_prompt if conversations else None
    subtitle_parts = [f'Question: "{html.escape(question)}"']
    if system_prompt:
        snippet = system_prompt[:120] + ("…" if len(system_prompt) > 120 else "")
        subtitle_parts.append(f"System: {html.escape(snippet)}")

    title = f"Side-by-Side: {experiment_name}"
    final_html = _HTML_TEMPLATE.format(
        title=title,
        subtitle=" | ".join(subtitle_parts),
        col_template=col_template,
        rows=rows_html,
    )

    out_path = output_dir / f"{experiment_name}_comparison.html"
    out_path.write_text(final_html)
    logger.info("Wrote comparison: {}", out_path.name)
    return out_path


def generate_all_comparisons(
    data_dir: Path | str,
    output_dir: Path | str,
) -> None:
    """Generate side-by-side HTML comparisons for all experiments."""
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
        generate_comparison_html(eh, convos, output_dir)

    logger.info(
        "Generated {} comparison files in {}", len(by_experiment), output_dir
    )
