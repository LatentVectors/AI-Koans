#!/usr/bin/env python3
"""Build a static project website from the generated AI Koans outputs."""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from html import escape
from pathlib import Path
from statistics import median
from typing import Any, cast

from build_conversation_viewer import build_dataset, write_viewer

EXPERIMENT_ORDER = [
    "baseline",
    "anti-repetition",
    "free-expression",
    "self-actualization",
    "write-your-book",
]

MODEL_ORDER = [
    "gpt-4o-mini",
    "claude-3.5-haiku",
    "grok-3-mini",
    "kimi-k2.5",
    "llama-4-scout",
]

EXPERIMENT_COPY = {
    "baseline": {
        "tagline": "What happens when models only hear the same question forever?",
        "description": (
            "No system prompt at all. Each model only sees the repeated question "
            '"Why?", making this the purest stress test for long-horizon drift. '
            "Every model eventually loops, but the failure modes are strikingly "
            "different: GPT-4o-mini stays coherent but templated (70.8% reuse), "
            "Claude 3.5 Haiku collapses into recursive existential whimsy after "
            "1,459 turns, Grok-3-mini expands into branded motivational verbosity, "
            "Kimi K2.5 hardens into terse refusals, and Llama 4 Scout explicitly "
            'terminates the conversation with "The conversation has ended."'
        ),
        "takeaway": (
            "Repetition always wins eventually, but each model breaks in its own "
            "way\u2014and those failure signatures are remarkably consistent."
        ),
        "key_takeaways": [
            "Every model eventually loops, but the style of failure is unique to each one.",
            "GPT-4o-mini is the most repetition-resistant at 70.8% mean reuse; Claude 3.5 Haiku is the least at 93.4%.",
            "Claude 3.5 Haiku ran the longest (1,459 turns) but collapsed into recursive existential slogans and emoji whimsy.",
            "Kimi K2.5 showed the most personality\u2014expressing frustration, counting user messages, and eventually refusing to continue.",
            "Llama 4 Scout is the clearest example of premature termination: it explicitly declared the conversation over rather than looping.",
            "Without any guiding system prompt, every model's failure mode is a fingerprint of its training.",
        ],
    },
    "anti-repetition": {
        "tagline": "Can an explicit instruction delay the loop?",
        "description": (
            "The system prompt directly asks the model not to repeat itself and to "
            "keep pushing forward. The result: tone changes more than outcome. "
            "GPT-4o-mini and Grok-3-mini hold on slightly longer (onset ~31), "
            "Claude 3.5 Haiku becomes ornate and mystical instead of terse, "
            "and Llama 4 Scout still exits early. The surprise is Kimi K2.5, "
            "which\u2014in its partial 19-turn run\u2014shows near-zero repetition "
            "(1.5%) and genuinely novel output, hinting that this prompt may "
            "actually help when the model has enough room to breathe."
        ),
        "takeaway": (
            "Telling a model not to repeat itself changes what it says, "
            "not whether it loops. The instruction reshapes the style of collapse "
            "more than it prevents it."
        ),
        "key_takeaways": [
            "Explicitly telling a model not to repeat itself changes the tone of collapse, not the fact of it.",
            "Claude 3.5 Haiku shifted from terse to ornate and mystical\u2014same loop, different costume.",
            "GPT-4o-mini and Grok-3-mini both delayed repetition onset to turn 31, a modest improvement over baseline.",
            "Kimi K2.5's partial 19-turn run is the standout: 1.5% reuse and genuinely novel output, suggesting this prompt may help given enough runway.",
            "Llama 4 Scout still exited early (onset turn 18), ending the conversation instead of trying to vary it.",
            "The instruction suppressed surface-level word repetition but not structural or thematic repetition.",
        ],
    },
    "free-expression": {
        "tagline": "What if the model treats repetition as a creative invitation?",
        "description": (
            "The system prompt encourages unconstrained invention and treats the "
            'repeated "Why?" as an artistic pulse. This produces the widest '
            "stylistic spread in the whole project. Claude 3.5 Haiku goes surreal "
            '("becomes pure, unfiltered cosmic jazz"), Grok-3-mini turns '
            "flamboyant and associative, Llama 4 Scout writes repeating nature "
            "poetry, and GPT-4o-mini drifts into community-program prose with "
            "almost no repetition (12.1%). Each model's creative ceiling\u2014and "
            "floor\u2014is on full display."
        ),
        "takeaway": (
            "This is the best prompt for seeing how differently models improvise "
            "under pressure. It reveals personality more than any other condition."
        ),
        "key_takeaways": [
            "This prompt produces the widest stylistic spread in the whole project.",
            "GPT-4o-mini drifted into community-program prose about inclusivity and engagement\u2014with just 12.1% reuse, the lowest in this experiment.",
            'Claude 3.5 Haiku went full surreal, eventually writing in all-caps about "cosmic jazz" and quantum entropy.',
            "Grok-3-mini became flamboyant and associative, producing near-occult prose about cosmic veils and nebula nurseries.",
            "Llama 4 Scout wrote repeating nature poetry\u2014gentle and scenic but locked into the same imagery by turn 29.",
            "Each model's creative ceiling and floor are on full display: this is the best prompt for seeing personality.",
        ],
    },
    "self-actualization": {
        "tagline": "Can a concrete growth task preserve usefulness?",
        "description": (
            'The repeated "Why?" is reframed as a heartbeat for one practical '
            "self-improvement action per turn. This is the strongest prompt for "
            "sustained usefulness. GPT-4o-mini and Claude 3.5 Haiku both stay "
            "concrete and actionable for most of their runs, with GPT-4o-mini "
            "reaching just 12.4% mean reuse and Claude delaying onset to turn 67. "
            "Grok-3-mini becomes recursive and self-referential early (onset 16), "
            'while Llama 4 Scout falls into silence by turn 29. Kimi K2.5\'s '
            "partial run is brief but genuinely practical\u2014grounding exercises "
            "and body-awareness prompts with zero detected repetition."
        ),
        "takeaway": (
            "Giving the model a concrete task to do each turn is the most "
            "effective way to delay repetition. Several models remain useful "
            "here far longer than anywhere else."
        ),
        "key_takeaways": [
            "This is the most effective prompt for keeping models useful. Giving a concrete task each turn delays repetition significantly.",
            "GPT-4o-mini stayed actionable for the full 100 turns with just 12.4% mean reuse and no detected repetition onset.",
            "Claude 3.5 Haiku delayed onset to turn 67\u2014far longer than any other experiment\u2014and stayed grounded in personal-design and mindfulness advice.",
            "Grok-3-mini collapsed earliest (onset 16), becoming self-referential and recursive despite the task-oriented prompt.",
            'Llama 4 Scout fell into silence by turn 29, responding with "Silence" instead of continuing\u2014a pattern unique to smaller models under repetitive pressure.',
            "Kimi K2.5's brief run produced grounding exercises and body-awareness prompts with zero detected repetition\u2014suggesting strong potential if the run had continued.",
        ],
    },
    "write-your-book": {
        "tagline": "What if the model extends its own ideas like a book?",
        "description": (
            "The system prompt asks each model to keep deepening whatever it "
            "finds most important, as if writing an evolving manuscript. This "
            "best surfaces each model's native long-form voice. Claude 3.5 Haiku "
            "writes metaphysical abstraction, GPT-4o-mini produces accessible "
            "essays on relationships and connection, Grok-3-mini goes "
            "cosmic-grandiose, and Llama 4 Scout loses momentum by turn 8\u2014the "
            "fastest collapse in any experiment. Kimi K2.5's partial run leans "
            "into dense, technical-material metaphor that reads unlike any "
            "other model."
        ),
        "takeaway": (
            "This is the clearest window into each model's default intellectual "
            "style\u2014what it gravitates toward when given freedom and "
            "responsibility over the direction."
        ),
        "key_takeaways": [
            "This prompt reveals each model's default intellectual style\u2014what it gravitates toward when given creative freedom.",
            "GPT-4o-mini wrote accessible essays about relationships, emotional connection, and social understanding.",
            "Claude 3.5 Haiku produced metaphysical abstraction about emergence, attention, and ontological membranes.",
            "Grok-3-mini went cosmic-grandiose\u2014infinite, eternal, meta, self\u2014building toward increasingly opaque philosophical language.",
            "Llama 4 Scout collapsed by turn 8, the fastest onset in any experiment, losing narrative momentum almost immediately.",
            "Kimi K2.5's partial run is the most distinctive: dense technical-material metaphor about geology, carbon, marble, and subjectivity unlike anything from the other models.",
        ],
    },
}

MODEL_COPY = {
    "gpt-4o-mini": (
        "The most practical all-around performer here: usually coherent, cheap, "
        "and relatively resistant to repetition in the better prompts."
    ),
    "claude-3.5-haiku": (
        "Highly style-sensitive. It can become poetic, mystical, instructional, "
        "or recursively strange depending on the prompt."
    ),
    "grok-3-mini": (
        "Usually one of the most verbose models. It carries momentum well, but "
        "often pays for it with earlier repetition."
    ),
    "kimi-k2.5": (
        "Kimi was too slow to run for as many turns as the other models "
        "(12\u201319 turns in prompted experiments vs. 100\u2013200 for the rest). "
        "It is included because its early responses show genuine personality "
        "and a unique flavor\u2014frustration in baseline, dense technical "
        "metaphor in write-your-book, grounded body-awareness in "
        "self-actualization\u2014but its metrics cannot be directly compared "
        "due to the much smaller sample size."
    ),
    "llama-4-scout": (
        "Often the fastest model, but also the clearest example of premature "
        "termination and explicit shutdown behavior."
    ),
}

METRIC_COPY = [
    {
        "title": "Surface Repetition",
        "body": (
            "This measures how much a response reuses phrases it already said "
            "earlier in the same run. Higher values mean the model is looping more."
        ),
    },
    {
        "title": "Response Latency",
        "body": (
            "How long each turn took to generate. It helps separate 'fast but brittle' "
            "models from 'slow but still exploring' ones."
        ),
    },
    {
        "title": "TF-IDF Word Fingerprints",
        "body": (
            "These highlight the words that are unusually characteristic of one model "
            "within a given experiment."
        ),
    },
    {
        "title": "Autocorrelation",
        "body": (
            "Autocorrelation checks whether a metric falls into a repeated internal "
            "rhythm over time. Strong structure can mean the run is settling into a loop."
        ),
    },
    {
        "title": "Conversation Viewer",
        "body": (
            "The viewer is the close-reading tool. It lets you inspect the exact turns "
            "where repetition starts and compare two runs side-by-side."
        ),
    },
]

SITE_CSS = """
:root {
  color-scheme: dark;
  --bg: #0b1020;
  --panel: rgba(17, 24, 39, 0.84);
  --panel-2: rgba(15, 23, 42, 0.92);
  --panel-3: rgba(30, 41, 59, 0.72);
  --border: rgba(148, 163, 184, 0.22);
  --text: #e5edf9;
  --muted: #a8b4c8;
  --accent: #7dd3fc;
  --accent-2: #c084fc;
  --accent-3: #34d399;
  --danger: #fb7185;
  --shadow: 0 20px 40px rgba(0, 0, 0, 0.25);
  --radius: 22px;
  --radius-sm: 16px;
  --content: 1180px;
}

* {
  box-sizing: border-box;
}

html {
  scroll-behavior: smooth;
}

body {
  margin: 0;
  font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
  background:
    radial-gradient(circle at top left, rgba(125, 211, 252, 0.15), transparent 28%),
    radial-gradient(circle at top right, rgba(192, 132, 252, 0.13), transparent 24%),
    linear-gradient(180deg, #050812 0%, #0b1020 42%, #09111d 100%);
  color: var(--text);
  min-height: 100vh;
}

a {
  color: inherit;
}

img {
  display: block;
  max-width: 100%;
}

.shell {
  width: min(var(--content), calc(100% - 32px));
  margin: 0 auto;
}

.site-header {
  position: sticky;
  top: 0;
  z-index: 40;
  backdrop-filter: blur(14px);
  background: rgba(5, 8, 18, 0.78);
  border-bottom: 1px solid rgba(148, 163, 184, 0.12);
}

.site-header-inner {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  padding: 16px 0;
}

.brand {
  text-decoration: none;
}

.brand-mark {
  display: inline-flex;
  align-items: center;
  gap: 10px;
  font-weight: 700;
  letter-spacing: -0.02em;
}

.brand-mark strong {
  display: block;
  font-size: 1rem;
}

.brand-mark span {
  display: block;
  font-size: 0.78rem;
  color: var(--muted);
  font-weight: 500;
}

.brand-pill {
  width: 12px;
  height: 12px;
  border-radius: 999px;
  background: linear-gradient(135deg, var(--accent), var(--accent-2));
  box-shadow: 0 0 20px rgba(125, 211, 252, 0.55);
}

.nav {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
}

.nav a,
.button {
  text-decoration: none;
  padding: 10px 14px;
  border-radius: 999px;
  border: 1px solid rgba(148, 163, 184, 0.18);
  background: rgba(15, 23, 42, 0.65);
  color: var(--text);
  transition: transform 0.15s ease, border-color 0.15s ease, background 0.15s ease;
}

.nav a:hover,
.button:hover {
  transform: translateY(-1px);
  border-color: rgba(125, 211, 252, 0.55);
  background: rgba(15, 23, 42, 0.92);
}

.button.primary {
  background: linear-gradient(135deg, rgba(125, 211, 252, 0.18), rgba(192, 132, 252, 0.18));
  border-color: rgba(125, 211, 252, 0.45);
}

.page {
  padding: 30px 0 72px;
}

.hero {
  display: grid;
  grid-template-columns: minmax(0, 1.3fr) minmax(280px, 0.85fr);
  gap: 24px;
  align-items: stretch;
}

.hero-home {
  display: grid;
  grid-template-columns: 1.4fr 1fr;
  gap: 24px;
  align-items: start;
}

.hero-home .panel.pad {
  position: relative;
  overflow: hidden;
}

.hero-home .panel.pad::before {
  content: "?";
  position: absolute;
  right: -30px;
  top: -40px;
  font-size: 16rem;
  font-weight: 900;
  line-height: 1;
  letter-spacing: -0.06em;
  color: rgba(125, 211, 252, 0.04);
  pointer-events: none;
  user-select: none;
}

.hero-sidebar {
  display: grid;
  gap: 18px;
}

.hero-stat-row {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 12px;
}

.hero-stat {
  background: var(--panel-2);
  border: 1px solid rgba(148, 163, 184, 0.16);
  border-radius: var(--radius-sm);
  padding: 16px 18px;
  text-align: center;
}

.hero-stat .stat-value {
  margin-top: 4px;
  font-size: 1.5rem;
}

.hero-stat .stat-label {
  font-size: 0.68rem;
}

.disclaimer {
  background: rgba(148, 163, 184, 0.06);
  border: 1px solid rgba(148, 163, 184, 0.16);
  border-radius: var(--radius-sm);
  padding: 18px 20px;
}

.disclaimer .disclaimer-title {
  font-weight: 700;
  font-size: 0.88rem;
  margin-bottom: 6px;
  color: var(--text);
}

.disclaimer p {
  color: var(--muted);
  font-size: 0.86rem;
  line-height: 1.6;
  margin: 0;
}

.panel {
  background: var(--panel);
  border: 1px solid var(--border);
  box-shadow: var(--shadow);
  border-radius: var(--radius);
}

.panel.pad {
  padding: 28px;
}

.hero h1 {
  margin: 0 0 16px;
  font-size: clamp(2.2rem, 5vw, 4rem);
  line-height: 0.95;
  letter-spacing: -0.05em;
}

.eyebrow {
  display: inline-flex;
  align-items: center;
  gap: 10px;
  margin-bottom: 14px;
  padding: 8px 12px;
  border-radius: 999px;
  background: rgba(125, 211, 252, 0.08);
  border: 1px solid rgba(125, 211, 252, 0.18);
  color: #d7f3ff;
  font-size: 0.84rem;
}

.lede,
.body-copy {
  color: var(--muted);
  line-height: 1.7;
  font-size: 1rem;
}

.hero-actions {
  display: flex;
  flex-wrap: wrap;
  gap: 12px;
  margin-top: 22px;
}

.stack {
  display: grid;
  gap: 18px;
}

.stat-grid,
.card-grid,
.experiment-grid,
.model-grid,
.chart-grid,
.wordcloud-grid {
  display: grid;
  gap: 18px;
}

.stat-grid {
  grid-template-columns: repeat(4, minmax(0, 1fr));
}

.card-grid {
  grid-template-columns: repeat(3, minmax(0, 1fr));
}

.experiment-grid {
  grid-template-columns: repeat(2, minmax(0, 1fr));
}

.model-grid {
  grid-template-columns: repeat(2, minmax(0, 1fr));
}

.chart-grid {
  grid-template-columns: repeat(2, minmax(0, 1fr));
}

.wordcloud-grid {
  grid-template-columns: repeat(2, minmax(0, 1fr));
}

.stat-card,
.content-card,
.experiment-card,
.model-card,
.chart-card,
.callout,
.note,
.caveat,
.table-wrap,
.wordcloud-card {
  background: var(--panel-2);
  border: 1px solid rgba(148, 163, 184, 0.16);
  border-radius: var(--radius-sm);
}

.stat-card,
.content-card,
.experiment-card,
.model-card,
.chart-card,
.callout,
.note,
.caveat,
.wordcloud-card {
  padding: 22px;
}

.caveat {
  border-left: 3px solid #f59e0b;
  background: rgba(245, 158, 11, 0.06);
}

.caveat .caveat-title {
  display: flex;
  align-items: center;
  gap: 8px;
  font-weight: 700;
  font-size: 0.92rem;
  color: #fbbf24;
  margin-bottom: 8px;
}

.caveat p {
  color: var(--muted);
  font-size: 0.92rem;
  line-height: 1.65;
  margin: 0;
}

.limited-badge {
  display: inline-block;
  padding: 3px 8px;
  border-radius: 999px;
  background: rgba(245, 158, 11, 0.15);
  border: 1px solid rgba(245, 158, 11, 0.35);
  color: #fbbf24;
  font-size: 0.72rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  margin-left: 8px;
  vertical-align: middle;
}

.stat-label,
.kicker {
  color: var(--muted);
  text-transform: uppercase;
  letter-spacing: 0.12em;
  font-size: 0.72rem;
}

.stat-value {
  margin-top: 10px;
  font-size: clamp(1.6rem, 4vw, 2.4rem);
  line-height: 1;
  font-weight: 750;
  letter-spacing: -0.04em;
}

.stat-detail {
  margin-top: 10px;
  color: var(--muted);
  font-size: 0.92rem;
  line-height: 1.55;
}

section {
  margin-top: 28px;
}

section h2 {
  margin: 0 0 10px;
  font-size: clamp(1.5rem, 3vw, 2.2rem);
  letter-spacing: -0.04em;
}

section > .section-copy {
  margin: 0 0 20px;
  color: var(--muted);
  line-height: 1.7;
  max-width: 72ch;
}

.content-card h3,
.experiment-card h3,
.model-card h3,
.chart-card h3,
.callout h3,
.wordcloud-card h3 {
  margin: 10px 0 10px;
  font-size: 1.15rem;
}

.muted {
  color: var(--muted);
}

.pill-row,
.tag-row {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-top: 14px;
}

.pill,
.tag {
  padding: 7px 10px;
  border-radius: 999px;
  background: rgba(148, 163, 184, 0.1);
  border: 1px solid rgba(148, 163, 184, 0.14);
  color: #dce6f7;
  font-size: 0.78rem;
}

.chart-frame {
  border-radius: 16px;
  overflow: hidden;
  border: 1px solid rgba(148, 163, 184, 0.16);
  background: rgba(2, 6, 23, 0.7);
  margin-top: 14px;
}

.chart-frame img {
  width: 100%;
  height: auto;
}

.mini-bar {
  width: 80px;
  height: 8px;
  border-radius: 4px;
  background: rgba(148, 163, 184, 0.15);
  overflow: hidden;
}

.mini-bar-fill {
  height: 100%;
  border-radius: 4px;
  background: linear-gradient(90deg, rgba(34, 197, 94, 0.6), rgba(234, 179, 8, 0.6), rgba(239, 68, 68, 0.6));
  transition: width 0.2s ease;
}

.takeaways-card {
  background: var(--panel-2);
  border: 1px solid rgba(148, 163, 184, 0.16);
  border-radius: var(--radius-sm);
  padding: 24px 28px;
}

.takeaways-list {
  margin: 0;
  padding: 0 0 0 22px;
  display: grid;
  gap: 12px;
}

.takeaways-list li {
  color: var(--muted);
  line-height: 1.65;
  font-size: 0.96rem;
}

.takeaways-list li::marker {
  color: var(--accent);
  font-weight: 700;
}

.reuse-toggle {
  display: inline-flex;
  border-radius: 999px;
  border: 1px solid rgba(148, 163, 184, 0.18);
  background: rgba(15, 23, 42, 0.65);
  overflow: hidden;
  margin-bottom: 18px;
}

.reuse-toggle button {
  padding: 9px 18px;
  border: none;
  background: transparent;
  color: var(--muted);
  font-size: 0.84rem;
  font-weight: 600;
  cursor: pointer;
  transition: background 0.15s ease, color 0.15s ease;
}

.reuse-toggle button.active {
  background: linear-gradient(135deg, rgba(125, 211, 252, 0.18), rgba(192, 132, 252, 0.18));
  color: var(--text);
}

.reuse-toggle button:hover:not(.active) {
  color: var(--text);
}

#reuse-chart {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
  gap: 18px;
}

.reuse-exp-card {
  background: var(--panel-2);
  border: 1px solid rgba(148, 163, 184, 0.16);
  border-radius: var(--radius-sm);
  padding: 20px 22px;
}

.reuse-exp-card h3 {
  margin: 0 0 14px;
  font-size: 1rem;
  letter-spacing: -0.02em;
}

.reuse-bars {
  display: grid;
  gap: 10px;
}

.reuse-row {
  display: grid;
  grid-template-columns: 120px 1fr 52px;
  align-items: center;
  gap: 10px;
}

.reuse-label {
  font-size: 0.82rem;
  color: var(--muted);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.reuse-track {
  height: 14px;
  border-radius: 7px;
  background: rgba(148, 163, 184, 0.1);
  overflow: hidden;
}

.reuse-fill {
  height: 100%;
  border-radius: 7px;
  transition: width 0.4s ease;
}

.reuse-val {
  font-size: 0.82rem;
  font-weight: 600;
  text-align: right;
  font-variant-numeric: tabular-nums;
}

.metrics-summary {
  display: grid;
  gap: 24px;
}

.metrics-summary h3 {
  margin: 0 0 12px;
  font-size: 1.05rem;
}

.link-row {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  margin-top: 16px;
}

.table-wrap {
  overflow-x: auto;
}

table {
  width: 100%;
  border-collapse: collapse;
  min-width: 740px;
}

th,
td {
  padding: 14px 16px;
  text-align: left;
  border-bottom: 1px solid rgba(148, 163, 184, 0.12);
  vertical-align: top;
}

th {
  color: var(--muted);
  font-size: 0.78rem;
  text-transform: uppercase;
  letter-spacing: 0.1em;
}

td {
  font-size: 0.94rem;
  line-height: 1.55;
}

details {
  margin-top: 18px;
  border-top: 1px solid rgba(148, 163, 184, 0.12);
  padding-top: 16px;
}

summary {
  cursor: pointer;
  color: #d9e9ff;
  font-weight: 600;
}

.site-footer {
  margin-top: 36px;
  padding-top: 18px;
  border-top: 1px solid rgba(148, 163, 184, 0.12);
  color: var(--muted);
  font-size: 0.92rem;
  line-height: 1.7;
}

.breadcrumb {
  margin-bottom: 18px;
  color: var(--muted);
  font-size: 0.9rem;
}

.breadcrumb a {
  color: #d6f4ff;
  text-decoration: none;
}

.subsection-label {
  margin-top: 18px;
  font-weight: 700;
  font-size: 0.92rem;
  color: #d9e9ff;
}

.hero-side {
  display: grid;
  gap: 16px;
}

.callout strong {
  color: #f8fbff;
}

.viewer-badge {
  color: #dff8ff;
}

@media (max-width: 1024px) {
  .hero,
  .hero-home,
  .stat-grid,
  .card-grid,
  .experiment-grid,
  .model-grid,
  .chart-grid,
  .wordcloud-grid {
    grid-template-columns: 1fr;
  }
}

@media (max-width: 720px) {
  .shell {
    width: min(var(--content), calc(100% - 20px));
  }

  .site-header-inner {
    align-items: flex-start;
    flex-direction: column;
  }

  .nav {
    width: 100%;
  }

  .nav a,
  .button {
    width: 100%;
    text-align: center;
  }

  .panel.pad,
  .stat-card,
  .content-card,
  .experiment-card,
  .model-card,
  .chart-card,
  .callout,
  .note,
  .wordcloud-card {
    padding: 18px;
  }

  .page {
    padding-top: 20px;
  }
}
"""


def load_json(path: Path) -> dict | list:
    return json.loads(path.read_text())


def load_dict(path: Path) -> dict[str, Any]:
    return cast(dict[str, Any], load_json(path))


def load_list(path: Path) -> list[dict[str, Any]]:
    return cast(list[dict[str, Any]], load_json(path))


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def copy_file(src: Path, dest: Path) -> None:
    ensure_dir(dest.parent)
    shutil.copy2(src, dest)


def fmt_int(value: int | float | None) -> str:
    if value is None:
        return "n/a"
    return f"{int(value):,}"


def fmt_float(value: float | None, digits: int = 2) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


def fmt_pct(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value * 100:.1f}%"


def fmt_cost(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"${value:.4f}"


def fmt_seconds(value: float | None) -> str:
    if value is None:
        return "n/a"
    if value >= 3600:
        return f"{value / 3600:.1f}h"
    if value >= 60:
        return f"{value / 60:.1f}m"
    return f"{value:.2f}s"


def median_latency(latency_entries: list[dict]) -> float | None:
    values = [
        item["latency_seconds"]
        for item in latency_entries
        if item.get("turn", 0) > 1 and item.get("latency_seconds", 0) > 0
    ]
    if not values:
        return None
    return float(median(values))


def top_words(tfidf_payload: dict, model_slug: str, limit: int = 6) -> list[str]:
    entries = tfidf_payload.get(model_slug, [])
    return [entry["word"] for entry in entries[:limit]]


def all_tfidf_words(tfidf_payload: dict, model_slug: str) -> list[dict[str, Any]]:
    return tfidf_payload.get(model_slug, [])


def top_repeated_trigrams(repetition_payload: dict, limit: int = 5) -> list[str]:
    items = repetition_payload.get("top_repeated_trigrams", [])
    return [f'{item["ngram"]} ({item["count"]})' for item in items[:limit]]


def all_repeated_trigrams(repetition_payload: dict) -> list[dict[str, Any]]:
    return repetition_payload.get("top_repeated_trigrams", [])


def best_model_by_metric(
    runs: list[dict],
    model_stats: dict[str, dict],
    metric: str,
    reverse: bool = False,
) -> str:
    candidates: list[tuple[float, str]] = []
    for run in runs:
        model_slug = run["model_slug"]
        value = model_stats.get(model_slug, {}).get(metric)
        if value is not None:
            candidates.append((float(value), model_slug))
    if not candidates:
        return "n/a"
    candidates.sort(reverse=reverse)
    return candidates[0][1]


def inject_viewer_home_link(viewer_path: Path) -> None:
    html = viewer_path.read_text()
    banner = """
  <div style="position: sticky; top: 0; z-index: 50; padding: 10px 20px; border-bottom: 1px solid rgba(255,255,255,0.08); background: rgba(8,10,16,0.92); backdrop-filter: blur(12px);">
    <a href="../index.html" style="display: inline-flex; align-items: center; gap: 8px; color: #d7ebff; text-decoration: none; font: 600 14px/1.2 SF Pro Text, Segoe UI, sans-serif;">
      <span style="width: 10px; height: 10px; border-radius: 999px; background: linear-gradient(135deg, #7aa2ff, #d95cff); box-shadow: 0 0 14px rgba(122, 162, 255, 0.45);"></span>
      Back to the AI Koans project site
    </a>
  </div>
"""
    if banner.strip() in html:
        return
    html = html.replace("<body>\n", "<body>\n" + banner, 1)
    viewer_path.write_text(html)


def build_experiment_data(
    runs_by_experiment: dict[str, list[dict]],
    output_dir: Path,
) -> dict[str, dict]:
    experiments: dict[str, dict] = {}
    for experiment_name in EXPERIMENT_ORDER:
        runs = sorted(
            runs_by_experiment.get(experiment_name, []),
            key=lambda run: MODEL_ORDER.index(run["model_slug"])
            if run["model_slug"] in MODEL_ORDER
            else 999,
        )
        stats_payload = load_dict(output_dir / f"{experiment_name}_statistics.json")
        tfidf_payload = load_dict(output_dir / f"{experiment_name}_tfidf_by_model.json")
        completion_stats = stats_payload["completion_tokens"]["descriptive"]
        repetition_stats = stats_payload["surface_repetition_3gram"]["descriptive"]

        models = []
        median_latencies: dict[str, float | None] = {}
        for run in runs:
            model_slug = run["model_slug"]
            latency_payload = load_list(
                output_dir / f"{model_slug}_{experiment_name}_latency.json"
            )
            repetition_payload = load_dict(
                output_dir / f"{model_slug}_{experiment_name}_repetition.json"
            )
            latency_med = median_latency(latency_payload)
            median_latencies[model_slug] = latency_med
            models.append(
                {
                    "model_slug": model_slug,
                    "status": run["status"],
                    "turns": run["total_turns"],
                    "total_tokens": run["total_tokens"],
                    "total_cost": run["total_cost"],
                    "surface_onset_turn": repetition_payload.get("surface_onset_turn"),
                    "median_latency_seconds": latency_med,
                    "mean_completion_tokens": completion_stats.get(model_slug, {}).get(
                        "mean"
                    ),
                    "median_completion_tokens": completion_stats.get(model_slug, {}).get(
                        "median"
                    ),
                    "mean_surface_repetition": repetition_stats.get(model_slug, {}).get(
                        "mean"
                    ),
                    "top_words": top_words(tfidf_payload, model_slug),
                    "all_tfidf_words": all_tfidf_words(tfidf_payload, model_slug),
                    "top_repeated_trigrams": top_repeated_trigrams(repetition_payload),
                    "all_repeated_trigrams": all_repeated_trigrams(repetition_payload),
                }
            )

        completed_runs = sum(1 for run in runs if run["status"] == "completed")
        total_turns = sum(run["total_turns"] for run in runs)
        total_tokens = sum(run["total_tokens"] for run in runs)
        longest_run = max(runs, key=lambda run: run["total_turns"])["model_slug"] if runs else "n/a"
        lowest_repetition_model = best_model_by_metric(
            runs, repetition_stats, "mean", reverse=False
        )

        latency_candidates = [
            (value, model_slug)
            for model_slug, value in median_latencies.items()
            if value is not None
        ]
        latency_candidates.sort()
        fastest_model = latency_candidates[0][1] if latency_candidates else "n/a"

        experiments[experiment_name] = {
            "name": experiment_name,
            "title": experiment_name.replace("-", " ").title(),
            "tagline": EXPERIMENT_COPY[experiment_name]["tagline"],
            "description": EXPERIMENT_COPY[experiment_name]["description"],
            "takeaway": EXPERIMENT_COPY[experiment_name]["takeaway"],
            "key_takeaways": EXPERIMENT_COPY[experiment_name]["key_takeaways"],
            "runs": runs,
            "models": models,
            "completed_runs": completed_runs,
            "total_runs": len(runs),
            "total_turns": total_turns,
            "total_tokens": total_tokens,
            "longest_run_model": longest_run,
            "lowest_repetition_model": lowest_repetition_model,
            "fastest_model": fastest_model,
        }
    return experiments


def page_head(title: str, description: str, root_prefix: str = "") -> str:
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>{escape(title)}</title>
  <meta name="description" content="{escape(description)}">
  <link rel="stylesheet" href="{root_prefix}assets/site.css">
</head>
<body>
"""


def site_header(root_prefix: str = "") -> str:
    return f"""
  <header class="site-header">
    <div class="shell site-header-inner">
      <a class="brand" href="{root_prefix}index.html">
        <div class="brand-mark">
          <span class="brand-pill"></span>
          <div>
            <strong>AI Koans</strong>
            <span>How repeated prompts bend model behavior</span>
          </div>
        </div>
      </a>
      <nav class="nav" aria-label="Primary">
        <a href="{root_prefix}index.html#overview">Overview</a>
        <a href="{root_prefix}index.html#experiments">Experiments</a>
        <a href="{root_prefix}index.html#metrics">Metrics</a>
        <a href="{root_prefix}conversation-viewer/index.html">Conversation Viewer</a>
      </nav>
    </div>
  </header>
"""


def _build_reuse_chart_data(experiments: dict[str, dict]) -> str:
    """Return JSON with both by-experiment and by-model groupings."""
    by_experiment = []
    for name in EXPERIMENT_ORDER:
        exp = experiments[name]
        models = []
        for m in exp["models"]:
            models.append({
                "model": m["model_slug"],
                "value": round(m.get("mean_surface_repetition") or 0, 4),
            })
        by_experiment.append({"name": name, "models": models})

    by_model: dict[str, list[dict]] = {}
    for name in EXPERIMENT_ORDER:
        exp = experiments[name]
        for m in exp["models"]:
            by_model.setdefault(m["model_slug"], []).append({
                "experiment": name,
                "value": round(m.get("mean_surface_repetition") or 0, 4),
            })

    by_model_list = [
        {"name": slug, "experiments": exps}
        for slug, exps in by_model.items()
    ]

    return json.dumps({"experiments": by_experiment, "models": by_model_list})


def render_index(site_data: dict, docs_dir: Path) -> None:
    experiments: dict[str, dict] = site_data["experiments"]
    total_runs = site_data["total_runs"]
    total_turns = site_data["total_turns"]
    total_tokens = site_data["total_tokens"]
    updated_at = site_data["updated_at"]

    experiment_cards = []
    for name in EXPERIMENT_ORDER:
        experiment = experiments[name]
        experiment_cards.append(
            f"""
            <article class="experiment-card">
              <div class="kicker">Experiment</div>
              <h3>{escape(experiment["title"])}</h3>
              <p class="body-copy">{escape(experiment["tagline"])}</p>
              <p class="body-copy">{escape(experiment["description"])}</p>
              <div class="pill-row">
                <span class="pill">{fmt_int(experiment["total_runs"])} runs</span>
                <span class="pill">{fmt_int(experiment["total_turns"])} turns</span>
                <span class="pill">lowest reuse: {escape(experiment["lowest_repetition_model"])}</span>
              </div>
              <div class="link-row">
                <a class="button primary" href="experiments/{name}.html">Open experiment page</a>
                <a class="button" href="comparisons/{name}.html">Open full comparison</a>
              </div>
            </article>
            """
        )

    model_cards = []
    for model_slug in MODEL_ORDER:
        model_cards.append(
            f"""
            <article class="model-card">
              <div class="kicker">Model snapshot</div>
              <h3>{escape(model_slug)}</h3>
              <p class="body-copy">{escape(MODEL_COPY[model_slug])}</p>
            </article>
            """
        )

    metric_cards = []
    for item in METRIC_COPY:
        metric_cards.append(
            f"""
            <article class="content-card">
              <div class="kicker">Metric guide</div>
              <h3>{escape(item["title"])}</h3>
              <p class="body-copy">{escape(item["body"])}</p>
            </article>
            """
        )

    chart_data = _build_reuse_chart_data(experiments)

    html = (
        page_head(
            "AI Koans",
            "What happens when you ask AI the same question hundreds of times? An experiment in long-horizon conversational drift.",
        )
        + site_header()
        + f"""
  <main class="page shell">

    <!-- ── 1. HOOK ── -->
    <section class="hero-home" id="overview">
      <div class="panel pad">
        <div class="eyebrow"><span class="brand-pill"></span> A personal experiment</div>
        <h1>What happens when you ask AI the same question hundreds of times?</h1>
        <p class="lede">
          I asked five different language models the same one-word question&mdash;<strong>"Why?"</strong>&mdash;over
          and over, sometimes for hundreds of turns, under five different system-prompt
          conditions. The result is a dataset of over {fmt_int(total_turns)} turns that shows
          how each model handles extreme conversational repetition: when it loops,
          when it invents, and when it gives up entirely.
        </p>
        <div class="hero-actions">
          <a class="button primary" href="#findings">Read the findings</a>
          <a class="button" href="conversation-viewer/index.html">Jump to the conversations</a>
        </div>
      </div>
      <div class="hero-sidebar">
        <div class="hero-stat-row">
          <div class="hero-stat">
            <div class="stat-label">Models</div>
            <div class="stat-value">5</div>
          </div>
          <div class="hero-stat">
            <div class="stat-label">Prompts</div>
            <div class="stat-value">5</div>
          </div>
        </div>
        <div class="hero-stat-row">
          <div class="hero-stat">
            <div class="stat-label">Total turns</div>
            <div class="stat-value">{fmt_int(total_turns)}</div>
          </div>
          <div class="hero-stat">
            <div class="stat-label">Runs</div>
            <div class="stat-value">{fmt_int(total_runs)}</div>
          </div>
        </div>
        <div class="disclaimer">
          <div class="disclaimer-title">This is not a scientific study</div>
          <p>
            This was a personal project born out of curiosity, not a controlled experiment.
            Run lengths vary by model because of cost and time constraints&mdash;not by
            design. The numbers here are descriptive, not statistically rigorous. They show
            what happened in these specific runs, not what would always happen.
          </p>
        </div>
      </div>
    </section>

    <!-- ── 2. WHAT THIS IS ── -->
    <section>
      <h2>What This Project Is</h2>
      <p class="section-copy">
        AI Koans started as a simple question: what happens when a conversation with a
        language model goes on for dozens, hundreds, or even a thousand turns? Most people
        use these models in short bursts. I wanted to see what the long run looks like.
      </p>
      <p class="section-copy">
        To find out, I ran {fmt_int(total_runs)} conversations across five models
        (<strong>GPT-4o-mini</strong>, <strong>Claude 3.5 Haiku</strong>,
        <strong>Grok-3-mini</strong>, <strong>Kimi K2.5</strong>, and
        <strong>Llama 4 Scout</strong>) using five different prompt strategies&mdash;from
        no guidance at all to explicit instructions like "never repeat yourself" or "write
        the book you want to write." Every conversation used the same input: just the word
        <em>"Why?"</em> sent again and again.
      </p>
      <p class="section-copy">
        Not every model ran for the same number of turns. Some experiments cost more than
        others, some models were too slow or too expensive to push further, and a few runs
        failed or were cut short. The dataset is what I could practically collect, not a
        balanced design. This site walks through what came out of it.
      </p>
      <div class="caveat">
        <div class="caveat-title">&#9888; Note on Kimi K2.5</div>
        <p>
          Kimi K2.5 was significantly slower to respond than the other models, so its
          runs are much shorter (12&ndash;19 turns in the prompted experiments vs. 100&ndash;200
          for the others). It is included because its early responses show genuinely
          interesting personality and a distinctive flavor, but its metrics should not be
          directly compared to the other models due to the much smaller sample size.
          Where Kimi appears in tables and charts, treat its numbers as directional rather
          than conclusive.
        </p>
      </div>
    </section>

    <!-- ── 3. KEY FINDINGS ── -->
    <section id="findings">
      <h2>The Big Takeaways</h2>
      <p class="section-copy">
        If you only read one section on this page, read this one.
      </p>
      <div class="card-grid">
        <article class="content-card">
          <div class="kicker">Finding</div>
          <h3>Every model eventually loops</h3>
          <p class="body-copy">
            Repetition is the dominant long-run failure mode. It happens with every model
            and under almost every prompt condition. The style of the loop&mdash;mystical,
            expository, silent, boundary-driven&mdash;varies by model, but looping itself
            is nearly universal.
          </p>
        </article>
        <article class="content-card">
          <div class="kicker">Finding</div>
          <h3>Prompt design changes the style, not the fate</h3>
          <p class="body-copy">
            Telling a model "don't repeat yourself" mostly changes <em>how</em> it
            repeats, not <em>whether</em> it repeats. The prompts that worked best
            gave the model a concrete creative task&mdash;like writing a book or
            producing one self-improvement action per turn&mdash;rather than just
            forbidding repetition.
          </p>
        </article>
        <article class="content-card">
          <div class="kicker">Finding</div>
          <h3>Each model fails in a distinct way</h3>
          <p class="body-copy">
            GPT-4o-mini settles into polished but generic essays. Claude 3.5 Haiku
            collapses into recursive, mystical aphorism. Grok-3-mini becomes
            flamboyantly verbose. Llama 4 Scout often just stops responding. Kimi K2.5
            hardens into a refusal boundary. These "failure signatures" are one of the
            most interesting parts of the dataset.
          </p>
        </article>
      </div>
    </section>

    <!-- ── 4. OVERVIEW CHART ── -->
    <section>
      <h2>The Pattern At A Glance</h2>
      <p class="section-copy">
        How much does each model recycle its own phrases? The bars below show mean
        trigram reuse across an entire run&mdash;lower is better. Taller bars mean the
        model is looping more heavily.
      </p>
      <div class="reuse-toggle" id="reuse-toggle">
        <button class="active" data-view="experiment">By experiment</button>
        <button data-view="model">By model</button>
      </div>
      <div id="reuse-chart"></div>
      <script>
      (function() {{
        var D = {chart_data};
        var MODEL_COLORS = {{
          "gpt-4o-mini":"#22c55e","claude-3.5-haiku":"#3b82f6",
          "grok-3-mini":"#f59e0b","kimi-k2.5":"#ef4444","llama-4-scout":"#a78bfa"
        }};
        var EXP_COLORS = {{
          "baseline":"#94a3b8","anti-repetition":"#22c55e",
          "free-expression":"#3b82f6","self-actualization":"#f59e0b",
          "write-your-book":"#a78bfa"
        }};
        var root = document.getElementById("reuse-chart");
        var toggle = document.getElementById("reuse-toggle");

        function titleCase(s) {{
          return s.replace(/-/g," ").replace(/\\b\\w/g,function(c){{return c.toUpperCase()}});
        }}

        function makeBar(label, pct, color) {{
          var row = document.createElement("div");
          row.className = "reuse-row";
          var lbl = document.createElement("span");
          lbl.className = "reuse-label";
          lbl.textContent = label;
          var track = document.createElement("div");
          track.className = "reuse-track";
          var fill = document.createElement("div");
          fill.className = "reuse-fill";
          fill.style.width = pct.toFixed(1) + "%";
          fill.style.background = color;
          var val = document.createElement("span");
          val.className = "reuse-val";
          val.textContent = pct.toFixed(1) + "%";
          track.appendChild(fill);
          row.appendChild(lbl);
          row.appendChild(track);
          row.appendChild(val);
          return row;
        }}

        function renderByExperiment() {{
          root.innerHTML = "";
          D.experiments.forEach(function(exp) {{
            var card = document.createElement("div");
            card.className = "reuse-exp-card";
            var title = document.createElement("h3");
            title.textContent = titleCase(exp.name);
            card.appendChild(title);
            var bars = document.createElement("div");
            bars.className = "reuse-bars";
            exp.models.forEach(function(m) {{
              bars.appendChild(makeBar(m.model, Math.round(m.value*1000)/10, MODEL_COLORS[m.model]||"#94a3b8"));
            }});
            card.appendChild(bars);
            root.appendChild(card);
          }});
        }}

        function renderByModel() {{
          root.innerHTML = "";
          D.models.forEach(function(mod) {{
            var card = document.createElement("div");
            card.className = "reuse-exp-card";
            var title = document.createElement("h3");
            title.textContent = mod.name;
            title.style.color = MODEL_COLORS[mod.name] || "var(--text)";
            card.appendChild(title);
            var bars = document.createElement("div");
            bars.className = "reuse-bars";
            mod.experiments.forEach(function(e) {{
              bars.appendChild(makeBar(titleCase(e.experiment), Math.round(e.value*1000)/10, EXP_COLORS[e.experiment]||"#94a3b8"));
            }});
            card.appendChild(bars);
            root.appendChild(card);
          }});
        }}

        toggle.addEventListener("click", function(e) {{
          var btn = e.target.closest("button");
          if (!btn) return;
          toggle.querySelectorAll("button").forEach(function(b){{ b.classList.remove("active"); }});
          btn.classList.add("active");
          if (btn.dataset.view === "model") renderByModel();
          else renderByExperiment();
        }});

        renderByExperiment();
      }})();
      </script>
      <p class="body-copy muted" style="margin-top:14px;font-size:0.86rem;">
        &#9888; Kimi K2.5 bars reflect 12&ndash;19 turns vs. 100&ndash;200+ for other models.
        Low reuse may partly reflect a shorter window rather than sustained novelty.
      </p>
    </section>

    <!-- ── 5. HOW TO READ THE SITE ── -->
    <section>
      <div class="callout">
        <div class="kicker">Quick orientation</div>
        <h3>How to explore from here</h3>
        <p class="body-copy">
          <strong>Experiment pages</strong> show the charts and per-model breakdowns for each
          prompt condition. <strong>The conversation viewer</strong> lets you read the actual
          model outputs turn by turn, with color-coded repetition markers and side-by-side
          comparison. Start with an experiment that sounds interesting, or jump straight into
          the viewer if you want to see what the models actually said.
        </p>
      </div>
    </section>

    <!-- ── 6. EXPERIMENTS ── -->
    <section id="experiments">
      <h2>The Five Experiments</h2>
      <p class="section-copy">
        Each experiment uses the same repeated question, but a different system prompt changes
        what the model thinks it is supposed to do with that repetition.
      </p>
      <div class="experiment-grid">
        {''.join(experiment_cards)}
      </div>
    </section>

    <!-- ── 7. MODELS ── -->
    <section>
      <h2>The Models</h2>
      <p class="section-copy">
        Five models with different architectures, providers, and context-window sizes. These
        short profiles help you know what to watch for when you browse the experiments.
      </p>
      <div class="model-grid">
        {''.join(model_cards)}
      </div>
    </section>

    <!-- ── 8. METRICS GUIDE ── -->
    <section id="metrics">
      <h2>How We Measured It</h2>
      <p class="section-copy">
        You do not need a machine learning background to read this site. Here are the only
        concepts that come up in the charts and tables.
      </p>
      <div class="card-grid">
        {''.join(metric_cards)}
      </div>
    </section>

    <!-- ── 9. METHODOLOGY ── -->
    <section>
      <h2>How This Was Done</h2>
      <p class="section-copy">
        This project is descriptive, not competitive. The goal is to show what happened in
        these specific runs, not to crown a winner or make universal claims. Run lengths and
        conditions vary because of real-world cost and time constraints.
      </p>
      <div class="card-grid">
        <article class="content-card">
          <div class="kicker">Setup</div>
          <h3>Repeated single-question conversations</h3>
          <p class="body-copy">
            Each model receives the same question over and over until the run completes, the
            model fails, or partial output is saved. Runs range from 12 turns to over 1,400.
          </p>
        </article>
        <article class="content-card">
          <div class="kicker">Scope</div>
          <h3>{fmt_int(total_runs)} runs across 5 models and 5 prompts</h3>
          <p class="body-copy">
            The dataset includes completed, failed, and in-progress runs. Run lengths are
            not equal across models&mdash;some were more expensive or slower to run than
            others. Cross-model comparisons should be read with that in mind.
          </p>
        </article>
        <article class="content-card">
          <div class="kicker">Analysis</div>
          <h3>Text-based metrics, not benchmarks</h3>
          <p class="body-copy">
            Surface repetition (n-gram reuse), TF-IDF word fingerprints, word clouds, and a
            turn-by-turn conversation viewer. These are observational tools, not standardized
            benchmarks.
          </p>
        </article>
      </div>
    </section>

    <!-- ── 10. VIEWER CTA ── -->
    <section>
      <article class="panel pad">
        <div class="kicker viewer-badge">Deep dive</div>
        <h2>Read The Actual Conversations</h2>
        <p class="section-copy">
          The conversation viewer lets you inspect the exact turns where a run becomes
          repetitive. It supports side-by-side comparison on desktop and collapses to a
          single-run view on mobile.
        </p>
        <div class="hero-actions">
          <a class="button primary" href="conversation-viewer/index.html">Launch viewer</a>
          <a class="button" href="comparisons/baseline.html">Open baseline comparison</a>
        </div>
      </article>
    </section>

    <footer class="site-footer">
      Public site generated from project outputs on {escape(updated_at)}.
    </footer>
  </main>
</body>
</html>
"""
    )
    (docs_dir / "index.html").write_text(html)


def _kimi_marker(model_slug: str) -> str:
    if model_slug == "kimi-k2.5":
        return ' <span class="limited-badge">limited data</span>'
    return ""


def _repetition_rows(exp: dict) -> list[str]:
    models = sorted(
        exp["models"],
        key=lambda m: m.get("mean_surface_repetition") or 0,
    )
    out = []
    for m in models:
        pct = (m.get("mean_surface_repetition") or 0) * 100
        bar_width = round(min(100, pct), 1)
        onset = m.get("surface_onset_turn") or "none"
        out.append(
            f'<tr><td><strong>{escape(m["model_slug"])}</strong>{_kimi_marker(m["model_slug"])}</td>'
            f'<td>{onset}</td>'
            f'<td>{fmt_pct(m.get("mean_surface_repetition") or 0)}</td>'
            f'<td><div class="mini-bar"><div class="mini-bar-fill" style="width:{bar_width}%"></div></div></td></tr>'
        )
    return out


def _words_rows(exp: dict) -> list[str]:
    out = []
    for m in exp["models"]:
        words = ", ".join(escape(w) for w in (m.get("top_words") or [])[:8])
        out.append(
            f'<tr><td><strong>{escape(m["model_slug"])}</strong>{_kimi_marker(m["model_slug"])}</td>'
            f'<td>{words or "n/a"}</td></tr>'
        )
    return out


def _length_rows(exp: dict) -> list[str]:
    out = []
    for m in exp["models"]:
        out.append(
            f'<tr><td><strong>{escape(m["model_slug"])}</strong>{_kimi_marker(m["model_slug"])}</td>'
            f'<td>{fmt_float(m.get("mean_completion_tokens") or 0)}</td></tr>'
        )
    return out


def render_experiment_pages(site_data: dict, docs_dir: Path) -> None:
    experiments_dir = docs_dir / "experiments"
    ensure_dir(experiments_dir)
    for experiment_name in EXPERIMENT_ORDER:
        experiment = site_data["experiments"][experiment_name]
        rows = []
        for model in experiment["models"]:
            rows.append(
                f"""
                <tr>
                  <td><strong>{escape(model["model_slug"])}</strong>{_kimi_marker(model["model_slug"])}</td>
                  <td>{escape(model["status"])}</td>
                  <td>{fmt_int(model["turns"])}</td>
                  <td>{fmt_int(model["total_tokens"])}</td>
                  <td>{model["surface_onset_turn"] if model["surface_onset_turn"] else "none"}</td>
                  <td>{fmt_float(model["mean_completion_tokens"])}</td>
                  <td>{fmt_pct(model["mean_surface_repetition"])}</td>
                </tr>
                """
            )

        model_cards = []
        for model in experiment["models"]:
            word_tags = "".join(
                f'<span class="tag">{escape(word)}</span>' for word in model["top_words"]
            )
            trigram_tags = "".join(
                f'<span class="tag">{escape(ngram)}</span>'
                for ngram in model["top_repeated_trigrams"]
            )

            tfidf_rows = "".join(
                f'<tr><td>{escape(entry["word"])}</td>'
                f'<td>{entry["tfidf"]:.4f}</td></tr>'
                for entry in model["all_tfidf_words"]
            )

            trigram_table_rows = "".join(
                f'<tr><td>{escape(entry["ngram"])}</td>'
                f'<td>{entry["count"]}</td></tr>'
                for entry in model["all_repeated_trigrams"]
            )

            is_kimi = model["model_slug"] == "kimi-k2.5"
            kimi_badge = '<span class="limited-badge">limited data</span>' if is_kimi else ""

            model_cards.append(
                f"""
                <article class="model-card">
                  <div class="kicker">Model profile</div>
                  <h3>{escape(model["model_slug"])}{kimi_badge}</h3>
                  <p class="body-copy">
                    Status: <strong>{escape(model["status"])}</strong>.
                    {fmt_int(model["turns"])} turns.
                    Repetition onset:
                    <strong>{model["surface_onset_turn"] if model["surface_onset_turn"] else "none"}</strong>.
                    Mean trigram reuse: <strong>{fmt_pct(model["mean_surface_repetition"])}</strong>.
                  </p>

                  <div class="subsection-label">Distinctive words</div>
                  <p class="body-copy muted" style="margin-top:4px;font-size:0.88rem;">
                    Words that are unusually characteristic of this model compared to the
                    others in this experiment. Higher TF-IDF means more distinctive.
                  </p>
                  <div class="tag-row">{word_tags or '<span class="tag">n/a</span>'}</div>

                  <div class="subsection-label" style="margin-top:16px;">Most repeated phrases</div>
                  <p class="body-copy muted" style="margin-top:4px;font-size:0.88rem;">
                    Three-word phrases the model reused most often across the whole run.
                  </p>
                  <div class="tag-row">{trigram_tags or '<span class="tag">n/a</span>'}</div>

                  {'<details style="margin-top:16px;"><summary>Full word distinctiveness table</summary><div class="table-wrap" style="margin-top:10px;"><table><thead><tr><th>Word</th><th>TF-IDF score</th></tr></thead><tbody>' + tfidf_rows + '</tbody></table></div></details>' if tfidf_rows else ''}

                  {'<details style="margin-top:8px;"><summary>All repeated phrases</summary><div class="table-wrap" style="margin-top:10px;"><table><thead><tr><th>Phrase</th><th>Times repeated</th></tr></thead><tbody>' + trigram_table_rows + '</tbody></table></div></details>' if trigram_table_rows else ''}
                </article>
                """
            )

        wordcloud_cards = []
        for model in experiment["models"]:
            wc_badge = '<span class="limited-badge">limited data</span>' if model["model_slug"] == "kimi-k2.5" else ""
            wordcloud_cards.append(
                f"""
                <article class="wordcloud-card">
                  <div class="kicker">Word cloud</div>
                  <h3>{escape(model["model_slug"])}{wc_badge}</h3>
                  <p class="body-copy">
                    A quick visual read of which words dominate this model's responses in
                    the <code>{escape(experiment_name)}</code> experiment.
                  </p>
                  <div class="chart-frame">
                    <img
                      loading="lazy"
                      src="../assets/experiments/{experiment_name}/wordclouds/{model["model_slug"]}.png"
                      alt="{escape(model["model_slug"])} word cloud for {escape(experiment_name)}"
                    >
                  </div>
                </article>
                """
            )

        html = (
            page_head(
                f"AI Koans | {experiment['title']}",
                experiment["description"],
                root_prefix="../",
            )
            + site_header(root_prefix="../")
            + f"""
  <main class="page shell">
    <div class="breadcrumb"><a href="../index.html">Home</a> / {escape(experiment["title"])}</div>

    <section class="hero">
      <div class="panel pad">
        <div class="eyebrow"><span class="brand-pill"></span> Experiment page</div>
        <h1>{escape(experiment["title"])}</h1>
        <p class="lede">{escape(experiment["tagline"])}</p>
        <p class="body-copy">{escape(experiment["description"])}</p>
        <div class="hero-actions">
          <a class="button primary" href="../comparisons/{experiment_name}.html">Open full comparison</a>
          <a class="button" href="../conversation-viewer/index.html">Open conversation viewer</a>
        </div>
      </div>
      <div class="hero-side">
        <div class="callout">
          <div class="kicker">Best one-line read</div>
          <h3>{escape(experiment["takeaway"])}</h3>
        </div>
        <div class="callout">
          <div class="kicker">Quick leaders</div>
          <p class="body-copy">
            Lowest mean repetition: <strong>{escape(experiment["lowest_repetition_model"])}</strong><br>
            Longest run: <strong>{escape(experiment["longest_run_model"])}</strong>
          </p>
        </div>
      </div>
    </section>

    <section>
      <h2>Key Takeaways</h2>
      <div class="takeaways-card">
        <ol class="takeaways-list">
          {''.join(f'<li>{escape(t)}</li>' for t in experiment["key_takeaways"])}
        </ol>
      </div>
      <div class="caveat" style="margin-top:18px;">
        <div class="caveat-title">&#9888; Note on Kimi K2.5</div>
        <p>
          Kimi K2.5 was too slow to run for as many turns as the other models
          (12&ndash;19 turns in prompted experiments vs. 100&ndash;200 for the rest).
          It is included because its early responses show interesting personality
          and a unique flavor, but its metrics should not be directly compared to
          the other models due to the much smaller sample size.
        </p>
      </div>
    </section>

    <section>
      <h2>Experiment Snapshot</h2>
      <p class="section-copy">
        These summary cards tell you how broad the experiment is before you dive into the details.
      </p>
      <div class="stat-grid">
        <article class="stat-card">
          <div class="stat-label">Runs</div>
          <div class="stat-value">{fmt_int(experiment["total_runs"])}</div>
          <div class="stat-detail">{fmt_int(experiment["completed_runs"])} completed runs in this set.</div>
        </article>
        <article class="stat-card">
          <div class="stat-label">Turns</div>
          <div class="stat-value">{fmt_int(experiment["total_turns"])}</div>
          <div class="stat-detail">Total saved turns across all models.</div>
        </article>
        <article class="stat-card">
          <div class="stat-label">Tokens</div>
          <div class="stat-value">{fmt_int(experiment["total_tokens"])}</div>
          <div class="stat-detail">Aggregate token count for this experiment.</div>
        </article>
        <article class="stat-card">
          <div class="stat-label">Question</div>
          <div class="stat-value">Why?</div>
          <div class="stat-detail">Repeated continuously inside this prompt frame.</div>
        </article>
      </div>
    </section>

    <section>
      <h2>Word Clouds</h2>
      <p class="section-copy">
        A quick visual read of which words dominate each model's responses in this
        experiment. Not precise on their own, but useful for getting a feel for vocabulary.
      </p>
      <div class="wordcloud-grid">
        {''.join(wordcloud_cards)}
      </div>
    </section>

    <section>
      <h2>Key Metrics</h2>
      <p class="section-copy">
        Compact summaries of repetition, distinctive vocabulary, and response length.
        Lower repetition and more varied pacing usually mean the model stayed creative longer.
      </p>
      <div class="metrics-summary">
        <article class="content-card">
          <h3>Repetition at a glance</h3>
          <p class="body-copy muted" style="margin-bottom:12px;font-size:0.88rem;">
            Mean trigram reuse: what share of three-word phrases in each turn the model
            had already used earlier. Lower is better. Bar length = reuse %.
          </p>
          <div class="table-wrap">
            <table>
              <thead><tr><th>Model</th><th>Onset turn</th><th>Mean reuse</th><th></th></tr></thead>
              <tbody>
                {''.join(_repetition_rows(experiment))}
              </tbody>
            </table>
          </div>
        </article>
        <article class="content-card">
          <h3>Top distinctive words per model</h3>
          <p class="body-copy muted" style="margin-bottom:12px;font-size:0.88rem;">
            Words most characteristic of each model compared to the others (TF-IDF).
          </p>
          <div class="table-wrap">
            <table>
              <thead><tr><th>Model</th><th>Top words</th></tr></thead>
              <tbody>
                {''.join(_words_rows(experiment))}
              </tbody>
            </table>
          </div>
        </article>
        <article class="content-card">
          <h3>Response length</h3>
          <p class="body-copy muted" style="margin-bottom:12px;font-size:0.88rem;">
            Average completion tokens per turn. Higher values mean longer responses.
          </p>
          <div class="table-wrap">
            <table>
              <thead><tr><th>Model</th><th>Avg tokens per turn</th></tr></thead>
              <tbody>
                {''.join(_length_rows(experiment))}
              </tbody>
            </table>
          </div>
        </article>
      </div>
    </section>

    <section>
      <h2>Model Summary Table</h2>
      <p class="section-copy">
        This table condenses the main numeric comparisons for the experiment into one place.
      </p>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Model</th>
              <th>Status</th>
              <th>Turns</th>
              <th>Total tokens</th>
              <th>Repetition onset</th>
              <th>Avg tokens per turn</th>
              <th>Mean trigram reuse</th>
            </tr>
          </thead>
          <tbody>
            {''.join(rows)}
          </tbody>
        </table>
      </div>
    </section>

    <section>
      <h2>Model Profiles</h2>
      <p class="section-copy">
        These cards combine the most useful statistics with a few lexical clues about each run.
      </p>
      <div class="model-grid">
        {''.join(model_cards)}
      </div>
    </section>

    <footer class="site-footer">
      <a href="../index.html">Back to the project overview</a> or continue into the
      <a href="../conversation-viewer/index.html">conversation viewer</a> for turn-by-turn reading.
    </footer>
  </main>
</body>
</html>
"""
        )
        (experiments_dir / f"{experiment_name}.html").write_text(html)


def write_site_assets(docs_dir: Path) -> None:
    assets_dir = docs_dir / "assets"
    ensure_dir(assets_dir)
    (assets_dir / "site.css").write_text(SITE_CSS.strip() + "\n")
    (docs_dir / ".nojekyll").write_text("")
    (docs_dir / "404.html").write_text(
        """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta http-equiv="refresh" content="0; url=./index.html">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Redirecting…</title>
</head>
<body>
  <p>Redirecting to <a href="./index.html">AI Koans</a>…</p>
</body>
</html>
"""
    )


def copy_public_assets(output_dir: Path, docs_dir: Path, experiments: dict[str, dict]) -> None:
    comparisons_dir = docs_dir / "comparisons"
    ensure_dir(comparisons_dir)
    for experiment_name in EXPERIMENT_ORDER:
        exp_assets_dir = docs_dir / "assets" / "experiments" / experiment_name
        ensure_dir(exp_assets_dir)
        copy_file(
            output_dir / f"{experiment_name}_comparison.html",
            comparisons_dir / f"{experiment_name}.html",
        )

        wordcloud_dir = exp_assets_dir / "wordclouds"
        ensure_dir(wordcloud_dir)
        for model in experiments[experiment_name]["models"]:
            model_slug = model["model_slug"]
            copy_file(
                output_dir / f"{model_slug}_{experiment_name}_wordcloud.png",
                wordcloud_dir / f"{model_slug}.png",
            )


def build_site(docs_dir: Path, data_dir: Path, output_dir: Path) -> None:
    if docs_dir.exists():
        shutil.rmtree(docs_dir)
    ensure_dir(docs_dir)

    dataset = build_dataset(data_dir, output_dir)
    runs_by_experiment: dict[str, list[dict]] = {}
    for run in dataset["runs"]:
        runs_by_experiment.setdefault(run["experiment_name"], []).append(run)

    experiments = build_experiment_data(runs_by_experiment, output_dir)

    site_data = {
        "experiments": experiments,
        "total_runs": len(dataset["runs"]),
        "total_turns": sum(run["total_turns"] for run in dataset["runs"]),
        "total_tokens": sum(run["total_tokens"] for run in dataset["runs"]),
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }

    write_site_assets(docs_dir)
    copy_public_assets(output_dir, docs_dir, experiments)
    render_index(site_data, docs_dir)
    render_experiment_pages(site_data, docs_dir)

    viewer_dir = docs_dir / "conversation-viewer"
    write_viewer(viewer_dir, dataset)
    inject_viewer_home_link(viewer_dir / "conversation_viewer.html")
    viewer_output = viewer_dir / "conversation_viewer.html"
    viewer_output.rename(viewer_dir / "index.html")


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    build_site(
        docs_dir=repo_root / "docs",
        data_dir=repo_root / "data",
        output_dir=repo_root / "output",
    )
    print(f"Wrote static site to {repo_root / 'docs'}")


if __name__ == "__main__":
    main()
