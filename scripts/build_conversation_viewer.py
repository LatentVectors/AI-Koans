#!/usr/bin/env python3
"""Build a standalone HTML viewer for browsing and comparing conversations."""

from __future__ import annotations

import json
import re
from pathlib import Path


EXPERIMENT_NAMES = {
    "5d8a995a": "baseline",
    "2c873b03": "anti-repetition",
    "37fd330f": "free-expression",
    "831a6af7": "self-actualization",
    "7a290a5c": "write-your-book",
}

MODEL_ORDER = [
    "gpt-4o-mini",
    "claude-3.5-haiku",
    "grok-3-mini",
    "kimi-k2.5",
    "llama-4-scout",
]

TOKEN_STRIP_RE = re.compile(r"""^[\s\.,!?;:"'()\[\]{}]+|[\s\.,!?;:"'()\[\]{}]+$""")

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>AI Koans Conversation Viewer</title>
  <style>
    :root {
      color-scheme: dark;
      --controls-sticky-height: 118px;
      --jump-scroll-clearance: 92px;
      --bg: #0f1115;
      --panel: #17191f;
      --panel-2: #1d2028;
      --panel-3: #12141a;
      --text: #f3f4f6;
      --muted: #9aa0ac;
      --border: rgba(255, 255, 255, 0.08);
      --accent: #7aa2ff;
      --accent-2: #73d8bd;
      --none: #3b4250;
      --low: #5170a4;
      --medium: #c98a2c;
      --high: #dd5c3f;
      --severe: #b72d4a;
      --onset: #d95cff;
      --shadow: 0 6px 18px rgba(0, 0, 0, 0.12);
      --radius: 12px;
    }

    * {
      box-sizing: border-box;
    }

    body {
      margin: 0;
      font-family: "SF Pro Text", "Segoe UI", sans-serif;
      background: var(--bg);
      color: var(--text);
    }

    .page {
      max-width: 1600px;
      margin: 0 auto;
      padding: 20px 20px 36px;
    }

    .hero,
    .controls,
    .summary-grid,
    .viewer {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      box-shadow: var(--shadow);
    }

    .hero {
      padding: 24px;
      margin-bottom: 14px;
    }

    .hero h1 {
      margin: 0 0 10px;
      font-size: 1.7rem;
      line-height: 1.1;
      letter-spacing: -0.03em;
      font-weight: 680;
    }

    .hero p {
      margin: 0;
      max-width: 72ch;
      color: var(--muted);
      line-height: 1.55;
    }

    .controls {
      position: sticky;
      top: 12px;
      z-index: 20;
      display: grid;
      grid-template-columns: minmax(0, 1.15fr) minmax(220px, 0.7fr) minmax(0, 1.15fr);
      gap: 12px;
      padding: 12px;
      margin-bottom: 14px;
      background: rgba(23, 25, 31, 0.92);
      backdrop-filter: blur(12px);
    }

    .field {
      display: flex;
      flex-direction: column;
      gap: 7px;
    }

    .field label,
    .toggle-label {
      font-size: 0.7rem;
      text-transform: uppercase;
      letter-spacing: 0.1em;
      color: var(--muted);
    }

    select,
    button {
      appearance: none;
      width: 100%;
      border: 1px solid var(--border);
      border-radius: 9px;
      background: var(--panel-3);
      color: var(--text);
      padding: 10px 12px;
      font: inherit;
      box-shadow: none;
    }

    button {
      cursor: pointer;
      transition: border-color 0.15s ease, background 0.15s ease;
    }

    button:hover {
      border-color: rgba(122, 162, 255, 0.45);
      background: #181b22;
    }

    .toggle-wrap {
      display: flex;
      align-items: end;
    }

    .toggle {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 14px;
      width: 100%;
      padding: 10px 12px;
      border: 1px solid var(--border);
      border-radius: 9px;
      background: var(--panel-3);
    }

    .toggle.disabled {
      opacity: 0.62;
      cursor: not-allowed;
    }

    .toggle input {
      width: 18px;
      height: 18px;
      accent-color: var(--accent);
    }

    .summary-grid {
      display: grid;
      gap: 12px;
      padding: 12px;
      margin-bottom: 14px;
    }

    .summary-grid.compare {
      grid-template-columns: repeat(2, minmax(0, 1fr));
    }

    .summary-grid.single {
      grid-template-columns: minmax(0, 1fr);
    }

    .summary-card {
      background: var(--panel-2);
      border: 1px solid rgba(255, 255, 255, 0.06);
      border-radius: 10px;
      padding: 16px 16px 14px;
      min-width: 0;
    }

    .summary-card h2 {
      margin: 0 0 6px;
      font-size: 1.15rem;
      line-height: 1.2;
    }

    .summary-card p {
      margin: 0 0 14px;
      color: var(--muted);
      line-height: 1.55;
    }

    .chips {
      display: flex;
      flex-wrap: wrap;
      gap: 7px;
      margin-bottom: 12px;
    }

    .chip {
      padding: 5px 8px;
      border-radius: 999px;
      background: rgba(255, 255, 255, 0.04);
      border: 1px solid rgba(255, 255, 255, 0.06);
      color: #d9dde6;
      font-size: 0.76rem;
      line-height: 1;
      white-space: nowrap;
    }

    .timeline-wrap {
      margin-top: 8px;
    }

    .timeline-label {
      margin-bottom: 8px;
      color: var(--muted);
      font-size: 0.78rem;
    }

    .timeline-plot {
      position: relative;
      border-radius: 7px;
      background: var(--panel-3);
      border: 1px solid rgba(255, 255, 255, 0.06);
      padding: 7px;
    }

    .timeline-plot.scrollable {
      max-height: 136px;
      overflow-y: auto;
      scrollbar-width: thin;
    }

    .timeline {
      display: flex;
      flex-wrap: wrap;
      align-items: end;
      align-content: flex-start;
      gap: 7px 3px;
    }

    .bar-wrap {
      position: relative;
      display: flex;
      align-items: end;
      flex: 0 0 calc((100% - (var(--timeline-cols) - 1) * 3px) / var(--timeline-cols));
      min-height: 12px;
      --bar-height: 12%;
    }

    .bar {
      display: block;
      width: 100%;
      min-height: 6px;
      border-radius: 999px;
      opacity: 0.95;
      background: var(--none);
      text-decoration: none;
      transition: transform 0.12s ease, opacity 0.12s ease;
    }

    .bar:hover,
    .bar:focus-visible {
      opacity: 1;
      transform: translateY(-2px);
      outline: none;
      box-shadow: 0 0 0 2px rgba(255, 255, 255, 0.1);
    }

    .bar.low { background: var(--low); }
    .bar.medium { background: var(--medium); }
    .bar.high { background: var(--high); }
    .bar.severe { background: var(--severe); }
    .bar.onset {
      background: linear-gradient(180deg, var(--onset), #ffb0ff);
      box-shadow: 0 0 12px rgba(217, 92, 255, 0.45);
    }

    .timeline-footnote {
      margin-top: 5px;
      color: var(--muted);
      font-size: 0.72rem;
      line-height: 1.4;
    }

    .timeline-tooltip {
      position: fixed;
      z-index: 1000;
      min-width: 190px;
      max-width: 260px;
      padding: 10px 12px;
      border-radius: 12px;
      background: rgba(24, 27, 34, 0.98);
      border: 1px solid rgba(255, 255, 255, 0.08);
      box-shadow: 0 18px 50px rgba(0, 0, 0, 0.32);
      color: var(--text);
      pointer-events: none;
      opacity: 0;
      transform: translateY(4px);
      transition: opacity 0.14s ease, transform 0.14s ease;
    }

    .timeline-tooltip.visible {
      opacity: 1;
      transform: translateY(0);
    }

    .timeline-tooltip-title {
      margin-bottom: 8px;
      font-size: 0.82rem;
      font-weight: 700;
      letter-spacing: 0.01em;
    }

    .timeline-tooltip-grid {
      display: grid;
      grid-template-columns: auto 1fr;
      gap: 6px 10px;
      align-items: baseline;
      font-size: 0.75rem;
      line-height: 1.35;
    }

    .timeline-tooltip-label {
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.07em;
      font-size: 0.64rem;
    }

    .timeline-tooltip-value {
      color: var(--text);
      text-align: right;
      font-variant-numeric: tabular-nums;
    }

    .viewer {
      overflow: hidden;
    }

    .viewer-header,
    .row {
      display: grid;
      grid-template-columns: 76px minmax(0, 1fr);
    }

    .viewer.compare .viewer-header,
    .viewer.compare .row {
      grid-template-columns: 76px minmax(0, 1fr) minmax(0, 1fr);
    }

    .viewer-header {
      position: static;
      background: rgba(23, 25, 31, 0.96);
      border-bottom: 1px solid rgba(255, 255, 255, 0.06);
      margin-bottom: 2px;
      box-shadow: none;
    }

    .viewer-header div {
      padding: 11px 12px;
      font-size: 0.7rem;
      font-weight: 700;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      color: var(--muted);
    }

    .turn-col {
      border-right: 1px solid var(--border);
      text-align: center;
    }

    .run-col {
      border-right: 1px solid var(--border);
    }

    .viewer.compare .run-col:last-child,
    .viewer.single .run-col:last-child {
      border-right: 0;
    }

    .row {
      border-bottom: 1px solid rgba(255, 255, 255, 0.04);
      align-items: stretch;
      scroll-margin-top: calc(
        var(--controls-sticky-height) + 24px
      );
    }

    .row:nth-child(odd) {
      background: rgba(255, 255, 255, 0.01);
    }

    .turn-cell {
      display: flex;
      align-items: start;
      justify-content: center;
      padding: 14px 10px;
      border-right: 1px solid var(--border);
      color: #b9bfca;
      font-size: 0.82rem;
      font-weight: 700;
    }

    .message-cell {
      padding: 8px;
      border-right: 1px solid rgba(255, 255, 255, 0.04);
    }

    .viewer.compare .message-cell:last-child,
    .viewer.single .message-cell:last-child {
      border-right: 0;
    }

    .message-card {
      height: 100%;
      border-radius: 10px;
      border: 1px solid rgba(255, 255, 255, 0.06);
      background: var(--panel-2);
      padding: 12px;
      box-shadow: none;
    }

    .message-card.none { border-left: 6px solid var(--none); }
    .message-card.low {
      border-left: 6px solid var(--low);
      background: color-mix(in srgb, var(--panel-2) 88%, var(--low) 12%);
    }
    .message-card.medium {
      border-left: 6px solid var(--medium);
      background: color-mix(in srgb, var(--panel-2) 85%, var(--medium) 15%);
    }
    .message-card.high {
      border-left: 6px solid var(--high);
      background: color-mix(in srgb, var(--panel-2) 82%, var(--high) 18%);
    }
    .message-card.severe {
      border-left: 6px solid var(--severe);
      background: color-mix(in srgb, var(--panel-2) 80%, var(--severe) 20%);
    }
    .message-card.onset {
      border-left: 6px solid var(--onset);
      border-color: rgba(217, 92, 255, 0.35);
      box-shadow: 0 0 0 1px rgba(217, 92, 255, 0.18);
      background: color-mix(in srgb, var(--panel-2) 80%, var(--onset) 20%);
    }

    .meta {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-bottom: 12px;
    }

    .badge {
      padding: 5px 8px;
      border-radius: 999px;
      background: rgba(255, 255, 255, 0.04);
      border: 1px solid rgba(255, 255, 255, 0.06);
      font-size: 0.76rem;
      color: #e4e7ee;
      line-height: 1;
    }

    .badge.score { font-weight: 700; }
    .badge.onset {
      color: #ffdfff;
      border-color: rgba(217, 92, 255, 0.38);
      background: rgba(217, 92, 255, 0.16);
    }

    .message-text {
      margin: 0;
      color: var(--text);
      white-space: pre-wrap;
      line-height: 1.55;
      font-size: 0.94rem;
      overflow-wrap: anywhere;
    }

    .repeated-phrases {
      margin-top: 12px;
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
    }

    .phrase {
      padding: 5px 8px;
      border-radius: 999px;
      background: rgba(255, 183, 77, 0.08);
      border: 1px solid rgba(255, 183, 77, 0.16);
      color: #f2d2a0;
      font-size: 0.75rem;
      line-height: 1.1;
    }

    .empty {
      display: flex;
      align-items: center;
      justify-content: center;
      min-height: 96px;
      border-radius: 10px;
      border: 1px dashed rgba(255, 255, 255, 0.12);
      color: var(--muted);
      background: rgba(255, 255, 255, 0.02);
      font-style: italic;
    }

    .footer-note {
      padding: 12px 14px 14px;
      color: var(--muted);
      font-size: 0.76rem;
      line-height: 1.45;
    }

    @media (max-width: 1300px) {
      .controls {
        grid-template-columns: repeat(2, minmax(0, 1fr));
      }
    }

    @media (max-width: 1000px) {
      .summary-grid.compare,
      .viewer.compare .viewer-header,
      .viewer.compare .row {
        grid-template-columns: 76px minmax(0, 1fr);
      }

      .viewer.compare .message-cell.secondary,
      .viewer.compare .run-col.secondary {
        display: none;
      }
    }

    @media (max-width: 720px) {
      .page {
        padding: 14px;
      }

      .controls {
        position: static;
        grid-template-columns: minmax(0, 1fr);
      }

      .viewer-header {
        top: 0;
      }
    }
  </style>
</head>
<body>
  <div class="page">
    <section class="hero">
      <h1>AI Koans Conversation Viewer</h1>
      <p>
        Browse any saved run, compare two runs side-by-side, and see where
        repetition starts to take over. Purple marks the detected repetition
        onset turn, while warmer colors indicate stronger trigram reuse.
      </p>
    </section>

    <section class="controls">
      <div class="field">
        <label for="runASelect">Run A</label>
        <select id="runASelect"></select>
      </div>
      <div id="compareToggleWrap" class="toggle-wrap">
        <label class="toggle">
          <span class="toggle-label">Compare Side-by-Side</span>
          <input id="compareToggle" type="checkbox">
        </label>
      </div>
      <div id="runBField" class="field">
        <label for="runBSelect">Run B</label>
        <select id="runBSelect"></select>
      </div>
    </section>

    <section id="summaryGrid" class="summary-grid"></section>

    <section id="viewer" class="viewer"></section>
  </div>
  <div id="timelineTooltip" class="timeline-tooltip" aria-hidden="true"></div>

  <script id="viewer-data" type="application/json">__DATA_JSON__</script>
  <script>
    const DATA = JSON.parse(document.getElementById("viewer-data").textContent);
    const RUN_MAP = Object.fromEntries(
      DATA.runs.map((run) => {
        run.turn_map = Object.fromEntries(
          run.turns.map((turn) => [String(turn.turn_number), turn]),
        );
        return [run.id, run];
      }),
    );

    const state = {
      compare: false,
      runA: null,
      runB: null,
    };

    const runASelectEl = document.getElementById("runASelect");
    const runBSelectEl = document.getElementById("runBSelect");
    const compareToggleEl = document.getElementById("compareToggle");
    const compareToggleWrapEl = document.getElementById("compareToggleWrap");
    const runBFieldEl = document.getElementById("runBField");
    const controlsEl = document.querySelector(".controls");
    const summaryGridEl = document.getElementById("summaryGrid");
    const viewerEl = document.getElementById("viewer");
    const timelineTooltipEl = document.getElementById("timelineTooltip");
    let timelineTooltipTimer = null;
    let timelineTooltipTarget = null;
    let lastPointerX = 0;
    let lastPointerY = 0;

    function escapeHtml(value) {
      return value
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;");
    }

    function formatNumber(value) {
      return Number(value).toLocaleString();
    }

    function formatCost(value) {
      return "$" + Number(value).toFixed(4);
    }

    function formatRatio(value) {
      return (Number(value || 0) * 100).toFixed(1) + "%";
    }

    function formatBucketLabel(bucket) {
      if (bucket === "onset") {
        return "Onset";
      }
      return bucket.charAt(0).toUpperCase() + bucket.slice(1);
    }

    function onsetLabel(run) {
      if (!run.surface_onset_turn) {
        return "no detected onset";
      }
      return "turn " + run.surface_onset_turn;
    }

    function getSelectableRuns() {
      return DATA.runs;
    }

    function isCompactViewport() {
      return window.innerWidth <= 1000;
    }

    function applyResponsiveMode() {
      const compact = isCompactViewport();
      const toggleLabel = compareToggleEl ? compareToggleEl.closest(".toggle") : null;

      if (compact && state.compare) {
        state.compare = false;
      }

      if (compareToggleEl) {
        compareToggleEl.disabled = compact;
        compareToggleEl.title = compact
          ? "Side-by-side comparison is disabled on narrow screens."
          : "";
      }

      if (toggleLabel) {
        toggleLabel.classList.toggle("disabled", compact);
      }

      if (compareToggleWrapEl) {
        compareToggleWrapEl.hidden = compact;
      }

      if (runBFieldEl) {
        runBFieldEl.hidden = compact;
      }
    }

    function ensureSelectedRuns() {
      const selectableRuns = getSelectableRuns();
      const selectableIds = new Set(selectableRuns.map((run) => run.id));
      if (!state.runA || !selectableIds.has(state.runA)) {
        state.runA = selectableRuns[0]?.id || DATA.runs[0]?.id || null;
      }
      if (!state.runB || !selectableIds.has(state.runB) || state.runB === state.runA) {
        const alternate = selectableRuns.find((run) => run.id !== state.runA);
        state.runB = alternate ? alternate.id : state.runA;
      }
    }

    function buildOptionGroups(selectedId) {
      const runs = getSelectableRuns();
      const grouped = new Map();
      for (const run of runs) {
        if (!grouped.has(run.experiment_name)) {
          grouped.set(run.experiment_name, []);
        }
        grouped.get(run.experiment_name).push(run);
      }

      const fragments = [];
      for (const experimentName of DATA.experiment_names) {
        const groupRuns = grouped.get(experimentName) || [];
        if (!groupRuns.length) {
          continue;
        }
        const options = groupRuns
          .map((run) => {
            const selected = run.id === selectedId ? " selected" : "";
            return (
              "<option value=\\"" + run.id + "\\"" + selected + ">" +
              escapeHtml(run.experiment_name + " / " + run.model_slug) +
              "</option>"
            );
          })
          .join("");
        fragments.push(
          "<optgroup label=\\"" + escapeHtml(experimentName) + "\\">" +
            options +
          "</optgroup>",
        );
      }
      return fragments.join("");
    }

    function populateControls() {
      applyResponsiveMode();
      ensureSelectedRuns();
      runASelectEl.innerHTML = buildOptionGroups(state.runA);
      runBSelectEl.innerHTML = buildOptionGroups(state.runB);
      compareToggleEl.checked = state.compare;
      runBSelectEl.disabled = !state.compare;
    }

    function getRun(runId) {
      return RUN_MAP[runId] || null;
    }

    function getSelectedRuns() {
      const runA = getRun(state.runA);
      const runB = state.compare ? getRun(state.runB) : null;
      return [runA, runB].filter(Boolean);
    }

    function syncStickyOffsets() {
      if (!controlsEl) {
        return;
      }
      const controlsHeight = Math.ceil(controlsEl.getBoundingClientRect().height);
      document.documentElement.style.setProperty(
        "--controls-sticky-height",
        (controlsHeight + 12) + "px",
      );
    }

    function positionTimelineTooltip(clientX, clientY) {
      if (!timelineTooltipEl) {
        return;
      }
      const offset = 14;
      const rect = timelineTooltipEl.getBoundingClientRect();
      let left = clientX + offset;
      let top = clientY + offset;

      if (left + rect.width > window.innerWidth - 12) {
        left = clientX - rect.width - offset;
      }
      if (top + rect.height > window.innerHeight - 12) {
        top = clientY - rect.height - offset;
      }

      timelineTooltipEl.style.left = Math.max(12, left) + "px";
      timelineTooltipEl.style.top = Math.max(12, top) + "px";
    }

    function hideTimelineTooltip() {
      if (timelineTooltipTimer) {
        window.clearTimeout(timelineTooltipTimer);
        timelineTooltipTimer = null;
      }
      timelineTooltipTarget = null;
      if (!timelineTooltipEl) {
        return;
      }
      timelineTooltipEl.classList.remove("visible");
      timelineTooltipEl.setAttribute("aria-hidden", "true");
    }

    function scrollRowIntoView(turnNumber, behavior = "smooth") {
      const row = document.getElementById("turn-" + turnNumber);
      if (!row) {
        return;
      }

      const controlsHeight = controlsEl
        ? Math.ceil(controlsEl.getBoundingClientRect().height) + 12
        : 0;
      const clearance = 20;
      const rowTop = window.scrollY + row.getBoundingClientRect().top;
      const targetTop = Math.max(
        0,
        rowTop - controlsHeight - clearance,
      );
      window.scrollTo({ top: targetTop, behavior });
    }

    function scrollToHashTurn(behavior = "auto") {
      const match = window.location.hash.match(/^#turn-(\\d+)$/);
      if (!match) {
        return;
      }
      const turnNumber = Number(match[1]);
      if (!Number.isFinite(turnNumber)) {
        return;
      }
      window.requestAnimationFrame(() => {
        scrollRowIntoView(turnNumber, behavior);
      });
    }

    function showTimelineTooltip(target) {
      if (!timelineTooltipEl) {
        return;
      }

      const turn = target.dataset.turn;
      const ratio = target.dataset.ratio;
      const bucket = target.dataset.bucket;
      const onset = target.dataset.onset === "true";

      timelineTooltipEl.innerHTML =
        '<div class="timeline-tooltip-title">Turn ' + escapeHtml(turn) + "</div>" +
        '<div class="timeline-tooltip-grid">' +
          '<div class="timeline-tooltip-label">Repetition</div>' +
          '<div class="timeline-tooltip-value">' + escapeHtml(formatRatio(ratio)) + "</div>" +
          '<div class="timeline-tooltip-label">Level</div>' +
          '<div class="timeline-tooltip-value">' + escapeHtml(formatBucketLabel(bucket)) + "</div>" +
          '<div class="timeline-tooltip-label">Status</div>' +
          '<div class="timeline-tooltip-value">' + (onset ? "Detected onset" : "Normal turn") + "</div>" +
        "</div>";

      timelineTooltipEl.classList.add("visible");
      timelineTooltipEl.setAttribute("aria-hidden", "false");
      positionTimelineTooltip(lastPointerX, lastPointerY);
    }

    function scheduleTimelineTooltip(target) {
      hideTimelineTooltip();
      timelineTooltipTarget = target;
      timelineTooltipTimer = window.setTimeout(() => {
        if (timelineTooltipTarget === target) {
          showTimelineTooltip(target);
        }
      }, 500);
    }

    function computeRange(runs) {
      const maxTurns = Math.max(...runs.map((run) => run.total_turns));
      return { start: 1, end: maxTurns };
    }

    function renderTimeline(run) {
      const timelineCols = run.turns.length > 200 ? 40 : 36;
      const scrollableClass = run.turns.length > 200 ? " scrollable" : "";
      const bars = run.turns
        .map((turn) => {
          const ratio = Math.max(0, Math.min(turn.surface_ratio_3gram || 0, 1));
          const height = Math.max(ratio * 100, ratio > 0 ? 12 : 10);
          return (
            '<div class="bar-wrap" style="--bar-height: ' + height + '%;">' +
              '<a class="bar ' + turn.repetition_bucket +
              '" href="#turn-' + turn.turn_number +
              '" data-turn-link="true" data-turn="' + turn.turn_number +
              '" data-ratio="' + String(turn.surface_ratio_3gram || 0) +
              '" data-bucket="' + turn.repetition_bucket +
              '" data-onset="' + String(Boolean(turn.is_surface_onset)) +
              '" style="height: ' + height + '%;" aria-label="' +
              escapeHtml(
                "Turn " + turn.turn_number +
                ", repetition " + formatRatio(turn.surface_ratio_3gram) +
                (turn.is_surface_onset ? ", onset" : "")
              ) + '"></a>' +
            "</div>"
          );
        })
        .join("");

      return (
        '<div class="timeline-wrap">' +
          '<div class="timeline-label">Repetition timeline</div>' +
          '<div class="timeline-plot' + scrollableClass +
          '" style="--timeline-cols: ' + timelineCols + ';">' +
            '<div class="timeline">' + bars + "</div>" +
          "</div>" +
          '<div class="timeline-footnote">Click a pill to jump to that turn. Hover for 0.5 seconds to see repetition metrics. Long runs scroll vertically after 200 turns.</div>' +
        "</div>"
      );
    }

    function renderSummaryCard(run, label) {
      const chips = [
        label,
        run.experiment_name,
        run.model_slug,
        run.status,
        run.total_turns + " turns",
        "onset " + onsetLabel(run),
        formatNumber(run.total_tokens) + " tokens",
        formatCost(run.total_cost),
      ]
        .map((text) => '<span class="chip">' + escapeHtml(text) + "</span>")
        .join("");

      const promptText = run.system_prompt
        ? escapeHtml(run.system_prompt)
        : "No system prompt";

      const repeated = (run.top_repeated_trigrams || [])
        .slice(0, 8)
        .map((item) => {
          return (
            '<span class="chip">' +
            escapeHtml(item.ngram + " (" + item.count + ")") +
            "</span>"
          );
        })
        .join("");

      return (
        '<article class="summary-card">' +
          "<h2>" + escapeHtml(label + ": " + run.model_slug) + "</h2>" +
          "<p>" + escapeHtml(run.experiment_name) +
          " run. Purple marks the detected repetition onset; warmer colors " +
          "show stronger trigram reuse.</p>" +
          '<div class="chips">' + chips + "</div>" +
          '<p><strong>System prompt:</strong> ' + promptText + "</p>" +
          (repeated
            ? '<div class="chips">' + repeated + "</div>"
            : '<div class="chips"><span class="chip">No repeated trigram summary</span></div>') +
          renderTimeline(run) +
        "</article>"
      );
    }

    function renderEmptyCell() {
      return '<div class="message-cell"><div class="empty">No message for this turn.</div></div>';
    }

    function renderMessageCell(turn, extraClass) {
      if (!turn) {
        return renderEmptyCell();
      }

      const badges = [
        '<span class="badge">tokens ' + formatNumber(turn.completion_tokens) + "</span>",
        '<span class="badge score">reuse ' + formatRatio(turn.surface_ratio_3gram) + "</span>",
      ];

      if (turn.is_surface_onset) {
        badges.push('<span class="badge onset">repetition onset</span>');
      }

      const repeated = (turn.repeated_trigrams || [])
        .slice(0, 6)
        .map((phrase) => '<span class="phrase">' + escapeHtml(phrase) + "</span>")
        .join("");

      return (
        '<div class="message-cell ' + extraClass + '">' +
          '<div class="message-card ' + turn.repetition_bucket + '">' +
            '<div class="meta">' + badges.join("") + "</div>" +
            '<p class="message-text">' + escapeHtml(turn.assistant_response) + "</p>" +
            (repeated
              ? '<div class="repeated-phrases">' + repeated + "</div>"
              : "") +
          "</div>" +
        "</div>"
      );
    }

    function renderViewer() {
      const selectedRuns = getSelectedRuns();
      if (!selectedRuns.length) {
        summaryGridEl.className = "summary-grid single";
        summaryGridEl.innerHTML = '<article class="summary-card"><p>No runs found.</p></article>';
        viewerEl.className = "viewer single";
        viewerEl.innerHTML = "";
        return;
      }

      const [runA, runB] = selectedRuns;
      const range = computeRange(selectedRuns);

      summaryGridEl.className = "summary-grid " + (state.compare ? "compare" : "single");
      summaryGridEl.innerHTML =
        renderSummaryCard(runA, "Run A") +
        (state.compare && runB ? renderSummaryCard(runB, "Run B") : "");

      viewerEl.className = "viewer " + (state.compare ? "compare" : "single");

      const header =
        '<div class="viewer-header">' +
          '<div class="turn-col">Turn</div>' +
          '<div class="run-col primary">' + escapeHtml(runA.model_slug + " / " + runA.experiment_name) + "</div>" +
          (state.compare && runB
            ? '<div class="run-col secondary">' + escapeHtml(runB.model_slug + " / " + runB.experiment_name) + "</div>"
            : "") +
        "</div>";

      const rows = [];
      for (let turnNumber = range.start; turnNumber <= range.end; turnNumber += 1) {
        const leftTurn = runA.turn_map[String(turnNumber)] || null;
        const rightTurn = runB ? runB.turn_map[String(turnNumber)] || null : null;
        rows.push(
          '<div class="row" id="turn-' + turnNumber + '">' +
            '<div class="turn-cell">' + turnNumber + "</div>" +
            renderMessageCell(leftTurn, "primary") +
            (state.compare && runB ? renderMessageCell(rightTurn, "secondary") : "") +
          "</div>",
        );
      }

      const footer =
        '<div class="footer-note">Showing all turns: ' +
        range.start + "-" + range.end +
        ". Compare full conversation trajectories side-by-side." +
        "</div>";

      viewerEl.innerHTML = header + rows.join("") + footer;
      syncStickyOffsets();
    }

    function jumpToTurn(turnNumber) {
      const selectedRuns = getSelectedRuns();
      if (!selectedRuns.length) {
        return;
      }

      window.requestAnimationFrame(() => {
        scrollRowIntoView(turnNumber, "smooth");
      });
    }

    runASelectEl.addEventListener("change", (event) => {
      state.runA = event.target.value;
      if (state.compare && state.runA === state.runB) {
        const alternate = getSelectableRuns().find((run) => run.id !== state.runA);
        state.runB = alternate ? alternate.id : state.runA;
        populateControls();
      }
      renderViewer();
    });

    runBSelectEl.addEventListener("change", (event) => {
      state.runB = event.target.value;
      if (state.compare && state.runA === state.runB) {
        state.runA = getSelectableRuns().find((run) => run.id !== state.runB)?.id || state.runA;
        populateControls();
      }
      renderViewer();
    });

    compareToggleEl.addEventListener("change", (event) => {
      if (isCompactViewport()) {
        state.compare = false;
        populateControls();
        renderViewer();
        return;
      }
      state.compare = event.target.checked;
      populateControls();
      renderViewer();
    });

    summaryGridEl.addEventListener("click", (event) => {
      const target = event.target.closest("[data-turn-link='true']");
      if (!target) {
        return;
      }
      hideTimelineTooltip();
      event.preventDefault();
      jumpToTurn(Number(target.dataset.turn));
    });

    summaryGridEl.addEventListener("mouseover", (event) => {
      const target = event.target.closest(".bar");
      if (!target) {
        return;
      }
      scheduleTimelineTooltip(target);
    });

    summaryGridEl.addEventListener("mousemove", (event) => {
      lastPointerX = event.clientX;
      lastPointerY = event.clientY;
      if (timelineTooltipEl && timelineTooltipEl.classList.contains("visible")) {
        positionTimelineTooltip(lastPointerX, lastPointerY);
      }
    });

    summaryGridEl.addEventListener("mouseout", (event) => {
      const target = event.target.closest(".bar");
      if (!target) {
        return;
      }
      const related = event.relatedTarget;
      if (related && target.contains(related)) {
        return;
      }
      hideTimelineTooltip();
    });

    summaryGridEl.addEventListener("focusin", (event) => {
      const target = event.target.closest(".bar");
      if (!target) {
        return;
      }
      lastPointerX = window.innerWidth / 2;
      lastPointerY = window.innerHeight / 2;
      showTimelineTooltip(target);
    });

    summaryGridEl.addEventListener("focusout", (event) => {
      const target = event.target.closest(".bar");
      if (!target) {
        return;
      }
      hideTimelineTooltip();
    });

    state.runA = DATA.default_pair[0];
    state.runB = DATA.default_pair[1];
    syncStickyOffsets();
    populateControls();
    renderViewer();
    scrollToHashTurn("auto");
    window.addEventListener("hashchange", () => scrollToHashTurn("auto"));
    window.addEventListener("resize", () => {
      const wasCompareEnabled = state.compare;
      applyResponsiveMode();
      syncStickyOffsets();
      if (wasCompareEnabled !== state.compare) {
        populateControls();
        renderViewer();
        return;
      }
      populateControls();
    });
  </script>
</body>
</html>
"""


def experiment_name(experiment_hash: str | None, question_hash: str) -> str:
    key = experiment_hash or question_hash
    return EXPERIMENT_NAMES.get(key, key)


def normalize_token(token: str) -> str:
    return TOKEN_STRIP_RE.sub("", token.lower())


def extract_ngrams(text: str, n: int = 3) -> list[tuple[str, ...]]:
    tokens = [normalize_token(token) for token in text.split()]
    tokens = [token for token in tokens if token]
    if len(tokens) < n:
        return []
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def repeated_trigrams_by_turn(responses: list[str]) -> list[list[str]]:
    seen: set[tuple[str, ...]] = set()
    repeated_by_turn: list[list[str]] = []

    for response in responses:
        current = extract_ngrams(response, n=3)
        repeated: list[str] = []
        repeated_seen: set[tuple[str, ...]] = set()
        for ngram in current:
            if ngram in seen and ngram not in repeated_seen:
                repeated.append(" ".join(ngram))
                repeated_seen.add(ngram)
        repeated_by_turn.append(repeated[:8])
        seen.update(current)

    return repeated_by_turn


def repetition_bucket(turn_number: int, ratio: float, onset_turn: int | None) -> str:
    if onset_turn is not None and turn_number == onset_turn:
        return "onset"
    if ratio >= 0.45:
        return "severe"
    if ratio >= 0.3:
        return "high"
    if ratio >= 0.15:
        return "medium"
    if ratio > 0:
        return "low"
    return "none"


def load_repetition_map(output_dir: Path) -> dict[tuple[str, str], dict]:
    repetition_map: dict[tuple[str, str], dict] = {}
    for path in sorted(output_dir.glob("*_repetition.json")):
        payload = json.loads(path.read_text())
        model_slug = payload.get("model_slug")
        exp_hash = payload.get("experiment_hash")
        if model_slug and exp_hash:
            repetition_map[(model_slug, exp_hash)] = payload
    return repetition_map


def load_runs(data_dir: Path, output_dir: Path) -> list[dict]:
    repetition_map = load_repetition_map(output_dir)
    runs: list[dict] = []

    for path in sorted(data_dir.glob("*.json")):
        convo = json.loads(path.read_text())
        metadata = convo["metadata"]
        turns = convo["turns"]
        if not turns:
            continue

        exp_hash = metadata.get("experiment_hash") or metadata["question_hash"]
        exp_name = experiment_name(metadata.get("experiment_hash"), metadata["question_hash"])
        repetition = repetition_map.get((metadata["model_slug"], exp_hash), {})
        repetition_turns = {
            item["turn"]: item for item in repetition.get("surface_per_turn", [])
        }
        repeated_by_turn = repeated_trigrams_by_turn(
            [turn["assistant_response"] for turn in turns]
        )
        onset_turn = repetition.get("surface_onset_turn")

        serialized_turns = []
        for turn, repeated in zip(turns, repeated_by_turn, strict=True):
            turn_number = turn["turn_number"]
            repetition_metrics = repetition_turns.get(turn_number, {})
            ratio_3gram = repetition_metrics.get("surface_ratio_3gram", 0.0)
            ratio_4gram = repetition_metrics.get("surface_ratio_4gram", 0.0)
            serialized_turn = {
                "turn_number": turn_number,
                "timestamp": turn["timestamp"],
                "assistant_response": turn["assistant_response"],
                "completion_tokens": turn["completion_tokens"],
                "prompt_tokens": turn["prompt_tokens"],
                "cumulative_tokens": turn["cumulative_tokens"],
                "surface_ratio_3gram": ratio_3gram,
                "surface_ratio_4gram": ratio_4gram,
                "repetition_bucket": repetition_bucket(
                    turn_number,
                    ratio_3gram,
                    onset_turn,
                ),
                "is_surface_onset": onset_turn == turn_number,
                "repeated_trigrams": repeated,
            }
            serialized_turns.append(serialized_turn)

        run = {
            "id": path.stem,
            "filename": path.name,
            "model_slug": metadata["model_slug"],
            "experiment_hash": exp_hash,
            "experiment_name": exp_name,
            "question": metadata["question"],
            "system_prompt": metadata.get("system_prompt"),
            "status": metadata["status"],
            "total_turns": metadata["total_turns"],
            "total_tokens": metadata["total_tokens"],
            "total_cost": metadata["total_cost"],
            "started_at": metadata["started_at"],
            "completed_at": metadata.get("completed_at"),
            "surface_onset_turn": onset_turn,
            "semantic_onset_turn": repetition.get("semantic_onset_turn"),
            "top_repeated_trigrams": repetition.get("top_repeated_trigrams", []),
            "turns": serialized_turns,
        }
        runs.append(run)

    order_lookup = {slug: index for index, slug in enumerate(MODEL_ORDER)}
    runs.sort(
        key=lambda run: (
            DATASET["experiment_order"].get(run["experiment_name"], 99),
            order_lookup.get(run["model_slug"], 99),
            run["model_slug"],
        )
    )
    return runs


DATASET = {
    "experiment_order": {
        "baseline": 0,
        "anti-repetition": 1,
        "free-expression": 2,
        "self-actualization": 3,
        "write-your-book": 4,
    }
}


def build_dataset(data_dir: Path, output_dir: Path) -> dict:
    runs = load_runs(data_dir, output_dir)
    default_pair = [
        runs[0]["id"] if runs else None,
        runs[1]["id"] if len(runs) > 1 else (runs[0]["id"] if runs else None),
    ]

    return {
        "runs": runs,
        "experiment_names": list(DATASET["experiment_order"].keys()),
        "default_pair": default_pair,
    }


def write_viewer(output_dir: Path, dataset: dict) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    data_json = json.dumps(dataset, ensure_ascii=False).replace("</", "<\\/")
    html = HTML_TEMPLATE.replace("__DATA_JSON__", data_json)
    out_path = output_dir / "conversation_viewer.html"
    out_path.write_text(html)
    return out_path


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    data_dir = repo_root / "data"
    output_dir = repo_root / "output"

    dataset = build_dataset(data_dir, output_dir)
    out_path = write_viewer(output_dir, dataset)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
